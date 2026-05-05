#!/bin/bash

set -a && source .env 2>/dev/null; set +a

# Anomaly detection inference for the Denoising Autoencoder
# (Kascenas et al., DGM4MICCAI 2021).
#
# Pipeline (paper, kept verbatim):
#   * Forward an input slice through the trained DAE → reconstruction.
#   * Anomaly score = mean over modalities of |input - recon|, masked by
#     the eroded brain foreground, then 5×5 median-pooled. SINGLE channel
#     (the paper does not split per modality).
#   * AP and best-DICE threshold are computed by pooling pixels across
#     ALL evaluated unhealthy slices, exactly as in evaluate.py.
#
# Output layout (mirrors flow-matching-main/execute_anomaly_detection.sh):
#   * sample_{idx}_{tag}.png  with tag ∈ {unhealthy, healthy}
#   * Unhealthy → DICE / IoU / AUROC + AP per sample, plus pooled best-DICE.
#   * Healthy   → PSNR / SSIM per modality + combined.
#   * metrics.csv (per sample), summary.txt (aggregates), infer.log.

# --use-cc : enable connected-component filter on the binarised mask.
#            Paper applies it 3D over a patient volume; per-slice eval here
#            falls back to 2D with the same min-component-size = 20.
USE_CC=0
for arg in "$@"; do
    case "$arg" in
        --use-cc)    USE_CC=1 ;;
        --no-use-cc) USE_CC=0 ;;
    esac
done

# ---------------------------------------------------------------- data path
if [ -d "/workspace/brats2021" ]; then
    DATA_PATH="${DATA_PATH:-/workspace/brats2021}"
else
    DATA_PATH="${DATA_PATH:-$(cd "$(dirname "$0")/.." && pwd)/data/brats2021}"
fi

# ---------------------------------------------------------------- checkpoint
CKPT_DIR="${CKPT_DIR:-./saved_models}"
CHECKPOINT="${CHECKPOINT:-$(ls -t "$CKPT_DIR"/*.pt 2>/dev/null | head -1)}"
if [ -z "$CHECKPOINT" ]; then
    echo "ERROR: No checkpoint found in $CKPT_DIR/"
    echo "Set CHECKPOINT=./saved_models/<id>.pt"
    exit 1
fi

# ---------------------------------------------------------------- knobs
NUM_UNHEALTHY="${NUM_UNHEALTHY:-100}"
NUM_HEALTHY="${NUM_HEALTHY:-50}"
THRESHOLD_STEPS="${THRESHOLD_STEPS:-1000}"
DEPTH="${DEPTH:-4}"
WF="${WF:-6}"
N_INPUT="${N_INPUT:-4}"

OUTPUT_DIR="${OUTPUT_DIR:-./anomaly_results_dae_n${NUM_UNHEALTHY}_${NUM_HEALTHY}_thr${THRESHOLD_STEPS}$([ "$USE_CC" -eq 1 ] && echo "_cc")}"
mkdir -p "$OUTPUT_DIR"

echo "Checkpoint: $CHECKPOINT"
echo "Data:       $DATA_PATH"
echo "Output:     $OUTPUT_DIR"
echo "samples:    $NUM_UNHEALTHY unhealthy + $NUM_HEALTHY healthy"
echo "threshold sweep: $THRESHOLD_STEPS candidates  use_cc=$USE_CC"

EXTRA_ARGS=()
if [ "$USE_CC" -eq 1 ]; then
    EXTRA_ARGS+=(--use_cc)
fi

uv run python src/infer_anomaly.py \
    --checkpoint        "$CHECKPOINT" \
    --data_root         "$DATA_PATH" \
    --output_dir        "$OUTPUT_DIR" \
    --num_unhealthy     "$NUM_UNHEALTHY" \
    --num_healthy       "$NUM_HEALTHY" \
    --threshold_steps   "$THRESHOLD_STEPS" \
    --depth             "$DEPTH" \
    --wf                "$WF" \
    --n_input           "$N_INPUT" \
    --device            cuda \
    "${EXTRA_ARGS[@]}" \
    2>&1 | tee "$OUTPUT_DIR/infer.log"

echo "Inference completed! Results saved to $OUTPUT_DIR"

# Optional HuggingFace upload — single upload_folder call, NOT per-file.
# Set SKIP_HF_UPLOAD=1 to suppress (e.g. smoke tests).
if [ "${SKIP_HF_UPLOAD:-0}" != "1" ] && [ -n "$HF_REPO" ] && [ -n "$HF_TOKEN" ]; then
    echo "Uploading anomaly results to HuggingFace: $HF_REPO ..."
    uv run python -c "
from huggingface_hub import HfApi, login
login(token='${HF_TOKEN}')
api = HfApi()
api.create_repo('${HF_REPO}', repo_type='dataset', exist_ok=True, private=True)
api.upload_folder(
    folder_path='${OUTPUT_DIR}',
    path_in_repo='$(basename "$OUTPUT_DIR")',
    repo_id='${HF_REPO}',
    repo_type='dataset',
)
print('Done: https://huggingface.co/datasets/${HF_REPO}')
"
fi
