#!/bin/bash

if [ -d "/workspace/brats2021" ]; then
    DATA_ROOT="${DATA_ROOT:-/workspace/brats2021}"
else
    DATA_ROOT="${DATA_ROOT:-/mnt/apple/k66/minhdd/data/brats2021}"
fi

LOG_DIR="${LOG_DIR:-./logs}"
mkdir -p "$LOG_DIR" saved_models

uv run python src/denoising.py \
    --dataset brats_npy \
    --data_root "$DATA_ROOT" \
    --identifier brats_dae \
    --batch_size 16 \
    --noise_res 16 \
    --noise_std 0.2 \
    --seed 0 \
    2>&1 | tee "$LOG_DIR/train_brats.log"

echo "Training completed!"
