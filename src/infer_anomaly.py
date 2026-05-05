"""
Anomaly detection inference for the Denoising Autoencoder
(Kascenas et al., DGM4MICCAI 2021 — https://openreview.net/forum?id=Bm8-t_ggzPD).

Paper logic (preserved verbatim):
  * Forward an input slice through the trained DAE → reconstruction.
  * Anomaly score per pixel = mean over modalities of |input - recon|, masked
    by the (eroded) brain foreground, then median-pooled 5×5.
    This collapses the 4-channel volume to a single 1-channel score map —
    the paper does NOT compute per-modality scores.
  * Pixel-level threshold:
      - AP (average precision) is computed on the raw 1-channel score (no
        threshold needed).
      - DICE is reported at the GLOBAL best-DICE threshold from a 1000-step
        sweep over the pooled unhealthy pixels (the paper's protocol).
  * Optional connected-component filter: in the original paper this is 3D
    over a patient's volume. Here we evaluate per-slice (no volume context),
    so the filter falls back to 2D with the same min-component-size = 20.

Output layout (match flow-matching-main/execute_anomaly_detection.sh):
  * Iterate val split with seed=42 permutation, cap --num_unhealthy + --num_healthy.
  * Filename: sample_{idx}_{tag}.png   tag ∈ {unhealthy, healthy}
  * Unhealthy → DICE / IoU / AUROC + AP
  * Healthy   → PSNR / SSIM (per-modality + combined-mean)
  * Per-sample running means after each sample (printed via tqdm.write).
  * Aggregates: metrics.csv (per sample), summary.txt.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from cc_filter import connected_components_3d
from unet import UNet
from utilities import median_pool

MODALITY_NAMES = ["T1", "T1ce", "T2", "FLAIR"]
MODEL_HW = 128


# ─── CLI ──────────────────────────────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True,
                   help="Path to saved_models/<id>.pt")
    p.add_argument("--data_root", required=True,
                   help="BraTS2021 root containing healthy/, unhealthy/, preprocessed_split.json")
    p.add_argument("--split_file", default=None,
                   help="Path to preprocessed_split.json (defaults to <data_root>/preprocessed_split.json)")
    p.add_argument("--num_unhealthy", type=int, default=100,
                   help="Cap on unhealthy samples to evaluate. -1 = all in val.")
    p.add_argument("--num_healthy", type=int, default=50,
                   help="Cap on healthy samples to evaluate. -1 = all in val.")
    p.add_argument("--output_dir", default="anomaly_results")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)

    # Model arch (must match training; defaults match denoising.py:121)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--wf", type=int, default=6)
    p.add_argument("--n_input", type=int, default=4)

    # Paper post-processing knobs
    p.add_argument("--use_cc", action="store_true",
                   help="Enable connected-component filter on the binarised "
                        "anomaly mask (paper default ON, but it's 3D in the "
                        "paper — here we apply it 2D per slice).")
    p.add_argument("--cc_min_size", type=int, default=20,
                   help="Drop CCs smaller than this (paper: 20 voxels in 3D).")
    p.add_argument("--threshold_steps", type=int, default=1000,
                   help="Number of thresholds in the global best-DICE sweep "
                        "(paper: 1000).")
    p.add_argument("--no_median_filter", action="store_true",
                   help="Skip 5x5 median pool on the anomaly score "
                        "(paper applies it).")
    return p.parse_args()


# ─── Data loading ─────────────────────────────────────────────────────────────

def _percentile_normalise(volume: torch.Tensor) -> torch.Tensor:
    """Per-modality 99th-percentile normalisation, foreground only.
    Mirrors brats_npy_dataset.py and the original data_preprocessing.py."""
    for c in range(volume.shape[0]):
        v = volume[c]
        fg = v[v > 0]
        if fg.numel() == 0:
            continue
        p99 = torch.quantile(fg, 0.99)
        if p99 > 0:
            volume[c] = v / p99
    return volume


def load_sample(data_root: str, entry: dict):
    """Load one slice + its GT segmentation, resize both to 128×128.

    Returns:
        x         : (4,128,128) float32, percentile-normalised
        label     : int  0=healthy 1=unhealthy
        gt_mask   : (1,128,128) float32 binary GT (zeros if missing)
    """
    rel_path = entry["path"]
    label = int(entry["label"])

    image_np = np.load(os.path.join(data_root, rel_path)).astype(np.float32)  # (4,256,256)
    x = torch.from_numpy(image_np)
    x = F.interpolate(x.unsqueeze(0), size=(MODEL_HW, MODEL_HW),
                      mode="bilinear", align_corners=False).squeeze(0)
    x = _percentile_normalise(x)

    seg_path = os.path.join(data_root, rel_path.replace(".npy", "_seg.npy"))
    if os.path.exists(seg_path):
        seg_np = np.load(seg_path).astype(np.float32)        # (1,256,256) or (256,256)
        if seg_np.ndim == 2:
            seg_np = seg_np[None]
        gt = torch.from_numpy(seg_np)
        # Use nearest-neighbour interp so the binary mask stays binary.
        gt = F.interpolate(gt.unsqueeze(0), size=(MODEL_HW, MODEL_HW),
                           mode="nearest").squeeze(0)
        gt = (gt > 0).float()
    else:
        gt = torch.zeros(1, MODEL_HW, MODEL_HW, dtype=torch.float32)
    return x, label, gt


# ─── Model ────────────────────────────────────────────────────────────────────

def load_model(checkpoint_path: str, depth: int, wf: int, n_input: int, device: str):
    model = UNet(in_channels=n_input, n_classes=n_input, norm="group",
                 up_mode="upconv", depth=depth, wf=wf, padding=True)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model = model.to(device).eval()
    return model


# ─── Anomaly score (paper's get_scores, verbatim) ─────────────────────────────

@torch.no_grad()
def anomaly_score(model: torch.nn.Module, x: torch.Tensor,
                  apply_median: bool = True) -> tuple:
    """
    Returns:
        recon : (B,4,H,W) reconstruction
        err   : (B,1,H,W) anomaly score (paper convention — single channel)
        mask  : (B,1,H,W) eroded brain mask used inside the score
    """
    clean = x.clone()
    mask = clean.sum(dim=1, keepdim=True) > 0.01
    # Paper line 49 of denoising.py: erode mask to suppress edge artefacts.
    mask = (F.avg_pool2d(mask.float(), kernel_size=5, stride=1, padding=2) > 0.95)
    recon = model(clean)
    err = ((clean - recon) * mask).abs().mean(dim=1, keepdim=True)
    if apply_median:
        err = median_pool(err, kernel_size=5, stride=1, padding=2)
    return recon, err, mask


# ─── Metrics ──────────────────────────────────────────────────────────────────

def _dice_iou(pred_bin: np.ndarray, gt_bin: np.ndarray):
    inter = (pred_bin * gt_bin).sum()
    total = pred_bin.sum() + gt_bin.sum()
    union = ((pred_bin + gt_bin) > 0).sum()
    dice = float(2 * inter / total) if total > 0 else 1.0
    iou = float(inter / union) if union > 0 else 1.0
    return dice, iou


def _auroc(score_2d: np.ndarray, gt_2d: np.ndarray, mask_2d: np.ndarray):
    s = score_2d[mask_2d > 0].ravel()
    y = gt_2d[mask_2d > 0].ravel().astype(int)
    if y.max() == 0 or y.min() == 1:
        return float("nan")
    try:
        return float(roc_auc_score(y, s))
    except Exception:
        return float("nan")


def compute_metrics_healthy(input_np: np.ndarray, recon_np: np.ndarray) -> dict:
    """PSNR/SSIM per modality + combined (mean over modalities)."""
    out = {}
    for i, name in enumerate(MODALITY_NAMES):
        p = float(peak_signal_noise_ratio(input_np[i], recon_np[i], data_range=1.0))
        s = float(structural_similarity(input_np[i], recon_np[i], data_range=1.0))
        out[name] = {"psnr": p, "ssim": s}
    p = float(peak_signal_noise_ratio(input_np.mean(0), recon_np.mean(0), data_range=1.0))
    s = float(structural_similarity(input_np.mean(0), recon_np.mean(0), data_range=1.0))
    out["combined"] = {"psnr": p, "ssim": s}
    return out


# ─── Visualisation ────────────────────────────────────────────────────────────

_COL_TITLES = ["Original", "Reconstruction", "Anomaly Map", "Binary", "GT Mask"]


def visualize_unhealthy(input_np, recon_np, score_2d, binary_2d, gt_2d,
                        idx, dice_v, iou_v, auroc_v, ap_v, threshold,
                        save_path, elapsed):
    """5 rows × 5 cols. Rows = T1 / T1ce / T2 / FLAIR / Combined.
    For per-modality rows we show input|recon|abs-diff|<empty>|gt; the score
    row uses the paper's single-channel score for cols 3/4.
    """
    n_rows, n_cols = 5, 5
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 4.0, n_rows * 4.0 + 0.6),
                             gridspec_kw={"hspace": 0.08, "wspace": 0.04})
    rows = []
    for i in range(4):
        per_diff = np.abs(input_np[i] - recon_np[i])
        rows.append((MODALITY_NAMES[i], input_np[i], recon_np[i], per_diff, "diff"))
    rows.append(("combined", input_np.mean(0), recon_np.mean(0), score_2d, "score"))

    for r, (row_key, orig, recon, diff_or_score, kind) in enumerate(rows):
        vmax_d = float(diff_or_score.max()) if diff_or_score.max() > 0 else 1.0
        axes[r, 0].imshow(orig, cmap="gray", vmin=0, vmax=1)
        axes[r, 1].imshow(recon, cmap="gray", vmin=0, vmax=1)
        axes[r, 2].imshow(diff_or_score, cmap="jet", vmin=0, vmax=vmax_d)
        if kind == "score":
            axes[r, 3].imshow(binary_2d, cmap="gray", vmin=0, vmax=1)
        else:
            axes[r, 3].imshow(np.zeros_like(orig), cmap="gray", vmin=0, vmax=1)
        axes[r, 4].imshow(gt_2d, cmap="gray", vmin=0, vmax=1)
        for c in range(n_cols):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            for sp in axes[r, c].spines.values():
                sp.set_visible(False)
        axes[r, 0].set_ylabel(row_key.upper(), fontsize=9, fontweight="bold",
                              rotation=0, labelpad=40, va="center")
        axes[r, 0].yaxis.set_visible(True)

    # Metrics overlay on the score row's anomaly cell.
    auroc_s = "nan" if np.isnan(auroc_v) else f"{auroc_v:.3f}"
    ap_s = "nan" if np.isnan(ap_v) else f"{ap_v:.3f}"
    metric_str = (f"DICE={dice_v:.3f}  IOU={iou_v:.3f}  "
                  f"AUROC={auroc_s}  AP={ap_s}  thr={threshold:.4f}")
    axes[4, 2].text(0.01, 0.01, metric_str, transform=axes[4, 2].transAxes,
                    fontsize=6.5, va="bottom", ha="left", color="white",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.6))

    for c, title in enumerate(_COL_TITLES):
        axes[0, c].set_title(title, fontsize=9, fontweight="bold", pad=4)
    fig.suptitle(f"Sample idx={idx}  |  Unhealthy  |  infer_time={elapsed:.2f}s",
                 fontsize=12, fontweight="bold")
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def visualize_healthy(input_np, recon_np, score_2d, gt_2d,
                      idx, mdict, save_path, elapsed):
    """Same 5×5 layout. Healthy → no binary mask, metrics show PSNR/SSIM."""
    n_rows, n_cols = 5, 5
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 4.0, n_rows * 4.0 + 0.6),
                             gridspec_kw={"hspace": 0.08, "wspace": 0.04})
    rows = []
    for i in range(4):
        per_diff = np.abs(input_np[i] - recon_np[i])
        rows.append((MODALITY_NAMES[i], input_np[i], recon_np[i], per_diff))
    rows.append(("combined", input_np.mean(0), recon_np.mean(0), score_2d))

    for r, (row_key, orig, recon, diff) in enumerate(rows):
        vmax = float(diff.max()) if diff.max() > 0 else 1.0
        axes[r, 0].imshow(orig, cmap="gray", vmin=0, vmax=1)
        axes[r, 1].imshow(recon, cmap="gray", vmin=0, vmax=1)
        axes[r, 2].imshow(diff, cmap="jet", vmin=0, vmax=vmax)
        axes[r, 3].imshow(np.zeros_like(orig), cmap="gray", vmin=0, vmax=1)
        axes[r, 4].imshow(gt_2d, cmap="gray", vmin=0, vmax=1)
        for c in range(n_cols):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            for sp in axes[r, c].spines.values():
                sp.set_visible(False)
        axes[r, 0].set_ylabel(row_key.upper(), fontsize=9, fontweight="bold",
                              rotation=0, labelpad=40, va="center")
        axes[r, 0].yaxis.set_visible(True)
        m = mdict.get(row_key, {})
        ms = f"PSNR={m.get('psnr', 0):.2f}dB  SSIM={m.get('ssim', 0):.3f}"
        axes[r, 2].text(0.01, 0.01, ms, transform=axes[r, 2].transAxes,
                        fontsize=6.5, va="bottom", ha="left", color="white",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.6))

    for c, title in enumerate(_COL_TITLES):
        axes[0, c].set_title(title, fontsize=9, fontweight="bold", pad=4)
    fig.suptitle(f"Sample idx={idx}  |  Healthy  |  infer_time={elapsed:.2f}s",
                 fontsize=12, fontweight="bold")
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = get_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    print(f"Loading model from {args.checkpoint}")
    model = load_model(args.checkpoint, args.depth, args.wf, args.n_input, device)

    split_file = args.split_file or os.path.join(args.data_root, "preprocessed_split.json")
    with open(split_file) as f:
        split = json.load(f)
    val_entries = split["val"]
    print(f"Val set: {len(val_entries)} slices  (from {split_file})")

    n_uh_total = sum(1 for e in val_entries if e["label"] == 1)
    n_h_total = sum(1 for e in val_entries if e["label"] == 0)
    cap_uh = n_uh_total if args.num_unhealthy < 0 else args.num_unhealthy
    cap_h = n_h_total if args.num_healthy < 0 else args.num_healthy
    print(f"Targeting {cap_uh} unhealthy + {cap_h} healthy "
          f"(val pool: {n_uh_total} unhealthy, {n_h_total} healthy)")

    order = np.random.permutation(len(val_entries))

    # Pass 1 — collect raw scores + GT for every selected slice. We need this
    # twice: once for the global threshold sweep (pooled across UH samples),
    # once for per-sample metrics + visualisation.
    uh_records = []   # list of dicts: idx, score_2d, gt_2d, mask_2d, input_np, recon_np, elapsed, auroc, ap
    h_records = []
    times = []

    pbar = tqdm(total=cap_uh + cap_h, dynamic_ncols=True)
    uh_done = h_done = 0

    csv_path = output_dir / "metrics.csv"
    csv_file = open(csv_path, "w")
    csv_file.write("idx,label,modality,dice,iou,auroc,ap,psnr,ssim,time_s\n")

    def _running_uh():
        if not uh_records:
            return None
        d = [r["dice"] for r in uh_records if not np.isnan(r["dice"])]
        i = [r["iou"] for r in uh_records if not np.isnan(r["iou"])]
        a = [r["auroc"] for r in uh_records if not np.isnan(r["auroc"])]
        ap = [r["ap"] for r in uh_records if not np.isnan(r["ap"])]
        return {
            "n": len(uh_records),
            "dice":  float(np.mean(d))  if d  else float("nan"),
            "iou":   float(np.mean(i))  if i  else float("nan"),
            "auroc": float(np.mean(a))  if a  else float("nan"),
            "ap":    float(np.mean(ap)) if ap else float("nan"),
        }

    def _running_h():
        if not h_records:
            return None
        p = [r["psnr"] for r in h_records if not np.isnan(r["psnr"])]
        s = [r["ssim"] for r in h_records if not np.isnan(r["ssim"])]
        return {
            "n": len(h_records),
            "psnr": float(np.mean(p)) if p else float("nan"),
            "ssim": float(np.mean(s)) if s else float("nan"),
        }

    def _update_postfix():
        post = {}
        ru = _running_uh()
        rh = _running_h()
        if ru:
            post["dice"]  = f"{ru['dice']:.3f}"
            post["auroc"] = f"{ru['auroc']:.3f}"
            post["ap"]    = f"{ru['ap']:.3f}"
        if rh:
            post["psnr"] = f"{rh['psnr']:.2f}"
            post["ssim"] = f"{rh['ssim']:.3f}"
        pbar.set_postfix(post, refresh=True)

    # --- Phase 1: forward every selected slice, store raw score for the sweep.
    for raw_idx in order:
        if uh_done >= cap_uh and h_done >= cap_h:
            break
        idx = int(raw_idx)
        entry = val_entries[idx]
        try:
            x, label, gt = load_sample(args.data_root, entry)
            if label == 1 and uh_done >= cap_uh:
                continue
            if label == 0 and h_done >= cap_h:
                continue

            t0 = time.time()
            x_in = x.unsqueeze(0).to(device)            # (1,4,128,128)
            recon, score, mask = anomaly_score(
                model, x_in, apply_median=not args.no_median_filter)
            elapsed = time.time() - t0

            input_np = x.numpy()                                # (4,128,128)
            recon_np = recon[0].cpu().numpy()                   # (4,128,128)
            score_2d = score[0, 0].cpu().numpy()                # (128,128)
            mask_2d  = mask[0, 0].cpu().numpy().astype(np.float32)
            gt_2d    = gt[0].numpy()                            # (128,128)

            if label == 1:
                # Per-sample AUROC + AP from the raw score (no threshold yet).
                auroc_v = _auroc(score_2d, gt_2d, mask_2d)
                if gt_2d.max() > 0 and mask_2d.max() > 0:
                    try:
                        ap_v = float(average_precision_score(
                            (gt_2d[mask_2d > 0] > 0).ravel().astype(int),
                            score_2d[mask_2d > 0].ravel()))
                    except Exception:
                        ap_v = float("nan")
                else:
                    ap_v = float("nan")
                rec = dict(idx=idx, label=label, score=score_2d, gt=gt_2d, mask=mask_2d,
                           input=input_np, recon=recon_np, elapsed=elapsed,
                           auroc=auroc_v, ap=ap_v,
                           dice=float("nan"), iou=float("nan"))   # filled in phase 2
                uh_records.append(rec)
                uh_done += 1
            else:
                mh = compute_metrics_healthy(input_np, recon_np)
                psnr_v = mh["combined"]["psnr"]
                ssim_v = mh["combined"]["ssim"]
                rec = dict(idx=idx, label=label, mh=mh, input=input_np, recon=recon_np,
                           score=score_2d, gt=gt_2d, mask=mask_2d, elapsed=elapsed,
                           psnr=psnr_v, ssim=ssim_v)
                h_records.append(rec)
                h_done += 1

            times.append(elapsed)

            # CSV line + per-sample log.
            if label == 1:
                running = _running_uh()
                this_str = (f"AUROC={auroc_v:.3f} AP={ap_v:.3f}  (dice/iou pending)")
                running_str = (f"mean(n={running['n']}) "
                               f"AUROC={running['auroc']:.3f} AP={running['ap']:.3f}")
            else:
                running = _running_h()
                this_str = f"PSNR={psnr_v:.2f} SSIM={ssim_v:.3f}"
                running_str = (f"mean(n={running['n']}) "
                               f"PSNR={running['psnr']:.2f} SSIM={running['ssim']:.3f}")
            tag = "unhealthy" if label == 1 else "healthy"
            tqdm.write(f"[idx={idx:>5}] {tag:9s}  {this_str}  t={elapsed:.2f}s  || {running_str}")
            pbar.update(1)
            _update_postfix()
        except Exception as e:
            import traceback
            print(f"\nError at idx={idx}: {e}")
            traceback.print_exc()
            continue

    pbar.close()

    # ── Phase 2: paper's global best-DICE threshold sweep over pooled UH.
    threshold_global = float("nan")
    ap_global = float("nan")
    max_dice_global = float("nan")
    max_dice_post_cc = float("nan")

    if uh_records:
        print("\nRunning global best-DICE sweep (paper protocol)...")
        # Pool all UH pixels inside their masks.
        score_pool = np.concatenate(
            [r["score"][r["mask"] > 0].ravel() for r in uh_records])
        gt_pool = np.concatenate(
            [(r["gt"][r["mask"] > 0] > 0).ravel().astype(np.uint8) for r in uh_records])
        try:
            ap_global = float(average_precision_score(gt_pool, score_pool))
        except Exception:
            ap_global = float("nan")

        # Threshold candidates: linspace over [0, max(score)] with `steps` points.
        s_max = float(score_pool.max()) if score_pool.size else 1.0
        thresholds = np.linspace(0.0, s_max, max(args.threshold_steps, 2))
        gt_bool = gt_pool.astype(bool)
        gt_sum = int(gt_bool.sum())
        best_dice = -1.0
        best_thr = 0.0
        for thr in thresholds:
            pred = score_pool > thr
            inter = int((pred & gt_bool).sum())
            den = int(pred.sum()) + gt_sum
            if den == 0:
                continue
            d = 2.0 * inter / den
            if d > best_dice:
                best_dice = d
                best_thr = float(thr)
        threshold_global = best_thr
        max_dice_global = best_dice
        print(f"  global best DICE = {max_dice_global:.4f}  "
              f"@ threshold = {threshold_global:.4f}  ({len(thresholds)} candidates)")
        print(f"  pooled AP        = {ap_global:.4f}")

        # Optional 3D CC filter — paper uses 3D but we only have per-slice
        # context, so apply 2D CC per slice with the same min-size.
        if args.use_cc:
            pred_pool_cc = []
            for r in uh_records:
                pred_bin = (r["score"] > threshold_global).astype(np.uint8)
                pred_t = torch.from_numpy(pred_bin).unsqueeze(0)   # (1,H,W)
                pred_t = connected_components_3d(pred_t.bool())     # 2D treats it as "1-slice volume"
                # connected_components_3d zeros components with filled_area<=20.
                pred_pool_cc.append(pred_t.numpy().ravel())
            pred_cc = np.concatenate(pred_pool_cc).astype(bool)
            inter_cc = int((pred_cc & gt_bool).sum())
            den_cc = int(pred_cc.sum()) + gt_sum
            max_dice_post_cc = (2.0 * inter_cc / den_cc) if den_cc > 0 else float("nan")
            print(f"  post-CC max DICE = {max_dice_post_cc:.4f}  (min_size={args.cc_min_size})")

        # Per-sample DICE/IoU at the global threshold; CC filter optional.
        for r in uh_records:
            pred = (r["score"] > threshold_global).astype(np.float32)
            if args.use_cc:
                pred_t = connected_components_3d(torch.from_numpy(pred.astype(bool)).unsqueeze(0))
                pred = pred_t.squeeze(0).numpy().astype(np.float32)
            d, i = _dice_iou(pred, r["gt"])
            r["dice"] = d
            r["iou"] = i
            r["binary"] = pred

    # ── Phase 3: write CSV + visualisations now that DICE/IoU are known.
    for r in uh_records:
        csv_file.write(f"{r['idx']},1,combined,"
                       f"{r['dice']},{r['iou']},{r['auroc']},{r['ap']},,,"
                       f"{r['elapsed']:.3f}\n")
        visualize_unhealthy(
            input_np=r["input"], recon_np=r["recon"], score_2d=r["score"],
            binary_2d=r.get("binary", np.zeros_like(r["score"])),
            gt_2d=r["gt"], idx=r["idx"],
            dice_v=r["dice"], iou_v=r["iou"], auroc_v=r["auroc"], ap_v=r["ap"],
            threshold=threshold_global,
            save_path=output_dir / f"sample_{r['idx']}_unhealthy.png",
            elapsed=r["elapsed"])

    for r in h_records:
        for key in MODALITY_NAMES + ["combined"]:
            m = r["mh"][key]
            csv_file.write(f"{r['idx']},0,{key},,,,,"
                           f"{m['psnr']},{m['ssim']},{r['elapsed']:.3f}\n")
        visualize_healthy(
            input_np=r["input"], recon_np=r["recon"], score_2d=r["score"],
            gt_2d=r["gt"], idx=r["idx"], mdict=r["mh"],
            save_path=output_dir / f"sample_{r['idx']}_healthy.png",
            elapsed=r["elapsed"])

    csv_file.close()

    # ── Summary
    def _nan_mean(vs):
        c = [v for v in vs if not (isinstance(v, float) and np.isnan(v))]
        return float(np.mean(c)) if c else float("nan")

    lines = []
    lines.append(f"Denoising AE inference  |  ckpt={args.checkpoint}\n")
    lines.append(f"data_root={args.data_root}  use_cc={args.use_cc}  "
                 f"threshold_steps={args.threshold_steps}  median_filter={not args.no_median_filter}")

    if uh_records:
        lines.append("\n=== Unhealthy (per-sample, threshold = global best-DICE) ===")
        d_mean = _nan_mean([r["dice"]  for r in uh_records])
        i_mean = _nan_mean([r["iou"]   for r in uh_records])
        a_mean = _nan_mean([r["auroc"] for r in uh_records])
        ap_mean = _nan_mean([r["ap"]   for r in uh_records])
        lines.append(f"  combined    DICE={d_mean:.4f}  IOU={i_mean:.4f}  "
                     f"AUROC={a_mean:.4f}  AP={ap_mean:.4f}  (n={len(uh_records)})")
        lines.append(f"\n=== Unhealthy (paper protocol — pooled across all UH pixels) ===")
        lines.append(f"  pooled AP            = {ap_global:.4f}")
        lines.append(f"  global max DICE      = {max_dice_global:.4f}  "
                     f"@ threshold={threshold_global:.4f}")
        if args.use_cc:
            lines.append(f"  post-CC max DICE     = {max_dice_post_cc:.4f}  "
                         f"(min_size={args.cc_min_size})")

    if h_records:
        lines.append("\n=== Healthy (PSNR / SSIM) ===")
        for key in MODALITY_NAMES + ["combined"]:
            p = _nan_mean([r["mh"][key]["psnr"] for r in h_records])
            s = _nan_mean([r["mh"][key]["ssim"] for r in h_records])
            lines.append(f"  {key:10s}  PSNR={p:.2f}dB  SSIM={s:.4f}")

    if times:
        t = np.array(times)
        lines.append("\n=== Inference time per sample (seconds) ===")
        lines.append(f"  n={len(t)}  mean={t.mean():.2f}  median={np.median(t):.2f}  "
                     f"min={t.min():.2f}  max={t.max():.2f}  total={t.sum():.1f}s")

    summary = "\n".join(lines) + "\n"
    print("\n" + summary)
    with open(output_dir / "summary.txt", "w") as f:
        f.write(summary)
    print(f"Results saved to {output_dir}/")


if __name__ == "__main__":
    main()
