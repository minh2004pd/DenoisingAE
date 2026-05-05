"""
BraTS dataset loader using preprocessed .npy slices from preprocessed_split.json.
Adapts the (4, 256, 256) float32 .npy slices to match DenoisingAE's expected format:
  - Resize to 128x128 (model input size)
  - Percentile normalization per modality (same as data_preprocessing.py)
  - Returns (x, y) where x: (4,128,128) float32, y: (1,128,128) zeros (no pixel mask)
"""

import json
import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def _percentile_normalise(volume: torch.Tensor) -> torch.Tensor:
    """Normalize each modality by its 99th percentile foreground value.
    Matches DenoisingAE's data_preprocessing.py normalise_percentile().
    volume: (4, H, W) float32
    """
    for c in range(volume.shape[0]):
        v = volume[c]
        foreground = v[v > 0]
        if foreground.numel() == 0:
            continue
        p99 = torch.quantile(foreground, 0.99)
        if p99 > 0:
            volume[c] = v / p99
    return volume


class BratsNpyDataset(Dataset):
    """
    Loads preprocessed .npy BraTS slices using preprocessed_split.json.
    Only uses healthy (label=0) slices for denoising AE training.
    """

    def __init__(self, data_root: str, split: str = "train", healthy_only: bool = True):
        """
        Args:
            data_root: path to brats2021 dir containing preprocessed_split.json
            split: "train" or "val"
            healthy_only: if True, only use label=0 (healthy) slices
        """
        split_file = os.path.join(data_root, "preprocessed_split.json")
        if not os.path.exists(split_file):
            raise FileNotFoundError(
                f"Split file not found: {split_file}\n"
                f"Run: python create_brats_split.py --data_path {data_root}"
            )

        with open(split_file) as f:
            split_data = json.load(f)

        entries = split_data[split]
        if healthy_only:
            entries = [e for e in entries if e["label"] == 0]

        self.data_root = data_root
        self.entries = entries

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        abs_path = os.path.join(self.data_root, entry["path"])
        image = np.load(abs_path).astype(np.float32)  # (4, 256, 256)

        x = torch.from_numpy(image)  # (4, 256, 256)

        # Resize 256→128 to match model input size
        x = F.interpolate(x.unsqueeze(0), size=(128, 128), mode="bilinear", align_corners=False).squeeze(0)

        # Percentile normalization per modality (same as original preprocessing)
        x = _percentile_normalise(x)

        # No pixel-level mask available — use zeros (consistent with healthy-only training)
        y = torch.zeros(1, 128, 128, dtype=torch.float32)

        return x, y
