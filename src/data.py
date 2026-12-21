"""PneumoniaMNIST (MedMNIST v2) loaded once as tensors on the target device.

The dataset is small (5 856 images of 28x28 or 64x64), so it fits in memory and we
batch by slicing tensors instead of using a DataLoader.
"""
from pathlib import Path

import numpy as np
import torch

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_pneumonia(device, size=28):
    """size: 28 (MedMNIST v2) or 64/128/224 (MedMNIST+, same images at higher resolution)."""
    from medmnist import PneumoniaMNIST

    DATA_DIR.mkdir(exist_ok=True)
    out = {}
    for split in ("train", "val", "test"):
        ds = PneumoniaMNIST(split=split, download=True, root=str(DATA_DIR), size=size)
        x = torch.tensor(ds.imgs, dtype=torch.float32).unsqueeze(1) / 255.0
        y = torch.tensor(ds.labels.squeeze(), dtype=torch.float32)
        out[split] = (x, y)
    # Normalise with train statistics only, so val/test leak nothing into training.
    mean, std = out["train"][0].mean(), out["train"][0].std()
    return {s: (((x - mean) / std).to(device), y.to(device)) for s, (x, y) in out.items()}


def subset(x, y, fraction, seed):
    """Stratified random subset, used to make fitness evaluation cheaper."""
    if fraction >= 1.0:
        return x, y
    rng = np.random.default_rng(seed)
    labels = y.cpu().numpy()
    idx = np.concatenate([
        rng.choice(np.flatnonzero(labels == c), int(round((labels == c).sum() * fraction)), replace=False)
        for c in (0, 1)
    ])
    idx = torch.tensor(np.sort(idx), device=x.device)
    return x[idx], y[idx]
