"""
Helper Utilities — Peren 2.0

Shared utility functions used across the pipeline.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    logger.debug("Random seed set to %d", seed)


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------

def get_device(cfg: dict) -> torch.device:
    """Resolve ``hardware.device`` from config to a ``torch.device``."""
    choice = cfg.get("hardware", {}).get("device", "auto")
    if choice == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(choice)
    logger.info("Using device: %s", device)
    return device


# ---------------------------------------------------------------------------
# AverageMeter
# ---------------------------------------------------------------------------

class AverageMeter:
    """Running average tracker for losses and metrics."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.sum += val * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count > 0 else 0.0


# ---------------------------------------------------------------------------
# File I/O helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if it doesn't exist."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def list_images(directory: str | Path, extensions: tuple = (".png", ".jpg", ".jpeg", ".tiff")) -> list[Path]:
    """Recursively list image files in *directory*."""
    d = Path(directory)
    files = []
    for ext in extensions:
        files.extend(d.rglob(f"*{ext}"))
    return sorted(files)


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def overlay_mask(image: np.ndarray, mask: np.ndarray, alpha: float = 0.5, colors: list | None = None) -> np.ndarray:
    """Overlay a class mask on an image with transparency.

    Parameters
    ----------
    image : (H, W, 3) uint8 BGR image
    mask  : (H, W) integer class labels
    alpha : blending factor
    colors : list of (B, G, R) per class, auto-generated if None
    """
    num_classes = int(mask.max()) + 1
    if colors is None:
        rng = np.random.RandomState(0)
        colors = [tuple(rng.randint(0, 255, 3).tolist()) for _ in range(num_classes)]

    overlay = image.copy()
    for c in range(1, num_classes):  # skip background
        overlay[mask == c] = colors[c]

    return ((1 - alpha) * image + alpha * overlay).astype(np.uint8)
