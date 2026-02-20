from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

try:
    RESAMPLE_BILINEAR = Image.Resampling.BILINEAR
except AttributeError:
    RESAMPLE_BILINEAR = Image.BILINEAR


def load_grayscale_image(path: str | Path, image_size: Sequence[int]) -> np.ndarray:
    """Load an image, convert to grayscale, resize, and return uint8 array."""
    width, height = int(image_size[0]), int(image_size[1])
    image = Image.open(path).convert("L")
    image = image.resize((width, height), RESAMPLE_BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def compute_lbp_codes(gray: np.ndarray) -> np.ndarray:
    """
    Compute basic 8-neighbor LBP codes for a grayscale image.

    The border pixels are excluded, so output shape is (H-2, W-2).
    """
    if gray.ndim != 2:
        raise ValueError("LBP expects a 2D grayscale image.")

    height, width = gray.shape
    if height < 3 or width < 3:
        raise ValueError("Image must be at least 3x3 for LBP.")

    center = gray[1:-1, 1:-1]

    neighbors = [
        gray[0:-2, 0:-2],  # top-left
        gray[0:-2, 1:-1],  # top
        gray[0:-2, 2:],  # top-right
        gray[1:-1, 2:],  # right
        gray[2:, 2:],  # bottom-right
        gray[2:, 1:-1],  # bottom
        gray[2:, 0:-2],  # bottom-left
        gray[1:-1, 0:-2],  # left
    ]

    codes = np.zeros(center.shape, dtype=np.uint8)
    for bit, neighbor in enumerate(neighbors):
        codes |= ((neighbor >= center).astype(np.uint8) << bit)
    return codes


def lbp_histogram(gray: np.ndarray, normalize: bool = True) -> np.ndarray:
    """
    Convert LBP code map to a 256-bin histogram feature.

    Returns float32 vector of shape (256,).
    """
    codes = compute_lbp_codes(gray)
    hist = np.bincount(codes.ravel(), minlength=256).astype(np.float32)

    if normalize:
        denom = np.sum(hist) + 1e-12
        hist = hist / denom
    return hist


def extract_lbp_feature(path: str | Path, image_size: Sequence[int]) -> np.ndarray:
    """Load image path and return normalized 256D LBP histogram."""
    gray = load_grayscale_image(path, image_size=image_size)
    return lbp_histogram(gray, normalize=True)

