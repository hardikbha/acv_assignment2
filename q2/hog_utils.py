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
    """Load image in grayscale and resize to (W, H)."""
    width, height = int(image_size[0]), int(image_size[1])
    image = Image.open(path).convert("L")
    image = image.resize((width, height), RESAMPLE_BILINEAR)
    return np.asarray(image, dtype=np.float32)


def compute_gradients(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute x/y gradients via finite differences (from scratch).
    Returns gx, gy with same shape as input.
    """
    if gray.ndim != 2:
        raise ValueError("HOG expects a 2D grayscale image.")

    gx = np.zeros_like(gray, dtype=np.float32)
    gy = np.zeros_like(gray, dtype=np.float32)

    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gx[:, 0] = gray[:, 1] - gray[:, 0]
    gx[:, -1] = gray[:, -1] - gray[:, -2]

    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    gy[0, :] = gray[1, :] - gray[0, :]
    gy[-1, :] = gray[-1, :] - gray[-2, :]

    return gx, gy


def hog_descriptor(
    gray: np.ndarray,
    cell_size: int = 8,
    block_size: int = 2,
    num_bins: int = 9,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Compute HOG feature vector from scratch.

    - Unsigned orientations in [0, 180).
    - Linear interpolation between adjacent orientation bins.
    - L2 normalization over blocks.
    """
    if gray.ndim != 2:
        raise ValueError("HOG expects a grayscale image.")

    gx, gy = compute_gradients(gray)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0

    height, width = gray.shape
    usable_h = (height // cell_size) * cell_size
    usable_w = (width // cell_size) * cell_size
    if usable_h < cell_size * block_size or usable_w < cell_size * block_size:
        raise ValueError("Image too small for HOG with given cell/block size.")

    mag = mag[:usable_h, :usable_w]
    ang = ang[:usable_h, :usable_w]

    cells_y = usable_h // cell_size
    cells_x = usable_w // cell_size
    cell_hist = np.zeros((cells_y, cells_x, num_bins), dtype=np.float32)

    bin_width = 180.0 / num_bins

    for cy in range(cells_y):
        for cx in range(cells_x):
            y0 = cy * cell_size
            y1 = y0 + cell_size
            x0 = cx * cell_size
            x1 = x0 + cell_size

            cell_mag = mag[y0:y1, x0:x1].ravel()
            cell_ang = ang[y0:y1, x0:x1].ravel()

            bin_pos = cell_ang / bin_width
            low_bin = np.floor(bin_pos).astype(np.int32) % num_bins
            high_bin = (low_bin + 1) % num_bins
            high_w = bin_pos - np.floor(bin_pos)
            low_w = 1.0 - high_w

            hist = np.zeros(num_bins, dtype=np.float32)
            for i in range(cell_mag.shape[0]):
                m = cell_mag[i]
                hist[low_bin[i]] += low_w[i] * m
                hist[high_bin[i]] += high_w[i] * m

            cell_hist[cy, cx] = hist

    blocks: list[np.ndarray] = []
    for by in range(cells_y - block_size + 1):
        for bx in range(cells_x - block_size + 1):
            block = cell_hist[by : by + block_size, bx : bx + block_size, :].ravel()
            norm = np.sqrt(np.sum(block * block) + eps * eps)
            block = block / norm
            blocks.append(block)

    if not blocks:
        raise ValueError("No HOG blocks formed; check image/cell/block sizes.")

    return np.concatenate(blocks).astype(np.float32)


def extract_hog_feature(
    path: str | Path,
    image_size: Sequence[int],
    cell_size: int = 8,
    block_size: int = 2,
    num_bins: int = 9,
) -> np.ndarray:
    gray = load_grayscale_image(path, image_size=image_size)
    return hog_descriptor(
        gray=gray,
        cell_size=cell_size,
        block_size=block_size,
        num_bins=num_bins,
    )

