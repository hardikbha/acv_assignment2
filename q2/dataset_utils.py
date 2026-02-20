from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

import numpy as np

from q2.hog_utils import extract_hog_feature

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".pgm", ".tif", ".tiff"}


def find_labeled_images(split_dir: str | Path) -> list[tuple[str, str]]:
    root = Path(split_dir)
    if not root.exists():
        raise FileNotFoundError(f"Split directory not found: {root}")

    class_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    if not class_dirs:
        raise ValueError(f"No class folders found inside: {root}")

    samples: list[tuple[str, str]] = []
    for class_dir in class_dirs:
        label = class_dir.name
        image_paths = sorted(
            p
            for p in class_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for img_path in image_paths:
            samples.append((str(img_path), label))
    return samples


def build_hog_csv(
    split_dir: str | Path,
    out_csv: str | Path,
    image_size: Sequence[int],
    cell_size: int = 8,
    block_size: int = 2,
    num_bins: int = 9,
) -> int:
    samples = find_labeled_images(split_dir)
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Determine feature length from first sample.
    sample_feat = extract_hog_feature(
        samples[0][0],
        image_size=image_size,
        cell_size=cell_size,
        block_size=block_size,
        num_bins=num_bins,
    )
    feat_len = int(sample_feat.shape[0])
    header = ["image_path", "label"] + [f"f{i}" for i in range(feat_len)]

    total = len(samples)
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for idx, (image_path, label) in enumerate(samples, start=1):
            feat = extract_hog_feature(
                image_path,
                image_size=image_size,
                cell_size=cell_size,
                block_size=block_size,
                num_bins=num_bins,
            )
            writer.writerow([image_path, label, *feat.tolist()])
            if idx % 200 == 0 or idx == total:
                print(f"[{out_path.name}] {idx}/{total} processed")
    return total


def load_feature_csv(csv_path: str | Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")

    image_paths: list[str] = []
    labels: list[str] = []
    features: list[list[float]] = []

    with path.open("r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"CSV is empty: {path}")

        for row in reader:
            if len(row) < 3:
                continue
            image_paths.append(row[0])
            labels.append(row[1])
            features.append([float(v) for v in row[2:]])

    if not features:
        raise ValueError(f"No feature rows found in: {path}")

    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels)
    return x, y, image_paths

