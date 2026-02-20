from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw
from sklearn.svm import SVC

from q1.lbp_utils import lbp_histogram

try:
    RESAMPLE_BILINEAR = Image.Resampling.BILINEAR
except AttributeError:
    RESAMPLE_BILINEAR = Image.BILINEAR


def _image_pyramid(
    gray: np.ndarray, scale_factor: float, min_size: Sequence[int]
) -> list[tuple[np.ndarray, float]]:
    """
    Return [(scaled_image, scale_to_original), ...].
    scale_to_original = original_size / scaled_size.
    """
    min_w, min_h = int(min_size[0]), int(min_size[1])
    scales: list[tuple[np.ndarray, float]] = []

    current = gray
    scale_to_original = 1.0
    while True:
        h, w = current.shape
        if w < min_w or h < min_h:
            break
        scales.append((current, scale_to_original))

        new_w = int(w / scale_factor)
        new_h = int(h / scale_factor)
        if new_w < min_w or new_h < min_h:
            break

        current_img = Image.fromarray(current)
        current = np.asarray(
            current_img.resize((new_w, new_h), RESAMPLE_BILINEAR), dtype=np.uint8
        )
        scale_to_original *= scale_factor

    return scales


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> np.ndarray:
    if len(boxes) == 0:
        return np.array([], dtype=np.int32)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)

    order = scores.argsort()[::-1]
    keep: list[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        union = areas[i] + areas[order[1:]] - inter + 1e-12
        iou = inter / union

        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]

    return np.asarray(keep, dtype=np.int32)


def detect_faces(
    image_path: str | Path,
    svm_model: SVC,
    window_size: Sequence[int] = (64, 64),
    step: int = 8,
    pyramid_scale: float = 1.25,
    score_threshold: float = 0.0,
    nms_iou: float = 0.3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sliding window face detection using LBP + trained binary SVM.

    Returns:
      boxes: ndarray [N,4] with [x1,y1,x2,y2]
      scores: ndarray [N]
    """
    image = Image.open(image_path).convert("L")
    gray = np.asarray(image, dtype=np.uint8)

    win_w, win_h = int(window_size[0]), int(window_size[1])
    boxes: list[list[int]] = []
    scores: list[float] = []

    for scaled, scale_to_original in _image_pyramid(
        gray, scale_factor=pyramid_scale, min_size=window_size
    ):
        h, w = scaled.shape
        for y in range(0, h - win_h + 1, step):
            for x in range(0, w - win_w + 1, step):
                patch = scaled[y : y + win_h, x : x + win_w]
                feat = lbp_histogram(patch, normalize=True).reshape(1, -1)
                score = float(svm_model.decision_function(feat)[0])
                if score < score_threshold:
                    continue

                x1 = int(x * scale_to_original)
                y1 = int(y * scale_to_original)
                x2 = int((x + win_w) * scale_to_original)
                y2 = int((y + win_h) * scale_to_original)
                boxes.append([x1, y1, x2, y2])
                scores.append(score)

    if not boxes:
        return np.zeros((0, 4), dtype=np.int32), np.zeros((0,), dtype=np.float32)

    box_arr = np.asarray(boxes, dtype=np.float32)
    score_arr = np.asarray(scores, dtype=np.float32)
    keep = _nms(box_arr, score_arr, iou_thresh=nms_iou)

    kept_boxes = box_arr[keep].astype(np.int32)
    kept_scores = score_arr[keep]
    return kept_boxes, kept_scores


def draw_boxes(
    image_path: str | Path,
    boxes: np.ndarray,
    scores: np.ndarray,
    out_path: str | Path,
) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = [int(v) for v in box]
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=2)
        draw.text((x1 + 2, max(0, y1 - 12)), f"{score:.2f}", fill=(255, 0, 0))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)

