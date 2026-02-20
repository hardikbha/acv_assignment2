from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC


def simple_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


class KNNClassifierScratch:
    """KNN implemented from scratch with NumPy (euclidean/manhattan/cosine)."""

    def __init__(self, k: int = 3, metric: str = "euclidean") -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        if metric not in {"euclidean", "manhattan", "cosine"}:
            raise ValueError("metric must be one of: euclidean, manhattan, cosine")
        self.k = int(k)
        self.metric = metric
        self.x_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        self.x_train = np.asarray(x_train, dtype=np.float32)
        self.y_train = np.asarray(y_train)
        if self.x_train.shape[0] != self.y_train.shape[0]:
            raise ValueError("x_train and y_train must have same number of samples.")

    def _distances(self, x: np.ndarray) -> np.ndarray:
        if self.x_train is None:
            raise RuntimeError("Model is not fit.")

        if self.metric == "euclidean":
            diff = self.x_train - x
            return np.sqrt(np.sum(diff * diff, axis=1))
        if self.metric == "manhattan":
            return np.sum(np.abs(self.x_train - x), axis=1)

        # cosine distance = 1 - cosine similarity
        x_norm = np.linalg.norm(x) + 1e-12
        train_norm = np.linalg.norm(self.x_train, axis=1) + 1e-12
        cosine_sim = (self.x_train @ x) / (train_norm * x_norm)
        return 1.0 - cosine_sim

    def predict_one(self, x: np.ndarray) -> Any:
        if self.y_train is None:
            raise RuntimeError("Model is not fit.")

        dists = self._distances(x)
        k = min(self.k, len(dists))
        nn_idx = np.argpartition(dists, k - 1)[:k]
        nn_labels = self.y_train[nn_idx]
        nn_dists = dists[nn_idx]

        classes, counts = np.unique(nn_labels, return_counts=True)
        max_count = np.max(counts)
        candidates = classes[counts == max_count]
        if len(candidates) == 1:
            return candidates[0]

        # Tie-break with smallest nearest-neighbor distance among candidates.
        best_label = candidates[0]
        best_dist = float("inf")
        for label in candidates:
            dist = float(np.min(nn_dists[nn_labels == label]))
            if dist < best_dist:
                best_dist = dist
                best_label = label
        return best_label

    def predict(self, x_test: np.ndarray) -> np.ndarray:
        x_test = np.asarray(x_test, dtype=np.float32)
        preds = [self.predict_one(x) for x in x_test]
        return np.asarray(preds)


@dataclass
class KNNResult:
    k: int
    metric: str
    val_acc: float
    model: KNNClassifierScratch


def tune_knn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    k_values: list[int],
    metrics: list[str],
) -> KNNResult:
    best: KNNResult | None = None

    for k, metric in product(k_values, metrics):
        model = KNNClassifierScratch(k=k, metric=metric)
        model.fit(x_train, y_train)
        y_val_pred = model.predict(x_val)
        val_acc = simple_accuracy(y_val, y_val_pred)
        print(f"[KNN] k={k:2d}, metric={metric:10s}, val_acc={val_acc:.4f}")

        if best is None or val_acc > best.val_acc:
            best = KNNResult(k=k, metric=metric, val_acc=val_acc, model=model)

    if best is None:
        raise RuntimeError("KNN tuning failed.")
    return best


@dataclass
class SVMResult:
    params: dict[str, Any]
    val_acc: float
    model: OneVsRestClassifier


def tune_multiclass_ovr_svm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    kernels: list[str] | None = None,
    c_values: list[float] | None = None,
    gamma_values: list[str | float] | None = None,
    degree_values: list[int] | None = None,
) -> SVMResult:
    kernels = kernels or ["linear", "rbf"]
    c_values = c_values or [0.1, 1.0, 10.0]
    gamma_values = gamma_values or ["scale", 0.01, 0.001]
    degree_values = degree_values or [2, 3]

    best: SVMResult | None = None

    for kernel in kernels:
        for c in c_values:
            if kernel == "linear":
                base = SVC(kernel=kernel, C=c)
                clf = OneVsRestClassifier(base)
                clf.fit(x_train, y_train)
                y_pred = clf.predict(x_val)
                acc = simple_accuracy(y_val, y_pred)
                params = {"kernel": kernel, "C": c}
                print(f"[OvR-SVM] {params}, val_acc={acc:.4f}")
                if best is None or acc > best.val_acc:
                    best = SVMResult(params=params, val_acc=acc, model=clf)

            elif kernel == "rbf":
                for gamma in gamma_values:
                    base = SVC(kernel=kernel, C=c, gamma=gamma)
                    clf = OneVsRestClassifier(base)
                    clf.fit(x_train, y_train)
                    y_pred = clf.predict(x_val)
                    acc = simple_accuracy(y_val, y_pred)
                    params = {"kernel": kernel, "C": c, "gamma": gamma}
                    print(f"[OvR-SVM] {params}, val_acc={acc:.4f}")
                    if best is None or acc > best.val_acc:
                        best = SVMResult(params=params, val_acc=acc, model=clf)

            elif kernel == "poly":
                for gamma, degree in product(gamma_values, degree_values):
                    base = SVC(kernel=kernel, C=c, gamma=gamma, degree=degree)
                    clf = OneVsRestClassifier(base)
                    clf.fit(x_train, y_train)
                    y_pred = clf.predict(x_val)
                    acc = simple_accuracy(y_val, y_pred)
                    params = {
                        "kernel": kernel,
                        "C": c,
                        "gamma": gamma,
                        "degree": degree,
                    }
                    print(f"[OvR-SVM] {params}, val_acc={acc:.4f}")
                    if best is None or acc > best.val_acc:
                        best = SVMResult(params=params, val_acc=acc, model=clf)
            else:
                raise ValueError(f"Unsupported kernel: {kernel}")

    if best is None:
        raise RuntimeError("SVM tuning failed.")
    return best


@dataclass
class BinarySVMResult:
    params: dict[str, Any]
    val_acc: float
    model: SVC


def tune_binary_svm(
    x_train: np.ndarray,
    y_train_binary: np.ndarray,
    x_val: np.ndarray,
    y_val_binary: np.ndarray,
    kernels: list[str] | None = None,
    c_values: list[float] | None = None,
    gamma_values: list[str | float] | None = None,
) -> BinarySVMResult:
    """
    Tune binary SVM where labels are numeric:
    1 = face, 0 = non-face
    """
    kernels = kernels or ["linear", "rbf"]
    c_values = c_values or [0.1, 1.0, 10.0]
    gamma_values = gamma_values or ["scale", 0.01, 0.001]

    best: BinarySVMResult | None = None

    for kernel in kernels:
        for c in c_values:
            if kernel == "linear":
                model = SVC(kernel=kernel, C=c, class_weight="balanced")
                model.fit(x_train, y_train_binary)
                y_pred = model.predict(x_val)
                acc = simple_accuracy(y_val_binary, y_pred)
                params = {"kernel": kernel, "C": c}
                print(f"[Binary-SVM] {params}, val_acc={acc:.4f}")
                if best is None or acc > best.val_acc:
                    best = BinarySVMResult(params=params, val_acc=acc, model=model)
            elif kernel == "rbf":
                for gamma in gamma_values:
                    model = SVC(
                        kernel=kernel, C=c, gamma=gamma, class_weight="balanced"
                    )
                    model.fit(x_train, y_train_binary)
                    y_pred = model.predict(x_val)
                    acc = simple_accuracy(y_val_binary, y_pred)
                    params = {"kernel": kernel, "C": c, "gamma": gamma}
                    print(f"[Binary-SVM] {params}, val_acc={acc:.4f}")
                    if best is None or acc > best.val_acc:
                        best = BinarySVMResult(params=params, val_acc=acc, model=model)
            else:
                raise ValueError(f"Unsupported kernel: {kernel}")

    if best is None:
        raise RuntimeError("Binary SVM tuning failed.")
    return best


def balance_binary_samples(
    x: np.ndarray, y: np.ndarray, random_seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Downsample each class to the smallest class count."""
    rng = np.random.default_rng(random_seed)
    classes = np.unique(y)
    class_indices = {cls: np.flatnonzero(y == cls) for cls in classes}
    min_count = min(len(idx) for idx in class_indices.values())

    kept: list[int] = []
    for cls in classes:
        idx = class_indices[cls]
        if len(idx) > min_count:
            idx = rng.choice(idx, size=min_count, replace=False)
        kept.extend(idx.tolist())

    kept = np.asarray(sorted(kept))
    return x[kept], y[kept]

