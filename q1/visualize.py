from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import LabelEncoder


def _sample_points(
    x: np.ndarray, y: np.ndarray, max_points: int, random_seed: int
) -> tuple[np.ndarray, np.ndarray]:
    if x.shape[0] <= max_points:
        return x, y
    rng = np.random.default_rng(random_seed)
    idx = rng.choice(x.shape[0], size=max_points, replace=False)
    return x[idx], y[idx]


def _scatter_save(
    points_2d: np.ndarray, y_enc: np.ndarray, class_names: list[str], out_path: Path, title: str
) -> None:
    plt.figure(figsize=(8, 6))
    unique_ids = np.unique(y_enc)
    cmap = plt.cm.get_cmap("tab20", len(unique_ids))

    for color_idx, class_id in enumerate(unique_ids):
        mask = y_enc == class_id
        plt.scatter(
            points_2d[mask, 0],
            points_2d[mask, 1],
            s=14,
            alpha=0.75,
            c=[cmap(color_idx)],
            label=class_names[class_id],
        )

    if len(unique_ids) <= 20:
        plt.legend(loc="best", fontsize=8)
    plt.title(title)
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_pca_tsne(
    x: np.ndarray,
    y: np.ndarray,
    output_dir: str | Path,
    prefix: str = "features",
    max_points: int = 2000,
    random_seed: int = 42,
) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    x_small, y_small = _sample_points(x, y, max_points=max_points, random_seed=random_seed)

    label_encoder = LabelEncoder()
    y_enc = label_encoder.fit_transform(y_small)
    class_names = label_encoder.classes_.tolist()

    pca = PCA(n_components=2, random_state=random_seed)
    x_pca = pca.fit_transform(x_small)

    n = x_small.shape[0]
    perplexity = min(30, max(5, n // 10))
    perplexity = min(perplexity, n - 1)
    tsne = TSNE(
        n_components=2,
        random_state=random_seed,
        init="pca",
        learning_rate="auto",
        perplexity=perplexity,
    )
    x_tsne = tsne.fit_transform(x_small)

    pca_path = output_dir / f"{prefix}_pca.png"
    tsne_path = output_dir / f"{prefix}_tsne.png"
    _scatter_save(x_pca, y_enc, class_names, pca_path, "PCA Scatter of LBP Features")
    _scatter_save(x_tsne, y_enc, class_names, tsne_path, "t-SNE Scatter of LBP Features")
    return pca_path, tsne_path

