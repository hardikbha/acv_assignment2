from __future__ import annotations

import random
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_transform(normalize: bool = True) -> transforms.Compose:
    tfms: list[transforms.Transform] = [transforms.ToTensor()]
    if normalize:
        tfms.append(transforms.Normalize((0.1307,), (0.3081,)))
    return transforms.Compose(tfms)


def get_mnist_torch_loaders(
    data_root: str = "data/mnist",
    batch_size: int = 128,
    val_size: int = 5000,
    normalize: bool = True,
    seed: int = 42,
    num_workers: int = 0,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
) -> dict[str, DataLoader]:
    seed_everything(seed)
    transform = _build_transform(normalize=normalize)

    full_train = datasets.MNIST(
        root=data_root, train=True, download=True, transform=transform
    )
    test_set = datasets.MNIST(
        root=data_root, train=False, download=True, transform=transform
    )

    train_size = len(full_train) - val_size
    if train_size <= 0:
        raise ValueError("val_size is too large for MNIST training split.")

    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(full_train, [train_size, val_size], generator=generator)

    if max_train_samples is not None and max_train_samples > 0:
        train_indices = train_set.indices[: min(max_train_samples, len(train_set.indices))]
        train_set = Subset(full_train, train_indices)

    if max_val_samples is not None and max_val_samples > 0:
        val_indices = val_set.indices[: min(max_val_samples, len(val_set.indices))]
        val_set = Subset(full_train, val_indices)

    if max_test_samples is not None and max_test_samples > 0:
        test_indices = list(range(min(max_test_samples, len(test_set))))
        test_set = Subset(test_set, test_indices)

    train_loader = DataLoader(
        train_set,  # type: ignore[arg-type]
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return {"train": train_loader, "val": val_loader, "test": test_loader}


def _subset_to_numpy(
    dataset: datasets.MNIST,
    indices: Sequence[int],
    flatten: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    x_list: list[np.ndarray] = []
    y_list: list[int] = []
    for idx in indices:
        x_t, y = dataset[idx]
        x_np = x_t.numpy().astype(np.float32)
        if flatten:
            x_np = x_np.reshape(-1)
        x_list.append(x_np)
        y_list.append(int(y))
    x = np.asarray(x_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    return x, y


def get_mnist_numpy_arrays(
    data_root: str = "data/mnist",
    val_size: int = 5000,
    normalize: bool = False,
    seed: int = 42,
    flatten: bool = True,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
) -> dict[str, np.ndarray]:
    """
    Return MNIST arrays split into train/val/test.

    normalize=False keeps values in [0, 1], typically stable for sigmoid MLP.
    """
    seed_everything(seed)
    transform = _build_transform(normalize=normalize)
    full_train = datasets.MNIST(
        root=data_root, train=True, download=True, transform=transform
    )
    test_set = datasets.MNIST(
        root=data_root, train=False, download=True, transform=transform
    )

    train_size = len(full_train) - val_size
    if train_size <= 0:
        raise ValueError("val_size is too large for MNIST training split.")

    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(full_train, [train_size, val_size], generator=generator)

    train_indices = train_subset.indices
    val_indices = val_subset.indices
    if max_train_samples is not None and max_train_samples > 0:
        train_indices = train_indices[: min(max_train_samples, len(train_indices))]
    if max_val_samples is not None and max_val_samples > 0:
        val_indices = val_indices[: min(max_val_samples, len(val_indices))]

    train_x, train_y = _subset_to_numpy(full_train, train_indices, flatten=flatten)
    val_x, val_y = _subset_to_numpy(full_train, val_indices, flatten=flatten)

    test_count = len(test_set)
    if max_test_samples is not None and max_test_samples > 0:
        test_count = min(max_test_samples, test_count)
    test_indices = list(range(test_count))
    test_x, test_y = _subset_to_numpy(test_set, test_indices, flatten=flatten)

    return {
        "x_train": train_x,
        "y_train": train_y,
        "x_val": val_x,
        "y_val": val_y,
        "x_test": test_x,
        "y_test": test_y,
    }


def one_hot_numpy(y: np.ndarray, num_classes: int = 10) -> np.ndarray:
    y = y.astype(np.int64)
    out = np.zeros((y.shape[0], num_classes), dtype=np.float32)
    out[np.arange(y.shape[0]), y] = 1.0
    return out
