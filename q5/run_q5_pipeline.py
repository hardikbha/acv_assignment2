from __future__ import annotations

import argparse
import json
import random
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from q5.models import build_model


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _save_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2)


def _load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r") as f:
        return json.load(f)


def _parse_float_list(value: str) -> list[float]:
    return [float(v.strip()) for v in value.split(",") if v.strip()]


def _parse_str_list(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def _parse_bool_list(value: str) -> list[bool]:
    out: list[bool] = []
    for v in _parse_str_list(value):
        val = v.lower()
        if val in {"true", "1", "yes", "y"}:
            out.append(True)
        elif val in {"false", "0", "no", "n"}:
            out.append(False)
        else:
            raise ValueError(f"Invalid boolean value: {v}")
    return out


def get_cifar10_loaders(
    data_root: str = "data/cifar10",
    batch_size: int = 128,
    val_size: int = 5000,
    augment: bool = True,
    seed: int = 42,
    num_workers: int = 0,
) -> dict[str, DataLoader]:
    seed_everything(seed)

    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    train_tfms = []
    if augment:
        train_tfms.extend(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
            ]
        )
    train_tfms.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    train_transform = transforms.Compose(train_tfms)
    eval_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])

    train_ds_aug = datasets.CIFAR10(root=data_root, train=True, download=True, transform=train_transform)
    train_ds_eval = datasets.CIFAR10(root=data_root, train=True, download=True, transform=eval_transform)
    test_ds = datasets.CIFAR10(root=data_root, train=False, download=True, transform=eval_transform)

    n = len(train_ds_aug)
    if val_size >= n:
        raise ValueError("val_size must be smaller than CIFAR10 train size.")
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    val_idx = idx[:val_size].tolist()
    train_idx = idx[val_size:].tolist()

    train_set = Subset(train_ds_aug, train_idx)
    val_set = Subset(train_ds_eval, val_idx)

    train_loader = DataLoader(
        train_set,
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
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return {"train": train_loader, "val": val_loader, "test": test_loader}


def evaluate_model(
    model: nn.Module, data_loader: DataLoader, criterion: nn.Module, device: torch.device
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            y = y.to(device)
            out = model(x)
            loss = criterion(out, y)
            total_loss += float(loss.item()) * x.size(0)
            total += x.size(0)
            correct += int((out.argmax(dim=1) == y).sum().item())
    return total_loss / max(1, total), correct / max(1, total)


def train_model(
    model: nn.Module,
    loaders: dict[str, DataLoader],
    epochs: int,
    lr: float,
    weight_decay: float,
    momentum: float,
    device: torch.device,
    checkpoint_dir: str | Path,
    tag: str,
    scheduler_name: str = "none",
) -> dict[str, Any]:
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)

    if scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    elif scheduler_name == "none":
        scheduler = None
    else:
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch_val_acc = 1
    best_epoch_val_loss = 1

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total = 0
        correct = 0

        for x, y in loaders["train"]:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * x.size(0)
            total += x.size(0)
            correct += int((out.argmax(dim=1) == y).sum().item())

        train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)
        val_loss, val_acc = evaluate_model(model, loaders["val"], criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if scheduler is not None:
            scheduler.step()

        print(
            f"[{tag}][Epoch {epoch:03d}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch_val_acc = epoch
            torch.save(model.state_dict(), checkpoint_dir / f"{tag}_best_val_acc.pt")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch_val_loss = epoch
            torch.save(model.state_dict(), checkpoint_dir / f"{tag}_best_val_loss.pt")

    return {
        "history": history,
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "best_epoch_val_acc": best_epoch_val_acc,
        "best_epoch_val_loss": best_epoch_val_loss,
    }


def plot_single_history(history: dict[str, list[float]], out_path: str | Path, title: str) -> None:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(9, 5))
    plt.plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    plt.plot(epochs, history["val_loss"], label="Val Loss", linewidth=2)
    plt.plot(epochs, history["val_acc"], label="Val Acc", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title(title)
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def _first_global_min_index(values: list[float]) -> int:
    arr = np.asarray(values)
    min_v = float(np.min(arr))
    return int(np.where(arr == min_v)[0][0]) + 1


def _first_global_max_index(values: list[float]) -> int:
    arr = np.asarray(values)
    max_v = float(np.max(arr))
    return int(np.where(arr == max_v)[0][0]) + 1


def write_weight_selection(history: dict[str, list[float]], out_path: str | Path, model_name: str) -> None:
    min_loss_epoch = _first_global_min_index(history["val_loss"])
    max_acc_epoch = _first_global_max_index(history["val_acc"])
    if min_loss_epoch == max_acc_epoch:
        rec = f"{model_name}: val-loss min and val-acc max align at epoch {min_loss_epoch}."
    else:
        rec = (
            f"{model_name}: val-loss minimum at epoch {min_loss_epoch}, val-accuracy maximum at "
            f"epoch {max_acc_epoch}. For classification deployment, prefer first global max val-accuracy epoch."
        )
    _save_json(
        out_path,
        {
            "model": model_name,
            "first_global_min_val_loss_epoch": min_loss_epoch,
            "first_global_max_val_acc_epoch": max_acc_epoch,
            "recommendation": rec,
        },
    )


def evaluate_checkpoint(
    model_name: str,
    checkpoint_path: str | Path,
    test_loader: DataLoader,
    device: torch.device,
    small_cnn_kwargs: dict[str, Any] | None = None,
) -> tuple[float, float]:
    model = build_model(model_name, num_classes=10, small_cnn_kwargs=small_cnn_kwargs).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    criterion = nn.CrossEntropyLoss()
    return evaluate_model(model, test_loader, criterion, device)


def train_one_config(
    model_name: str,
    model_kwargs: dict[str, Any] | None,
    loaders: dict[str, DataLoader],
    out_dir: Path,
    tag: str,
    epochs: int,
    lr: float,
    weight_decay: float,
    momentum: float,
    scheduler: str,
    device: torch.device,
) -> dict[str, Any]:
    model = build_model(model_name, num_classes=10, small_cnn_kwargs=model_kwargs)
    train_out = train_model(
        model=model,
        loaders=loaders,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        momentum=momentum,
        device=device,
        checkpoint_dir=out_dir,
        tag=tag,
        scheduler_name=scheduler,
    )
    ckpt = out_dir / f"{tag}_best_val_acc.pt"
    test_loss, test_acc = evaluate_checkpoint(
        model_name=model_name,
        checkpoint_path=ckpt,
        test_loader=loaders["test"],
        device=device,
        small_cnn_kwargs=model_kwargs,
    )

    history = train_out["history"]
    plot_single_history(history, out_dir / "curves.png", f"{model_name} ({tag})")
    write_weight_selection(history, out_dir / "weight_selection.json", model_name)

    result = {
        "model_name": model_name,
        "tag": tag,
        "config": {
            "epochs": epochs,
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "scheduler": scheduler,
            "model_kwargs": model_kwargs or {},
        },
        "history": history,
        "best_val_acc": train_out["best_val_acc"],
        "best_val_loss": train_out["best_val_loss"],
        "best_epoch_val_acc": train_out["best_epoch_val_acc"],
        "best_epoch_val_loss": train_out["best_epoch_val_loss"],
        "test_loss_using_best_val_acc": test_loss,
        "test_acc_using_best_val_acc": test_acc,
    }
    _save_json(out_dir / "history.json", result)
    print(f"[{model_name}] test_loss={test_loss:.4f}, test_acc={test_acc:.4f}")
    return result


def plot_comparison_figures(model_results: dict[str, dict[str, Any]], out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Train figure: train loss + train accuracy
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name, result in model_results.items():
        hist = result["history"]
        axes[0].plot(hist["train_loss"], label=name)
        axes[1].plot(hist["train_acc"], label=name)
    axes[0].set_title("Train Loss Comparison")
    axes[1].set_title("Train Accuracy Comparison")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.2)
    axes[0].legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "comparison_train.png", dpi=220)
    plt.close()

    # Validation figure: val loss + val accuracy
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name, result in model_results.items():
        hist = result["history"]
        axes[0].plot(hist["val_loss"], label=name)
        axes[1].plot(hist["val_acc"], label=name)
    axes[0].set_title("Validation Loss Comparison")
    axes[1].set_title("Validation Accuracy Comparison")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.2)
    axes[0].legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "comparison_val.png", dpi=220)
    plt.close()


def choose_best_model(model_results: dict[str, dict[str, Any]], out_path: str | Path) -> None:
    candidates = []
    for name, result in model_results.items():
        test_acc = result.get("test_acc_using_best_val_acc", -1.0)
        best_epoch = result.get("best_epoch_val_acc")
        hist = result.get("history", {})
        train_acc_at_best = None
        val_acc_at_best = None
        if best_epoch is not None and "train_acc" in hist and "val_acc" in hist:
            idx = int(best_epoch) - 1
            if 0 <= idx < len(hist["val_acc"]):
                train_acc_at_best = float(hist["train_acc"][idx])
                val_acc_at_best = float(hist["val_acc"][idx])
        gap = None
        if train_acc_at_best is not None and val_acc_at_best is not None:
            gap = train_acc_at_best - val_acc_at_best
        candidates.append((name, test_acc, gap))

    best_name, best_score, best_gap = max(candidates, key=lambda x: x[1])
    report = {
        "best_model": best_name,
        "best_test_acc": best_score,
        "generalization_gap_at_best_epoch": best_gap,
        "selection_criterion": "Highest test accuracy using checkpoint selected by best validation accuracy.",
    }
    _save_json(out_path, report)


def cmd_train_smallcnn(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    loaders = get_cifar10_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        val_size=args.val_size,
        augment=args.augment,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    model_kwargs = {
        "channels": (args.c1, args.c2, args.c3),
        "kernel_size": args.kernel_size,
        "activation": args.activation,
        "pooling": args.pooling,
        "use_bn": args.batch_norm,
        "dropout": args.dropout,
    }
    train_one_config(
        model_name="smallcnn",
        model_kwargs=model_kwargs,
        loaders=loaders,
        out_dir=out_dir,
        tag="smallcnn",
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
        scheduler=args.scheduler,
        device=device,
    )


def cmd_tune_smallcnn(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    root_dir = Path(args.output_dir)
    root_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    loaders = get_cifar10_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        val_size=args.val_size,
        augment=args.augment,
        seed=args.seed,
        num_workers=args.num_workers,
    )

    lrs = _parse_float_list(args.lr_list)
    wds = _parse_float_list(args.weight_decay_list)
    acts = _parse_str_list(args.activation_list)
    pools = _parse_str_list(args.pooling_list)
    bns = _parse_bool_list(args.batch_norm_list)
    drops = _parse_float_list(args.dropout_list)

    trials = list(product(lrs, wds, acts, pools, bns, drops))
    if args.max_trials > 0:
        trials = trials[: args.max_trials]

    all_results: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    for i, (lr, wd, act, pool, bn, drop) in enumerate(trials, start=1):
        trial_dir = root_dir / f"trial_{i:03d}"
        cfg = {
            "channels": (args.c1, args.c2, args.c3),
            "kernel_size": args.kernel_size,
            "activation": act,
            "pooling": pool,
            "use_bn": bn,
            "dropout": drop,
        }
        print(f"\n[Tune-SmallCNN] Trial {i}/{len(trials)} cfg={cfg}, lr={lr}, wd={wd}")
        result = train_one_config(
            model_name="smallcnn",
            model_kwargs=cfg,
            loaders=loaders,
            out_dir=trial_dir,
            tag=f"smallcnn_trial_{i:03d}",
            epochs=args.epochs,
            lr=lr,
            weight_decay=wd,
            momentum=args.momentum,
            scheduler=args.scheduler,
            device=device,
        )
        all_results.append(result)
        if best is None or result["best_val_acc"] > best["best_val_acc"]:
            best = result

    if best is None:
        raise RuntimeError("No tuning trials executed.")
    _save_json(root_dir / "tuning_results.json", {"all_trials": all_results, "best_trial": best})


def cmd_train_model_zoo(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    root_dir = Path(args.output_dir)
    root_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    model_names = _parse_str_list(args.models)
    lrs = _parse_float_list(args.lr_list)
    wds = _parse_float_list(args.weight_decay_list)
    if args.max_trials > 0:
        trial_grid = list(product(lrs, wds))[: args.max_trials]
    else:
        trial_grid = list(product(lrs, wds))

    loaders = get_cifar10_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        val_size=args.val_size,
        augment=args.augment,
        seed=args.seed,
        num_workers=args.num_workers,
    )

    best_results: dict[str, dict[str, Any]] = {}

    for model_name in model_names:
        model_dir = root_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        best_for_model: dict[str, Any] | None = None
        model_trials: list[dict[str, Any]] = []

        for trial_idx, (lr, wd) in enumerate(trial_grid, start=1):
            trial_dir = model_dir / f"trial_{trial_idx:03d}"
            print(f"\n[Model-Zoo] {model_name} trial {trial_idx}/{len(trial_grid)} lr={lr} wd={wd}")
            result = train_one_config(
                model_name=model_name,
                model_kwargs=None,
                loaders=loaders,
                out_dir=trial_dir,
                tag=f"{model_name}_trial_{trial_idx:03d}",
                epochs=args.epochs,
                lr=lr,
                weight_decay=wd,
                momentum=args.momentum,
                scheduler=args.scheduler,
                device=device,
            )
            model_trials.append(result)
            if best_for_model is None or result["best_val_acc"] > best_for_model["best_val_acc"]:
                best_for_model = result

        if best_for_model is None:
            raise RuntimeError(f"No trials executed for {model_name}")

        _save_json(model_dir / "tuning_results.json", {"trials": model_trials, "best_trial": best_for_model})
        best_results[model_name] = best_for_model

    # Optional: include smallcnn result if provided.
    if args.smallcnn_history_json:
        smallcnn_payload = _load_json(args.smallcnn_history_json)
        best_results["smallcnn"] = smallcnn_payload

    plot_comparison_figures(best_results, out_dir=root_dir / "comparison")
    choose_best_model(best_results, out_path=root_dir / "comparison" / "best_model_selection.json")
    _save_json(root_dir / "best_results_summary.json", best_results)


def cmd_full_pipeline(args: argparse.Namespace) -> None:
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)

    # Part I: Small CNN tuning
    tune_smallcnn_dir = root / "part1_smallcnn_tuning"
    cmd_tune_smallcnn(
        argparse.Namespace(
            data_root=args.data_root,
            output_dir=tune_smallcnn_dir,
            seed=args.seed,
            batch_size=args.batch_size,
            val_size=args.val_size,
            augment=args.augment,
            num_workers=args.num_workers,
            c1=args.c1,
            c2=args.c2,
            c3=args.c3,
            kernel_size=args.kernel_size,
            lr_list=args.smallcnn_lr_list,
            weight_decay_list=args.smallcnn_weight_decay_list,
            activation_list=args.smallcnn_activation_list,
            pooling_list=args.smallcnn_pooling_list,
            batch_norm_list=args.smallcnn_batch_norm_list,
            dropout_list=args.smallcnn_dropout_list,
            epochs=args.smallcnn_epochs,
            momentum=args.momentum,
            scheduler=args.scheduler,
            max_trials=args.smallcnn_max_trials,
        )
    )

    best_smallcnn = _load_json(tune_smallcnn_dir / "tuning_results.json")["best_trial"]
    smallcnn_history_path = tune_smallcnn_dir / "best_smallcnn_history.json"
    _save_json(smallcnn_history_path, best_smallcnn)

    # Part II + IX: Model zoo training/tuning and comparison
    cmd_train_model_zoo(
        argparse.Namespace(
            data_root=args.data_root,
            output_dir=root / "part2_model_zoo",
            seed=args.seed,
            batch_size=args.batch_size,
            val_size=args.val_size,
            augment=args.augment,
            num_workers=args.num_workers,
            models=args.models,
            lr_list=args.zoo_lr_list,
            weight_decay_list=args.zoo_weight_decay_list,
            epochs=args.zoo_epochs,
            momentum=args.momentum,
            scheduler=args.scheduler,
            max_trials=args.zoo_max_trials,
            smallcnn_history_json=smallcnn_history_path,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Assignment 1 - Question 5 (CIFAR10) Pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train_small = sub.add_parser("train_smallcnn", help="Q5-I: train 3-CONV+1-FC CNN")
    p_train_small.add_argument("--data-root", default="data/cifar10")
    p_train_small.add_argument("--output-dir", default="outputs/q5/part1_smallcnn")
    p_train_small.add_argument("--seed", type=int, default=42)
    p_train_small.add_argument("--batch-size", type=int, default=128)
    p_train_small.add_argument("--val-size", type=int, default=5000)
    p_train_small.add_argument("--augment", action="store_true")
    p_train_small.add_argument("--num-workers", type=int, default=0)
    p_train_small.add_argument("--c1", type=int, default=32)
    p_train_small.add_argument("--c2", type=int, default=64)
    p_train_small.add_argument("--c3", type=int, default=128)
    p_train_small.add_argument("--kernel-size", type=int, default=3)
    p_train_small.add_argument("--activation", default="relu", choices=["relu", "gelu", "leaky_relu"])
    p_train_small.add_argument("--pooling", default="max", choices=["max", "avg"])
    p_train_small.add_argument("--batch-norm", action="store_true")
    p_train_small.add_argument("--dropout", type=float, default=0.3)
    p_train_small.add_argument("--epochs", type=int, default=30)
    p_train_small.add_argument("--lr", type=float, default=0.05)
    p_train_small.add_argument("--weight-decay", type=float, default=5e-4)
    p_train_small.add_argument("--momentum", type=float, default=0.9)
    p_train_small.add_argument("--scheduler", default="none", choices=["none", "cosine"])
    p_train_small.set_defaults(func=cmd_train_smallcnn)

    p_tune_small = sub.add_parser("tune_smallcnn", help="Q5-I: tune small CNN hyperparameters")
    p_tune_small.add_argument("--data-root", default="data/cifar10")
    p_tune_small.add_argument("--output-dir", default="outputs/q5/part1_smallcnn_tuning")
    p_tune_small.add_argument("--seed", type=int, default=42)
    p_tune_small.add_argument("--batch-size", type=int, default=128)
    p_tune_small.add_argument("--val-size", type=int, default=5000)
    p_tune_small.add_argument("--augment", action="store_true")
    p_tune_small.add_argument("--num-workers", type=int, default=0)
    p_tune_small.add_argument("--c1", type=int, default=32)
    p_tune_small.add_argument("--c2", type=int, default=64)
    p_tune_small.add_argument("--c3", type=int, default=128)
    p_tune_small.add_argument("--kernel-size", type=int, default=3)
    p_tune_small.add_argument("--lr-list", default="0.05,0.01")
    p_tune_small.add_argument("--weight-decay-list", default="0.0005,0.0001")
    p_tune_small.add_argument("--activation-list", default="relu,gelu")
    p_tune_small.add_argument("--pooling-list", default="max,avg")
    p_tune_small.add_argument("--batch-norm-list", default="true,false")
    p_tune_small.add_argument("--dropout-list", default="0.3,0.5")
    p_tune_small.add_argument("--epochs", type=int, default=20)
    p_tune_small.add_argument("--momentum", type=float, default=0.9)
    p_tune_small.add_argument("--scheduler", default="none", choices=["none", "cosine"])
    p_tune_small.add_argument("--max-trials", type=int, default=8)
    p_tune_small.set_defaults(func=cmd_tune_smallcnn)

    p_zoo = sub.add_parser(
        "train_model_zoo",
        help="Q5-II/IX: train AlexNet, VGG16, GoogLeNet, ResNet152, EfficientNet-b1",
    )
    p_zoo.add_argument("--data-root", default="data/cifar10")
    p_zoo.add_argument("--output-dir", default="outputs/q5/part2_model_zoo")
    p_zoo.add_argument("--seed", type=int, default=42)
    p_zoo.add_argument("--batch-size", type=int, default=128)
    p_zoo.add_argument("--val-size", type=int, default=5000)
    p_zoo.add_argument("--augment", action="store_true")
    p_zoo.add_argument("--num-workers", type=int, default=0)
    p_zoo.add_argument(
        "--models",
        default="alexnet,vgg16,googlenet,resnet152,efficientnet_b1",
    )
    p_zoo.add_argument("--lr-list", default="0.05,0.01")
    p_zoo.add_argument("--weight-decay-list", default="0.0005,0.0001")
    p_zoo.add_argument("--epochs", type=int, default=20)
    p_zoo.add_argument("--momentum", type=float, default=0.9)
    p_zoo.add_argument("--scheduler", default="none", choices=["none", "cosine"])
    p_zoo.add_argument("--max-trials", type=int, default=4)
    p_zoo.add_argument("--smallcnn-history-json", default=None)
    p_zoo.set_defaults(func=cmd_train_model_zoo)

    p_full = sub.add_parser("full_pipeline", help="Run Q5 end-to-end")
    p_full.add_argument("--data-root", default="data/cifar10")
    p_full.add_argument("--output-root", default="outputs/q5")
    p_full.add_argument("--seed", type=int, default=42)
    p_full.add_argument("--batch-size", type=int, default=128)
    p_full.add_argument("--val-size", type=int, default=5000)
    p_full.add_argument("--augment", action="store_true")
    p_full.add_argument("--num-workers", type=int, default=0)
    p_full.add_argument("--momentum", type=float, default=0.9)
    p_full.add_argument("--scheduler", default="none", choices=["none", "cosine"])

    p_full.add_argument("--c1", type=int, default=32)
    p_full.add_argument("--c2", type=int, default=64)
    p_full.add_argument("--c3", type=int, default=128)
    p_full.add_argument("--kernel-size", type=int, default=3)
    p_full.add_argument("--smallcnn-lr-list", default="0.05,0.01")
    p_full.add_argument("--smallcnn-weight-decay-list", default="0.0005,0.0001")
    p_full.add_argument("--smallcnn-activation-list", default="relu,gelu")
    p_full.add_argument("--smallcnn-pooling-list", default="max,avg")
    p_full.add_argument("--smallcnn-batch-norm-list", default="true,false")
    p_full.add_argument("--smallcnn-dropout-list", default="0.3,0.5")
    p_full.add_argument("--smallcnn-epochs", type=int, default=20)
    p_full.add_argument("--smallcnn-max-trials", type=int, default=8)

    p_full.add_argument(
        "--models",
        default="alexnet,vgg16,googlenet,resnet152,efficientnet_b1",
    )
    p_full.add_argument("--zoo-lr-list", default="0.05,0.01")
    p_full.add_argument("--zoo-weight-decay-list", default="0.0005,0.0001")
    p_full.add_argument("--zoo-epochs", type=int, default=20)
    p_full.add_argument("--zoo-max-trials", type=int, default=4)
    p_full.set_defaults(func=cmd_full_pipeline)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

