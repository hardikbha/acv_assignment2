from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from q4.mnist_data import get_mnist_numpy_arrays, get_mnist_torch_loaders, one_hot_numpy, seed_everything
from q4.numpy_nn import NumpyMLP1Hidden, NumpyMLPConfig
from q4.torch_models import (
    Autoencoder1Hidden,
    LeNetMNISTSigmoid,
    MLP3LayerSigmoid,
    evaluate_classifier_mse,
    get_device,
    pretrain_stacked_autoencoders,
    train_autoencoder,
    train_classifier_mse,
)


def _save_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2)


def _load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r") as f:
        return json.load(f)


def plot_single_curves(history: dict[str, list[float]], out_path: str | Path, title: str) -> None:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(9, 5))
    plt.plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    plt.plot(epochs, history["val_loss"], label="Val Loss", linewidth=2)
    if "val_acc" in history:
        plt.plot(epochs, history["val_acc"], label="Val Acc", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_compare_baseline_pretrained(
    baseline_hist: dict[str, list[float]],
    pretrained_hist: dict[str, list[float]],
    out_path: str | Path,
) -> None:
    epochs_b = np.arange(1, len(baseline_hist["train_loss"]) + 1)
    epochs_p = np.arange(1, len(pretrained_hist["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(epochs_b, baseline_hist["train_loss"], label="Baseline", linewidth=2)
    axes[0].plot(epochs_p, pretrained_hist["train_loss"], label="Pretrained", linewidth=2)
    axes[0].set_title("Train Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.2)

    axes[1].plot(epochs_b, baseline_hist["val_loss"], label="Baseline", linewidth=2)
    axes[1].plot(epochs_p, pretrained_hist["val_loss"], label="Pretrained", linewidth=2)
    axes[1].set_title("Val Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.2)

    axes[2].plot(epochs_b, baseline_hist["val_acc"], label="Baseline", linewidth=2)
    axes[2].plot(epochs_p, pretrained_hist["val_acc"], label="Pretrained", linewidth=2)
    axes[2].set_title("Val Accuracy")
    axes[2].set_xlabel("Epoch")
    axes[2].grid(alpha=0.2)

    axes[0].legend()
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


def write_weight_selection_analysis(
    history: dict[str, list[float]], out_path: str | Path, model_name: str
) -> dict[str, Any]:
    min_loss_epoch = _first_global_min_index(history["val_loss"])
    max_acc_epoch = _first_global_max_index(history["val_acc"])
    min_loss_value = float(np.min(np.asarray(history["val_loss"])))
    max_acc_value = float(np.max(np.asarray(history["val_acc"])))

    if min_loss_epoch == max_acc_epoch:
        recommendation = (
            f"For {model_name}, both criteria agree at epoch {min_loss_epoch}. "
            "Use that checkpoint."
        )
    else:
        recommendation = (
            f"For {model_name}, val-loss minimum is at epoch {min_loss_epoch} "
            f"while val-accuracy maximum is at epoch {max_acc_epoch}. "
            "For classification deployment, prefer the checkpoint at first global "
            "maximum validation accuracy. For calibration/stability-oriented usage, "
            "the first global minimum validation loss may be preferred."
        )

    payload = {
        "model_name": model_name,
        "first_global_min_val_loss_epoch": min_loss_epoch,
        "first_global_max_val_acc_epoch": max_acc_epoch,
        "val_loss_min": min_loss_value,
        "val_acc_max": max_acc_value,
        "recommendation": recommendation,
    }
    _save_json(out_path, payload)
    return payload


def cmd_train_numpy_mlp(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = get_mnist_numpy_arrays(
        data_root=args.data_root,
        val_size=args.val_size,
        normalize=args.normalize_numpy,
        seed=args.seed,
        flatten=True,
    )
    cfg = NumpyMLPConfig(
        input_dim=784,
        hidden_dim=args.hidden_dim,
        output_dim=10,
        learning_rate=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    model = NumpyMLP1Hidden(cfg=cfg)
    history = model.train(
        x_train=data["x_train"],
        y_train=data["y_train"],
        x_val=data["x_val"],
        y_val=data["y_val"],
    )

    y_test_prob = model.predict_proba(data["x_test"])
    y_test_oh = one_hot_numpy(data["y_test"], num_classes=10)
    test_loss = float(np.mean((y_test_prob - y_test_oh) ** 2))
    test_acc = float(np.mean(np.argmax(y_test_prob, axis=1) == data["y_test"]))

    model.save_npz(out_dir / "numpy_mlp_weights.npz")
    _save_json(
        out_dir / "history.json",
        {
            "history": history,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "config": vars(cfg),
        },
    )
    plot_single_curves(history, out_dir / "curves.png", "Q4-I NumPy 1-Hidden MLP")
    print(f"[Q4-I] test_loss={test_loss:.4f}, test_acc={test_acc:.4f}")


def cmd_train_autoencoder(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    loaders = get_mnist_torch_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        val_size=args.val_size,
        normalize=args.normalize_torch,
        seed=args.seed,
    )
    model = Autoencoder1Hidden(input_dim=784, hidden_dim=args.hidden_dim)
    history = train_autoencoder(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        epochs=args.epochs,
        lr=args.lr,
        device=device,
        flatten_input=True,
        momentum=args.momentum,
        checkpoint_path=out_dir / "ae_best.pt",
    )

    _save_json(
        out_dir / "history.json",
        {"history": history, "hidden_dim": args.hidden_dim, "epochs": args.epochs, "lr": args.lr},
    )
    plot_single_curves(history, out_dir / "curves.png", "Q4-II Autoencoder")


def _eval_mlp_checkpoint(
    checkpoint_path: Path,
    test_loader: torch.utils.data.DataLoader,
    h1: int,
    h2: int,
    device: torch.device,
) -> tuple[float, float]:
    model = MLP3LayerSigmoid(input_dim=784, h1=h1, h2=h2, output_dim=10).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return evaluate_classifier_mse(model, test_loader, device=device, flatten_input=True)


def _eval_lenet_checkpoint(
    checkpoint_path: Path,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    model = LeNetMNISTSigmoid().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return evaluate_classifier_mse(model, test_loader, device=device, flatten_input=False)


def cmd_train_mlp_baseline(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    loaders = get_mnist_torch_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        val_size=args.val_size,
        normalize=args.normalize_torch,
        seed=args.seed,
    )
    model = MLP3LayerSigmoid(input_dim=784, h1=args.h1, h2=args.h2, output_dim=10)
    train_out = train_classifier_mse(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        epochs=args.epochs,
        lr=args.lr,
        device=device,
        flatten_input=True,
        momentum=args.momentum,
        checkpoint_dir=out_dir,
        tag="baseline_mlp",
    )

    best_acc_ckpt = out_dir / "baseline_mlp_best_val_acc.pt"
    test_loss, test_acc = _eval_mlp_checkpoint(best_acc_ckpt, loaders["test"], args.h1, args.h2, device)

    payload = {
        "history": train_out["history"],
        "best_val_loss": train_out["best_val_loss"],
        "best_val_acc": train_out["best_val_acc"],
        "best_epoch_val_loss": train_out["best_epoch_val_loss"],
        "best_epoch_val_acc": train_out["best_epoch_val_acc"],
        "test_loss_using_best_val_acc": test_loss,
        "test_acc_using_best_val_acc": test_acc,
        "h1": args.h1,
        "h2": args.h2,
    }
    _save_json(out_dir / "history.json", payload)
    plot_single_curves(train_out["history"], out_dir / "curves.png", "Q4-III Baseline 3-Layer MLP")
    write_weight_selection_analysis(train_out["history"], out_dir / "weight_selection.json", "baseline_mlp")
    print(f"[Q4-III] test_loss={test_loss:.4f}, test_acc={test_acc:.4f}")


def cmd_train_mlp_pretrained(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    loaders = get_mnist_torch_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        val_size=args.val_size,
        normalize=args.normalize_torch,
        seed=args.seed,
    )

    pre = pretrain_stacked_autoencoders(
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        h1=args.h1,
        h2=args.h2,
        epochs_each=args.pretrain_epochs,
        lr=args.pretrain_lr,
        device=device,
        momentum=args.momentum,
        checkpoint_dir=out_dir,
    )
    ae1 = pre["ae1"]
    ae2 = pre["ae2"]

    # Initialize first 2 layers with pretrained encoder weights.
    model = MLP3LayerSigmoid(input_dim=784, h1=args.h1, h2=args.h2, output_dim=10).to(device)
    with torch.no_grad():
        model.fc1.weight.copy_(ae1.encoder.weight)
        model.fc1.bias.copy_(ae1.encoder.bias)
        model.fc2.weight.copy_(ae2.encoder.weight)
        model.fc2.bias.copy_(ae2.encoder.bias)

    train_out = train_classifier_mse(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        epochs=args.finetune_epochs,
        lr=args.finetune_lr,
        device=device,
        flatten_input=True,
        momentum=args.momentum,
        checkpoint_dir=out_dir,
        tag="pretrained_mlp",
    )

    best_acc_ckpt = out_dir / "pretrained_mlp_best_val_acc.pt"
    test_loss, test_acc = _eval_mlp_checkpoint(best_acc_ckpt, loaders["test"], args.h1, args.h2, device)

    payload = {
        "hist_ae1": pre["hist_ae1"],
        "hist_ae2": pre["hist_ae2"],
        "history": train_out["history"],
        "best_val_loss": train_out["best_val_loss"],
        "best_val_acc": train_out["best_val_acc"],
        "best_epoch_val_loss": train_out["best_epoch_val_loss"],
        "best_epoch_val_acc": train_out["best_epoch_val_acc"],
        "test_loss_using_best_val_acc": test_loss,
        "test_acc_using_best_val_acc": test_acc,
        "h1": args.h1,
        "h2": args.h2,
    }
    _save_json(out_dir / "history.json", payload)
    plot_single_curves(train_out["history"], out_dir / "curves.png", "Q4-IV Pretrained 3-Layer MLP")
    plot_single_curves(pre["hist_ae1"], out_dir / "ae1_curves.png", "Q4-IV AE-1 Pretraining")
    plot_single_curves(pre["hist_ae2"], out_dir / "ae2_curves.png", "Q4-IV AE-2 Pretraining")
    write_weight_selection_analysis(train_out["history"], out_dir / "weight_selection.json", "pretrained_mlp")
    print(f"[Q4-IV] test_loss={test_loss:.4f}, test_acc={test_acc:.4f}")

    # Optional direct comparison with baseline if available.
    if args.baseline_history_json:
        baseline_payload = _load_json(args.baseline_history_json)
        baseline_hist = baseline_payload["history"]
        plot_compare_baseline_pretrained(
            baseline_hist=baseline_hist,
            pretrained_hist=train_out["history"],
            out_path=out_dir / "baseline_vs_pretrained.png",
        )


def cmd_train_lenet(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    loaders = get_mnist_torch_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        val_size=args.val_size,
        normalize=args.normalize_torch,
        seed=args.seed,
    )

    model = LeNetMNISTSigmoid()
    train_out = train_classifier_mse(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        epochs=args.epochs,
        lr=args.lr,
        device=device,
        flatten_input=False,
        momentum=args.momentum,
        checkpoint_dir=out_dir,
        tag="lenet",
    )

    best_acc_ckpt = out_dir / "lenet_best_val_acc.pt"
    test_loss, test_acc = _eval_lenet_checkpoint(best_acc_ckpt, loaders["test"], device)

    payload = {
        "history": train_out["history"],
        "best_val_loss": train_out["best_val_loss"],
        "best_val_acc": train_out["best_val_acc"],
        "best_epoch_val_loss": train_out["best_epoch_val_loss"],
        "best_epoch_val_acc": train_out["best_epoch_val_acc"],
        "test_loss_using_best_val_acc": test_loss,
        "test_acc_using_best_val_acc": test_acc,
    }
    _save_json(out_dir / "history.json", payload)
    plot_single_curves(train_out["history"], out_dir / "curves.png", "Q4-V LeNet")
    write_weight_selection_analysis(train_out["history"], out_dir / "weight_selection.json", "lenet")
    print(f"[Q4-V] test_loss={test_loss:.4f}, test_acc={test_acc:.4f}")


def cmd_compare_models(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline = _load_json(args.baseline_history_json)
    pretrained = _load_json(args.pretrained_history_json)
    lenet = _load_json(args.lenet_history_json)

    b_hist = baseline["history"]
    p_hist = pretrained["history"]
    l_hist = lenet["history"]

    # Figure 1: train losses comparison
    plt.figure(figsize=(8, 5))
    plt.plot(b_hist["train_loss"], label="Baseline MLP")
    plt.plot(p_hist["train_loss"], label="Pretrained MLP")
    plt.plot(l_hist["train_loss"], label="LeNet")
    plt.xlabel("Epoch")
    plt.ylabel("Train Loss")
    plt.title("Q4 Model Comparison - Train Loss")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "compare_train_loss.png", dpi=200)
    plt.close()

    # Figure 2: val accuracy comparison
    plt.figure(figsize=(8, 5))
    plt.plot(b_hist["val_acc"], label="Baseline MLP")
    plt.plot(p_hist["val_acc"], label="Pretrained MLP")
    plt.plot(l_hist["val_acc"], label="LeNet")
    plt.xlabel("Epoch")
    plt.ylabel("Val Accuracy")
    plt.title("Q4 Model Comparison - Validation Accuracy")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "compare_val_acc.png", dpi=200)
    plt.close()

    summary = {
        "baseline_best_val_acc": baseline["best_val_acc"],
        "pretrained_best_val_acc": pretrained["best_val_acc"],
        "lenet_best_val_acc": lenet["best_val_acc"],
        "baseline_test_acc": baseline.get("test_acc_using_best_val_acc"),
        "pretrained_test_acc": pretrained.get("test_acc_using_best_val_acc"),
        "lenet_test_acc": lenet.get("test_acc_using_best_val_acc"),
    }
    _save_json(out_dir / "comparison_summary.json", summary)

    # Choose best model by test_acc (fallback to val_acc if unavailable).
    scored = [
        ("baseline_mlp", summary.get("baseline_test_acc"), summary["baseline_best_val_acc"]),
        ("pretrained_mlp", summary.get("pretrained_test_acc"), summary["pretrained_best_val_acc"]),
        ("lenet", summary.get("lenet_test_acc"), summary["lenet_best_val_acc"]),
    ]
    scored_resolved = []
    for name, test_acc, val_acc in scored:
        score = test_acc if test_acc is not None else val_acc
        scored_resolved.append((name, score))
    best_name, best_score = max(scored_resolved, key=lambda x: x[1])

    justification = (
        "Best model selected using highest available generalization score "
        "(test accuracy when available, else validation accuracy). "
        f"Selected: {best_name} with score={best_score:.4f}."
    )
    _save_json(
        out_dir / "best_model_selection.json",
        {"best_model": best_name, "score": best_score, "justification": justification},
    )


def cmd_full_pipeline(args: argparse.Namespace) -> None:
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)

    # Part I
    cmd_train_numpy_mlp(
        argparse.Namespace(
            data_root=args.data_root,
            output_dir=root / "part1_numpy",
            hidden_dim=args.numpy_hidden_dim,
            lr=args.numpy_lr,
            epochs=args.numpy_epochs,
            batch_size=args.numpy_batch_size,
            val_size=args.val_size,
            seed=args.seed,
            normalize_numpy=args.normalize_numpy,
        )
    )

    # Part II
    cmd_train_autoencoder(
        argparse.Namespace(
            data_root=args.data_root,
            output_dir=root / "part2_autoencoder",
            hidden_dim=args.ae_hidden_dim,
            lr=args.ae_lr,
            epochs=args.ae_epochs,
            batch_size=args.batch_size,
            val_size=args.val_size,
            seed=args.seed,
            normalize_torch=args.normalize_torch,
            momentum=args.momentum,
        )
    )

    # Part III
    baseline_dir = root / "part3_baseline_mlp"
    cmd_train_mlp_baseline(
        argparse.Namespace(
            data_root=args.data_root,
            output_dir=baseline_dir,
            h1=args.h1,
            h2=args.h2,
            lr=args.baseline_lr,
            epochs=args.baseline_epochs,
            batch_size=args.batch_size,
            val_size=args.val_size,
            seed=args.seed,
            normalize_torch=args.normalize_torch,
            momentum=args.momentum,
        )
    )

    # Part IV
    pretrained_dir = root / "part4_pretrained_mlp"
    cmd_train_mlp_pretrained(
        argparse.Namespace(
            data_root=args.data_root,
            output_dir=pretrained_dir,
            h1=args.h1,
            h2=args.h2,
            pretrain_epochs=args.pretrain_epochs,
            pretrain_lr=args.pretrain_lr,
            finetune_epochs=args.finetune_epochs,
            finetune_lr=args.finetune_lr,
            batch_size=args.batch_size,
            val_size=args.val_size,
            seed=args.seed,
            normalize_torch=args.normalize_torch,
            momentum=args.momentum,
            baseline_history_json=baseline_dir / "history.json",
        )
    )

    # Part V
    lenet_dir = root / "part5_lenet"
    cmd_train_lenet(
        argparse.Namespace(
            data_root=args.data_root,
            output_dir=lenet_dir,
            lr=args.lenet_lr,
            epochs=args.lenet_epochs,
            batch_size=args.batch_size,
            val_size=args.val_size,
            seed=args.seed,
            normalize_torch=args.normalize_torch,
            momentum=args.momentum,
        )
    )

    # Part VI/VII/VIII summary
    cmd_compare_models(
        argparse.Namespace(
            baseline_history_json=baseline_dir / "history.json",
            pretrained_history_json=pretrained_dir / "history.json",
            lenet_history_json=lenet_dir / "history.json",
            output_dir=root / "comparison",
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Assignment 1 - Question 4 (MNIST) Pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_np = sub.add_parser("train_numpy_mlp", help="Q4-I: NumPy 1-hidden MLP (manual gradients)")
    p_np.add_argument("--data-root", default="data/mnist")
    p_np.add_argument("--output-dir", default="outputs/q4/part1_numpy")
    p_np.add_argument("--hidden-dim", type=int, default=128)
    p_np.add_argument("--lr", type=float, default=0.1)
    p_np.add_argument("--epochs", type=int, default=20)
    p_np.add_argument("--batch-size", type=int, default=64)
    p_np.add_argument("--val-size", type=int, default=5000)
    p_np.add_argument("--seed", type=int, default=42)
    p_np.add_argument("--normalize-numpy", action="store_true")
    p_np.set_defaults(func=cmd_train_numpy_mlp)

    p_ae = sub.add_parser("train_autoencoder", help="Q4-II: PyTorch 1-hidden autoencoder")
    p_ae.add_argument("--data-root", default="data/mnist")
    p_ae.add_argument("--output-dir", default="outputs/q4/part2_autoencoder")
    p_ae.add_argument("--hidden-dim", type=int, default=256)
    p_ae.add_argument("--lr", type=float, default=0.05)
    p_ae.add_argument("--epochs", type=int, default=15)
    p_ae.add_argument("--batch-size", type=int, default=128)
    p_ae.add_argument("--val-size", type=int, default=5000)
    p_ae.add_argument("--seed", type=int, default=42)
    p_ae.add_argument("--normalize-torch", action="store_true")
    p_ae.add_argument("--momentum", type=float, default=0.0)
    p_ae.set_defaults(func=cmd_train_autoencoder)

    p_b = sub.add_parser("train_mlp_baseline", help="Q4-III: 3-layer MLP baseline")
    p_b.add_argument("--data-root", default="data/mnist")
    p_b.add_argument("--output-dir", default="outputs/q4/part3_baseline_mlp")
    p_b.add_argument("--h1", type=int, default=256)
    p_b.add_argument("--h2", type=int, default=128)
    p_b.add_argument("--lr", type=float, default=0.05)
    p_b.add_argument("--epochs", type=int, default=20)
    p_b.add_argument("--batch-size", type=int, default=128)
    p_b.add_argument("--val-size", type=int, default=5000)
    p_b.add_argument("--seed", type=int, default=42)
    p_b.add_argument("--normalize-torch", action="store_true")
    p_b.add_argument("--momentum", type=float, default=0.0)
    p_b.set_defaults(func=cmd_train_mlp_baseline)

    p_p = sub.add_parser(
        "train_mlp_pretrained",
        help="Q4-IV: 3-layer MLP initialized from stacked autoencoders",
    )
    p_p.add_argument("--data-root", default="data/mnist")
    p_p.add_argument("--output-dir", default="outputs/q4/part4_pretrained_mlp")
    p_p.add_argument("--h1", type=int, default=256)
    p_p.add_argument("--h2", type=int, default=128)
    p_p.add_argument("--pretrain-epochs", type=int, default=10)
    p_p.add_argument("--pretrain-lr", type=float, default=0.05)
    p_p.add_argument("--finetune-epochs", type=int, default=20)
    p_p.add_argument("--finetune-lr", type=float, default=0.05)
    p_p.add_argument("--batch-size", type=int, default=128)
    p_p.add_argument("--val-size", type=int, default=5000)
    p_p.add_argument("--seed", type=int, default=42)
    p_p.add_argument("--normalize-torch", action="store_true")
    p_p.add_argument("--momentum", type=float, default=0.0)
    p_p.add_argument("--baseline-history-json", default=None)
    p_p.set_defaults(func=cmd_train_mlp_pretrained)

    p_l = sub.add_parser("train_lenet", help="Q4-V: LeNet implementation")
    p_l.add_argument("--data-root", default="data/mnist")
    p_l.add_argument("--output-dir", default="outputs/q4/part5_lenet")
    p_l.add_argument("--lr", type=float, default=0.05)
    p_l.add_argument("--epochs", type=int, default=20)
    p_l.add_argument("--batch-size", type=int, default=128)
    p_l.add_argument("--val-size", type=int, default=5000)
    p_l.add_argument("--seed", type=int, default=42)
    p_l.add_argument("--normalize-torch", action="store_true")
    p_l.add_argument("--momentum", type=float, default=0.0)
    p_l.set_defaults(func=cmd_train_lenet)

    p_c = sub.add_parser(
        "compare_models",
        help="Q4-VI/VII/VIII: compare baseline/pretrained/LeNet and produce selection report",
    )
    p_c.add_argument("--baseline-history-json", required=True)
    p_c.add_argument("--pretrained-history-json", required=True)
    p_c.add_argument("--lenet-history-json", required=True)
    p_c.add_argument("--output-dir", default="outputs/q4/comparison")
    p_c.set_defaults(func=cmd_compare_models)

    p_full = sub.add_parser("full_pipeline", help="Run Q4 end-to-end (Parts I to VIII)")
    p_full.add_argument("--data-root", default="data/mnist")
    p_full.add_argument("--output-root", default="outputs/q4")
    p_full.add_argument("--seed", type=int, default=42)
    p_full.add_argument("--val-size", type=int, default=5000)
    p_full.add_argument("--batch-size", type=int, default=128)
    p_full.add_argument("--momentum", type=float, default=0.0)
    p_full.add_argument("--normalize-numpy", action="store_true")
    p_full.add_argument("--normalize-torch", action="store_true")

    p_full.add_argument("--numpy-hidden-dim", type=int, default=128)
    p_full.add_argument("--numpy-lr", type=float, default=0.1)
    p_full.add_argument("--numpy-epochs", type=int, default=20)
    p_full.add_argument("--numpy-batch-size", type=int, default=64)

    p_full.add_argument("--ae-hidden-dim", type=int, default=256)
    p_full.add_argument("--ae-lr", type=float, default=0.05)
    p_full.add_argument("--ae-epochs", type=int, default=15)

    p_full.add_argument("--h1", type=int, default=256)
    p_full.add_argument("--h2", type=int, default=128)
    p_full.add_argument("--baseline-lr", type=float, default=0.05)
    p_full.add_argument("--baseline-epochs", type=int, default=20)
    p_full.add_argument("--pretrain-epochs", type=int, default=10)
    p_full.add_argument("--pretrain-lr", type=float, default=0.05)
    p_full.add_argument("--finetune-epochs", type=int, default=20)
    p_full.add_argument("--finetune-lr", type=float, default=0.05)
    p_full.add_argument("--lenet-lr", type=float, default=0.05)
    p_full.add_argument("--lenet-epochs", type=int, default=20)
    p_full.set_defaults(func=cmd_full_pipeline)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

