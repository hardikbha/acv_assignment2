from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import classification_report
from sklearn.svm import SVC

from q1.models import (
    KNNClassifierScratch,
    balance_binary_samples,
    simple_accuracy,
    tune_binary_svm,
    tune_knn,
    tune_multiclass_ovr_svm,
)
from q1.visualize import plot_pca_tsne
from q2.dataset_utils import build_hog_csv, load_feature_csv
from q2.sliding_window_detector import detect_persons, draw_boxes

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def cmd_extract_csv(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        split_dir = Path(args.dataset_root) / split
        out_csv = output_dir / f"{split}.csv"
        n = build_hog_csv(
            split_dir,
            out_csv,
            image_size=args.image_size,
            cell_size=args.cell_size,
            block_size=args.block_size,
            num_bins=args.num_bins,
        )
        print(f"{split}: wrote {n} samples to {out_csv}")


def cmd_classify_multiclass(args: argparse.Namespace) -> None:
    x_train, y_train, _ = load_feature_csv(args.train_csv)
    x_val, y_val, _ = load_feature_csv(args.val_csv)
    x_test, y_test, _ = load_feature_csv(args.test_csv)

    print("\n=== KNN tuning on validation ===")
    knn_best = tune_knn(
        x_train,
        y_train,
        x_val,
        y_val,
        k_values=[1, 3, 5, 7, 9, 11],
        metrics=["euclidean", "manhattan", "cosine"],
    )

    x_trainval = np.vstack([x_train, x_val])
    y_trainval = np.concatenate([y_train, y_val])
    knn_final = KNNClassifierScratch(k=knn_best.k, metric=knn_best.metric)
    knn_final.fit(x_trainval, y_trainval)
    knn_test_pred = knn_final.predict(x_test)
    knn_test_acc = simple_accuracy(y_test, knn_test_pred)

    print("\n=== OvR SVM tuning on validation ===")
    svm_best = tune_multiclass_ovr_svm(x_train, y_train, x_val, y_val)
    best_params = svm_best.params
    print(f"Best OvR-SVM params on val: {best_params} (acc={svm_best.val_acc:.4f})")

    if best_params["kernel"] == "linear":
        svm_final = SVC(kernel="linear", C=best_params["C"])
    elif best_params["kernel"] == "rbf":
        svm_final = SVC(kernel="rbf", C=best_params["C"], gamma=best_params["gamma"])
    else:
        svm_final = SVC(
            kernel="poly",
            C=best_params["C"],
            gamma=best_params["gamma"],
            degree=best_params["degree"],
        )
    from sklearn.multiclass import OneVsRestClassifier

    svm_ovr_final = OneVsRestClassifier(svm_final)
    svm_ovr_final.fit(x_trainval, y_trainval)
    svm_test_pred = svm_ovr_final.predict(x_test)
    svm_test_acc = simple_accuracy(y_test, svm_test_pred)

    print("\n=== Test Results ===")
    print(
        f"KNN best: k={knn_best.k}, metric={knn_best.metric}, "
        f"val_acc={knn_best.val_acc:.4f}, test_acc={knn_test_acc:.4f}"
    )
    print(
        f"OvR-SVM best: params={best_params}, "
        f"val_acc={svm_best.val_acc:.4f}, test_acc={svm_test_acc:.4f}"
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "multiclass_results.json").open("w") as f:
        json.dump(
            {
                "knn_best": {
                    "k": knn_best.k,
                    "metric": knn_best.metric,
                    "val_acc": knn_best.val_acc,
                    "test_acc": knn_test_acc,
                },
                "svm_best": {
                    "params": best_params,
                    "val_acc": svm_best.val_acc,
                    "test_acc": svm_test_acc,
                },
            },
            f,
            indent=2,
        )

    joblib.dump(
        {
            "k": knn_best.k,
            "metric": knn_best.metric,
            "x_train": x_trainval,
            "y_train": y_trainval,
        },
        out_dir / "knn_multiclass.joblib",
    )
    joblib.dump(svm_ovr_final, out_dir / "svm_ovr_multiclass.joblib")


def cmd_train_binary(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    csv_dir = output_dir / "binary_csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        split_dir = Path(args.dataset_root) / split
        out_csv = csv_dir / f"{split}.csv"
        n = build_hog_csv(
            split_dir,
            out_csv,
            image_size=args.image_size,
            cell_size=args.cell_size,
            block_size=args.block_size,
            num_bins=args.num_bins,
        )
        print(f"{split}: wrote {n} samples to {out_csv}")

    x_train, y_train, _ = load_feature_csv(csv_dir / "train.csv")
    x_val, y_val, _ = load_feature_csv(csv_dir / "val.csv")
    x_test, y_test, _ = load_feature_csv(csv_dir / "test.csv")

    valid_labels = {args.human_label, args.nonhuman_label}
    if not set(np.unique(y_train)).issubset(valid_labels):
        raise ValueError(
            f"Expected labels {valid_labels}, got train labels {set(np.unique(y_train))}"
        )

    if args.balance_train:
        x_train, y_train = balance_binary_samples(x_train, y_train, random_seed=42)
        print(
            "Balanced train split:",
            {label: int(np.sum(y_train == label)) for label in np.unique(y_train)},
        )

    y_train_bin = (y_train == args.human_label).astype(np.int32)
    y_val_bin = (y_val == args.human_label).astype(np.int32)
    y_test_bin = (y_test == args.human_label).astype(np.int32)

    print("\n=== Binary SVM tuning on validation ===")
    best = tune_binary_svm(x_train, y_train_bin, x_val, y_val_bin)

    x_trainval = np.vstack([x_train, x_val])
    y_trainval = np.concatenate([y_train_bin, y_val_bin])

    best_params = best.params
    if best_params["kernel"] == "linear":
        model = SVC(kernel="linear", C=best_params["C"], class_weight="balanced")
    else:
        model = SVC(
            kernel="rbf",
            C=best_params["C"],
            gamma=best_params["gamma"],
            class_weight="balanced",
        )
    model.fit(x_trainval, y_trainval)

    y_test_pred = model.predict(x_test)
    test_acc = simple_accuracy(y_test_bin, y_test_pred)

    print("\n=== Binary Test Results ===")
    print(
        f"Best Binary-SVM params={best_params}, val_acc={best.val_acc:.4f}, "
        f"test_acc={test_acc:.4f}"
    )
    print(
        classification_report(
            y_test_bin, y_test_pred, target_names=[args.nonhuman_label, args.human_label]
        )
    )

    payload = {
        "model": model,
        "human_label": args.human_label,
        "nonhuman_label": args.nonhuman_label,
        "image_size": [int(args.image_size[0]), int(args.image_size[1])],
        "cell_size": args.cell_size,
        "block_size": args.block_size,
        "num_bins": args.num_bins,
        "best_params": best_params,
        "val_acc": float(best.val_acc),
        "test_acc": float(test_acc),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, output_dir / "binary_human_nonhuman_svm.joblib")
    with (output_dir / "binary_results.json").open("w") as f:
        json.dump(
            {"best_params": best_params, "val_acc": best.val_acc, "test_acc": test_acc},
            f,
            indent=2,
        )


def cmd_detect(args: argparse.Namespace) -> None:
    payload = joblib.load(args.model_path)
    model = payload["model"]
    image_size = payload.get("image_size", [64, 128])
    cell_size = payload.get("cell_size", 8)
    block_size = payload.get("block_size", 2)
    num_bins = payload.get("num_bins", 9)

    input_path = Path(args.input)
    if input_path.is_file():
        image_paths = [input_path]
    else:
        image_paths = sorted(
            [
                p
                for p in input_path.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ]
        )
    if not image_paths:
        raise ValueError(f"No images found in: {input_path}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for image_path in image_paths:
        boxes, scores = detect_persons(
            image_path=image_path,
            svm_model=model,
            window_size=image_size,
            step=args.step,
            pyramid_scale=args.pyramid_scale,
            score_threshold=args.threshold,
            nms_iou=args.nms_iou,
            cell_size=cell_size,
            block_size=block_size,
            num_bins=num_bins,
        )
        out_file = out_dir / f"{image_path.stem}_detected{image_path.suffix}"
        draw_boxes(image_path, boxes, scores, out_file)
        print(f"{image_path.name}: {len(boxes)} detections -> {out_file}")


def cmd_plot(args: argparse.Namespace) -> None:
    x, y, _ = load_feature_csv(args.csv_path)
    pca_path, tsne_path = plot_pca_tsne(
        x=x,
        y=y,
        output_dir=args.output_dir,
        prefix=args.prefix,
        max_points=args.max_points,
    )
    print(f"PCA plot saved:  {pca_path}")
    print(f"t-SNE plot saved: {tsne_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Assignment 1 - Question 2 Pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_extract = sub.add_parser("extract_csv", help="Part I: extract HOG features to CSV")
    p_extract.add_argument("--dataset-root", required=True, help="Path with train/val/test")
    p_extract.add_argument("--output-dir", default="outputs/q2/features")
    p_extract.add_argument(
        "--image-size",
        nargs=2,
        type=int,
        default=[64, 128],
        metavar=("W", "H"),
        help="Resize size before HOG",
    )
    p_extract.add_argument("--cell-size", type=int, default=8)
    p_extract.add_argument("--block-size", type=int, default=2)
    p_extract.add_argument("--num-bins", type=int, default=9)
    p_extract.set_defaults(func=cmd_extract_csv)

    p_cls = sub.add_parser(
        "classify_multiclass",
        help="Part II: tune KNN and OvR-SVM using val and report test accuracy",
    )
    p_cls.add_argument("--train-csv", required=True)
    p_cls.add_argument("--val-csv", required=True)
    p_cls.add_argument("--test-csv", required=True)
    p_cls.add_argument("--output-dir", default="outputs/q2/multiclass")
    p_cls.set_defaults(func=cmd_classify_multiclass)

    p_bin = sub.add_parser(
        "train_binary",
        help="Part III: train binary SVM for human vs non-human",
    )
    p_bin.add_argument(
        "--dataset-root",
        required=True,
        help="Path with train/val/test and labels as folders (human/non_human)",
    )
    p_bin.add_argument("--human-label", default="human")
    p_bin.add_argument("--nonhuman-label", default="non_human")
    p_bin.add_argument("--output-dir", default="outputs/q2/binary")
    p_bin.add_argument("--image-size", nargs=2, type=int, default=[64, 128], metavar=("W", "H"))
    p_bin.add_argument("--cell-size", type=int, default=8)
    p_bin.add_argument("--block-size", type=int, default=2)
    p_bin.add_argument("--num-bins", type=int, default=9)
    p_bin.add_argument("--balance-train", action="store_true")
    p_bin.set_defaults(func=cmd_train_binary)

    p_det = sub.add_parser(
        "detect",
        help="Part IV: run sliding-window person detection with trained binary SVM",
    )
    p_det.add_argument("--model-path", required=True, help="binary_human_nonhuman_svm.joblib")
    p_det.add_argument("--input", required=True, help="Image or directory of images")
    p_det.add_argument("--output-dir", default="outputs/q2/detections")
    p_det.add_argument("--step", type=int, default=8)
    p_det.add_argument("--pyramid-scale", type=float, default=1.2)
    p_det.add_argument("--threshold", type=float, default=0.0)
    p_det.add_argument("--nms-iou", type=float, default=0.3)
    p_det.set_defaults(func=cmd_detect)

    p_plot = sub.add_parser("plot", help="Part V: PCA and t-SNE scatter")
    p_plot.add_argument("--csv-path", required=True)
    p_plot.add_argument("--output-dir", default="outputs/q2/plots")
    p_plot.add_argument("--prefix", default="hog")
    p_plot.add_argument("--max-points", type=int, default=2000)
    p_plot.set_defaults(func=cmd_plot)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

