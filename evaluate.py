"""Evaluate a trained garbage classifier checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from vision.dataset import create_dataset
from vision.model import load_model_from_checkpoint
from vision.utils import CLASS_ORDER, resolve_device, save_json, setup_logging


def parse_args() -> argparse.Namespace:
    """Parse evaluation options."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("vision/checkpoints/best_model.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("vision/data/processed"))
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--output-dir", type=Path, default=Path("vision/reports"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tta-hflip", action="store_true", help="Average predictions for the image and its horizontal flip.")
    parser.add_argument("--max-misclassified", type=int, default=24)
    return parser.parse_args()


def compute_metrics(y_true: list[int], y_pred: list[int], class_names: list[str]) -> dict[str, Any]:
    """Compute accuracy, per-class precision, recall, and F1."""

    num_classes = len(class_names)
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for actual, predicted in zip(y_true, y_pred):
        matrix[actual, predicted] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    for index, name in enumerate(class_names):
        tp = int(matrix[index, index])
        fp = int(matrix[:, index].sum() - tp)
        fn = int(matrix[index, :].sum() - tp)
        support = int(matrix[index, :].sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    accuracy = float(np.trace(matrix) / matrix.sum()) if matrix.sum() else 0.0
    precisions = [float(values["precision"]) for values in per_class.values()]
    recalls = [float(values["recall"]) for values in per_class.values()]
    f1_scores = [float(values["f1"]) for values in per_class.values()]
    supports = [int(values["support"]) for values in per_class.values()]
    support_total = sum(supports)
    weighted_f1 = (
        sum(score * support for score, support in zip(f1_scores, supports)) / support_total
        if support_total
        else 0.0
    )
    return {
        "accuracy": accuracy,
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "macro_precision": float(np.mean(precisions)) if precisions else 0.0,
        "macro_recall": float(np.mean(recalls)) if recalls else 0.0,
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "class_names": class_names,
    }


def format_report(metrics: dict[str, Any]) -> str:
    """Format metrics as a classification report."""

    lines = ["classification report", ""]
    lines.append(f"{'class':<14}{'precision':>11}{'recall':>11}{'f1':>11}{'support':>11}")
    for name, values in metrics["per_class"].items():
        lines.append(
            f"{name:<14}{values['precision']:>11.4f}{values['recall']:>11.4f}"
            f"{values['f1']:>11.4f}{values['support']:>11}"
        )
    lines.append("")
    lines.append(f"accuracy: {metrics['accuracy']:.4f}")
    lines.append(f"balanced_accuracy: {metrics['balanced_accuracy']:.4f}")
    lines.append(f"macro_precision: {metrics['macro_precision']:.4f}")
    lines.append(f"macro_recall: {metrics['macro_recall']:.4f}")
    lines.append(f"macro_f1: {metrics['macro_f1']:.4f}")
    lines.append(f"weighted_f1: {metrics['weighted_f1']:.4f}")
    return "\n".join(lines) + "\n"


def save_confusion_matrix(matrix: list[list[int]], class_names: list[str], path: Path) -> None:
    """Save confusion matrix plot with English labels."""

    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.array(matrix)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(array, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks(range(len(class_names)), class_names, rotation=35, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    for row in range(array.shape[0]):
        for col in range(array.shape[1]):
            ax.text(col, row, str(array[row, col]), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_misclassified_samples(
    dataset,
    y_true: list[int],
    y_pred: list[int],
    confidences: list[float],
    class_names: list[str],
    output_dir: Path,
    max_count: int,
) -> list[dict[str, Any]]:
    """Copy a few misclassified images with labeled filenames."""

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    rows: list[dict[str, Any]] = []
    for index, (actual, predicted, confidence) in enumerate(zip(y_true, y_pred, confidences)):
        if actual == predicted:
            continue
        sample = dataset.samples[index]
        target_name = f"{saved + 1:03d}_actual-{class_names[actual]}_pred-{class_names[predicted]}_{confidence:.3f}.jpg"
        target_path = output_dir / target_name
        with Image.open(sample.path) as image:
            image = image.convert("RGB")
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, image.width, 24), fill=(255, 255, 255))
            draw.text((4, 4), f"{class_names[actual]} -> {class_names[predicted]} {confidence:.3f}", fill=(0, 0, 0))
            image.save(target_path, quality=90)
        rows.append(
            {
                "image_path": str(sample.path),
                "true_label": class_names[actual],
                "predicted_label": class_names[predicted],
                "confidence": round(float(confidence), 6),
                "saved_image": str(target_path),
            }
        )
        saved += 1
        if saved >= max_count:
            break
    return rows


def write_misclassified_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """Write machine-readable details for saved error samples."""

    fields = ["image_path", "true_label", "predicted_label", "confidence", "saved_image"]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_error_analysis(metrics: dict[str, Any], path: Path) -> None:
    """Write a concise, evidence-based confusion summary."""

    matrix = np.asarray(metrics["confusion_matrix"], dtype=int)
    names = metrics["class_names"]
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    actual, predicted = np.unravel_index(int(off_diagonal.argmax()), off_diagonal.shape)
    lines = ["# Error Analysis", ""]
    if int(off_diagonal.sum()) == 0:
        lines.append("No misclassified evaluation samples were found.")
    else:
        lines.extend(
            [
                f"- Most frequent confusion: `{names[actual]}` -> `{names[predicted]}` ({int(off_diagonal[actual, predicted])} samples).",
                f"- Macro F1: `{metrics['macro_f1']:.4f}`.",
                "- Interpretation: visual overlap, ambiguous multi-object images, and dataset style differences are hypotheses; inspect the exported error images before treating them as confirmed causes.",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    """Run evaluation and save reports."""

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    device = resolve_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    class_names = checkpoint["class_names"]
    if class_names != CLASS_ORDER:
        raise ValueError(f"Checkpoint class_names must be {CLASS_ORDER}, got {class_names}")
    image_size = int(checkpoint["image_size"])
    dataset = create_dataset(args.data_dir, args.split, class_names, image_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    model = load_model_from_checkpoint(checkpoint, device)

    y_true: list[int] = []
    y_pred: list[int] = []
    confidences: list[float] = []
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            if args.tta_hflip:
                logits = (logits + model(torch.flip(images, dims=[3]))) / 2.0
            probs = torch.softmax(logits, dim=1)
            conf, pred = probs.max(dim=1)
            y_true.extend(int(item) for item in labels.tolist())
            y_pred.extend(int(item) for item in pred.cpu().tolist())
            confidences.extend(float(item) for item in conf.cpu().tolist())

    metrics = compute_metrics(y_true, y_pred, class_names)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics["split"] = args.split
    metrics["tta_hflip"] = bool(args.tta_hflip)
    prefix = "" if args.split == "val" else f"{args.split}_"
    save_json(metrics, args.output_dir / f"{prefix}evaluation.json")
    (args.output_dir / f"{prefix}classification_report.txt").write_text(format_report(metrics), encoding="utf-8")
    save_confusion_matrix(metrics["confusion_matrix"], class_names, args.output_dir / f"{prefix}confusion_matrix.png")
    misclassified_rows = save_misclassified_samples(
        dataset,
        y_true,
        y_pred,
        confidences,
        class_names,
        args.output_dir / f"{prefix}misclassified",
        args.max_misclassified,
    )
    write_misclassified_csv(misclassified_rows, args.output_dir / f"{prefix}misclassified.csv")
    write_error_analysis(metrics, args.output_dir / f"{prefix}error_analysis.md")
    return metrics


def main() -> int:
    """CLI entry point."""

    setup_logging()
    args = parse_args()
    metrics = evaluate(args)
    print(json.dumps({"accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"], "per_class": metrics["per_class"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
