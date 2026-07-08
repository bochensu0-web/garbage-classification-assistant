"""Evaluate a trained garbage classifier checkpoint."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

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
    parser.add_argument("--output-dir", type=Path, default=Path("vision/reports"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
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
    return {
        "accuracy": accuracy,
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
) -> None:
    """Copy a few misclassified images with labeled filenames."""

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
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
        saved += 1
        if saved >= max_count:
            break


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
    dataset = create_dataset(args.data_dir, "val", class_names, image_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    model = load_model_from_checkpoint(checkpoint, device)

    y_true: list[int] = []
    y_pred: list[int] = []
    confidences: list[float] = []
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            conf, pred = probs.max(dim=1)
            y_true.extend(int(item) for item in labels.tolist())
            y_pred.extend(int(item) for item in pred.cpu().tolist())
            confidences.extend(float(item) for item in conf.cpu().tolist())

    metrics = compute_metrics(y_true, y_pred, class_names)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_json(metrics, args.output_dir / "evaluation.json")
    (args.output_dir / "classification_report.txt").write_text(format_report(metrics), encoding="utf-8")
    save_confusion_matrix(metrics["confusion_matrix"], class_names, args.output_dir / "confusion_matrix.png")
    save_misclassified_samples(
        dataset,
        y_true,
        y_pred,
        confidences,
        class_names,
        args.output_dir / "misclassified",
        args.max_misclassified,
    )
    return metrics


def main() -> int:
    """CLI entry point."""

    setup_logging()
    args = parse_args()
    metrics = evaluate(args)
    print(json.dumps({"accuracy": metrics["accuracy"], "per_class": metrics["per_class"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

