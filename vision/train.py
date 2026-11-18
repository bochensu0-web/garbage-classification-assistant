"""Train a CPU-friendly ResNet18 garbage classifier."""

from __future__ import annotations

import argparse
import csv
import logging
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from vision.dataset import GarbageImageDataset, create_dataset, limit_dataset
from vision.model import build_model, set_backbone_trainable
from vision.utils import NORMALIZATION, load_class_info, load_train_config, resolve_device, set_random_seed, setup_logging

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("vision/configs/train_config.json"))
    parser.add_argument("--mapping", type=Path, default=Path("vision/configs/class_mapping.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("vision/data/processed"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("vision/checkpoints"))
    parser.add_argument("--reports-dir", type=Path, default=Path("vision/reports"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--fine-tune-learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--freeze-backbone-epochs", type=int)
    parser.add_argument("--scheduler", choices=["step", "cosine", "plateau"])
    parser.add_argument("--label-smoothing", type=float)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--reset-optimizer",
        action="store_true",
        help="Ignore saved optimizer/scheduler state on resume and start fresh at --learning-rate.",
    )
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-val-samples", type=int)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--unfreeze-layer4", action="store_true")
    parser.add_argument("--no-freeze-backbone", action="store_true")
    return parser.parse_args()


def merge_config(args: argparse.Namespace) -> dict[str, Any]:
    """Merge JSON config and CLI overrides."""

    config = load_train_config(args.config)
    overrides = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "fine_tune_learning_rate": args.fine_tune_learning_rate,
        "weight_decay": args.weight_decay,
        "image_size": args.image_size,
        "random_seed": args.seed,
        "num_workers": args.num_workers,
        "freeze_backbone_epochs": args.freeze_backbone_epochs,
        "scheduler": args.scheduler,
        "label_smoothing": args.label_smoothing,
    }
    for key, value in overrides.items():
        if value is not None:
            config[key] = value
    if args.no_pretrained:
        config["pretrained"] = False
    if args.unfreeze_layer4:
        config["unfreeze_layer4"] = True
    if args.no_freeze_backbone:
        config["freeze_backbone"] = False
    if args.smoke_test:
        config["epochs"] = 1
        config["pretrained"] = False
        args.max_train_samples = args.max_train_samples or 32
        args.max_val_samples = args.max_val_samples or 16
    return config


def labels_from_dataset(dataset: Dataset[tuple[torch.Tensor, int]]) -> list[int]:
    """Collect labels from a dataset or Subset."""

    if isinstance(dataset, GarbageImageDataset):
        return [sample.label for sample in dataset.samples]
    if hasattr(dataset, "indices") and hasattr(dataset, "dataset"):
        base = dataset.dataset
        if isinstance(base, GarbageImageDataset):
            return [base.samples[index].label for index in dataset.indices]
    return [int(dataset[index][1]) for index in range(len(dataset))]


def compute_class_weights(labels: list[int], num_classes: int, device: torch.device) -> torch.Tensor:
    """Compute inverse-frequency class weights."""

    counts = torch.bincount(torch.tensor(labels), minlength=num_classes).float()
    weights = counts.sum() / (num_classes * counts.clamp_min(1.0))
    return weights.to(device)


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> int:
    """Return number of correct predictions in a batch."""

    return int((logits.argmax(dim=1) == labels).sum().item())


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Return parameters that should be optimized."""

    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def build_optimizer(model: nn.Module, learning_rate: float, weight_decay: float) -> torch.optim.Optimizer:
    """Build the AdamW optimizer for currently trainable parameters."""

    return torch.optim.AdamW(trainable_parameters(model), lr=learning_rate, weight_decay=weight_decay)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    remaining_epochs: int,
) -> Any:
    """Build a learning-rate scheduler from config."""

    scheduler_name = str(config.get("scheduler", "step")).lower()
    if scheduler_name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=float(config.get("scheduler_gamma", 0.5)),
            patience=int(config.get("scheduler_patience", 2)),
            min_lr=float(config.get("min_learning_rate", 1e-6)),
        )
    if scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, remaining_epochs),
            eta_min=float(config.get("min_learning_rate", 1e-6)),
        )
    return torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=int(config["scheduler_step_size"]),
        gamma=float(config["scheduler_gamma"]),
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Run one train or validation epoch."""

    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    context = torch.enable_grad() if is_train else torch.inference_mode()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if is_train:
                loss.backward()
                optimizer.step()
            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_correct += accuracy_from_logits(logits, labels)
            total_samples += batch_size

    return total_loss / total_samples, total_correct / total_samples


def save_checkpoint(
    path: Path,
    model: nn.Module,
    epoch: int,
    val_accuracy: float,
    class_names: list[str],
    display_names: dict[str, str],
    image_size: int,
    config: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    best_val_accuracy: float | None = None,
    best_epoch: int | None = None,
) -> None:
    """Save a training checkpoint with metadata."""

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": "resnet18",
            "class_names": class_names,
            "class_to_idx": {name: index for index, name in enumerate(class_names)},
            "display_names": display_names,
            "image_size": image_size,
            "normalization": NORMALIZATION,
            "epoch": epoch,
            "val_accuracy": val_accuracy,
            "config": config,
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "best_val_accuracy": best_val_accuracy,
            "best_epoch": best_epoch,
        },
        path,
    )


def save_history(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write training history CSV."""

    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_training_plots(rows: list[dict[str, Any]], reports_dir: Path) -> None:
    """Save loss and accuracy curves from actual epoch history."""

    if not rows:
        return
    reports_dir.mkdir(parents=True, exist_ok=True)
    epochs = [int(row["epoch"]) for row in rows]
    for metric, title, path in (
        ("loss", "Training and Validation Loss", reports_dir / "loss_curve.png"),
        ("accuracy", "Training and Validation Accuracy", reports_dir / "accuracy_curve.png"),
    ):
        figure, axis = plt.subplots(figsize=(7, 4))
        axis.plot(epochs, [float(row[f"train_{metric}"]) for row in rows], label="train")
        axis.plot(epochs, [float(row[f"val_{metric}"]) for row in rows], label="val")
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_ylabel(metric.capitalize())
        axis.legend()
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(path, dpi=150)
        plt.close(figure)


def main() -> int:
    """Train model entry point."""

    setup_logging()
    args = parse_args()
    config = merge_config(args)
    set_random_seed(int(config["random_seed"]))
    device = resolve_device(args.device)
    class_names, display_names = load_class_info(args.mapping)
    checkpoint_dir = args.checkpoint_dir / "smoke_test" if args.smoke_test else args.checkpoint_dir
    reports_dir = args.reports_dir / "smoke_test" if args.smoke_test else args.reports_dir

    train_dataset = create_dataset(args.data_dir, "train", class_names, int(config["image_size"]))
    val_dataset = create_dataset(args.data_dir, "val", class_names, int(config["image_size"]))
    train_dataset_limited = limit_dataset(train_dataset, args.max_train_samples)
    val_dataset_limited = limit_dataset(val_dataset, args.max_val_samples)

    train_loader = DataLoader(
        train_dataset_limited,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=int(config["num_workers"]),
    )
    val_loader = DataLoader(
        val_dataset_limited,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=int(config["num_workers"]),
    )

    LOGGER.info("Device: %s", device)
    LOGGER.info("Train class counts: %s", train_dataset.class_counts())
    LOGGER.info("Val class counts: %s", val_dataset.class_counts())

    resume_checkpoint: dict[str, Any] | None = None
    start_epoch = 1
    best_val_accuracy = -1.0
    best_epoch = 0
    if args.resume:
        resume_checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        start_epoch = int(resume_checkpoint.get("epoch", 0)) + 1
        best_val_accuracy = float(
            resume_checkpoint.get("best_val_accuracy", resume_checkpoint.get("val_accuracy", -1.0))
        )
        best_epoch = int(resume_checkpoint.get("best_epoch", resume_checkpoint.get("epoch", 0)))

    model = build_model(
        num_classes=len(class_names),
        pretrained=bool(config["pretrained"]),
        freeze_backbone=bool(config["freeze_backbone"]),
        unfreeze_layer4=bool(config["unfreeze_layer4"])
        and (start_epoch > int(config["freeze_backbone_epochs"]) or int(config["freeze_backbone_epochs"]) <= 0),
    ).to(device)

    if resume_checkpoint:
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        LOGGER.info("Resumed model weights from %s", args.resume)
        if best_val_accuracy >= 0:
            LOGGER.info("Existing best validation accuracy from checkpoint: %.4f", best_val_accuracy)

    labels = labels_from_dataset(train_dataset_limited)
    class_weights = compute_class_weights(labels, len(class_names), device) if config["use_class_weights"] else None
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=float(config.get("label_smoothing", 0.0)))
    optimizer = build_optimizer(model, float(config["learning_rate"]), float(config["weight_decay"]))
    scheduler = build_scheduler(optimizer, config, max(1, int(config["epochs"]) - start_epoch + 1))
    if resume_checkpoint and not args.reset_optimizer:
        optimizer_state = resume_checkpoint.get("optimizer_state_dict")
        scheduler_state = resume_checkpoint.get("scheduler_state_dict")
        try:
            if optimizer_state:
                optimizer.load_state_dict(optimizer_state)
            if scheduler_state:
                scheduler.load_state_dict(scheduler_state)
            LOGGER.info("Restored optimizer and scheduler state.")
        except (ValueError, KeyError) as exc:
            LOGGER.warning("Could not restore optimizer/scheduler state; continuing with fresh state: %s", exc)
    elif resume_checkpoint:
        LOGGER.info("Reset optimizer/scheduler; starting fresh at the configured learning rate.")

    patience = int(config.get("early_stopping_patience", 0) or 0)
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []

    for epoch in range(start_epoch, int(config["epochs"]) + 1):
        start = time.perf_counter()
        should_unfreeze_layer4 = (
            bool(config["unfreeze_layer4"])
            and bool(config["freeze_backbone"])
            and epoch == int(config["freeze_backbone_epochs"]) + 1
        )
        if should_unfreeze_layer4:
            LOGGER.info("Unfreezing layer4 for fine-tuning.")
            set_backbone_trainable(model, trainable=False, unfreeze_layer4=True)
            optimizer = build_optimizer(
                model,
                float(config.get("fine_tune_learning_rate", float(config["learning_rate"]) * 0.1)),
                float(config["weight_decay"]),
            )
            scheduler = build_scheduler(optimizer, config, int(config["epochs"]) - epoch + 1)

        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        elapsed = time.perf_counter() - start
        lr = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "learning_rate": lr,
            "best_val_accuracy": max(best_val_accuracy, val_acc),
            "epoch_seconds": round(elapsed, 3),
        }
        history.append(row)
        LOGGER.info(
            "Epoch %d/%d train_loss=%.4f train_acc=%.4f val_loss=%.4f val_acc=%.4f lr=%.6f",
            epoch,
            int(config["epochs"]),
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            lr,
        )

        improved = val_acc > best_val_accuracy
        if improved:
            best_val_accuracy = val_acc
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_acc)
        else:
            scheduler.step()

        if improved:
            save_checkpoint(
                checkpoint_dir / "best_model.pt",
                model,
                epoch,
                val_acc,
                class_names,
                display_names,
                int(config["image_size"]),
                config,
                optimizer,
                scheduler,
                best_val_accuracy,
                best_epoch,
            )
        save_checkpoint(
            checkpoint_dir / "last_model.pt",
            model,
            epoch,
            val_acc,
            class_names,
            display_names,
            int(config["image_size"]),
            config,
            optimizer,
            scheduler,
            best_val_accuracy,
            best_epoch,
        )
        if not improved and patience > 0 and epochs_without_improvement >= patience:
            LOGGER.info("Early stopping at epoch %d.", epoch)
            break

    save_history(reports_dir / "training_history.csv", history)
    save_training_plots(history, reports_dir)
    LOGGER.info("Best validation accuracy %.4f at epoch %d.", best_val_accuracy, best_epoch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
