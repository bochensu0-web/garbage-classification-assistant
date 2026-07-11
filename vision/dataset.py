"""Dataset and transform helpers for garbage image classification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps
from torch import Tensor
from torch.utils.data import Dataset, Subset
from torchvision import transforms

from vision.utils import CLASS_ORDER, IMAGENET_MEAN, IMAGENET_STD

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class ImageSample:
    """One image sample with a fixed class index."""

    path: Path
    label: int
    class_name: str


class GarbageImageDataset(Dataset[tuple[Tensor, int]]):
    """ImageFolder-like dataset with explicit class order from config."""

    def __init__(
        self,
        root: Path,
        class_names: list[str],
        transform: Callable[[Image.Image], Tensor] | None = None,
    ) -> None:
        """Create dataset by scanning root/<class_name> directories."""

        self.root = root
        self.class_names = class_names
        self.class_to_idx = {name: index for index, name in enumerate(class_names)}
        self.transform = transform
        self.samples = self._scan_samples()

    def _scan_samples(self) -> list[ImageSample]:
        """Scan class directories and return ordered samples."""

        if not self.root.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.root}")
        samples: list[ImageSample] = []
        missing = [name for name in self.class_names if not (self.root / name).is_dir()]
        if missing:
            raise FileNotFoundError(f"Missing class directories in {self.root}: {missing}")
        for class_name in self.class_names:
            class_dir = self.root / class_name
            for path in sorted(item for item in class_dir.rglob("*") if item.is_file()):
                if path.suffix.lower() in IMAGE_EXTENSIONS:
                    samples.append(ImageSample(path=path, label=self.class_to_idx[class_name], class_name=class_name))
        if not samples:
            raise FileNotFoundError(f"No images found in dataset directory: {self.root}")
        return samples

    def __len__(self) -> int:
        """Return sample count."""

        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        """Load image and label."""

        sample = self.samples[index]
        with Image.open(sample.path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            if self.transform is not None:
                return self.transform(image), sample.label
            return transforms.ToTensor()(image), sample.label

    def class_counts(self) -> dict[str, int]:
        """Count samples by class name."""

        return {
            name: sum(1 for sample in self.samples if sample.class_name == name)
            for name in self.class_names
        }


def build_transforms(image_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    """Build training and validation transforms."""

    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12, hue=0.03),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            transforms.RandomErasing(p=0.12, scale=(0.02, 0.10), ratio=(0.3, 3.3)),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize(image_size + 32),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_transform, val_transform


def create_dataset(
    data_dir: Path,
    split: str,
    class_names: list[str],
    image_size: int,
) -> GarbageImageDataset:
    """Create a train or validation dataset."""

    train_transform, val_transform = build_transforms(image_size)
    transform = train_transform if split == "train" else val_transform
    return GarbageImageDataset(data_dir / split, class_names, transform=transform)


def limit_dataset(dataset: GarbageImageDataset, max_samples: int | None) -> Dataset[tuple[Tensor, int]]:
    """Return a deterministic class-balanced subset for smoke tests."""

    if max_samples is None or max_samples <= 0 or max_samples >= len(dataset):
        return dataset

    indices_by_class: dict[str, list[int]] = {name: [] for name in dataset.class_names}
    for index, sample in enumerate(dataset.samples):
        indices_by_class[sample.class_name].append(index)

    base_count = max_samples // len(dataset.class_names)
    remainder = max_samples % len(dataset.class_names)
    selected: list[int] = []
    for class_index, class_name in enumerate(dataset.class_names):
        take = base_count + (1 if class_index < remainder else 0)
        selected.extend(indices_by_class[class_name][:take])

    return Subset(dataset, sorted(selected))


def class_counts_from_labels(labels: list[int], class_names: list[str]) -> dict[str, int]:
    """Count labels by configured class order."""

    return {name: labels.count(index) for index, name in enumerate(class_names)}
