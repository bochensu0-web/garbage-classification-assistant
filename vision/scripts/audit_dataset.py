"""Read-only audit for processed garbage-classification datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, UnidentifiedImageError

from vision.dataset import GarbageImageDataset, IMAGE_EXTENSIONS
from vision.utils import CLASS_ORDER, relative_path, save_json

EXPECTED_FORMATS = {
    ".jpg": {"JPEG"},
    ".jpeg": {"JPEG"},
    ".png": {"PNG"},
    ".webp": {"WEBP"},
}


class DatasetAuditError(RuntimeError):
    """Raised when the dataset layout cannot be audited safely."""


def parse_args() -> argparse.Namespace:
    """Parse audit options."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("vision/data/processed"))
    parser.add_argument("--report-dir", type=Path, default=Path("vision/reports"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-count", type=int, default=25)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    """Return an exact SHA256 digest without loading the whole file at once."""

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


SPLITS = ("train", "val", "test")


def validate_layout(data_dir: Path) -> dict[str, dict[str, Path]]:
    """Validate fixed split and class directories, returning their paths."""

    result: dict[str, dict[str, Path]] = {}
    for split in SPLITS:
        split_dir = data_dir / split
        if not split_dir.is_dir():
            raise DatasetAuditError(f"Missing split directory: {split_dir}")
        actual = sorted(path.name for path in split_dir.iterdir() if path.is_dir())
        if set(actual) != set(CLASS_ORDER):
            raise DatasetAuditError(
                f"{split_dir} must contain exactly {CLASS_ORDER}; found {actual}"
            )
        result[split] = {name: split_dir / name for name in CLASS_ORDER}
    return result


def image_files(directory: Path) -> tuple[list[Path], list[Path]]:
    """Return supported image files and other files in a class directory."""

    all_files = sorted(path for path in directory.rglob("*") if path.is_file())
    return (
        [path for path in all_files if path.suffix.lower() in IMAGE_EXTENSIONS],
        [path for path in all_files if path.suffix.lower() not in IMAGE_EXTENSIONS],
    )


def inspect_image(path: Path) -> dict[str, Any] | None:
    """Inspect one image and return an anomaly record, or None when healthy."""

    try:
        with Image.open(path) as image:
            image_format = image.format
            image = ImageOps.exif_transpose(image)
            width, height = image.size
            mode = image.mode
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        return {"path": relative_path(path), "issue": "unreadable", "detail": str(exc)}

    issues: list[str] = []
    if width <= 0 or height <= 0:
        issues.append("zero_dimension")
    if width < 64 or height < 64:
        issues.append("small_resolution")
    if mode == "L":
        issues.append("grayscale")
    if mode == "RGBA":
        issues.append("rgba")
    if min(width, height) > 0 and max(width, height) / min(width, height) > 3.0:
        issues.append("extreme_aspect_ratio")
    expected = EXPECTED_FORMATS.get(path.suffix.lower(), set())
    if image_format not in expected:
        issues.append(f"extension_format_mismatch:{image_format}")
    if not issues:
        return None
    return {
        "path": relative_path(path),
        "issue": ",".join(issues),
        "width": width,
        "height": height,
        "mode": mode,
        "format": image_format,
    }


def build_sample_grid(paths: list[Path], title: str, output_path: Path, seed: int, count: int) -> None:
    """Save a deterministic, English-labelled visual sample grid."""

    randomizer = random.Random(seed)
    selected = list(paths)
    randomizer.shuffle(selected)
    selected = selected[:count]
    columns = 5
    rows = max(1, (max(1, len(selected)) + columns - 1) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(14, 2.8 * rows))
    flat_axes = list(getattr(axes, "flat", [axes]))
    for axis in flat_axes:
        axis.axis("off")
    for axis, path in zip(flat_axes, selected):
        try:
            with Image.open(path) as image:
                axis.imshow(ImageOps.exif_transpose(image).convert("RGB"))
            axis.set_title(path.name, fontsize=7)
        except (OSError, UnidentifiedImageError, ValueError):
            axis.set_title(f"unreadable: {path.name}", fontsize=7)
        axis.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def audit_dataset(data_dir: Path, report_dir: Path, seed: int = 42, sample_count: int = 25) -> dict[str, Any]:
    """Audit a processed dataset without modifying data files."""

    layout = validate_layout(data_dir)
    counts: dict[str, dict[str, int]] = {split: {} for split in layout}
    hashes: dict[str, list[dict[str, str]]] = defaultdict(list)
    anomalies: list[dict[str, Any]] = []
    non_image_files: list[str] = []
    sample_root = report_dir / "dataset_samples"

    for split, class_dirs in layout.items():
        for class_index, class_name in enumerate(CLASS_ORDER):
            files, other_files = image_files(class_dirs[class_name])
            counts[split][class_name] = len(files)
            non_image_files.extend(relative_path(path) for path in other_files)
            for path in files:
                anomaly = inspect_image(path)
                if anomaly is not None:
                    anomaly["split"] = split
                    anomaly["class_name"] = class_name
                    anomalies.append(anomaly)
                hashes[sha256_file(path)].append(
                    {
                        "path": relative_path(path),
                        "split": split,
                        "class_name": class_name,
                        "class_index": str(class_index),
                    }
                )
            build_sample_grid(
                files,
                f"{split} / {class_name}",
                sample_root / f"{split}_{class_name}.jpg",
                seed + class_index + (SPLITS.index(split) * 100),
                sample_count,
            )

    duplicate_groups = [
        {"sha256": digest, "files": entries}
        for digest, entries in hashes.items()
        if len(entries) > 1
    ]
    cross_split_duplicates = [group for group in duplicate_groups if len({entry["split"] for entry in group["files"]}) > 1]
    split_totals = {split: sum(by_class.values()) for split, by_class in counts.items()}
    imbalance_by_split: dict[str, dict[str, float | int | None]] = {}
    for split, split_counts in counts.items():
        split_values = list(split_counts.values())
        minimum = min(split_values) if split_values else 0
        maximum = max(split_values) if split_values else 0
        imbalance_by_split[split] = {
            "min_count": minimum,
            "max_count": maximum,
            "max_to_min_ratio": maximum / minimum if minimum else None,
        }
    all_counts = [count for by_class in counts.values() for count in by_class.values()]

    split_datasets = {split: GarbageImageDataset(data_dir / split, CLASS_ORDER) for split in SPLITS}
    expected_mapping = {name: index for index, name in enumerate(CLASS_ORDER)}
    mapping_ok = all(dataset.class_to_idx == expected_mapping for dataset in split_datasets.values())
    manifest = "\n".join(
        f"{entry['split']}/{entry['class_name']}/{entry['path']}:{digest}"
        for digest, entries in sorted(hashes.items())
        for entry in sorted(entries, key=lambda item: item["path"])
    )
    dataset_version = hashlib.sha256(manifest.encode("utf-8")).hexdigest()
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "data_dir": relative_path(data_dir),
        "data_version": {"algorithm": "sha256", "manifest_hash": dataset_version},
        "class_order": CLASS_ORDER,
        "expected_class_to_idx": expected_mapping,
        "split_class_to_idx": {split: dataset.class_to_idx for split, dataset in split_datasets.items()},
        "class_mapping_correct": mapping_ok,
        "counts": counts,
        "split_totals": split_totals,
        "imbalance_by_split": imbalance_by_split,
        "has_empty_class": any(count == 0 for count in all_counts),
        "obvious_imbalance": any(
            bool(values["max_to_min_ratio"] and values["max_to_min_ratio"] > 1.5)
            for values in imbalance_by_split.values()
        ),
        "anomaly_count": len(anomalies),
        "anomalies": anomalies,
        "non_image_file_count": len(non_image_files),
        "non_image_files": non_image_files,
        "duplicate_group_count": len(duplicate_groups),
        "cross_split_duplicate_group_count": len(cross_split_duplicates),
        "dataset_suitable_for_training": mapping_ok and not cross_split_duplicates and min(all_counts) > 0,
    }
    save_json(report, report_dir / "class_distribution.json")
    save_json(
        {
            "generated_at": report["generated_at"],
            "duplicate_groups": duplicate_groups,
            "cross_split_duplicate_groups": cross_split_duplicates,
        },
        report_dir / "duplicate_images.json",
    )
    write_markdown_reports(report, duplicate_groups, cross_split_duplicates, report_dir)
    return report


def write_markdown_reports(
    report: dict[str, Any],
    duplicates: list[dict[str, Any]],
    cross_split: list[dict[str, Any]],
    report_dir: Path,
) -> None:
    """Write human-readable distribution and duplicate reports."""

    lines = ["# Class Distribution", "", "| Split | Class | Count | Share |", "| --- | --- | ---: | ---: |"]
    for split, counts in report["counts"].items():
        total = report["split_totals"][split]
        for class_name in CLASS_ORDER:
            share = counts[class_name] / total if total else 0.0
            lines.append(f"| {split} | {class_name} | {counts[class_name]} | {share:.2%} |")
    lines.extend(
        [
            "",
            f"- Fixed mapping correct: `{report['class_mapping_correct']}`",
        *[f"- {split} max/min ratio: `{report['imbalance_by_split'][split]['max_to_min_ratio']}`" for split in SPLITS],
            f"- Empty class: `{report['has_empty_class']}`",
            f"- Obvious imbalance (>1.5x): `{report['obvious_imbalance']}`",
            f"- Image anomalies: `{report['anomaly_count']}`",
            f"- Non-image files: `{report['non_image_file_count']}`",
        ]
    )
    (report_dir / "class_distribution.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    duplicate_lines = [
        "# Final Dataset Duplicate Audit",
        "",
        f"- Generated at: `{report['generated_at']}`",
        f"- Data version (SHA256 manifest): `{report['data_version']['manifest_hash']}`",
        f"- Split totals: `{report['split_totals']}`",
        f"- Exact SHA256 duplicate groups: `{len(duplicates)}`",
        f"- Cross-split duplicate groups: `{len(cross_split)}`",
        "",
    ]
    if cross_split:
        duplicate_lines.append("## Cross-Split Duplicates")
        duplicate_lines.append("")
        for group in cross_split:
            duplicate_lines.append(f"- `{group['sha256']}`")
            duplicate_lines.extend(f"  - `{entry['path']}`" for entry in group["files"])
    else:
        duplicate_lines.append("No exact SHA256 duplicate was found across train and validation splits.")
    (report_dir / "duplicate_images.md").write_text("\n".join(duplicate_lines) + "\n", encoding="utf-8")


def main() -> int:
    """Run the read-only audit from the command line."""

    args = parse_args()
    try:
        report = audit_dataset(args.data_dir, args.report_dir, args.seed, args.sample_count)
    except DatasetAuditError as exc:
        print(f"Audit failed: {exc}")
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
