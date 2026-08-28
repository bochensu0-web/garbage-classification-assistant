"""Check raw garbage images and create ImageFolder train/val splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

LOGGER = logging.getLogger(__name__)

CLASS_ORDER = ["recyclable", "hazardous", "kitchen", "other"]
DEFAULT_DISPLAY_NAMES = {
    "recyclable": "可回收物",
    "hazardous": "有害垃圾",
    "kitchen": "厨余垃圾",
    "other": "其他垃圾",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_SEED = 42
DEFAULT_VAL_RATIO = 0.2
IMBALANCE_RATIO_THRESHOLD = 3.0


class DatasetPreparationError(RuntimeError):
    """Raised when the raw dataset cannot be prepared safely."""


@dataclass(frozen=True)
class ClassMapping:
    """Validated source-directory to target-class mapping."""

    class_order: list[str]
    source_mapping: dict[str, str]
    display_names: dict[str, str]


@dataclass(frozen=True)
class ImageRecord:
    """A valid image discovered in a mapped source directory."""

    source_path: Path
    source_dir: str
    target_class: str


@dataclass(frozen=True)
class SplitPlan:
    """Deterministic train/validation split plan."""

    train: dict[str, list[ImageRecord]]
    val: dict[str, list[ImageRecord]]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("vision/data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("vision/data/processed"))
    parser.add_argument("--mapping", type=Path, default=Path("vision/configs/class_mapping.json"))
    parser.add_argument("--report-dir", type=Path, default=Path("vision/reports"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    parser.add_argument("--force", action="store_true", help="Regenerate processed data if it already exists.")
    parser.add_argument("--dry-run", action="store_true", help="Check data and print the plan without copying files.")
    return parser.parse_args()


def configure_logging() -> None:
    """Configure concise console logging."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def load_class_mapping(path: Path) -> ClassMapping:
    """Load and validate class mapping JSON."""

    if not path.exists():
        raise DatasetPreparationError(f"Mapping file not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    class_order = data.get("class_order", CLASS_ORDER)
    if class_order != CLASS_ORDER:
        raise DatasetPreparationError(f"class_order must be exactly {CLASS_ORDER}, got {class_order}")

    source_mapping = data.get("source_mapping") or data.get("mapping")
    if not isinstance(source_mapping, dict) or not source_mapping:
        raise DatasetPreparationError("Mapping file must contain a non-empty source_mapping object.")

    invalid_targets = sorted({target for target in source_mapping.values() if target not in CLASS_ORDER})
    if invalid_targets:
        raise DatasetPreparationError(f"Invalid target classes in mapping: {invalid_targets}")

    display_names = DEFAULT_DISPLAY_NAMES | data.get("display_names", {})
    return ClassMapping(class_order=class_order, source_mapping=dict(source_mapping), display_names=display_names)


def relative_to_cwd(path: Path) -> str:
    """Return a readable path relative to cwd when possible."""

    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def is_processed_nonempty(processed_dir: Path) -> bool:
    """Return whether processed_dir already contains files or folders."""

    return processed_dir.exists() and any(processed_dir.iterdir())


def ensure_output_is_safe(processed_dir: Path, force: bool, dry_run: bool) -> None:
    """Refuse to overwrite existing processed data unless --force is set."""

    if dry_run:
        return
    if is_processed_nonempty(processed_dir) and not force:
        raise DatasetPreparationError(
            f"Processed directory already exists and is not empty: {processed_dir}. "
            "Use --force to regenerate it."
        )
    if processed_dir.exists() and force:
        shutil.rmtree(processed_dir)


def validate_source_directories(raw_dir: Path, mapping: ClassMapping) -> tuple[list[str], list[str]]:
    """Validate that raw source directories match the mapping exactly."""

    if not raw_dir.exists():
        raise DatasetPreparationError(f"Raw data directory not found: {raw_dir}")
    if not raw_dir.is_dir():
        raise DatasetPreparationError(f"Raw data path is not a directory: {raw_dir}")

    source_dirs = sorted(path.name for path in raw_dir.iterdir() if path.is_dir())
    mapped_dirs = sorted(mapping.source_mapping)
    unknown_dirs = sorted(set(source_dirs) - set(mapped_dirs))
    missing_dirs = sorted(set(mapped_dirs) - set(source_dirs))

    if unknown_dirs or missing_dirs:
        messages = []
        if unknown_dirs:
            messages.append(f"Unknown raw directories not present in mapping: {unknown_dirs}")
        if missing_dirs:
            messages.append(f"Mapped source directories not found in raw data: {missing_dirs}")
        raise DatasetPreparationError("; ".join(messages))

    return source_dirs, mapped_dirs


def verify_image(path: Path) -> bool:
    """Return True if Pillow can open and verify an image."""

    try:
        with Image.open(path) as image:
            ImageOps.exif_transpose(image)
            image.verify()
        return True
    except (OSError, UnidentifiedImageError, ValueError):
        return False


def scan_raw_dataset(raw_dir: Path, mapping: ClassMapping) -> dict[str, Any]:
    """Scan raw data, validate images, and collect statistics."""

    source_dirs, _ = validate_source_directories(raw_dir, mapping)
    records_by_class: dict[str, list[ImageRecord]] = {code: [] for code in CLASS_ORDER}
    source_image_counts: dict[str, int] = {name: 0 for name in source_dirs}
    source_valid_counts: dict[str, int] = {name: 0 for name in source_dirs}
    non_image_files: list[str] = []
    corrupted_images: list[str] = []

    for root_file in sorted(path for path in raw_dir.iterdir() if path.is_file()):
        non_image_files.append(relative_to_cwd(root_file))

    for source_dir in source_dirs:
        target_class = mapping.source_mapping[source_dir]
        source_path = raw_dir / source_dir
        for path in sorted(item for item in source_path.rglob("*") if item.is_file()):
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                non_image_files.append(relative_to_cwd(path))
                continue

            source_image_counts[source_dir] += 1
            if verify_image(path):
                record = ImageRecord(source_path=path, source_dir=source_dir, target_class=target_class)
                records_by_class[target_class].append(record)
                source_valid_counts[source_dir] += 1
            else:
                corrupted_images.append(relative_to_cwd(path))

    valid_counts = {code: len(records_by_class[code]) for code in CLASS_ORDER}
    warnings = build_dataset_warnings(valid_counts)
    return {
        "source_dirs": source_dirs,
        "records_by_class": records_by_class,
        "source_image_counts": source_image_counts,
        "source_valid_counts": source_valid_counts,
        "valid_counts": valid_counts,
        "non_image_files": non_image_files,
        "corrupted_images": corrupted_images,
        "warnings": warnings,
    }


def build_dataset_warnings(valid_counts: dict[str, int]) -> list[str]:
    """Build warnings for empty classes and obvious class imbalance."""

    warnings: list[str] = []
    empty = [code for code, count in valid_counts.items() if count == 0]
    if empty:
        warnings.append(f"Empty target classes: {empty}")

    positive_counts = [count for count in valid_counts.values() if count > 0]
    if positive_counts:
        min_count = min(positive_counts)
        max_count = max(positive_counts)
        if min_count > 0 and max_count / min_count > IMBALANCE_RATIO_THRESHOLD:
            warnings.append(
                "Class imbalance exceeds "
                f"{IMBALANCE_RATIO_THRESHOLD:.1f}x: min={min_count}, max={max_count}"
            )
    return warnings


def assert_no_empty_classes(valid_counts: dict[str, int]) -> None:
    """Raise if any target class has no valid images."""

    empty = [code for code, count in valid_counts.items() if count == 0]
    if empty:
        raise DatasetPreparationError(f"Cannot prepare dataset because target classes are empty: {empty}")


def build_split_plan(
    records_by_class: dict[str, list[ImageRecord]],
    seed: int = DEFAULT_SEED,
    val_ratio: float = DEFAULT_VAL_RATIO,
) -> SplitPlan:
    """Create a deterministic stratified split plan."""

    if not 0.0 < val_ratio < 1.0:
        raise DatasetPreparationError(f"val_ratio must be between 0 and 1, got {val_ratio}")

    train: dict[str, list[ImageRecord]] = {code: [] for code in CLASS_ORDER}
    val: dict[str, list[ImageRecord]] = {code: [] for code in CLASS_ORDER}

    for class_index, code in enumerate(CLASS_ORDER):
        records = sorted(records_by_class[code], key=lambda item: relative_to_cwd(item.source_path))
        duplicate_groups: dict[str, list[ImageRecord]] = {}
        for record in records:
            digest = hashlib.sha256(record.source_path.read_bytes()).hexdigest()
            duplicate_groups.setdefault(digest, []).append(record)

        groups = sorted(
            duplicate_groups.values(),
            key=lambda group: relative_to_cwd(group[0].source_path),
        )
        random.Random(seed + class_index).shuffle(groups)
        target_val_count = int(len(records) * val_ratio)
        if len(records) > 1 and target_val_count == 0:
            target_val_count = 1

        val_records: list[ImageRecord] = []
        train_records: list[ImageRecord] = []
        for group in groups:
            current_distance = abs(target_val_count - len(val_records))
            next_distance = abs(target_val_count - (len(val_records) + len(group)))
            if len(val_records) < target_val_count and (
                next_distance <= current_distance or not val_records
            ):
                val_records.extend(group)
            else:
                train_records.extend(group)

        val[code] = sorted(val_records, key=lambda item: relative_to_cwd(item.source_path))
        train[code] = sorted(train_records, key=lambda item: relative_to_cwd(item.source_path))

    return SplitPlan(train=train, val=val)


def make_output_filename(record: ImageRecord, raw_dir: Path) -> str:
    """Create a stable filename that avoids collisions in ImageFolder dirs."""

    relative = record.source_path.relative_to(raw_dir)
    digest = hashlib.sha1(relative.as_posix().encode("utf-8")).hexdigest()[:10]
    stem = "__".join(part for part in relative.with_suffix("").parts)
    return f"{stem}__{digest}{record.source_path.suffix.lower()}"


def copy_split(split_name: str, records_by_class: dict[str, list[ImageRecord]], raw_dir: Path, processed_dir: Path) -> None:
    """Copy one split into ImageFolder-compatible category directories."""

    for code in CLASS_ORDER:
        target_dir = processed_dir / split_name / code
        target_dir.mkdir(parents=True, exist_ok=True)
        for record in records_by_class[code]:
            target_path = target_dir / make_output_filename(record, raw_dir)
            shutil.copy2(record.source_path, target_path)


def write_processed_dataset(plan: SplitPlan, raw_dir: Path, processed_dir: Path) -> None:
    """Write train and validation splits to processed_dir."""

    copy_split("train", plan.train, raw_dir, processed_dir)
    copy_split("val", plan.val, raw_dir, processed_dir)


def summarize_split(plan: SplitPlan) -> dict[str, dict[str, int]]:
    """Return train and validation counts by class."""

    return {
        "train": {code: len(plan.train[code]) for code in CLASS_ORDER},
        "val": {code: len(plan.val[code]) for code in CLASS_ORDER},
    }


def build_report(
    mapping: ClassMapping,
    scan_result: dict[str, Any],
    plan: SplitPlan,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Build a JSON-serializable dataset report."""

    split_counts = summarize_split(plan)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "raw_dir": relative_to_cwd(args.raw_dir),
        "processed_dir": relative_to_cwd(args.processed_dir),
        "mapping_path": relative_to_cwd(args.mapping),
        "class_order": mapping.class_order,
        "display_names": mapping.display_names,
        "source_mapping": mapping.source_mapping,
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "dry_run": args.dry_run,
        "force": args.force,
        "source_directories": scan_result["source_dirs"],
        "source_image_counts": scan_result["source_image_counts"],
        "source_valid_counts": scan_result["source_valid_counts"],
        "valid_counts": scan_result["valid_counts"],
        "split_counts": split_counts,
        "non_image_file_count": len(scan_result["non_image_files"]),
        "non_image_files": scan_result["non_image_files"],
        "corrupted_image_count": len(scan_result["corrupted_images"]),
        "corrupted_images": scan_result["corrupted_images"],
        "unmapped_directories": [],
        "warnings": scan_result["warnings"],
    }


def write_json_report(report: dict[str, Any], report_path: Path) -> None:
    """Write dataset report as JSON."""

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_markdown_report(report: dict[str, Any], report_path: Path) -> None:
    """Write dataset report as Markdown."""

    lines = [
        "# Dataset Preparation Report",
        "",
        f"- Generated at: `{report['generated_at']}`",
        f"- Raw dir: `{report['raw_dir']}`",
        f"- Processed dir: `{report['processed_dir']}`",
        f"- Seed: `{report['seed']}`",
        f"- Validation ratio: `{report['val_ratio']}`",
        f"- Dry run: `{report['dry_run']}`",
        "",
        "## Class Counts",
        "",
        "| Class | Display name | Valid | Train | Val |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for code in CLASS_ORDER:
        lines.append(
            f"| {code} | {report['display_names'][code]} | "
            f"{report['valid_counts'][code]} | "
            f"{report['split_counts']['train'][code]} | "
            f"{report['split_counts']['val'][code]} |"
        )

    lines.extend(
        [
            "",
            "## Source Directories",
            "",
            "| Source dir | Target class | Raw images | Valid images |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    for source_dir, target in sorted(report["source_mapping"].items()):
        lines.append(
            f"| {source_dir} | {target} | "
            f"{report['source_image_counts'].get(source_dir, 0)} | "
            f"{report['source_valid_counts'].get(source_dir, 0)} |"
        )

    lines.extend(["", "## Warnings", ""])
    if report["warnings"]:
        lines.extend(f"- {warning}" for warning in report["warnings"])
    else:
        lines.append("- None")

    lines.extend(["", "## Corrupted Images", ""])
    if report["corrupted_images"]:
        lines.extend(f"- `{path}`" for path in report["corrupted_images"])
    else:
        lines.append("- None")

    lines.extend(["", "## Non-image Files", ""])
    lines.append(f"- Count: `{report['non_image_file_count']}`")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_terminal_summary(report: dict[str, Any]) -> None:
    """Print a concise terminal summary."""

    print("Dataset preparation summary")
    print(f"Raw dir: {report['raw_dir']}")
    print(f"Processed dir: {report['processed_dir']}")
    print(f"Seed: {report['seed']}")
    print("")
    print("Class counts:")
    for code in CLASS_ORDER:
        print(
            f"  {code}: raw_valid={report['valid_counts'][code]}, "
            f"train={report['split_counts']['train'][code]}, "
            f"val={report['split_counts']['val'][code]}"
        )
    print("")
    print(f"Non-image files skipped: {report['non_image_file_count']}")
    print(f"Corrupted images: {report['corrupted_image_count']}")
    if report["corrupted_images"]:
        for path in report["corrupted_images"]:
            print(f"  corrupted: {path}")
    print("Unmapped directories: []")
    if report["warnings"]:
        print("Warnings:")
        for warning in report["warnings"]:
            print(f"  - {warning}")


def prepare_dataset(args: argparse.Namespace) -> dict[str, Any]:
    """Prepare the dataset and return the generated report."""

    mapping = load_class_mapping(args.mapping)
    scan_result = scan_raw_dataset(args.raw_dir, mapping)
    assert_no_empty_classes(scan_result["valid_counts"])
    plan = build_split_plan(scan_result["records_by_class"], seed=args.seed, val_ratio=args.val_ratio)
    ensure_output_is_safe(args.processed_dir, force=args.force, dry_run=args.dry_run)

    if not args.dry_run:
        write_processed_dataset(plan, args.raw_dir, args.processed_dir)

    report = build_report(mapping, scan_result, plan, args)
    write_json_report(report, args.report_dir / "dataset_report.json")
    write_markdown_report(report, args.report_dir / "dataset_report.md")
    return report


def main() -> int:
    """CLI entry point."""

    configure_logging()
    args = parse_args()
    try:
        report = prepare_dataset(args)
    except DatasetPreparationError as exc:
        LOGGER.error("%s", exc)
        return 1

    print_terminal_summary(report)
    if args.dry_run:
        LOGGER.info("Dry run complete; no files were copied.")
    else:
        LOGGER.info("Processed dataset written to %s", args.processed_dir)
    LOGGER.info("Reports written to %s", args.report_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
