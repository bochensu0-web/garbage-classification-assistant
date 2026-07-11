"""Build reproducible train/validation/test splits from the audited ModelScope subset."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from vision.utils import CLASS_ORDER, relative_path, save_json

SPLITS = ("train", "val", "test")
MANIFEST_FIELDS = [
    "processed_path",
    "source_split",
    "source_path",
    "original_class",
    "target_class",
    "split",
    "pixel_sha256",
    "width",
    "height",
]


class SplitBuildError(RuntimeError):
    """Raised when a split cannot be built safely and reproducibly."""


def parse_args() -> argparse.Namespace:
    """Parse source, output and stratification settings."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("vision/data/raw/modelscope_garbage_competition/train"),
    )
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=Path("vision/reports/modelscope_subset_manifest.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("vision/data/processed"))
    parser.add_argument(
        "--manifest-output",
        type=Path,
        default=Path("vision/reports/modelscope_processed_manifest.csv"),
    )
    parser.add_argument("--report-dir", type=Path, default=Path("vision/reports"))
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="Explicitly replace an existing output directory.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    """Reject impossible split ratios before touching the output directory."""

    if any(ratio <= 0 for ratio in (train_ratio, val_ratio, test_ratio)):
        raise SplitBuildError("All split ratios must be greater than zero.")
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-9:
        raise SplitBuildError("train, val and test ratios must sum to exactly 1.0.")


def load_source_manifest(path: Path, source_dir: Path) -> dict[str, list[dict[str, str]]]:
    """Load and validate the downloader manifest against the source directory."""

    if not path.is_file():
        raise SplitBuildError(f"Source manifest does not exist: {path}")
    with path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    required = {"label_name", "target_class", "raw_path", "pixel_sha256", "width", "height", "source_split"}
    if not rows or not required.issubset(rows[0]):
        raise SplitBuildError(f"Source manifest is missing required columns: {path}")

    source_root = source_dir.resolve()
    by_class: dict[str, list[dict[str, str]]] = {name: [] for name in CLASS_ORDER}
    hashes: set[str] = set()
    for row in rows:
        target = row["target_class"]
        if target not in by_class:
            raise SplitBuildError(f"Unexpected target class in manifest: {target}")
        if row["source_split"] != "train":
            raise SplitBuildError("This builder accepts only official train-source images.")
        image_path = Path(row["raw_path"])
        if not image_path.is_file():
            raise SplitBuildError(f"Manifest references a missing image: {image_path}")
        try:
            image_path.resolve().relative_to(source_root)
        except ValueError as exc:
            raise SplitBuildError(f"Manifest image is outside source directory: {image_path}") from exc
        if row["pixel_sha256"] in hashes:
            raise SplitBuildError("Source manifest contains a duplicate normalized image hash.")
        hashes.add(row["pixel_sha256"])
        by_class[target].append(row)

    for target, class_rows in by_class.items():
        if not class_rows:
            raise SplitBuildError(f"Source class is empty: {target}")
    return by_class


def stratified_split(
    source_rows: dict[str, list[dict[str, str]]],
    seed: int,
    train_ratio: float,
    val_ratio: float,
) -> dict[str, dict[str, list[dict[str, str]]]]:
    """Split each fixed class deterministically while preserving class proportions."""

    result = {split: {name: [] for name in CLASS_ORDER} for split in SPLITS}
    for offset, class_name in enumerate(CLASS_ORDER):
        rows = sorted(source_rows[class_name], key=lambda row: row["raw_path"])
        random.Random(seed + offset).shuffle(rows)
        train_end = int(len(rows) * train_ratio)
        val_end = train_end + int(len(rows) * val_ratio)
        result["train"][class_name] = rows[:train_end]
        result["val"][class_name] = rows[train_end:val_end]
        result["test"][class_name] = rows[val_end:]
    return result


def validate_images(split_rows: dict[str, dict[str, list[dict[str, str]]]]) -> None:
    """Verify every planned source image is still readable before copying."""

    unreadable: list[str] = []
    for classes in split_rows.values():
        for rows in classes.values():
            for row in rows:
                try:
                    with Image.open(Path(row["raw_path"])) as image:
                        image.verify()
                except (OSError, UnidentifiedImageError, ValueError):
                    unreadable.append(row["raw_path"])
    if unreadable:
        raise SplitBuildError(f"Refusing to copy unreadable source images: {unreadable[:10]}")


def ensure_output_is_safe(output_dir: Path, force: bool) -> None:
    """Reject existing output unless the caller explicitly opts in to replacement."""

    if not output_dir.exists():
        return
    if not any(output_dir.iterdir()):
        return
    if not force:
        raise SplitBuildError(
            f"Output already exists and is non-empty: {output_dir}. Use --force only after review."
        )
    project_root = Path.cwd().resolve()
    resolved_output = output_dir.resolve()
    try:
        resolved_output.relative_to(project_root)
    except ValueError as exc:
        raise SplitBuildError(f"Refusing to replace output outside project root: {resolved_output}") from exc


def write_split(
    split_rows: dict[str, dict[str, list[dict[str, str]]]],
    output_dir: Path,
    manifest_path: Path,
    report_dir: Path,
    seed: int,
    dry_run: bool,
) -> dict[str, Any]:
    """Copy one deterministic split tree and write its provenance manifest."""

    counts = {
        split: {class_name: len(rows) for class_name, rows in classes.items()}
        for split, classes in split_rows.items()
    }
    all_hashes = [
        row["pixel_sha256"]
        for classes in split_rows.values()
        for rows in classes.values()
        for row in rows
    ]
    if len(all_hashes) != len(set(all_hashes)):
        raise SplitBuildError("A normalized image hash appears in more than one planned split.")
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_id": "swift/garbage_competition",
        "source_split": "train",
        "class_order": CLASS_ORDER,
        "seed": seed,
        "counts": counts,
        "split_totals": {split: sum(classes.values()) for split, classes in counts.items()},
        "dry_run": dry_run,
        "duplicates_across_splits": 0,
    }
    if dry_run:
        return report

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for split in SPLITS:
            for class_name in CLASS_ORDER:
                destination_dir = output_dir / split / class_name
                destination_dir.mkdir(parents=True, exist_ok=True)
                for index, row in enumerate(split_rows[split][class_name], start=1):
                    source_path = Path(row["raw_path"])
                    destination_path = destination_dir / f"modelscope_{class_name}_{index:04d}_{row['pixel_sha256'][:12]}.jpg"
                    shutil.copy2(source_path, destination_path)
                    writer.writerow(
                        {
                            "processed_path": relative_path(destination_path),
                            "source_split": row["source_split"],
                            "source_path": relative_path(source_path),
                            "original_class": row["label_name"],
                            "target_class": class_name,
                            "split": split,
                            "pixel_sha256": row["pixel_sha256"],
                            "width": row["width"],
                            "height": row["height"],
                        }
                    )
    save_json(report, report_dir / "modelscope_split_summary.json")
    write_markdown(report, report_dir / "modelscope_split_summary.md")
    return report


def write_markdown(report: dict[str, Any], path: Path) -> None:
    """Write the planned or completed split counts as Markdown."""

    lines = [
        "# ModelScope Dataset Split Summary",
        "",
        f"- Dataset: `{report['dataset_id']}`",
        f"- Official source split: `{report['source_split']}`",
        f"- Seed: {report['seed']}",
        f"- Dry run: {report['dry_run']}",
        f"- Exact duplicate hashes across output splits: {report['duplicates_across_splits']}",
        "",
        "| Split | recyclable | hazardous | kitchen | other | Total |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split in SPLITS:
        counts = report["counts"][split]
        lines.append(
            f"| {split} | {counts['recyclable']} | {counts['hazardous']} | "
            f"{counts['kitchen']} | {counts['other']} | {report['split_totals'][split]} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    """Validate, plan and optionally build the fixed-class split directory."""

    args = parse_args()
    validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)
    source_rows = load_source_manifest(args.source_manifest, args.source_dir)
    split_rows = stratified_split(source_rows, args.seed, args.train_ratio, args.val_ratio)
    validate_images(split_rows)
    if not args.dry_run:
        ensure_output_is_safe(args.output_dir, args.force)
    report = write_split(
        split_rows,
        args.output_dir,
        args.manifest_output,
        args.report_dir,
        args.seed,
        args.dry_run,
    )
    print(json.dumps(report["counts"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
