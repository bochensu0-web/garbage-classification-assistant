"""Append newly streamed ModelScope samples to training data without changing val/test."""

from __future__ import annotations

import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

from vision.utils import CLASS_ORDER, relative_path

PROCESSED_FIELDS = [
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


def parse_args() -> argparse.Namespace:
    """Parse safe append settings."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=Path("vision/reports/modelscope_subset_manifest.csv"),
    )
    parser.add_argument(
        "--processed-manifest",
        type=Path,
        default=Path("vision/reports/modelscope_processed_manifest.csv"),
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("vision/data/processed"))
    parser.add_argument("--expected-new-per-class", type=int, default=240)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a UTF-8 CSV with a required header."""

    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"CSV is empty: {path}")
    return rows


def new_rows(source_rows: list[dict[str, str]], processed_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Return source rows absent from all existing processed splits by pixel hash."""

    existing_hashes = {row["pixel_sha256"] for row in processed_rows}
    result = [row for row in source_rows if row["pixel_sha256"] not in existing_hashes]
    if len({row["pixel_sha256"] for row in result}) != len(result):
        raise ValueError("New source rows contain duplicate pixel hashes.")
    if any(row["source_split"] != "train" for row in result):
        raise ValueError("Only official train-source rows can be appended to training data.")
    if any(row["target_class"] not in CLASS_ORDER for row in result):
        raise ValueError("Source manifest contains an unknown target class.")
    return result


def validate_plan(rows: list[dict[str, str]], expected_per_class: int) -> Counter[str]:
    """Require the exact balanced expansion requested by the caller."""

    counts: Counter[str] = Counter(row["target_class"] for row in rows)
    expected = {name: expected_per_class for name in CLASS_ORDER}
    if dict(counts) != expected:
        raise ValueError(f"Expected new rows {expected}, found {dict(counts)}")
    return counts


def append_rows(rows: list[dict[str, str]], processed_dir: Path, manifest_path: Path) -> None:
    """Copy only unseen source images into train and append provenance rows."""

    for class_name in CLASS_ORDER:
        if not (processed_dir / "train" / class_name).is_dir():
            raise FileNotFoundError(f"Missing train class directory: {processed_dir / 'train' / class_name}")

    with manifest_path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=PROCESSED_FIELDS)
        for row in sorted(rows, key=lambda item: (item["target_class"], item["pixel_sha256"])):
            source = Path(row["raw_path"])
            if not source.is_file():
                raise FileNotFoundError(f"Source image missing: {source}")
            destination = (
                processed_dir
                / "train"
                / row["target_class"]
                / f"modelscope_extra_{row['target_class']}_{row['pixel_sha256'][:12]}.jpg"
            )
            if destination.exists():
                raise FileExistsError(f"Refusing to overwrite existing image: {destination}")
            shutil.copy2(source, destination)
            writer.writerow(
                {
                    "processed_path": relative_path(destination),
                    "source_split": row["source_split"],
                    "source_path": relative_path(source),
                    "original_class": row["label_name"],
                    "target_class": row["target_class"],
                    "split": "train",
                    "pixel_sha256": row["pixel_sha256"],
                    "width": row["width"],
                    "height": row["height"],
                }
            )


def main() -> int:
    """Validate an append-only plan and optionally apply it."""

    args = parse_args()
    source_rows = read_csv(args.source_manifest)
    processed_rows = read_csv(args.processed_manifest)
    rows = new_rows(source_rows, processed_rows)
    counts = validate_plan(rows, args.expected_new_per_class)
    print({"new_per_class": dict(counts), "dry_run": args.dry_run})
    if not args.dry_run:
        append_rows(rows, args.processed_dir, args.processed_manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
