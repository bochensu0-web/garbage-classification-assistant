"""Read-only audit for the streamed ModelScope garbage competition subset."""

from __future__ import annotations

import argparse
import csv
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
from PIL import Image, ImageFilter, ImageOps, ImageStat, UnidentifiedImageError

from vision.utils import CLASS_ORDER, relative_path, save_json

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args() -> argparse.Namespace:
    """Parse command-line options for a read-only source audit."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("vision/data/raw/modelscope_garbage_competition/train"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("vision/reports/modelscope_subset_manifest.csv"),
    )
    parser.add_argument("--report-dir", type=Path, default=Path("vision/reports"))
    parser.add_argument("--sample-count", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    """Return the exact byte SHA256 for one local file."""

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect_image(path: Path) -> dict[str, Any] | None:
    """Return image issues and a conservative low-sharpness candidate flag."""

    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image_format = image.format
            image = ImageOps.exif_transpose(image)
            width, height = image.size
            mode = image.mode
            edge_variance = ImageStat.Stat(
                image.convert("L").filter(ImageFilter.FIND_EDGES)
            ).var[0]
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        return {"path": relative_path(path), "issue": "unreadable", "detail": str(exc)}

    issues: list[str] = []
    if width < 64 or height < 64:
        issues.append("small_resolution")
    if min(width, height) and max(width, height) / min(width, height) > 3:
        issues.append("extreme_aspect_ratio")
    if mode == "L":
        issues.append("grayscale")
    if mode == "RGBA":
        issues.append("rgba")
    if image_format != "JPEG":
        issues.append(f"unexpected_format:{image_format}")
    # This is a review hint, not proof that an image is unusable or mislabeled.
    if edge_variance < 75:
        issues.append("low_sharpness_candidate")
    if not issues:
        return None
    return {
        "path": relative_path(path),
        "issue": ",".join(issues),
        "width": width,
        "height": height,
        "mode": mode,
        "format": image_format,
        "edge_variance": round(edge_variance, 3),
    }


def build_grid(paths: list[Path], output_path: Path, title: str, seed: int, count: int) -> None:
    """Save a deterministic visual sample grid without changing source files."""

    selected = paths.copy()
    random.Random(seed).shuffle(selected)
    selected = selected[:count]
    columns = 5
    rows = max(1, (len(selected) + columns - 1) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(14, 2.8 * rows))
    for axis in axes.flat:
        axis.axis("off")
    for axis, path in zip(axes.flat, selected):
        with Image.open(path) as image:
            axis.imshow(ImageOps.exif_transpose(image).convert("RGB"))
        axis.set_title(path.name[:24], fontsize=6)
        axis.axis("off")
    figure.suptitle(title)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=140)
    plt.close(figure)


def load_manifest(path: Path) -> list[dict[str, str]]:
    """Load the downloader manifest and validate its required fields."""

    if not path.is_file():
        raise FileNotFoundError(f"Subset manifest does not exist: {path}")
    with path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    required = {"label_name", "target_class", "raw_path", "pixel_sha256", "source_split"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Manifest has missing required columns: {path}")
    return rows


def audit_subset(
    data_dir: Path,
    manifest_path: Path,
    report_dir: Path,
    seed: int = 42,
    sample_count: int = 25,
) -> dict[str, Any]:
    """Audit downloaded source samples and create reports and visual grids."""

    rows = load_manifest(manifest_path)
    by_class: dict[str, list[Path]] = {}
    for class_name in CLASS_ORDER:
        class_dir = data_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing expected source class directory: {class_dir}")
        by_class[class_name] = sorted(path for path in class_dir.iterdir() if path.is_file())

    manifest_paths = {Path(row["raw_path"]) for row in rows}
    actual_paths = {path for paths in by_class.values() for path in paths}
    anomalies: list[dict[str, Any]] = []
    quality_review_paths: list[Path] = []
    hashes: dict[str, list[str]] = defaultdict(list)
    extension_counts: Counter[str] = Counter()
    label_counts: dict[str, Counter[str]] = {name: Counter() for name in CLASS_ORDER}
    untracked_files: list[str] = []

    for row in rows:
        target = row["target_class"]
        if target not in label_counts:
            raise ValueError(f"Manifest contains unexpected target class: {target}")
        label_counts[target][row["label_name"]] += 1

    for class_name, paths in by_class.items():
        for path in paths:
            extension_counts[path.suffix.lower()] += 1
            if path not in manifest_paths:
                untracked_files.append(relative_path(path))
            anomaly = inspect_image(path)
            if anomaly:
                anomaly["target_class"] = class_name
                anomalies.append(anomaly)
                quality_review_paths.append(path)
            hashes[sha256_file(path)].append(relative_path(path))
        build_grid(
            paths,
            report_dir / "dataset_samples" / f"modelscope_train_{class_name}.jpg",
            f"ModelScope train / {class_name}",
            seed + CLASS_ORDER.index(class_name),
            sample_count,
        )

    if quality_review_paths:
        build_grid(
            quality_review_paths,
            report_dir / "dataset_samples" / "modelscope_train_quality_review.jpg",
            "ModelScope train / quality review candidates",
            seed + 99,
            len(quality_review_paths),
        )

    duplicate_groups = [
        {"sha256": digest, "files": files}
        for digest, files in hashes.items()
        if len(files) > 1
    ]
    counts = {name: len(paths) for name, paths in by_class.items()}
    lowest = min(counts.values()) if counts else 0
    highest = max(counts.values()) if counts else 0
    blocking_anomalies = [
        anomaly for anomaly in anomalies if "unreadable" in str(anomaly["issue"])
    ]
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_id": "swift/garbage_competition",
        "source_split": "train",
        "data_dir": relative_path(data_dir),
        "manifest": relative_path(manifest_path),
        "class_order": CLASS_ORDER,
        "counts": counts,
        "manifest_row_count": len(rows),
        "files_match_manifest": not untracked_files and len(actual_paths) == len(manifest_paths),
        "untracked_files": untracked_files,
        "missing_manifest_files": sorted(relative_path(path) for path in manifest_paths - actual_paths),
        "formats": dict(sorted(extension_counts.items())),
        "anomaly_count": len(anomalies),
        "anomalies": anomalies,
        "blocking_anomaly_count": len(blocking_anomalies),
        "quality_review_candidate_count": len(quality_review_paths),
        "duplicate_group_count": len(duplicate_groups),
        "duplicate_groups": duplicate_groups,
        "max_to_min_ratio": highest / lowest if lowest else None,
        "has_empty_class": any(count == 0 for count in counts.values()),
        "label_counts": {name: dict(counter.most_common()) for name, counter in label_counts.items()},
        "sample_grid_dir": relative_path(report_dir / "dataset_samples"),
        "suitable_as_train_source": (
            all(counts.get(name, 0) == 960 for name in CLASS_ORDER)
            and not blocking_anomalies
            and not duplicate_groups
            and not untracked_files
            and len(actual_paths) == len(manifest_paths)
        ),
    }
    save_json(report, report_dir / "garbage_competition_audit.json")
    write_markdown(report, report_dir / "garbage_competition_audit.md")
    return report


def write_markdown(report: dict[str, Any], path: Path) -> None:
    """Write a concise human-readable audit summary."""

    lines = [
        "# ModelScope Garbage Competition Subset Audit",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Dataset: `{report['dataset_id']}` ({report['source_split']} only)",
        f"- Manifest rows: {report['manifest_row_count']}",
        f"- Files match manifest: {report['files_match_manifest']}",
        f"- Pillow/quality-review findings: {report['anomaly_count']}",
        f"- Blocking unreadable images: {report['blocking_anomaly_count']}",
        f"- Manual quality-review candidates: {report['quality_review_candidate_count']}",
        f"- Exact duplicate groups: {report['duplicate_group_count']}",
        f"- Empty class present: {report['has_empty_class']}",
        f"- Max/min class ratio: {report['max_to_min_ratio']}",
        f"- Suitable as train source: {report['suitable_as_train_source']}",
        "",
        "| Target class | Images |",
        "| --- | ---: |",
    ]
    lines.extend(f"| {name} | {count} |" for name, count in report["counts"].items())
    lines.extend(
        [
            "",
            "## Manual Review Required",
            "",
            "The download uses the dataset's official `label_name` large-class prefix. "
            "Automatic checks cannot prove that every image is correctly labelled or visually relevant. "
            "Review the four sample grids and the low-sharpness candidates before using this source for training.",
            "",
            "## Label Coverage",
            "",
        ]
    )
    for target, labels in report["label_counts"].items():
        lines.append(f"### {target}")
        lines.append("")
        lines.append(f"Official subclass labels represented: {len(labels)}")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    """Run the read-only audit and print its concise outcome."""

    args = parse_args()
    report = audit_subset(args.data_dir, args.manifest, args.report_dir, args.seed, args.sample_count)
    print(json.dumps({"counts": report["counts"], "suitable_as_train_source": report["suitable_as_train_source"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
