"""Stream a balanced four-class subset from ModelScope without full download."""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import os
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator

from PIL import Image, ImageOps

LOGGER = logging.getLogger(__name__)

DATASET_ID = "swift/garbage_competition"
CLASS_ORDER = ["recyclable", "hazardous", "kitchen", "other"]
PREFIX_MAPPING = {
    "可回收物": "recyclable",
    "可回收垃圾": "recyclable",
    "有害垃圾": "hazardous",
    "厨余垃圾": "kitchen",
    "湿垃圾": "kitchen",
    "其他垃圾": "other",
    "其它垃圾": "other",
    "干垃圾": "other",
}
MANIFEST_FIELDS = [
    "dataset_id",
    "source_split",
    "stream_index",
    "label_id",
    "label_name",
    "target_class",
    "raw_path",
    "pixel_sha256",
    "width",
    "height",
]


class SubsetDownloadError(RuntimeError):
    """Raised when an official sample cannot be mapped or saved safely."""


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-id", default=DATASET_ID)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("vision/data/raw/modelscope_garbage_competition"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("vision/data/downloads/garbage_competition/cache"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("vision/reports/modelscope_subset_manifest.csv"),
    )
    parser.add_argument("--target-per-class", type=int, default=960)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle-buffer", type=int, default=10_000)
    parser.add_argument("--max-scan", type=int)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def map_label_name(label_name: str) -> tuple[str, str]:
    """Map an official large-class prefix and return target and subclass."""

    prefix, separator, subclass = label_name.partition("-")
    if not separator or not subclass.strip():
        raise SubsetDownloadError(f"Invalid official label_name: {label_name!r}")
    target = PREFIX_MAPPING.get(prefix.strip())
    if target is None:
        raise SubsetDownloadError(
            f"Unmapped official large-class prefix {prefix!r} in {label_name!r}"
        )
    return target, subclass.strip()


def pixel_sha256(image: Image.Image) -> str:
    """Hash normalized RGB pixels so duplicate encodings are still detected."""

    rgb = ImageOps.exif_transpose(image).convert("RGB")
    digest = hashlib.sha256()
    digest.update(f"{rgb.width}x{rgb.height}:RGB".encode("ascii"))
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def configure_project_cache(cache_dir: Path) -> None:
    """Direct ModelScope and Hugging Face caches into the project directory."""

    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MODELSCOPE_CACHE"] = str(cache_dir / "modelscope")
    os.environ["HF_HOME"] = str(cache_dir / "huggingface")
    os.environ["HF_DATASETS_CACHE"] = str(cache_dir / "huggingface" / "datasets")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")


def load_official_stream(
    dataset_id: str,
    cache_dir: Path,
    seed: int,
    shuffle_buffer: int,
) -> Iterable[dict[str, Any]]:
    """Load and shuffle the official labelled train split in streaming mode."""

    configure_project_cache(cache_dir)
    from modelscope.msdatasets import MsDataset

    stream = MsDataset.load(
        dataset_id,
        split="train",
        use_streaming=True,
        cache_dir=str(cache_dir),
    )
    if not hasattr(stream, "shuffle"):
        raise SubsetDownloadError("The installed ModelScope stream does not support shuffle().")
    return stream.shuffle(seed=seed, buffer_size=shuffle_buffer)


def existing_state(
    output_dir: Path,
    manifest_path: Path,
) -> tuple[Counter[str], set[str]]:
    """Read resumable counts and hashes from an existing manifest."""

    counts: Counter[str] = Counter()
    hashes: set[str] = set()
    if not manifest_path.exists():
        if output_dir.exists() and any(output_dir.rglob("*.jpg")):
            raise SubsetDownloadError(
                f"Images exist without resumable manifest: {output_dir}. Refusing to guess state."
            )
        return counts, hashes

    with manifest_path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            raw_path = Path(row["raw_path"])
            if not raw_path.is_file():
                raise SubsetDownloadError(f"Manifest image is missing: {raw_path}")
            counts[row["target_class"]] += 1
            hashes.add(row["pixel_sha256"])
    return counts, hashes


def append_manifest(path: Path, row: dict[str, Any]) -> None:
    """Append one completed sample to the UTF-8 manifest."""

    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def save_sample(
    row: dict[str, Any],
    stream_index: int,
    output_dir: Path,
    manifest_path: Path,
    seen_hashes: set[str],
) -> str | None:
    """Validate, deduplicate, and atomically save one official stream row."""

    label_name = str(row.get("label_name", ""))
    target_class, _ = map_label_name(label_name)
    image = row.get("images")
    if not isinstance(image, Image.Image):
        raise SubsetDownloadError(f"Row {stream_index} has no PIL image.")
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    digest = pixel_sha256(rgb)
    if digest in seen_hashes:
        return None

    label_id = int(row["label"])
    target_dir = output_dir / "train" / target_class
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / f"modelscope_competition_{label_id:03d}_{digest[:16]}.jpg"
    if target_path.exists():
        raise SubsetDownloadError(f"Target already exists outside manifest: {target_path}")
    temporary_path = target_path.with_suffix(".jpg.part")
    rgb.save(temporary_path, format="JPEG", quality=95, optimize=True)
    temporary_path.replace(target_path)

    append_manifest(
        manifest_path,
        {
            "dataset_id": DATASET_ID,
            "source_split": "train",
            "stream_index": stream_index,
            "label_id": label_id,
            "label_name": label_name,
            "target_class": target_class,
            "raw_path": str(target_path),
            "pixel_sha256": digest,
            "width": rgb.width,
            "height": rgb.height,
        },
    )
    seen_hashes.add(digest)
    return target_class


def download_balanced_subset(
    stream: Iterable[dict[str, Any]],
    output_dir: Path,
    manifest_path: Path,
    target_per_class: int,
    max_scan: int | None = None,
) -> Counter[str]:
    """Consume a shuffled stream until every target class reaches its quota."""

    if target_per_class <= 0:
        raise ValueError("target_per_class must be positive.")
    counts, seen_hashes = existing_state(output_dir, manifest_path)
    unknown_labels: set[str] = set()

    for stream_index, row in enumerate(stream):
        if max_scan is not None and stream_index >= max_scan:
            break
        label_name = str(row.get("label_name", ""))
        try:
            target_class, _ = map_label_name(label_name)
        except SubsetDownloadError:
            unknown_labels.add(label_name)
            continue
        if counts[target_class] >= target_per_class:
            continue
        saved_class = save_sample(
            row,
            stream_index,
            output_dir,
            manifest_path,
            seen_hashes,
        )
        if saved_class is not None:
            counts[saved_class] += 1
        if stream_index % 250 == 0:
            LOGGER.info("Scanned %d rows; selected %s", stream_index + 1, dict(counts))
        if all(counts[name] >= target_per_class for name in CLASS_ORDER):
            break

    if unknown_labels:
        raise SubsetDownloadError(f"Unmapped labels encountered: {sorted(unknown_labels)}")
    missing = {name: target_per_class - counts[name] for name in CLASS_ORDER if counts[name] < target_per_class}
    if missing:
        raise SubsetDownloadError(f"Stream ended before quotas were met: {missing}")
    return counts


def main() -> int:
    """Download the balanced official subset."""

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    args = parse_args()
    plan = {
        "dataset_id": args.dataset_id,
        "source_split": "train",
        "target_per_class": args.target_per_class,
        "classes": CLASS_ORDER,
        "seed": args.seed,
        "output_dir": str(args.output_dir),
        "cache_dir": str(args.cache_dir),
    }
    print(plan)
    if args.dry_run:
        return 0

    stream = load_official_stream(
        args.dataset_id,
        args.cache_dir,
        args.seed,
        args.shuffle_buffer,
    )
    counts = download_balanced_subset(
        stream,
        args.output_dir,
        args.manifest,
        args.target_per_class,
        args.max_scan,
    )
    print({name: counts[name] for name in CLASS_ORDER})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
