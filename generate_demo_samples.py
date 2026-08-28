"""Select representative held-out test predictions for demonstrations."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from vision.predict import GarbagePredictor
from vision.utils import CLASS_ORDER


def parse_args() -> argparse.Namespace:
    """Parse demonstration-sample generation options."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("vision/data/processed/test"))
    parser.add_argument("--checkpoint", type=Path, default=Path("vision/checkpoints/best_model.pt"))
    parser.add_argument("--output", type=Path, default=Path("vision/reports/demo_prediction_samples.csv"))
    return parser.parse_args()


def predict_test_samples(data_dir: Path, checkpoint: Path) -> list[dict[str, Any]]:
    """Predict all held-out images once and retain JSON-safe results."""

    predictor = GarbagePredictor(checkpoint)
    rows: list[dict[str, Any]] = []
    for actual in CLASS_ORDER:
        for path in sorted((data_dir / actual).glob("*.jpg")):
            result = predictor.predict(path, top_k=1)
            predicted = str(result["category"])
            rows.append(
                {
                    "image_path": str(path),
                    "actual": actual,
                    "predicted": predicted,
                    "confidence": float(result["confidence"]),
                    "correct": predicted == actual,
                    "warning": str(result.get("warning", "")),
                }
            )
    return rows


def select_demo_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Choose one confident correct and one confusing example per class."""

    selected: list[dict[str, Any]] = []
    for actual in CLASS_ORDER:
        class_rows = [row for row in rows if row["actual"] == actual]
        correct = sorted((row for row in class_rows if row["correct"]), key=lambda row: -float(row["confidence"]))
        incorrect = sorted((row for row in class_rows if not row["correct"]), key=lambda row: -float(row["confidence"]))
        if correct:
            selected.append({**correct[0], "role": "typical_correct"})
        if incorrect:
            selected.append({**incorrect[0], "role": "confusing_error"})
        elif len(correct) > 1:
            selected.append({**correct[-1], "role": "lowest_confidence_correct"})
    return selected


def write_rows(rows: list[dict[str, Any]], output: Path) -> None:
    """Write a compact CSV that the frontend team can use for demo setup."""

    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["role", "image_path", "actual", "predicted", "confidence", "correct", "warning"]
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    """Generate the representative test-sample CSV."""

    args = parse_args()
    all_rows = predict_test_samples(args.data_dir, args.checkpoint)
    selected = select_demo_rows(all_rows)
    write_rows(selected, args.output)
    print(f"Wrote {len(selected)} demo rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
