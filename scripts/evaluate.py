"""Evaluate a trained checkpoint on the held-out YOLO test split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("weights")
    parser.add_argument("--data", default="data/rdd2022/data.yaml")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    args = parser.parse_args()
    weights = Path(args.weights)
    weights = weights if weights.is_absolute() else PROJECT_ROOT / weights
    data_path = Path(args.data)
    data_path = data_path if data_path.is_absolute() else PROJECT_ROOT / data_path
    if not weights.exists():
        raise SystemExit(f"Checkpoint not found: {weights}")
    if not data_path.exists():
        raise SystemExit(f"Dataset data.yaml not found: {data_path}")
    from ultralytics import YOLO
    model = YOLO(str(weights))
    metrics = model.val(data=str(data_path), split=args.split, project=str(PROJECT_ROOT / "outputs" / "evaluation"), name="road-damage-eval", plots=True)
    box = metrics.box
    precision, recall = float(box.mp), float(box.mr)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    report = {"precision": precision, "recall": recall, "f1": f1, "map50": float(box.map50), "map50_95": float(box.map), "split": args.split}
    output = PROJECT_ROOT / "outputs" / "metrics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
