"""Prepare an already-downloaded RDD2022 subset for YOLO training.

This script intentionally does not download data. RDD2022 distribution terms
and mirrors can change, so the user must obtain it from the official source.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.road_damage.dataset import validate_yolo_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default="data/rdd2022")
    args = parser.parse_args()
    report = validate_yolo_dataset(Path(args.root))
    print(report)
    if not report["valid"]:
        print("Dataset validation failed. Fix the reported issues before training.")
        return 1
    print("Dataset validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
