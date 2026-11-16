"""Dataset validation and leakage-safe split helpers."""

from __future__ import annotations

from pathlib import Path
import random

from .config import CLASS_NAMES


def label_path_for_image(image_path: Path, root: Path) -> Path:
    """Resolve labels for both flat and standard YOLO images/labels layouts."""
    relative = image_path.relative_to(root)
    parts = list(relative.parts)
    if "images" in parts:
        parts[parts.index("images")] = "labels"
        return root.joinpath(*parts).with_suffix(".txt")
    return image_path.with_suffix(".txt")


def validate_yolo_dataset(root: str | Path) -> dict:
    """Validate image/label pairing and label ranges without fabricating data."""
    root_path = Path(root)
    issues: list[str] = []
    image_paths = sorted(p for p in root_path.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    labels = 0
    objects = 0
    for image_path in image_paths:
        label_path = label_path_for_image(image_path, root_path)
        if not label_path.exists():
            issues.append(f"Missing label: {label_path}")
            continue
        labels += 1
        for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                issues.append(f"Invalid label columns: {label_path}:{line_number}")
                continue
            try:
                class_id, *values = [float(value) for value in parts]
            except ValueError:
                issues.append(f"Non-numeric label: {label_path}:{line_number}")
                continue
            if int(class_id) != class_id or int(class_id) not in CLASS_NAMES or not all(0 <= value <= 1 for value in values):
                issues.append(f"Out-of-range label: {label_path}:{line_number}")
                continue
            objects += 1
    return {"images": len(image_paths), "labels": labels, "objects": objects, "issues": issues, "valid": not issues and bool(image_paths)}


def split_image_paths(image_paths: list[Path], train_fraction: float, val_fraction: float, seed: int = 42) -> dict[str, list[Path]]:
    """Split unique image paths deterministically; test receives the remainder."""
    if not 0 < train_fraction < 1 or not 0 < val_fraction < 1 or train_fraction + val_fraction >= 1:
        raise ValueError("train_fraction and val_fraction must be positive and leave a test split")
    paths = list(dict.fromkeys(image_paths))
    random.Random(seed).shuffle(paths)
    train_end = int(len(paths) * train_fraction)
    val_end = train_end + int(len(paths) * val_fraction)
    return {"train": paths[:train_end], "val": paths[train_end:val_end], "test": paths[val_end:]}
