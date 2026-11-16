"""RDD-style annotation parsing and YOLO conversion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .config import CLASS_NAMES


def clamp_box(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> tuple[float, float, float, float] | None:
    """Clamp a box to image bounds and reject degenerate boxes."""
    x1, x2 = sorted((max(0.0, min(width, x1)), max(0.0, min(width, x2))))
    y1, y2 = sorted((max(0.0, min(height, y1)), max(0.0, min(height, y2))))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def to_yolo_line(class_id: int, box: tuple[float, float, float, float], width: int, height: int) -> str:
    """Convert absolute xyxy coordinates to a normalized YOLO label line."""
    if class_id not in CLASS_NAMES:
        raise ValueError(f"Unsupported class id: {class_id}")
    x1, y1, x2, y2 = box
    cx, cy = ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height)
    bw, bh = ((x2 - x1) / width, (y2 - y1) / height)
    return f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def parse_rdd_json(annotation_path: str | Path, image_width: int, image_height: int) -> list[str]:
    """Parse common RDD JSON formats into YOLO lines.

    RDD releases use a list of records containing `objects`, where each object
    has `classTitle` and `points.exterior`; this parser also accepts a single
    record for convenience.
    """
    with Path(annotation_path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload if isinstance(payload, list) else [payload]
    name_to_id = {name: index for index, name in CLASS_NAMES.items()}
    lines: list[str] = []
    for record in records:
        for item in record.get("objects", record.get("annotations", [])):
            class_name = item.get("classTitle", item.get("category"))
            if class_name not in name_to_id:
                continue
            points = item.get("points", {})
            exterior = points.get("exterior", item.get("bbox"))
            if not exterior or len(exterior) < 2:
                continue
            xs, ys = zip(*exterior)
            box = clamp_box(min(xs), min(ys), max(xs), max(ys), image_width, image_height)
            if box:
                lines.append(to_yolo_line(name_to_id[class_name], box, image_width, image_height))
    return lines


def write_yolo_label(path: str | Path, lines: Iterable[str]) -> None:
    """Write a label file, including an empty file for negative images."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(lines)
    output.write_text(content + ("\n" if content else ""), encoding="utf-8")
