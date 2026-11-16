"""Drawing and serialization helpers for detections."""

from __future__ import annotations

import cv2
import numpy as np

from .config import CLASS_DESCRIPTIONS, CLASS_NAMES


def draw_detections(image: np.ndarray, detections: list[dict]) -> np.ndarray:
    """Draw detections without mutating the input image."""
    output = image.copy()
    for detection in detections:
        x1, y1, x2, y2 = [int(round(value)) for value in detection["box"]]
        class_name = detection["class_name"]
        confidence = float(detection["confidence"])
        color = (44, 180, 100) if class_name != "D40" else (30, 120, 230)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        label = f"{class_name} {confidence:.1%}"
        baseline_y = max(22, y1)
        cv2.rectangle(output, (x1, baseline_y - 22), (x1 + max(100, len(label) * 10), baseline_y), color, -1)
        cv2.putText(output, label, (x1 + 4, baseline_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return output


def summarize_detections(detections: list[dict]) -> dict:
    """Return deterministic counts and confidence summaries for the UI."""
    counts = {name: 0 for name in CLASS_NAMES.values()}
    for detection in detections:
        name = detection.get("class_name")
        if name in counts:
            counts[name] += 1
    return {"total": len(detections), "counts": counts, "descriptions": CLASS_DESCRIPTIONS}
