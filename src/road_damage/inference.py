"""Ultralytics model loading and inference with clear missing-model behavior."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import CLASS_NAMES


class ModelUnavailableError(RuntimeError):
    """Raised when inference is requested without a usable trained checkpoint."""


def load_model(weights: str | Path):
    """Load a trained Ultralytics checkpoint lazily."""
    weight_path = Path(weights)
    if not weight_path.exists():
        raise ModelUnavailableError(f"Model checkpoint not found: {weight_path}")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ModelUnavailableError("Ultralytics is not installed. Install requirements.txt first.") from exc
    return YOLO(str(weight_path))


def predict(model: Any, image, confidence: float = 0.25, iou: float = 0.45, device: str | None = None) -> list[dict]:
    """Run inference and normalize results into serializable dictionaries."""
    results = model.predict(source=image, conf=confidence, iou=iou, device=device, verbose=False)
    detections: list[dict] = []
    for result in results:
        names = getattr(result, "names", CLASS_NAMES)
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            continue
        for box, cls, conf in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist()):
            class_id = int(cls)
            class_name = names.get(class_id, CLASS_NAMES.get(class_id, f"class_{class_id}"))
            detections.append({"box": [float(value) for value in box], "class_id": class_id, "class_name": class_name, "confidence": float(conf)})
    return detections
