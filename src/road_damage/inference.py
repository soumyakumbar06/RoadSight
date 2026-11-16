"""Ultralytics model loading and inference with clear missing-model behavior."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import CLASS_NAMES


class ModelUnavailableError(RuntimeError):
    """Raised when inference is requested without a usable trained checkpoint."""


class ModelClassMismatchError(RuntimeError):
    """Raised when a checkpoint is not trained for the four required classes."""


def load_model(weights: str | Path):
    """Load a trained Ultralytics checkpoint lazily."""
    weight_path = Path(weights)
    if not weight_path.exists():
        raise ModelUnavailableError(f"Model checkpoint not found: {weight_path}")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ModelUnavailableError("Ultralytics is not installed. Install requirements.txt first.") from exc
    try:
        model = YOLO(str(weight_path))
    except Exception as exc:
        raise ModelUnavailableError(f"Could not load checkpoint: {weight_path}: {exc}") from exc
    validate_model_classes(model)
    return model


def validate_model_classes(model: Any) -> None:
    """Require exactly the expected RDD2022 class ids and names."""
    names = getattr(model, "names", None)
    if isinstance(names, list):
        names = {index: value for index, value in enumerate(names)}
    if not isinstance(names, dict):
        raise ModelClassMismatchError("Checkpoint does not expose a class-name mapping.")
    normalized = {int(key): str(value).strip() for key, value in names.items()}
    if normalized != CLASS_NAMES:
        raise ModelClassMismatchError(
            f"Checkpoint classes {normalized} do not match required classes {CLASS_NAMES}. "
            "Use a checkpoint fine-tuned on D00, D10, D20 and D40."
        )


def predict(model: Any, image, confidence: float = 0.25, iou: float = 0.45, device: str | None = None) -> list[dict]:
    """Run inference and normalize results into serializable dictionaries."""
    def as_list(value):
        return value.tolist() if hasattr(value, "tolist") else list(value)

    results = model.predict(source=image, conf=confidence, iou=iou, device=device, verbose=False)
    detections: list[dict] = []
    for result in results:
        names = getattr(result, "names", CLASS_NAMES)
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            continue
        for box, cls, conf in zip(as_list(boxes.xyxy), as_list(boxes.cls), as_list(boxes.conf)):
            class_id = int(cls)
            class_name = CLASS_NAMES.get(class_id)
            if class_name is None:
                raise ModelClassMismatchError(f"Inference returned unsupported class id {class_id}.")
            detections.append({"box": [float(value) for value in box], "class_id": class_id, "class_name": class_name, "confidence": float(conf)})
    return detections
