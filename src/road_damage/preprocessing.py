"""Safe image loading and model-input preprocessing helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class InvalidImageError(ValueError):
    """Raised when an image cannot be decoded or has an invalid shape."""


def load_image(source: str | Path | bytes) -> np.ndarray:
    """Load an image as a BGR OpenCV array, rejecting corrupt inputs."""
    if isinstance(source, (str, Path)):
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    else:
        encoded = np.frombuffer(source, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None or image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
        raise InvalidImageError("The uploaded file is not a valid color image.")
    return image


def resize_for_preview(image: np.ndarray, max_side: int = 1600) -> np.ndarray:
    """Resize only when needed, preserving aspect ratio and image detail."""
    if max_side <= 0:
        raise ValueError("max_side must be positive")
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale == 1.0:
        return image.copy()
    return cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR image to RGB for Streamlit/PIL display."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise InvalidImageError("Expected an image with three color channels.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
