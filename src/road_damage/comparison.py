"""Side-by-side road-condition comparison using image-derived evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .cv_engine import AnalysisResult, analyze_image
from .preprocessing import InvalidImageError, load_image, resize_for_preview


@dataclass
class ComparisonResult:
    before: AnalysisResult
    after: AnalysisResult
    difference: np.ndarray
    alignment_note: str
    changes: dict[str, Any]


def compare_images(before_source: str | bytes | np.ndarray, after_source: str | bytes | np.ndarray, settings: dict[str, Any] | None = None) -> ComparisonResult:
    """Compare two images after aspect-preserving resize; no geometric registration is assumed."""
    before = analyze_image(before_source, settings)
    after_image = after_source if isinstance(after_source, np.ndarray) else load_image(after_source)
    after_image = resize_for_preview(after_image, int((settings or {}).get("max_side", 1600)))
    after_image = cv2.resize(after_image, (before.original.shape[1], before.original.shape[0]), interpolation=cv2.INTER_AREA)
    after = analyze_image(after_image, settings)
    difference = cv2.absdiff(before.enhanced, after.enhanced)
    difference = cv2.normalize(difference, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    changes = {
        "candidate_delta": after.summary["total"] - before.summary["total"],
        "area_delta_px": after.summary["candidate_area_px"] - before.summary["candidate_area_px"],
        "perimeter_delta_px": round(after.summary["perimeter_px"] - before.summary["perimeter_px"], 1),
        "crack_delta": after.summary["crack_like"] - before.summary["crack_like"],
        "pothole_delta": after.summary["pothole_like"] - before.summary["pothole_like"],
    }
    return ComparisonResult(before, after, difference, "Images were resized to a common canvas but not perspective-registered. Lighting, camera angle, crop and seasonal changes can imitate deterioration or improvement.", changes)
