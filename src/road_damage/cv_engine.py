"""Classical computer-vision road-surface candidate analysis.

This module deliberately reports *candidate* defects. It does not contain a
trained classifier and therefore must not be presented as a replacement for a
labelled road-damage model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np

from .preprocessing import InvalidImageError, load_image, resize_for_preview


@dataclass
class CandidateRegion:
    kind: str
    label: str
    box: tuple[int, int, int, int]
    area: int
    area_ratio: float
    aspect_ratio: float
    elongation: float
    solidity: float
    contrast: float
    perimeter: float
    length_px: float
    width_px: float
    severity: str
    severity_score: float

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["box"] = list(self.box)
        return value


@dataclass
class AnalysisResult:
    original: np.ndarray
    gray: np.ndarray
    enhanced: np.ndarray
    edges: np.ndarray
    adaptive_threshold: np.ndarray
    morphology: np.ndarray
    crack_mask: np.ndarray
    pothole_mask: np.ndarray
    damage_heatmap: np.ndarray
    annotated: np.ndarray
    candidates: list[CandidateRegion]
    settings: dict[str, Any]
    created_at: str

    @property
    def summary(self) -> dict[str, Any]:
        cracks = [item for item in self.candidates if item.kind == "crack"]
        potholes = [item for item in self.candidates if item.kind == "pothole"]
        return {
            "total": len(self.candidates),
            "crack_like": len(cracks),
            "pothole_like": len(potholes),
            "high": sum(item.severity == "High" for item in self.candidates),
            "medium": sum(item.severity == "Medium" for item in self.candidates),
            "low": sum(item.severity == "Low" for item in self.candidates),
            "candidate_area_px": sum(item.area for item in self.candidates),
            "perimeter_px": round(sum(item.perimeter for item in self.candidates), 1),
        }


def _normalise(value: float, low: float, high: float) -> float:
    if high <= low:
        return 0.0
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


def _severity(area_ratio: float, contrast: float, irregularity: float) -> tuple[str, float]:
    score = 100.0 * (
        0.40 * _normalise(area_ratio, 0.002, 0.10)
        + 0.35 * _normalise(contrast, 8.0, 65.0)
        + 0.25 * np.clip(irregularity, 0.0, 1.0)
    )
    label = "High" if score >= 65 else "Medium" if score >= 35 else "Low"
    return label, round(score, 1)


def _contour_features(contour: np.ndarray, image_shape: tuple[int, int], gray: np.ndarray) -> dict[str, Any] | None:
    area = float(cv2.contourArea(contour))
    height, width = image_shape
    minimum = max(30.0, height * width * 0.00008)
    if area < minimum:
        return None
    x, y, w, h = cv2.boundingRect(contour)
    if w < 5 or h < 5:
        return None
    perimeter = max(float(cv2.arcLength(contour, True)), 1.0)
    hull_area = max(float(cv2.contourArea(cv2.convexHull(contour))), 1.0)
    moments = cv2.moments(contour)
    if moments["m00"]:
        mu20 = moments["mu20"] / moments["m00"]
        mu02 = moments["mu02"] / moments["m00"]
        mu11 = moments["mu11"] / moments["m00"]
        covariance = np.array([[mu20, mu11], [mu11, mu02]], dtype=np.float64)
        eigenvalues = np.linalg.eigvalsh(covariance)
        elongation = float(np.sqrt(max(eigenvalues[-1], 1e-6) / max(eigenvalues[0], 1e-6)))
    else:
        elongation = max(w, h) / max(min(w, h), 1)
    region = gray[y : y + h, x : x + w]
    contrast = float(np.std(region)) if region.size else 0.0
    solidity = min(1.0, area / hull_area)
    return {
        "box": (x, y, x + w, y + h),
        "area": int(area),
        "area_ratio": area / (width * height),
        "aspect_ratio": max(w, h) / max(min(w, h), 1),
        "elongation": elongation,
        "solidity": solidity,
        "contrast": contrast,
        "perimeter": perimeter,
        "circularity": float(4.0 * np.pi * area / (perimeter * perimeter)),
    }


def _overlap(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return intersection / union if union else 0.0


def _make_candidate(kind: str, features: dict[str, Any]) -> CandidateRegion:
    irregularity = 1.0 - features["solidity"]
    if kind == "crack":
        irregularity = max(irregularity, _normalise(features["elongation"], 2.0, 12.0))
        label = "Crack-like candidate"
    else:
        irregularity = max(irregularity, 1.0 - features["circularity"])
        label = "Pothole-like candidate"
    severity, score = _severity(features["area_ratio"], features["contrast"], irregularity)
    length_px = max(features["box"][2] - features["box"][0], features["box"][3] - features["box"][1])
    width_px = features["area"] / max(length_px, 1)
    return CandidateRegion(
        kind=kind,
        label=label,
        box=features["box"],
        area=features["area"],
        area_ratio=round(features["area_ratio"], 5),
        aspect_ratio=round(features["aspect_ratio"], 2),
        elongation=round(features["elongation"], 2),
        solidity=round(features["solidity"], 3),
        contrast=round(features["contrast"], 2),
        perimeter=round(features["perimeter"], 1),
        length_px=round(float(length_px), 1),
        width_px=round(float(width_px), 1),
        severity=severity,
        severity_score=score,
    )


def draw_candidates(image: np.ndarray, candidates: list[CandidateRegion]) -> np.ndarray:
    """Draw candidate boxes, labels and severity without mutating ``image``."""
    output = image.copy()
    colors = {"crack": (30, 180, 220), "pothole": (60, 100, 230)}
    for item in candidates:
        x1, y1, x2, y2 = item.box
        color = colors[item.kind]
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        label = f"{item.label} | {item.severity} ({item.severity_score:.0f})"
        top = max(22, y1)
        cv2.rectangle(output, (x1, top - 22), (x1 + max(170, len(label) * 8), top), color, -1)
        cv2.putText(output, label, (x1 + 4, top - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return output


def build_heatmap(crack_mask: np.ndarray, pothole_mask: np.ndarray) -> np.ndarray:
    """Create a visual evidence heatmap from the two binary candidate masks."""
    crack_strength = cv2.GaussianBlur(crack_mask, (0, 0), 7)
    pothole_strength = cv2.GaussianBlur(pothole_mask, (0, 0), 11)
    combined = cv2.addWeighted(crack_strength, 0.55, pothole_strength, 0.75, 0)
    combined = cv2.normalize(combined, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(combined, cv2.COLORMAP_TURBO)


def analyze_image(source: str | bytes | np.ndarray, settings: dict[str, Any] | None = None) -> AnalysisResult:
    """Run preprocessing, segmentation and transparent heuristic analysis."""
    settings = {
        "max_side": 1600,
        "canny_low": 45,
        "canny_high": 140,
        "adaptive_block": 31,
        "adaptive_c": 7,
        "min_crack_area": 30,
        "min_pothole_area_ratio": 0.002,
        **(settings or {}),
    }
    if isinstance(source, np.ndarray):
        image = source.copy()
        if image.ndim != 3 or image.shape[2] != 3:
            raise InvalidImageError("Expected a BGR color image.")
    else:
        image = load_image(source)
    image = resize_for_preview(image, int(settings["max_side"]))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.medianBlur(gray, 3)
    denoised = cv2.GaussianBlur(denoised, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    edges = cv2.Canny(enhanced, int(settings["canny_low"]), int(settings["canny_high"]))
    block = int(settings["adaptive_block"])
    block = block if block % 2 == 1 else block + 1
    adaptive = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, int(settings["adaptive_c"]))

    crack_mask = cv2.bitwise_or(edges, adaptive)
    crack_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    crack_mask = cv2.morphologyEx(crack_mask, cv2.MORPH_CLOSE, crack_kernel, iterations=1)
    crack_mask = cv2.morphologyEx(crack_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)

    blackhat_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    blackhat = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, blackhat_kernel)
    _, pothole_mask = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    pothole_mask = cv2.morphologyEx(pothole_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
    pothole_mask = cv2.morphologyEx(pothole_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)

    candidates: list[CandidateRegion] = []
    contours, _ = cv2.findContours(crack_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        features = _contour_features(contour, gray.shape, enhanced)
        if features and features["elongation"] >= 2.0 and features["aspect_ratio"] >= 1.5 and features["area"] >= int(settings["min_crack_area"]):
            candidates.append(_make_candidate("crack", features))
    contours, _ = cv2.findContours(pothole_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        features = _contour_features(contour, gray.shape, enhanced)
        if features and features["area_ratio"] >= float(settings["min_pothole_area_ratio"]) and features["aspect_ratio"] <= 8.0:
            candidate = _make_candidate("pothole", features)
            if not any(_overlap(candidate.box, existing.box) > 0.65 for existing in candidates):
                candidates.append(candidate)
    candidates.sort(key=lambda item: (item.kind, -item.severity_score))
    annotated = draw_candidates(image, candidates)
    heatmap = build_heatmap(crack_mask, pothole_mask)
    return AnalysisResult(
        original=image,
        gray=gray,
        enhanced=enhanced,
        edges=edges,
        adaptive_threshold=adaptive,
        morphology=crack_mask,
        crack_mask=crack_mask,
        pothole_mask=pothole_mask,
        damage_heatmap=heatmap,
        annotated=annotated,
        candidates=candidates,
        settings=settings,
        created_at=datetime.now(timezone.utc).isoformat(),
    )

