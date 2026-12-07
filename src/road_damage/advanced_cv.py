"""Advanced, transparent computer-vision techniques for road inspection.

Every function works on local image arrays and returns both measurements and
visual evidence. None of the outputs are trained-model confidence scores.
All lengths and widths are pixel estimates unless a camera calibration is
provided by the user.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.morphology import skeletonize

from .cv_engine import CandidateRegion, AnalysisResult, analyze_image, draw_candidates
from .preprocessing import InvalidImageError, load_image, resize_for_preview


def _as_binary(mask: np.ndarray) -> np.ndarray:
    if not isinstance(mask, np.ndarray) or mask.ndim != 2:
        raise InvalidImageError("A single-channel segmentation mask is required.")
    return (mask > 0).astype(np.uint8)


def _as_color_image(source: str | bytes | np.ndarray) -> np.ndarray:
    if isinstance(source, np.ndarray):
        image = source.copy()
        if image.ndim != 3 or image.shape[2] != 3:
            raise InvalidImageError("Expected a three-channel color image.")
        return image
    return load_image(source)


def skeletonize_cracks(mask: np.ndarray, original: np.ndarray | None = None) -> dict[str, Any]:
    """Skeletonize a crack mask and estimate length, width, endpoints and branches."""
    binary = _as_binary(mask)
    skeleton = skeletonize(binary).astype(np.uint8)
    distance = cv2.distanceTransform((binary * 255).astype(np.uint8), cv2.DIST_L2, 5)
    widths = distance[skeleton > 0] * 2.0
    neighbour_count = cv2.filter2D(skeleton, cv2.CV_16S, np.ones((3, 3), np.uint8)) - skeleton
    endpoints_mask = (skeleton == 1) & (neighbour_count == 1)
    branches_mask = (skeleton == 1) & (neighbour_count >= 3)
    if original is None:
        visualization = cv2.cvtColor((binary * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    else:
        if original.ndim != 3 or original.shape[:2] != binary.shape:
            raise InvalidImageError("Original image and crack mask must have matching dimensions.")
        visualization = original.copy()
    visualization[skeleton > 0] = (0, 0, 255)
    visualization[endpoints_mask] = (0, 255, 0)
    visualization[branches_mask] = (255, 0, 255)
    return {
        "mask": (binary * 255).astype(np.uint8),
        "skeleton": (skeleton * 255).astype(np.uint8),
        "visualization": visualization,
        "length_px": int(np.count_nonzero(skeleton)),
        "average_width_px": round(float(widths.mean()) if widths.size else 0.0, 2),
        "maximum_width_px": round(float(widths.max()) if widths.size else 0.0, 2),
        "endpoints": int(np.count_nonzero(endpoints_mask)),
        "branching_points": int(np.count_nonzero(branches_mask)),
        "note": "Length and width are pixel estimates. Convert to physical units only with camera scale/calibration.",
    }


def _roi_bounds(image: np.ndarray, roi: tuple[int, int, int, int] | None) -> tuple[int, int, int, int]:
    height, width = image.shape[:2]
    if roi is None:
        return 0, 0, width, height
    x, y, w, h = [int(value) for value in roi]
    x, y = max(0, min(x, width - 1)), max(0, min(y, height - 1))
    return x, y, max(1, min(w, width - x)), max(1, min(h, height - y))


def _texture_features(gray: np.ndarray, levels: int = 32) -> dict[str, float]:
    quantized = np.clip((gray.astype(np.float32) / 256.0 * levels).astype(np.uint8), 0, levels - 1)
    glcm = graycomatrix(quantized, distances=[1], angles=[0, np.pi / 4, np.pi / 2], levels=levels, symmetric=True, normed=True)
    return {name: round(float(np.mean(graycoprops(glcm, name))), 5) for name in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")}


def texture_analysis(source: str | bytes | np.ndarray, roi: tuple[int, int, int, int] | None = None, radius: int = 1, points: int = 8, levels: int = 32) -> dict[str, Any]:
    """Compute LBP and GLCM features for an ROI and its surrounding road texture."""
    image = _as_color_image(source)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    x, y, w, h = _roi_bounds(gray, roi)
    region = gray[y : y + h, x : x + w]
    lbp = local_binary_pattern(region, points, radius, method="uniform")
    bins = points + 2
    histogram, _ = np.histogram(lbp, bins=np.arange(0, bins + 1), range=(0, bins), density=True)
    visual = np.uint8(np.clip(lbp / max(bins - 1, 1) * 255, 0, 255))
    ring_mask = np.zeros(gray.shape, dtype=np.uint8)
    ring_mask[max(0, y - h // 2) : min(gray.shape[0], y + h + h // 2), max(0, x - w // 2) : min(gray.shape[1], x + w + w // 2)] = 1
    ring_mask[y : y + h, x : x + w] = 0
    surrounding = gray[ring_mask.astype(bool)]
    surrounding_image = surrounding.reshape(1, -1) if surrounding.size >= 2 else region
    region_features = _texture_features(region, levels)
    surrounding_features = _texture_features(surrounding_image, levels)
    difference = {key: round(region_features[key] - surrounding_features[key], 5) for key in region_features}
    return {
        "roi": (x, y, w, h),
        "gray": gray,
        "lbp_visualization": visual,
        "lbp_histogram": [round(float(value), 6) for value in histogram],
        "glcm": region_features,
        "surrounding_glcm": surrounding_features,
        "texture_difference": difference,
        "note": "Texture differences support suspicious-region review; texture alone does not prove road damage.",
    }


def _box_iou(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = first
    a1, b1, a2, b2 = second
    intersection = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - intersection
    return intersection / union if union else 0.0


def multi_scale_analysis(source: str | bytes | np.ndarray, scales: int = 3, settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Analyze image pyramids and map all boxes back to original coordinates."""
    image = _as_color_image(source)
    image = resize_for_preview(image, int((settings or {}).get("max_side", 1600)))
    scales = max(1, min(int(scales), 5))
    records: list[dict[str, Any]] = []
    combined: list[CandidateRegion] = []
    for index in range(scales):
        factor = 1.0 / (2**index)
        scaled = image if index == 0 else cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        result = analyze_image(scaled, settings)
        mapped: list[CandidateRegion] = []
        for candidate in result.candidates:
            x1, y1, x2, y2 = candidate.box
            box = tuple(int(round(value / factor)) for value in (x1, y1, x2, y2))
            mapped_item = replace(candidate, box=box, area=int(candidate.area / max(factor * factor, 1e-6)), length_px=round(candidate.length_px / factor, 1), width_px=round(candidate.width_px / factor, 1), perimeter=round(candidate.perimeter / factor, 1))
            mapped.append(mapped_item)
            if not any(item.kind == mapped_item.kind and _box_iou(item.box, mapped_item.box) > 0.5 for item in combined):
                combined.append(mapped_item)
            elif any(item.kind == mapped_item.kind and _box_iou(item.box, mapped_item.box) > 0.5 and item.severity_score < mapped_item.severity_score for item in combined):
                combined = [mapped_item if item.kind == mapped_item.kind and _box_iou(item.box, mapped_item.box) > 0.5 else item for item in combined]
        records.append({"index": index, "factor": factor, "image": scaled, "annotated": result.annotated, "candidates": mapped, "count": len(mapped)})
    return {"original": image, "scales": records, "combined_candidates": combined, "combined_visualization": draw_candidates(image, combined), "count_by_scale": [record["count"] for record in records]}


def color_space_analysis(source: str | bytes | np.ndarray, color_space: str = "HSV", channel: str = "Value", threshold: int | None = None) -> dict[str, Any]:
    """Inspect RGB/HSV/LAB channels and produce a transparent threshold mask."""
    image = _as_color_image(source)
    spaces = {
        "RGB": (cv2.cvtColor(image, cv2.COLOR_BGR2RGB), ["Red", "Green", "Blue"]),
        "HSV": (cv2.cvtColor(image, cv2.COLOR_BGR2HSV), ["Hue", "Saturation", "Value"]),
        "LAB": (cv2.cvtColor(image, cv2.COLOR_BGR2LAB), ["Lightness", "A", "B"]),
    }
    selected_space = color_space.upper()
    if selected_space not in spaces:
        raise ValueError("color_space must be RGB, HSV or LAB")
    converted, names = spaces[selected_space]
    channels = {name: converted[:, :, index] for index, name in enumerate(names)}
    selected_channel = channel if channel in channels else names[0]
    selected = channels[selected_channel]
    if threshold is None:
        threshold, mask = cv2.threshold(selected, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(selected, int(threshold), 255, cv2.THRESH_BINARY)
    return {"space": selected_space, "channel": selected_channel, "channels": channels, "selected": selected, "mask": mask, "threshold": int(threshold), "note": "Color-space differences reveal intensity or chromatic variation; they do not by themselves identify damage."}


def morphological_refinement(mask: np.ndarray, operation: str = "Closing", kernel_size: int = 3, iterations: int = 1) -> dict[str, Any]:
    """Apply one configurable morphology operation and return before/after masks."""
    binary = (_as_binary(mask) * 255).astype(np.uint8)
    kernel_size = max(1, int(kernel_size))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    operations = {"Erosion": cv2.MORPH_ERODE, "Dilation": cv2.MORPH_DILATE, "Opening": cv2.MORPH_OPEN, "Closing": cv2.MORPH_CLOSE}
    if operation not in operations:
        raise ValueError(f"operation must be one of {sorted(operations)}")
    refined = cv2.morphologyEx(binary, operations[operation], kernel, iterations=max(1, int(iterations)))
    return {"before": binary, "after": refined, "operation": operation, "kernel_size": kernel_size, "iterations": max(1, int(iterations)), "before_pixels": int(np.count_nonzero(binary)), "after_pixels": int(np.count_nonzero(refined))}


def run_advanced_analysis(source: str | bytes | np.ndarray, base_result: AnalysisResult | None = None, scales: int = 3, color_space: str = "HSV", color_channel: str = "Value", morphology_operation: str = "Closing", morphology_kernel: int = 3, roi: tuple[int, int, int, int] | None = None) -> dict[str, Any]:
    """Run all five techniques and return one combined, inspectable result."""
    image = _as_color_image(source)
    base = base_result or analyze_image(image)
    skeleton = skeletonize_cracks(base.crack_mask, base.original)
    texture = texture_analysis(base.original, roi)
    multiscale = multi_scale_analysis(base.original, scales)
    color = color_space_analysis(base.original, color_space, color_channel)
    morphology = morphological_refinement(base.crack_mask, morphology_operation, morphology_kernel)
    return {
        "skeleton": skeleton,
        "texture": texture,
        "multiscale": multiscale,
        "color": color,
        "morphology": morphology,
        "summary": {
            "candidate_crack_regions": base.summary["crack_like"],
            "suspicious_irregular_regions": base.summary["pothole_like"],
            "crack_length_px": skeleton["length_px"],
            "average_crack_width_px": skeleton["average_width_px"],
            "skeleton_endpoints": skeleton["endpoints"],
            "branching_points": skeleton["branching_points"],
            "lbp_histogram": texture["lbp_histogram"],
            "glcm": texture["glcm"],
            "multi_scale_candidate_counts": multiscale["count_by_scale"],
            "color_space": color["space"],
            "morphology_operation": morphology["operation"],
        },
    }
