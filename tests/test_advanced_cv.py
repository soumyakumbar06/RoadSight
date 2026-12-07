import cv2
import numpy as np
import pytest

from src.road_damage.advanced_cv import color_space_analysis, morphological_refinement, multi_scale_analysis, run_advanced_analysis, skeletonize_cracks, texture_analysis
from src.road_damage.preprocessing import InvalidImageError


def road_image(height=180, width=260):
    image = np.full((height, width, 3), 120, dtype=np.uint8)
    cv2.line(image, (12, 20), (width - 20, height - 45), (20, 20, 20), 3)
    cv2.rectangle(image, (width // 2, height // 2), (width - 20, height - 15), (30, 30, 30), -1)
    return image


def test_skeleton_length_width_endpoints_and_branches():
    mask = np.zeros((80, 100), dtype=np.uint8)
    cv2.line(mask, (10, 40), (90, 40), 255, 5)
    cv2.line(mask, (50, 40), (50, 70), 255, 5)
    result = skeletonize_cracks(mask, road_image(80, 100))
    assert result["length_px"] > 0
    assert result["average_width_px"] > 0
    assert result["maximum_width_px"] >= result["average_width_px"]
    assert result["endpoints"] >= 2
    assert result["branching_points"] >= 1
    assert result["visualization"].shape == (80, 100, 3)


def test_skeleton_empty_mask_is_valid():
    result = skeletonize_cracks(np.zeros((20, 30), dtype=np.uint8))
    assert result["length_px"] == 0
    assert result["average_width_px"] == 0
    assert result["endpoints"] == 0


def test_texture_lbp_glcm_and_roi_comparison():
    result = texture_analysis(road_image(), roi=(20, 20, 80, 80), radius=1, points=8)
    assert len(result["lbp_histogram"]) == 10
    assert set(result["glcm"]) == {"contrast", "dissimilarity", "homogeneity", "energy", "correlation"}
    assert set(result["texture_difference"]) == set(result["glcm"])
    assert result["lbp_visualization"].ndim == 2


def test_multiscale_maps_candidates_to_original_dimensions():
    image = road_image(240, 320)
    result = multi_scale_analysis(image, scales=3)
    assert len(result["scales"]) == 3
    assert result["combined_visualization"].shape == image.shape
    for item in result["combined_candidates"]:
        x1, y1, x2, y2 = item.box
        assert 0 <= x1 <= x2 <= image.shape[1]
        assert 0 <= y1 <= y2 <= image.shape[0]


def test_color_spaces_and_threshold_masks():
    image = road_image()
    for space, channel in [("RGB", "Red"), ("HSV", "Value"), ("LAB", "Lightness")]:
        result = color_space_analysis(image, space, channel)
        assert len(result["channels"]) == 3
        assert result["selected"].shape == image.shape[:2]
        assert result["mask"].dtype == np.uint8
    with pytest.raises(ValueError):
        color_space_analysis(image, "XYZ", "Value")


def test_morphology_operations_and_kernel_sizes():
    mask = np.zeros((50, 50), dtype=np.uint8)
    mask[20:30, 20:30] = 255
    mask[2, 2] = 255
    for operation in ["Erosion", "Dilation", "Opening", "Closing"]:
        result = morphological_refinement(mask, operation, kernel_size=3, iterations=1)
        assert result["before"].shape == mask.shape
        assert result["after"].dtype == np.uint8
    with pytest.raises(ValueError):
        morphological_refinement(mask, "Invalid")


def test_combined_advanced_summary_and_invalid_image():
    result = run_advanced_analysis(road_image(), scales=2)
    assert result["summary"]["crack_length_px"] >= 0
    assert len(result["summary"]["multi_scale_candidate_counts"]) == 2
    with pytest.raises(InvalidImageError):
        run_advanced_analysis(b"invalid")
