"""End-to-end smoke test for the local, model-free analysis pipeline."""

import cv2
import numpy as np

from src.road_damage.cv_engine import analyze_image


def test_end_to_end_local_image_analysis():
    image = np.full((180, 260, 3), 120, dtype=np.uint8)
    cv2.line(image, (20, 30), (230, 145), (20, 20, 20), 4)
    result = analyze_image(image)
    assert result.annotated.shape == image.shape
    assert isinstance(result.candidates, list)
    assert set(result.summary) >= {"total", "crack_like", "pothole_like"}
