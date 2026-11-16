"""End-to-end test enabled only when real project artifacts are available."""

from pathlib import Path

import pytest

from src.road_damage.inference import load_model, predict
from src.road_damage.preprocessing import load_image


ROOT = Path(__file__).parents[1]
CHECKPOINT = ROOT / "models" / "best.pt"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
REAL_IMAGE = next((path for path in (ROOT / "data").rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS), None) if (ROOT / "data").exists() else None


@pytest.mark.skipif(not CHECKPOINT.exists() or REAL_IMAGE is None, reason="Requires a trained models/best.pt and a real dataset image")
def test_real_checkpoint_inference_on_real_image():
    model = load_model(CHECKPOINT)
    detections = predict(model, load_image(REAL_IMAGE), confidence=0.25)
    assert isinstance(detections, list)
    for detection in detections:
        assert detection["class_name"] in {"D00", "D10", "D20", "D40"}
        assert len(detection["box"]) == 4
        assert 0 <= detection["confidence"] <= 1
