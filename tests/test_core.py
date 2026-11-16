from pathlib import Path

import cv2
import numpy as np
import pytest

from src.road_damage.annotations import clamp_box, to_yolo_line
from src.road_damage.dataset import label_path_for_image, split_image_paths, validate_yolo_dataset
from src.road_damage.preprocessing import InvalidImageError, load_image
from src.road_damage.inference import ModelClassMismatchError, ModelUnavailableError, load_model, predict, validate_model_classes
from src.road_damage.visualization import draw_detections, summarize_detections


def test_load_image_rejects_invalid_bytes():
    with pytest.raises(InvalidImageError):
        load_image(b"not-an-image")


def test_annotation_conversion():
    assert clamp_box(-1, 2, 50, 80, 100, 100) == (0.0, 2.0, 50.0, 80.0)
    assert to_yolo_line(3, (0, 0, 100, 50), 100, 100) == "3 0.500000 0.250000 1.000000 0.500000"


def test_empty_detection_visualization():
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    assert draw_detections(image, []).shape == image.shape
    assert summarize_detections([])["total"] == 0


def test_checkpoint_class_validation():
    class GoodModel:
        names = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}

    class BadModel:
        names = {0: "person"}

    validate_model_classes(GoodModel())
    with pytest.raises(ModelClassMismatchError):
        validate_model_classes(BadModel())


def test_missing_checkpoint_is_explicit():
    with pytest.raises(ModelUnavailableError, match="Model checkpoint not found"):
        load_model("models/does-not-exist.pt")


def test_inference_returns_boxes_and_supports_no_detections():
    class EmptyBoxes:
        xyxy = []
        cls = []
        conf = []

    class Result:
        names = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}
        boxes = EmptyBoxes()

    class Model:
        names = Result.names

        def predict(self, **kwargs):
            return [Result()]

    assert predict(Model(), np.zeros((20, 20, 3), dtype=np.uint8)) == []


def test_split_is_deterministic_and_disjoint(tmp_path: Path):
    paths = [tmp_path / f"{i}.jpg" for i in range(20)]
    first = split_image_paths(paths, 0.7, 0.15)
    second = split_image_paths(paths, 0.7, 0.15)
    assert first == second
    assert not set(first["train"]) & set(first["val"])
    assert not set(first["train"]) & set(first["test"])


def test_dataset_validation(tmp_path: Path):
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    (tmp_path / "images" / "train").mkdir(parents=True)
    (tmp_path / "labels" / "train").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "images" / "train" / "road.jpg"), image)
    (tmp_path / "labels" / "train" / "road.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    assert label_path_for_image(tmp_path / "images" / "train" / "road.jpg", tmp_path) == tmp_path / "labels" / "train" / "road.txt"
    report = validate_yolo_dataset(tmp_path)
    assert report["valid"]
    assert report["objects"] == 1
