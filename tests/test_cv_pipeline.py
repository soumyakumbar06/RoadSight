from pathlib import Path

import cv2
import numpy as np

from src.road_damage.cv_engine import analyze_image
from src.road_damage.comparison import compare_images
from src.road_damage.history import delete_analysis, list_analyses, list_maintenance, save_analysis, save_maintenance
from src.road_damage.preprocessing import InvalidImageError, load_image
from src.road_damage.reporting import csv_bytes, pdf_bytes
from src.road_damage.video import process_video


def road_fixture() -> np.ndarray:
    image = np.full((240, 320, 3), 125, dtype=np.uint8)
    cv2.line(image, (30, 40), (285, 160), (25, 25, 25), 5)
    cv2.ellipse(image, (220, 190), (45, 24), 20, 0, 360, (30, 30, 30), -1)
    return image


def test_pipeline_returns_all_visual_stages_and_measurements():
    result = analyze_image(road_fixture())
    assert result.original.shape == (240, 320, 3)
    assert result.gray.shape == (240, 320)
    assert result.enhanced.shape == (240, 320)
    assert result.edges.shape == (240, 320)
    assert result.annotated.shape == result.original.shape
    assert isinstance(result.summary["total"], int)
    assert all(item.severity in {"Low", "Medium", "High"} for item in result.candidates)


def test_empty_detection_is_safe():
    result = analyze_image(np.full((100, 100, 3), 128, dtype=np.uint8), {"min_crack_area": 5000, "min_pothole_area_ratio": 0.5})
    assert result.candidates == []
    assert result.summary["total"] == 0


def test_invalid_image_is_rejected():
    try:
        load_image(b"not an image")
    except InvalidImageError:
        pass
    else:
        raise AssertionError("invalid bytes should raise InvalidImageError")


def test_reports_and_history(tmp_path: Path):
    result = analyze_image(road_fixture())
    csv = csv_bytes([("fixture.jpg", result)])
    pdf = pdf_bytes("fixture.jpg", result)
    assert b"filename" in csv
    assert pdf.startswith(b"%PDF")
    db = tmp_path / "history.db"
    inspection_id = save_analysis(db, "fixture.jpg", result.created_at, result.summary, "Test Road", "Test City", "dry")
    rows = list_analyses(db)
    assert len(rows) == 1
    assert rows[0]["inspection_id"] == inspection_id
    assert rows[0]["road_name"] == "Test Road"
    save_maintenance(db, inspection_id, "In Progress", "Patch scheduled", "2026-11-16")
    assert list_maintenance(db, inspection_id)[0]["status"] == "In Progress"
    delete_analysis(db, rows[0]["id"])
    assert list_analyses(db) == []


def test_comparison_reports_change_metrics():
    before = road_fixture()
    after = before.copy()
    cv2.circle(after, (80, 180), 20, (10, 10, 10), -1)
    comparison = compare_images(before, after)
    assert comparison.difference.shape == comparison.before.gray.shape
    assert "area_delta_px" in comparison.changes
    assert "not perspective-registered" in comparison.alignment_note


def test_video_sampling_generates_output():
    frame = road_fixture()
    path = Path(__file__).parent / "_test_video.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (frame.shape[1], frame.shape[0]))
    for _ in range(3):
        writer.write(frame)
    writer.release()
    try:
        output, summaries = process_video(str(path), interval=1, max_frames=3)
        assert output.startswith(b"\x00\x00\x00") or len(output) > 100
        assert len(summaries) == 3
    finally:
        path.unlink(missing_ok=True)
