"""Frame-sampled video analysis using the same CV engine as image analysis."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2

from .cv_engine import AnalysisResult, analyze_image


def process_video(source: str | bytes, interval: int = 10, max_frames: int = 300) -> tuple[bytes, list[dict]]:
    """Return an annotated MP4 and one summary row per sampled frame."""
    if isinstance(source, bytes):
        with NamedTemporaryFile(suffix=".mp4", delete=False) as handle:
            handle.write(source)
            input_path = Path(handle.name)
    else:
        input_path = Path(source)
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise ValueError("The uploaded video could not be opened by OpenCV.")
    fps = capture.get(cv2.CAP_PROP_FPS) or 10.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        capture.release()
        raise ValueError("The video has no readable frames.")
    with NamedTemporaryFile(suffix=".mp4", delete=False) as output_handle:
        output_path = Path(output_handle.name)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    summaries: list[dict] = []
    frame_index = 0
    sampled = 0
    while frame_index < max_frames * max(1, interval):
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index % max(1, interval) == 0:
            result: AnalysisResult = analyze_image(frame, {"max_side": max(width, height)})
            annotated = cv2.resize(result.annotated, (width, height), interpolation=cv2.INTER_AREA) if result.annotated.shape[:2] != (height, width) else result.annotated
            summaries.append({"frame": frame_index, **result.summary})
            sampled += 1
        else:
            annotated = frame
        writer.write(annotated)
        frame_index += 1
        if sampled >= max_frames:
            break
    capture.release()
    writer.release()
    data = output_path.read_bytes()
    output_path.unlink(missing_ok=True)
    if isinstance(source, bytes):
        input_path.unlink(missing_ok=True)
    return data, summaries

