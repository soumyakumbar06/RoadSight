"""CSV and PDF report generation for CV analyses."""

from __future__ import annotations

from io import BytesIO
from typing import Iterable

import cv2
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .cv_engine import AnalysisResult


def candidate_rows(filename: str, result: AnalysisResult) -> list[dict]:
    rows = []
    for item in result.candidates:
        rows.append({"filename": filename, "analysed_at": result.created_at, **item.to_dict()})
    if not rows:
        rows.append({"filename": filename, "analysed_at": result.created_at, "kind": "none", "label": "No candidate regions", "box": [], "area": 0, "area_ratio": 0, "aspect_ratio": 0, "elongation": 0, "solidity": 0, "contrast": 0, "perimeter": 0, "length_px": 0, "width_px": 0, "severity": "None", "severity_score": 0})
    return rows


def csv_bytes(items: Iterable[tuple[str, AnalysisResult]]) -> bytes:
    rows = [row for filename, result in items for row in candidate_rows(filename, result)]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def pdf_bytes(filename: str, result: AnalysisResult, inspection_details: dict | None = None) -> bytes:
    stream = BytesIO()
    document = SimpleDocTemplate(stream, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    story = [Paragraph("Road Damage Inspection Report", styles["Title"]), Paragraph("Classical computer vision candidate analysis", styles["Normal"]), Spacer(1, 12)]
    if inspection_details:
        story.append(Paragraph("Inspection ID: " + str(inspection_details.get("inspection_id", "")) + " | Road: " + str(inspection_details.get("road_name", "")) + " | Location: " + str(inspection_details.get("location", "")), styles["Normal"]))
    summary = result.summary
    table_data = [["Measure", "Value"], ["Image", filename], ["Total candidates", summary["total"]], ["Crack-like", summary["crack_like"]], ["Pothole-like", summary["pothole_like"]], ["High severity", summary["high"]], ["Medium severity", summary["medium"]], ["Low severity", summary["low"]]]
    table = Table(table_data, colWidths=[170, 300])
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story += [table, Spacer(1, 14)]
    for title, array in [("Annotated candidates", result.annotated), ("Damage heatmap", result.damage_heatmap), ("Crack segmentation", result.crack_mask), ("Pothole segmentation", result.pothole_mask)]:
        ok, encoded = cv2.imencode(".jpg", array)
        if ok:
            story.append(Paragraph(title, styles["Heading3"]))
            image = Image(BytesIO(encoded.tobytes()))
            image._restrictSize(520, 260)
            story += [image, Spacer(1, 8)]
    story.append(Paragraph("Methodology and limitations: grayscale conversion, median/Gaussian denoising, CLAHE enhancement, Canny/adaptive threshold segmentation, morphology, connected contours and shape heuristics. Regions are suspicious candidates, not verified damage classifications or measured model accuracy.", styles["BodyText"]))
    document.build(story)
    return stream.getvalue()

