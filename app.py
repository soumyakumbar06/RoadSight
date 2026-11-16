"""Streamlit interface for trained road-damage checkpoints."""

from __future__ import annotations

from pathlib import Path

import cv2
import streamlit as st

from src.road_damage.config import CLASS_DESCRIPTIONS, CLASS_NAMES, load_config
from src.road_damage.inference import ModelClassMismatchError, ModelUnavailableError, load_model, predict
from src.road_damage.preprocessing import InvalidImageError, bgr_to_rgb, load_image, resize_for_preview
from src.road_damage.visualization import draw_detections, summarize_detections

ROOT = Path(__file__).parent
CONFIG = load_config(ROOT / "config.yaml")
DEFAULT_WEIGHTS = ROOT / "models" / "best.pt"

st.set_page_config(page_title="Road Damage Detection", page_icon="🛣️", layout="wide")
st.markdown("""
<style>
.hero { padding: 1.8rem 2rem; border-radius: 18px; background: linear-gradient(120deg,#172b4d,#0f766e); color: white; margin-bottom: 1.2rem; }
.hero h1 { margin: 0; font-size: 2.4rem; }
.metric-card { border: 1px solid #d9e2ec; border-radius: 12px; padding: 0.8rem; background: #fff; }
</style>
<div class="hero"><h1>🛣️ AI-Based Road Damage Detection</h1><p>YOLO-powered inspection for cracks and potholes using trained road-damage data.</p></div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Go to", ["Detect damage", "Model information", "Dataset readiness"], label_visibility="collapsed")
    st.divider()
    st.caption("This application displays only predictions from a loaded trained checkpoint.")

if page == "Detect damage":
    st.subheader("Upload a road image")
    weights = st.text_input("Trained checkpoint path", value="models/best.pt", help="Use a checkpoint fine-tuned on the four RDD2022 classes.")
    confidence = st.slider("Confidence threshold", 0.05, 0.95, float(CONFIG["model"]["confidence_threshold"]), 0.05)
    uploaded = st.file_uploader("Choose JPG, JPEG, PNG or BMP", type=["jpg", "jpeg", "png", "bmp"])
    detect = st.button("Detect Damage", type="primary", disabled=uploaded is None, use_container_width=True)
    if uploaded:
        try:
            image = resize_for_preview(load_image(uploaded.getvalue()))
            left, right = st.columns(2)
            with left:
                st.image(bgr_to_rgb(image), caption="Original image", use_container_width=True)
            if detect:
                try:
                    model = load_model(Path(weights) if Path(weights).is_absolute() else ROOT / weights)
                    detections = predict(model, image, confidence=confidence, iou=float(CONFIG["model"]["iou_threshold"]))
                    annotated = draw_detections(image, detections)
                    summary = summarize_detections(detections)
                    with right:
                        st.image(bgr_to_rgb(annotated), caption="Detected damage", use_container_width=True)
                    st.subheader("Detection results")
                    st.metric("Total detections", summary["total"])
                    cols = st.columns(4)
                    for column, name in zip(cols, CLASS_NAMES.values()):
                        column.metric(name, summary["counts"][name])
                    if detections:
                        st.dataframe([{"Class": d["class_name"], "Description": CLASS_DESCRIPTIONS.get(d["class_name"], ""), "Confidence": f"{d['confidence']:.1%}"} for d in detections], use_container_width=True, hide_index=True)
                    else:
                        st.info("No damage was detected above the selected confidence threshold.")
                    success, encoded = cv2.imencode(".jpg", annotated)
                    if success:
                        st.download_button("Download annotated image", encoded.tobytes(), "road_damage_detection.jpg", "image/jpeg")
                except (ModelUnavailableError, ModelClassMismatchError) as exc:
                    st.error(str(exc))
                    if isinstance(exc, ModelUnavailableError) and not DEFAULT_WEIGHTS.exists():
                        st.info("No trained road-damage checkpoint is present yet. Prepare RDD2022 India and train the model before running inference.")
                        st.markdown("Official dataset source: [CRDDC/RDD2022](https://crddc2022.sekilab.global/data/)")
                        st.code("""python scripts/prepare_dataset.py --source C:\\path\\to\\RDD2022_India --output data\\rdd2022 --country India
python scripts/train.py --data data\\rdd2022\\data.yaml --weights yolov8n.pt --epochs 50 --batch 8 --imgsz 640 --device auto --output models\\best.pt""", language="powershell")
            else:
                with right:
                    st.info("Click Detect Damage to run the trained model on this image.")
        except InvalidImageError as exc:
            st.error(str(exc))
else:
    if page == "Model information":
        st.subheader("Model information")
        st.write(f"Architecture: **{CONFIG['model']['architecture']}** (lightweight YOLO transfer-learning starting point)")
        st.write("Classes: D00, D10, D20 and D40 from the India subset of RDD2022.")
        st.info("Evaluation metrics appear here only after scripts/evaluate.py has produced a real metrics.json file.")
        metrics_path = ROOT / "outputs" / "metrics.json"
        if metrics_path.exists():
            st.json(metrics_path.read_text(encoding="utf-8"))
    else:
        st.subheader("Dataset readiness")
        st.write("Place the legitimately obtained RDD2022 India subset under `data/rdd2022/`, then run the preparation and validation commands in the README.")
        st.warning("No dataset is bundled with this project. Download and licensing terms must be reviewed by the user.")
