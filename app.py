"""Road Damage Detection and Analysis using classical computer vision."""

from __future__ import annotations

import html
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.road_damage.advanced_cv import color_space_analysis, morphological_refinement, multi_scale_analysis, run_advanced_analysis, skeletonize_cracks, texture_analysis
from src.road_damage.cv_engine import AnalysisResult, analyze_image
from src.road_damage.history import delete_analysis, list_analyses, save_analysis
from src.road_damage.preprocessing import InvalidImageError, bgr_to_rgb, load_image
from src.road_damage.reporting import csv_bytes, pdf_bytes

ROOT = Path(__file__).parent
DB_PATH = ROOT / "database" / "analysis_history.db"

st.set_page_config(page_title="RoadSight", page_icon="🛣️", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
:root { --navy:#10243a; --navy-2:#19334c; --lime:#b7df52; --paper:#f4f7f5; --line:#dce5df; --ink:#182a3b; --muted:#687887; }
.stApp { background:var(--paper); color:var(--ink); }
[data-testid="stHeader"] { background:rgba(244,247,245,.92); }
[data-testid="stMainBlockContainer"] { max-width:1440px; padding-top:1.5rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,var(--navy),#0c1b2b 82%); border-right:1px solid #29445d; }
[data-testid="stSidebar"] * { color:#edf4f5; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#b9c8d2; }
.brand-lockup { display:flex; gap:.8rem; align-items:center; padding:.55rem .25rem 1.2rem; margin-bottom:.8rem; border-bottom:1px solid #ffffff29; }
.brand-mark { display:grid; place-items:center; width:43px; height:43px; flex:none; border-radius:13px; background:var(--lime); color:var(--navy); font-size:1.35rem; }
.brand-name { font-size:1rem; font-weight:800; line-height:1.2; color:#fff; }
.brand-caption { margin-top:.25rem; color:#afc2ce; font-size:.72rem; letter-spacing:.1em; text-transform:uppercase; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding:.28rem .48rem; border-radius:10px; transition:background .15s ease, transform .15s ease; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#ffffff12; transform:translateX(2px); }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background:#b7df5220; box-shadow:inset 3px 0 var(--lime); }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p { color:#fff; font-weight:700; }
.hero { position:relative; overflow:hidden; padding:1.55rem 1.85rem; border:1px solid #29445d; border-radius:18px; background:var(--navy); color:white; margin-bottom:1.45rem; box-shadow:0 10px 26px #10243a18; }
.hero:after { content:""; position:absolute; right:7%; top:-45px; width:6px; height:260px; background:repeating-linear-gradient(to bottom,#b7df52 0 22px,transparent 22px 38px); opacity:.8; transform:rotate(22deg); }
.hero h1 { margin:0; color:#fff; font-size:clamp(1.65rem,3vw,2.25rem); letter-spacing:-.035em; }
.hero p { max-width:760px; margin:.48rem 0 0; color:#c3d0d8; font-size:.98rem; }
.hero h1 { font-size:clamp(2.5rem,5.2vw,4.1rem); line-height:1; letter-spacing:-.055em; }
.hero { padding:2rem 2.1rem; margin-bottom:1.65rem; }
.st-key-dashboard_grid [data-testid="stButton"] button { width:100%; min-height:170px; height:100%; padding:1.25rem 1.35rem; align-items:flex-start; justify-content:flex-start; text-align:left; white-space:pre-wrap; font-size:1.02rem; line-height:1.55; border-radius:18px; border:1px solid #d8e2dc; border-bottom:4px solid #90b43e; background:linear-gradient(145deg,#fff 0%,#f7f9f4 100%); box-shadow:0 10px 24px #10243a10; }
.st-key-dashboard_grid [data-testid="stButton"] button:hover { border-color:#b2ce78; border-bottom-color:#ee9b32; background:#fff; box-shadow:0 16px 30px #10243a1a; transform:translateY(-3px); }
.st-key-dashboard_grid [data-testid="stButton"] button p { white-space:pre-wrap; }
.st-key-dashboard_grid [data-testid="stHorizontalBlock"] { gap:1.1rem; }
.page-return [data-testid="stButton"] button { background:#ffffff12; border-color:#ffffff2b; color:#fff; }
h1,h2,h3 { color:var(--navy); letter-spacing:-.025em; }
[data-testid="stMetric"] { padding:1rem 1.05rem; border:1px solid var(--line); border-radius:14px; background:#fff; box-shadow:0 4px 14px #19334c0a; }
[data-testid="stMetricLabel"] { color:var(--muted); font-size:.78rem; font-weight:700; }
[data-testid="stMetricValue"] { color:var(--navy); font-weight:800; }
[data-testid="stFileUploader"] section { border:1px dashed #9aabb8; border-radius:14px; background:#fff; }
[data-testid="stFileUploader"] section:hover { border-color:#6f9a26; background:#fbfdf6; }
[data-testid="stButton"] button,[data-testid="stDownloadButton"] button { min-height:2.65rem; border-radius:10px; border:1px solid #cbd7de; background:#fff; color:var(--navy); font-weight:700; transition:all .16s ease; }
[data-testid="stButton"] button:hover,[data-testid="stDownloadButton"] button:hover { border-color:#82a83a; color:var(--navy); box-shadow:0 5px 14px #10243a18; transform:translateY(-1px); }
[data-testid="stButton"] button[kind="primary"] { background:var(--navy); border-color:var(--navy); color:#fff; }
[data-testid="stButton"] button[kind="primary"]:hover { background:var(--navy-2); border-color:var(--lime); }
[data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; background:#fff; }
[data-testid="stTabs"] [role="tab"] { color:var(--muted); font-weight:700; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] { color:var(--navy); border-bottom-color:#84ad34; }
[data-testid="stExpander"] { border:1px solid var(--line); border-radius:12px; background:#fff; }
[data-testid="stAlert"] { border-radius:12px; }
.feature-card { min-height:132px; padding:1.05rem 1.1rem; border:1px solid var(--line); border-radius:15px; background:#fff; box-shadow:0 6px 18px #10243a0b; }
.feature-card:hover { border-color:#a8c77a; box-shadow:0 10px 22px #10243a15; }
.feature-top { display:flex; align-items:center; gap:.72rem; margin-bottom:.62rem; }
.feature-icon { display:grid; place-items:center; width:38px; height:38px; flex:none; border-radius:11px; background:#eef5df; font-size:1.12rem; }
.feature-title { color:var(--navy); font-size:1rem; font-weight:800; }
.feature-copy { margin:0; color:var(--muted); font-size:.86rem; line-height:1.5; }
.algorithm-list { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:.5rem; margin:.8rem 0 .25rem; }
.algorithm-chip { padding:.62rem .7rem; border:1px solid #dce7c8; border-radius:10px; background:#f7faef; color:#42552c; font-size:.79rem; font-weight:650; }
@media (max-width:760px) { [data-testid="stMainBlockContainer"] { padding:1rem 1rem 2rem; } .hero { padding:1.25rem; } .hero:after { right:5%; opacity:.45; } }
</style>
""", unsafe_allow_html=True)

FEATURE_PAGES = ("Single Image Analysis", "Batch Analysis", "Advanced Computer Vision", "Processing Lab", "Reports", "History")
PAGE_ICONS = {"Single Image Analysis": "🖼️", "Batch Analysis": "▤", "Advanced Computer Vision": "⌖", "Processing Lab": "⌘", "Reports": "⇩", "History": "◷"}
st.session_state.setdefault("page_navigation", "Dashboard")
if st.session_state["page_navigation"] not in ("Dashboard", *FEATURE_PAGES):
    st.session_state["page_navigation"] = "Dashboard"
page = st.session_state["page_navigation"]


def _navigate_to(target: str) -> None:
    st.session_state["page_navigation"] = target


with st.sidebar:
    st.markdown("<div class='brand-lockup'><div class='brand-mark'>⌁</div><div><div class='brand-name'>RoadSight</div><div class='brand-caption'>Inspection platform</div></div></div>", unsafe_allow_html=True)
    if page != "Dashboard":
        st.markdown("<div class='page-return'>", unsafe_allow_html=True)
        st.button("←  Dashboard", key="return_dashboard", on_click=_navigate_to, args=("Dashboard",), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)


def _init_state() -> None:
    st.session_state.setdefault("latest_result", None)
    st.session_state.setdefault("latest_filename", "analysis.jpg")
    st.session_state.setdefault("batch_results", [])
    st.session_state.setdefault("lab_result", None)
    st.session_state.setdefault("latest_inspection_id", None)
    st.session_state.setdefault("latest_details", {})
    st.session_state.setdefault("advanced_skeleton", None)
    st.session_state.setdefault("advanced_texture", None)
    st.session_state.setdefault("advanced_multiscale", None)
    st.session_state.setdefault("advanced_color", None)
    st.session_state.setdefault("advanced_morphology", None)
    st.session_state.setdefault("advanced_combined", None)


def _image_download(result: AnalysisResult, filename: str) -> None:
    ok, encoded = cv2.imencode(".jpg", result.annotated)
    if ok:
        st.download_button("Download annotated image", encoded.tobytes(), f"{Path(filename).stem}_annotated.jpg", "image/jpeg", use_container_width=True)


def _show_summary(result: AnalysisResult) -> None:
    summary = result.summary
    cols = st.columns(5)
    for column, label, value in zip(cols, ["Candidates", "Crack-like", "Pothole-like", "High", "Medium"], [summary["total"], summary["crack_like"], summary["pothole_like"], summary["high"], summary["medium"]]):
        column.metric(label, value)
    if result.candidates:
        data = [{"Type": item.label, "Severity": item.severity, "Score": item.severity_score, "Area (px)": item.area, "Perimeter (px)": item.perimeter, "Length (px)": item.length_px, "Width (px)": item.width_px, "Aspect ratio": item.aspect_ratio, "Contrast": item.contrast} for item in result.candidates]
        st.dataframe(pd.DataFrame(data), use_container_width=True, hide_index=True)
    else:
        st.info("No suspicious candidate regions were found with the current image-based thresholds. This is not proof that the image has no damage.")


def _show_result(result: AnalysisResult, filename: str) -> None:
    left, right = st.columns(2)
    with left:
        st.image(bgr_to_rgb(result.original), caption="Original image", use_container_width=True)
    with right:
        st.image(bgr_to_rgb(result.annotated), caption="Candidate regions", use_container_width=True)
    heat_left, heat_right = st.columns(2)
    with heat_left:
        st.image(bgr_to_rgb(result.damage_heatmap), caption="Damage evidence heatmap", use_container_width=True)
    with heat_right:
        st.image(result.crack_mask, caption="Crack segmentation mask", use_container_width=True)
    _show_summary(result)
    _image_download(result, filename)
    st.caption("Labels are heuristic image-processing candidates, not verified classes from a trained AI model.")


def _settings_panel() -> dict:
    with st.expander("Analysis thresholds", expanded=False):
        low, high = st.slider("Canny edge thresholds", 0, 255, (45, 140))
        block = st.slider("Adaptive threshold block size", 11, 61, 31, step=2)
        constant = st.slider("Adaptive threshold constant", 1, 15, 7)
        min_crack = st.slider("Minimum crack candidate area (pixels)", 10, 1000, 30, step=10)
        min_pothole = st.slider("Minimum pothole candidate area (% image)", 0.05, 5.0, 0.2, step=0.05) / 100
    return {"canny_low": low, "canny_high": high, "adaptive_block": block, "adaptive_c": constant, "min_crack_area": min_crack, "min_pothole_area_ratio": min_pothole}


def _run_single(uploaded, settings: dict, road_name: str = "", location: str = "", notes: str = "") -> AnalysisResult | None:
    try:
        result = analyze_image(uploaded.getvalue(), settings)
    except InvalidImageError as exc:
        st.error(str(exc))
        return None
    st.session_state["latest_result"] = result
    st.session_state["latest_filename"] = uploaded.name
    inspection_id = save_analysis(DB_PATH, uploaded.name, result.created_at, result.summary, road_name, location, notes)
    st.session_state["latest_inspection_id"] = inspection_id
    st.session_state["latest_details"] = {"inspection_id": inspection_id, "road_name": road_name, "location": location, "notes": notes}
    return result


def dashboard() -> None:
    st.markdown("<div class='hero'><p class='hero-kicker'>ROAD INSPECTION WORKSPACE</p><h1>RoadSight</h1><p>Image-based road assessment, made clear and actionable.</p></div>", unsafe_allow_html=True)
    cards = [
        ("Single Image Analysis", "🖼️", "Inspect a road image and review measured candidate regions.", "single"),
        ("Batch Analysis", "▤", "Process multiple road images and compare their results.", "batch"),
        ("Advanced Computer Vision", "⌖", "Explore skeleton, texture, scale, color and morphology tools.", "advanced"),
        ("Processing Lab", "⌘", "Review each stage from image preparation to segmentation masks.", "lab"),
        ("Reports", "⇩", "Download the latest inspection as a PDF or CSV report.", "reports"),
        ("History", "◷", "Search and manage locally saved inspection records.", "history"),
    ]
    with st.container(key="dashboard_grid"):
        for start in range(0, len(cards), 3):
            columns = st.columns(3)
            for column, (title, icon, description, slug) in zip(columns, cards[start:start + 3]):
                with column:
                    st.button(f"{icon}  **{title}**\n\n{description}", key=f"dashboard_card_{slug}", on_click=_navigate_to, args=(title,), use_container_width=True)


def single_image() -> None:
    st.subheader("Single image analysis")
    st.caption("Upload a road-surface image, add optional inspection details, then review the candidate evidence and measurements.")
    uploaded = st.file_uploader("Upload JPG, JPEG, PNG or BMP", type=["jpg", "jpeg", "png", "bmp"], key="single")
    detail_left, detail_right = st.columns(2)
    with detail_left:
        road_name = st.text_input("Road / inspection name", placeholder="Main Street inspection")
    with detail_right:
        location = st.text_input("Location", placeholder="Ward, city or GPS note")
    notes = st.text_area("Inspector notes", placeholder="Optional context, weather or lighting notes")
    settings = _settings_panel()
    if uploaded:
        try:
            st.image(bgr_to_rgb(load_image(uploaded.getvalue())), caption="Selected road image", use_container_width=True)
        except InvalidImageError as exc:
            st.error(str(exc))
            return
        if st.button("Start analysis", type="primary", use_container_width=True):
            result = _run_single(uploaded, settings, road_name, location, notes)
            if result:
                _show_result(result, uploaded.name)
        elif st.session_state["latest_result"] is not None and st.session_state["latest_filename"] == uploaded.name:
            _show_result(st.session_state["latest_result"], uploaded.name)
    else:
        st.info("Choose an image to begin.")


def batch_analysis() -> None:
    st.subheader("Batch analysis")
    st.caption("Run the same image-based screening pipeline across a set of road photographs.")
    uploads = st.file_uploader("Upload multiple road images", type=["jpg", "jpeg", "png", "bmp"], accept_multiple_files=True, key="batch")
    settings = _settings_panel()
    if uploads and st.button("Analyze batch", type="primary", use_container_width=True):
        results = []
        progress = st.progress(0.0)
        for index, uploaded in enumerate(uploads, start=1):
            try:
                result = analyze_image(uploaded.getvalue(), settings)
                results.append((uploaded.name, result))
                save_analysis(DB_PATH, uploaded.name, result.created_at, result.summary)
            except InvalidImageError as exc:
                st.warning(f"{uploaded.name}: {exc}")
            progress.progress(index / len(uploads))
        st.session_state["batch_results"] = results
    results = st.session_state["batch_results"]
    if results:
        frame = pd.DataFrame([{"Image": name, **result.summary} for name, result in results])
        total_candidates = int(frame["total"].sum())
        crack_candidates = int(frame["crack_like"].sum())
        pothole_candidates = int(frame["pothole_like"].sum())
        metrics = st.columns(4)
        for column, label, value in zip(metrics, ["Images processed", "Candidates", "Crack-like", "Pothole-like"], [len(results), total_candidates, crack_candidates, pothole_candidates]):
            column.metric(label, value)
        st.dataframe(frame, use_container_width=True, hide_index=True)
        chart = px.bar(frame, x="Image", y=["crack_like", "pothole_like"], barmode="group", title="Candidate regions by image", color_discrete_sequence=["#83a936", "#ee9b32"])
        chart.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white", font_color="#526273", margin=dict(l=12, r=12, t=55, b=12), legend_title_text="Candidate type")
        st.plotly_chart(chart, use_container_width=True)
        st.download_button("Download batch CSV", csv_bytes(results), "road_damage_batch.csv", "text/csv", use_container_width=True)
        for name, result in results:
            with st.expander(name):
                _show_result(result, name)


def _advanced_image(uploaded):
    if uploaded:
        return uploaded.getvalue(), uploaded.name
    if st.session_state.get("latest_result") is not None:
        return st.session_state["latest_result"].original, st.session_state.get("latest_filename", "latest_analysis.jpg")
    return None, ""


def _download_cv_image(label: str, image: np.ndarray, filename: str, key: str) -> None:
    extension = ".png" if image.ndim == 2 else ".jpg"
    ok, encoded = cv2.imencode(extension, image)
    if ok:
        st.download_button(label, encoded.tobytes(), filename, "image/png" if extension == ".png" else "image/jpeg", key=key, use_container_width=True)


def advanced_computer_vision() -> None:
    st.subheader("Advanced Computer Vision")
    st.caption("These are transparent image-processing analyses. Pixel measurements are not physical measurements without camera calibration, and texture/color evidence does not prove damage.")
    uploaded = st.file_uploader("Upload an image or reuse the latest Single Image analysis", type=["jpg", "jpeg", "png", "bmp"], key="advanced_upload")
    source, filename = _advanced_image(uploaded)
    if source is None:
        st.info("Upload an image here or analyze one from the Single Image page first.")
        return
    try:
        preview = load_image(source) if not isinstance(source, np.ndarray) else source
    except InvalidImageError as exc:
        st.error(str(exc))
        return
    st.image(bgr_to_rgb(preview), caption=f"Working image: {filename}", use_container_width=True)
    tabs = st.tabs(["1 · Crack skeleton", "2 · LBP / GLCM", "3 · Multi-scale", "4 · RGB / HSV / LAB", "5 · Morphology"])

    with tabs[0]:
        st.markdown("**Skeletonization & measurement** — thins the segmented crack mask to one-pixel paths. Endpoints and branch points are topology estimates.")
        if st.button("Run skeleton analysis", key="run_skeleton", type="primary"):
            base = analyze_image(source)
            st.session_state["advanced_skeleton"] = skeletonize_cracks(base.crack_mask, base.original)
        result = st.session_state.get("advanced_skeleton")
        if result:
            cols = st.columns(5)
            for col, label, value in zip(cols, ["Length (px)", "Average width (px)", "Maximum width (px)", "Endpoints", "Branches"], [result["length_px"], result["average_width_px"], result["maximum_width_px"], result["endpoints"], result["branching_points"]]):
                col.metric(label, value)
            left, right = st.columns(2)
            with left:
                st.image(bgr_to_rgb(result["visualization"]), caption="Skeleton overlay (red path, green endpoints, magenta branches)", use_container_width=True)
            with right:
                st.image(result["skeleton"], caption="One-pixel skeleton", use_container_width=True)
            _download_cv_image("Download skeleton overlay", result["visualization"], "crack_skeleton_overlay.jpg", "download_skeleton_overlay")
            _download_cv_image("Download skeleton mask", result["skeleton"], "crack_skeleton.png", "download_skeleton_mask")
            st.info(result["note"])

    with tabs[1]:
        st.markdown("**Texture analysis** — Local Binary Patterns describe neighborhood patterns; GLCM summarizes gray-level spatial relationships. Texture supports review but is not a classifier.")
        height, width = preview.shape[:2]
        roi_enabled = st.checkbox("Use a region of interest", value=False, key="texture_roi_enabled")
        roi = None
        if roi_enabled:
            x = st.slider("ROI x", 0, max(0, width - 1), 0, key="texture_x")
            y = st.slider("ROI y", 0, max(0, height - 1), 0, key="texture_y")
            w = st.slider("ROI width", 1, width - x, max(1, width // 3), key="texture_w")
            h = st.slider("ROI height", 1, height - y, max(1, height // 3), key="texture_h")
            roi = (x, y, w, h)
        radius = st.slider("LBP radius", 1, 4, 1, key="lbp_radius")
        points = st.slider("LBP sampling points", 4, 24, 8, step=4, key="lbp_points")
        if st.button("Run texture analysis", key="run_texture", type="primary"):
            st.session_state["advanced_texture"] = texture_analysis(source, roi, radius, points)
        result = st.session_state.get("advanced_texture")
        if result:
            left, right = st.columns(2)
            with left:
                st.image(result["lbp_visualization"], caption="LBP visualization", use_container_width=True)
                st.plotly_chart(px.bar(x=list(range(len(result["lbp_histogram"]))), y=result["lbp_histogram"], labels={"x": "LBP bin", "y": "Normalized frequency"}, title="LBP histogram"), use_container_width=True)
            with right:
                st.dataframe(pd.DataFrame([result["glcm"], result["surrounding_glcm"]], index=["Selected region", "Surrounding texture"]), use_container_width=True)
                st.dataframe(pd.DataFrame([result["texture_difference"]], index=["Selected - surrounding"]), use_container_width=True)
            st.info(result["note"])

    with tabs[2]:
        st.markdown("**Multi-scale analysis** — runs the existing candidate extractor at pyramid resolutions and maps boxes back to the original image before overlap merging.")
        scale_count = st.slider("Number of pyramid scales", 1, 5, 3, key="advanced_scales")
        if st.button("Run multi-scale analysis", key="run_multiscale", type="primary"):
            st.session_state["advanced_multiscale"] = multi_scale_analysis(source, scale_count)
        result = st.session_state.get("advanced_multiscale")
        if result:
            st.metric("Combined candidate regions", len(result["combined_candidates"]))
            st.image(bgr_to_rgb(result["combined_visualization"]), caption="Combined candidates in original coordinates", use_container_width=True)
            scale_cols = st.columns(min(4, len(result["scales"])))
            for col, record in zip(scale_cols, result["scales"]):
                with col:
                    st.image(bgr_to_rgb(record["annotated"]), caption=f"Scale {record['index'] + 1} ({record['factor']:.2f}x): {record['count']}", use_container_width=True)
            _download_cv_image("Download combined multi-scale result", result["combined_visualization"], "multiscale_candidates.jpg", "download_multiscale")

    with tabs[3]:
        st.markdown("**Color-space analysis** — RGB preserves channel identity, HSV separates hue/saturation/value, and LAB separates lightness from chromatic axes. Color variation may also come from lighting or stains.")
        space = st.selectbox("Color space", ["RGB", "HSV", "LAB"], key="advanced_color_space")
        channel_options = {"RGB": ["Red", "Green", "Blue"], "HSV": ["Hue", "Saturation", "Value"], "LAB": ["Lightness", "A", "B"]}[space]
        channel = st.selectbox("Channel", channel_options, key="advanced_color_channel")
        threshold = st.slider("Threshold (0 = automatic Otsu)", 0, 255, 0, key="advanced_color_threshold")
        if st.button("Run color-space analysis", key="run_color", type="primary"):
            st.session_state["advanced_color"] = color_space_analysis(source, space, channel, None if threshold == 0 else threshold)
        result = st.session_state.get("advanced_color")
        if result:
            cols = st.columns(3)
            for col, (name, channel_image) in zip(cols, result["channels"].items()):
                with col:
                    st.image(channel_image, caption=name, use_container_width=True)
            st.image(result["mask"], caption=f"{result['space']} {result['channel']} threshold mask ({result['threshold']})", use_container_width=True)
            _download_cv_image("Download color threshold mask", result["mask"], "color_space_mask.png", "download_color_mask")
            st.info(result["note"])

    with tabs[4]:
        st.markdown("**Morphological refinement** — erosion and opening suppress isolated pixels; dilation and closing can reconnect fragmented evidence. Small kernels are safer for thin cracks.")
        operation = st.selectbox("Operation", ["Erosion", "Dilation", "Opening", "Closing"], key="morph_operation")
        kernel = st.slider("Kernel size", 1, 15, 3, step=2, key="morph_kernel")
        iterations = st.slider("Iterations", 1, 3, 1, key="morph_iterations")
        if st.button("Run morphology analysis", key="run_morphology", type="primary"):
            base = analyze_image(source)
            st.session_state["advanced_morphology"] = morphological_refinement(base.crack_mask, operation, kernel, iterations)
        result = st.session_state.get("advanced_morphology")
        if result:
            cols = st.columns(2)
            with cols[0]:
                st.image(result["before"], caption=f"Before ({result['before_pixels']} foreground pixels)", use_container_width=True)
            with cols[1]:
                st.image(result["after"], caption=f"After ({result['after_pixels']} foreground pixels)", use_container_width=True)
            st.metric("Foreground pixel change", result["after_pixels"] - result["before_pixels"])
            _download_cv_image("Download refined mask", result["after"], "refined_segmentation.png", "download_refined_mask")

    st.divider()
    st.subheader("Combined advanced analysis")
    st.caption("Runs all five techniques using the same uploaded image and current base CV segmentation.")
    if st.button("Run combined advanced analysis", key="run_combined", type="primary", use_container_width=True):
        st.session_state["advanced_combined"] = run_advanced_analysis(source, scales=3)
    combined = st.session_state.get("advanced_combined")
    if combined:
        st.dataframe(pd.DataFrame([combined["summary"]]).drop(columns=["lbp_histogram", "glcm"]), use_container_width=True, hide_index=True)
        st.write("GLCM metrics")
        st.dataframe(pd.DataFrame([combined["summary"]["glcm"]]), use_container_width=True, hide_index=True)


def processing_lab() -> None:
    st.subheader("Image processing laboratory")
    st.caption("Follow the image through enhancement, edge extraction and candidate-mask generation.")
    uploaded = st.file_uploader("Upload an image to inspect each pipeline stage", type=["jpg", "jpeg", "png", "bmp"], key="lab")
    if uploaded and st.button("Run laboratory pipeline", use_container_width=True):
        try:
            st.session_state["lab_result"] = analyze_image(uploaded.getvalue(), _settings_panel())
        except InvalidImageError as exc:
            st.error(str(exc))
    result = st.session_state.get("lab_result")
    if result:
        st.markdown("#### Image preparation and edge evidence")
        items = [("Original", result.original), ("Grayscale", result.gray), ("CLAHE enhanced", result.enhanced), ("Canny edges", result.edges)]
        cols = st.columns(4)
        for column, (title, image) in zip(cols, items):
            with column:
                st.image(bgr_to_rgb(image) if image.ndim == 3 else image, caption=title, use_container_width=True)
        st.markdown("#### Candidate evidence and output")
        items = [("Adaptive threshold", result.adaptive_threshold), ("Crack mask", result.crack_mask), ("Pothole mask", result.pothole_mask), ("Final annotations", result.annotated)]
        cols = st.columns(4)
        for column, (title, image) in zip(cols, items):
            with column:
                st.image(bgr_to_rgb(image) if image.ndim == 3 else image, caption=title, use_container_width=True)


def reports() -> None:
    st.subheader("Reports")
    st.caption("Export the most recent single-image inspection. Reports contain the saved analysis measurements and visual evidence.")
    result = st.session_state["latest_result"]
    filename = st.session_state["latest_filename"]
    if result:
        details = st.session_state.get("latest_details", {})
        report_name = html.escape(Path(filename).name)
        inspection_id = html.escape(str(details.get("inspection_id") or "Not available"))
        st.markdown(f"<div class='feature-card'><div class='feature-top'><div class='feature-icon'>▧</div><div class='feature-title'>{report_name}</div></div><p class='feature-copy'>Inspection ID: {inspection_id} · PDF and CSV exports are generated from this actual analysis result.</p></div>", unsafe_allow_html=True)
        pdf_col, csv_col = st.columns(2)
        with pdf_col:
            st.download_button("⇩  Download PDF report", pdf_bytes(filename, result, details), f"{Path(filename).stem}_report.pdf", "application/pdf", use_container_width=True)
        with csv_col:
            st.download_button("⇩  Download CSV report", csv_bytes([(filename, result)]), f"{Path(filename).stem}_report.csv", "text/csv", use_container_width=True)
    else:
        st.info("Run an image analysis first to generate reports.")


def history_page() -> None:
    st.subheader("Analysis history")
    st.caption("Search and manage inspections saved in the local SQLite database.")
    rows = list_analyses(DB_PATH)
    if not rows:
        st.info("No local analyses have been saved yet.")
        return
    st.metric("Saved inspections", len(rows))
    search = st.text_input("Search by inspection ID, road or location")
    if search:
        query = search.lower()
        rows = [row for row in rows if query in " ".join(str(row.get(key, "")) for key in ("inspection_id", "road_name", "location", "filename")).lower()]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    if not rows:
        st.info("No matching inspections.")
        return
    with st.expander("Manage a saved record"):
        selected = st.number_input("Record ID to delete", min_value=1, step=1, value=rows[0]["id"])
        if st.button("Delete selected record"):
            delete_analysis(DB_PATH, int(selected))
            st.rerun()


_init_state()
{"Dashboard": dashboard, "Single Image Analysis": single_image, "Batch Analysis": batch_analysis, "Advanced Computer Vision": advanced_computer_vision, "Processing Lab": processing_lab, "Reports": reports, "History": history_page}[page]()
