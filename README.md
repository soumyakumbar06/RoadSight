# Road Damage Detection and Analysis Using Computer Vision

An offline Streamlit road-inspection application built with classical computer vision. It flags **crack-like** and **pothole-like candidate regions** in road images, measures their image properties, estimates heuristic severity, and produces local reports.

This project does **not** use YOLO, pretrained weights, a dataset, a GPU, or a trained classifier. Results are screening candidates and must be verified by a human inspector.

## Features

- Single-image analysis for JPG, JPEG, PNG and BMP.
- Denoising, grayscale conversion, CLAHE contrast enhancement and edge maps.
- Crack-like segmentation using Canny, adaptive thresholding, morphology, contours and elongation.
- Pothole-like segmentation using black-hat local contrast, morphology and irregular-shape analysis.
- Candidate boxes, area, aspect ratio, elongation, solidity, contrast and transparent severity scores.
- Approximate contour perimeter, crack length/width in pixels and damage-evidence heatmaps.
- Batch processing with charts and CSV export.
- Processing laboratory for every intermediate image stage.
- SQLite inspection history with unique IDs, road/location details, search and deletion.
- PDF and CSV reports containing annotated, heatmap and segmentation visuals.
- Advanced Computer Vision workspace with crack skeletons, LBP/GLCM texture, multi-scale pyramids, RGB/HSV/LAB inspection and configurable morphology.
- Explicit no-detection handling and invalid-file errors.

## Installation

PowerShell from the project root:

```powershell
cd C:\Users\Soumya\OneDrive\Desktop\cv_project
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If `.venv` already exists, reuse it and run only the last two commands. No external download is needed after package installation.

## Run the application

```powershell
cd C:\Users\Soumya\OneDrive\Desktop\cv_project
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

## Test and compile

```powershell
python -m compileall app.py src tests
python -m pytest -q
```

Tests use synthetic images only to validate algorithm mechanics. They are not accuracy measurements.

## Architecture

```text
app.py                              Streamlit navigation and presentation
src/road_damage/cv_engine.py       preprocessing, masks, contours, measurements
src/road_damage/advanced_cv.py     skeletons, texture, pyramids, colour spaces, morphology
src/road_damage/preprocessing.py   safe OpenCV image loading and colour conversion
src/road_damage/reporting.py       CSV and ReportLab PDF exports
src/road_damage/history.py         SQLite persistence
src/road_damage/visualization.py   reusable drawing helpers from the original project
tests/                              unit and integration-style tests
database/                           local SQLite file, ignored by Git
outputs/                            generated outputs, ignored by Git
```

## Methodology

1. Validate and decode the image with OpenCV.
2. Resize only oversized images while preserving aspect ratio.
3. Apply median/Gaussian denoising and CLAHE enhancement.
4. Build crack-like evidence from Canny edges and adaptive thresholding.
5. Build pothole-like evidence from black-hat local contrast and morphology.
6. Extract connected contours and reject regions that do not meet configurable geometric constraints.
7. Measure area, area ratio, aspect ratio, elongation, solidity and local contrast.
8. Draw candidate boxes and calculate an explainable heuristic severity score.

### Advanced techniques

- **Skeletonization:** `skimage.morphology.skeletonize` reduces the binary crack mask to a one-pixel topology. Skeleton pixel count approximates length; OpenCV distance-transform radii estimate average and maximum width. Eight-neighbour counts identify endpoints and branching pixels.
- **Texture:** uniform Local Binary Patterns compare local neighborhoods and produce a normalized histogram. Quantized gray-level co-occurrence matrices at multiple directions provide contrast, dissimilarity, homogeneity, energy and correlation. The selected region is compared with a surrounding ring.
- **Multi-scale:** the image pyramid runs candidate extraction at several resolutions. Candidate boxes are mapped using the inverse scale factor and merged by same-type intersection-over-union, preserving original-image coordinates.
- **Colour spaces:** RGB, HSV and LAB channels are displayed and thresholded independently. HSV separates value from saturation; LAB separates lightness from chromatic axes. These are inspection aids because illumination and stains can change color.
- **Morphology:** configurable erosion, dilation, opening and closing operate on the crack segmentation mask. Small kernels are recommended to avoid removing genuine thin cracks; the before/after foreground-pixel count is shown.

The **Advanced Computer Vision** page exposes each technique independently and also runs a combined summary. Every output is an image-derived measurement; none is a confidence score or physical measurement without calibration.

Severity is an image-based prioritization aid, not a safety rating. Shadows, stains, lane markings, compression, lighting and camera angle may create false positives or missed candidates.

## Reports and history

Run an image or batch analysis, then use **Reports** to download PDF/CSV files. Each completed analysis is stored in `database/analysis_history.db` with a unique inspection ID and optional road/location/notes fields. The database is local and is excluded from Git. Use **History** to search, inspect or delete records.

## Dataset and model policy

The application intentionally does not download or require RDD2022, pretrained weights or model checkpoints. The former YOLO scripts remain in the repository for historical reference, but they are not imported by the application and are not required for local operation.

## Limitations and future work

This system has no labelled test set and therefore reports no fabricated precision, recall, F1 or mAP. Future work could add a human-reviewed annotation workflow, calibration against a labelled local dataset, perspective-aware road-region masking, temporal tracking and a separately licensed trained detector.

## Academic references

- OpenCV documentation: https://docs.opencv.org/
- NumPy documentation: https://numpy.org/doc/
- Streamlit documentation: https://docs.streamlit.io/
- Canny, J. (1986), “A Computational Approach to Edge Detection,” IEEE TPAMI.
- Zuiderveld, K. (1994), “Contrast Limited Adaptive Histogram Equalization,” Graphics Gems IV.

See [ACADEMIC_DOCUMENTATION.md](./ACADEMIC_DOCUMENTATION.md) for the project report.
