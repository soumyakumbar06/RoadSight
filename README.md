# AI-Based Road Damage Detection Using YOLO

This project is a modular computer-vision application for detecting four road-damage categories in road images:

| Code | Category |
| --- | --- |
| D00 | Longitudinal cracks |
| D10 | Transverse cracks |
| D20 | Alligator cracks |
| D40 | Potholes |

## Status and truthful limitations

The repository contains the complete preparation, validation, training, evaluation, inference and Streamlit workflows. It does **not** bundle RDD2022 images or a trained checkpoint. Predictions and metrics are shown only after the user supplies a legitimate dataset and trains a model; no results are fabricated.

## Architecture

`app.py` is the presentation layer. Reusable code lives under `src/road_damage/`: preprocessing validates images, annotations converts labels, dataset validates YOLO data, inference wraps Ultralytics, and visualization draws and summarizes detections. `scripts/` contains explicit preparation, training and evaluation entry points.

## Dataset

Use the Road Damage Dataset 2022 (RDD2022), prioritizing its India subset and retaining D00, D10, D20 and D40. The official CRDDC data page is https://crddc2022.sekilab.global/data/ and the authors’ repository is https://github.com/sekilab/RoadDamageDetector. The dataset paper describes 47,420 images across six countries, including India. Source materials indicate CC BY-SA 4.0; verify the current terms on the official host and preserve attribution. Do not use an unverified mirror or commit images to Git.

The preparation script accepts an extracted source directory containing image files and matching YOLO `.txt` or Pascal VOC `.xml` annotations. It filters India filenames, makes deterministic image-level splits, converts VOC boxes when present, writes `data.yaml`, and refuses missing or malformed annotations. JSON annotations require an explicit schema adapter; they are never guessed.

## Installation

Recommended: Python 3.10–3.12 in a virtual environment. Python 3.14 is installed on the development machine, but PyTorch wheel support must be confirmed for the target platform.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PyTorch installation fails, install the appropriate CPU/CUDA build from the official PyTorch selector, then rerun the requirements installation.

## Dataset validation and training

```powershell
python scripts/prepare_dataset.py --source C:\path\to\RDD2022\India --output data/rdd2022 --country India
python scripts/prepare_dataset.py --source C:\path\to\RDD2022\India --output data/rdd2022 --country India --seed 42
python scripts/train.py --data data/rdd2022/data.yaml --weights yolov8n.pt --epochs 50 --batch 8 --imgsz 640 --device auto --output models/best.pt
python scripts/evaluate.py models/best.pt --data data/rdd2022/data.yaml --split test
```

The training script stops before training if image/label validation fails, fine-tunes a lightweight YOLO model, and copies the measured best checkpoint to `models/best.pt`. Use `--resume` with the run checkpoint when an interrupted run must continue. Ultralytics may download the starting `yolov8n.pt` checkpoint; review that behavior and keep the resulting weights out of Git unless using Git LFS.

## Run the application

```powershell
streamlit run app.py
```

In the app, leave the checkpoint path as `models/best.pt`, upload a supported image, click **Detect Damage**, inspect detections, and download the annotated result. The app verifies that the checkpoint contains exactly D00, D10, D20 and D40. Missing checkpoints, class mismatches and empty detections are reported explicitly; no result is generated without a real checkpoint.

## Tests

```powershell
pytest -q
```

## Structure

```text
app.py
config.yaml
requirements.txt
src/road_damage/       reusable application modules
scripts/                dataset, training and evaluation commands
tests/                  automated unit tests
data/                   local dataset location, ignored by Git
models/                 local checkpoints, ignored by Git
outputs/                metrics, plots and training runs
```

## Evaluation

`evaluate.py` uses the held-out test split and records precision, recall, mAP@0.5 and mAP@0.5:0.95 in `outputs/metrics.json`. Ultralytics writes confusion matrices, PR curves and validation plots under `outputs/evaluation/`. Precision is the fraction of predicted boxes that are correct; recall is the fraction of true objects found; F1 is the harmonic mean of precision and recall; mAP summarizes precision-recall performance across classes and IoU thresholds.

## Academic documentation

See [ACADEMIC_DOCUMENTATION.md](ACADEMIC_DOCUMENTATION.md) for a report-ready abstract, methodology, architecture, implementation, results template and references. The results section is deliberately marked for measured values from the user’s run.

## Deployment and GitHub

For deployment, install the same requirements, provide the checkpoint through a private artifact store or Git LFS, and run `streamlit run app.py`. Never commit private data, secrets, raw images or large checkpoints. Initialize Git with `git init`, review `git status`, commit source/documentation, and publish using the GitHub provider’s normal remote setup.

## References

- Maeda et al., “Road Damage Detection and Classification Using Deep Neural Networks with Smartphone Images,” Computer-Aided Civil and Infrastructure Engineering, 2018.
- Arya et al., “RDD2022: A Multi-national Image Dataset for Automatic Road Damage Detection,” 2022.
- Ultralytics YOLO documentation: https://docs.ultralytics.com/
- PyTorch documentation: https://pytorch.org/docs/
