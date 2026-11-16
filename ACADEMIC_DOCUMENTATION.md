# AI-Based Road Damage Detection Using Deep Learning and YOLO

## Abstract

This project implements an object-detection workflow for identifying longitudinal cracks, transverse cracks, alligator cracks and potholes in road images. The system prepares road-damage annotations, fine-tunes a lightweight YOLO model, evaluates it on a held-out split and exposes inference through a Streamlit interface. Experimental metrics are intentionally not included until a real RDD2022-derived training run is completed.

## Introduction and problem statement

Road-surface inspection is often manual, slow and difficult to scale. A computer-vision system can assist inspectors by locating visible damage and presenting a confidence score for each candidate region. The problem is challenging because road texture, lighting, perspective, weather and damage size vary significantly.

## Objectives

1. Prepare a leakage-safe RDD2022 subset for object detection.
2. Fine-tune a lightweight YOLO model on four specified categories.
3. Measure precision, recall, F1, mAP@0.5 and mAP@0.5:0.95 on held-out data.
4. Deliver a robust image-upload application with downloadable visualizations.

## Literature survey

Prior road-damage research has shown that smartphone imagery and deep object detectors can support scalable pavement inspection. The RDD2022 work extended geographic diversity and provided a common benchmark for road-damage detection. Modern YOLO detectors provide a practical latency/accuracy tradeoff for an interactive application. The claims and references should be expanded with the student’s institutionally required sources after reviewing the primary papers.

## Methodology

The pipeline validates image decoding and YOLO labels, preserves image detail during preview resizing, splits unique images deterministically, and fine-tunes a lightweight pretrained YOLO architecture. Augmentation is delegated to the training framework so that it remains consistent with the model configuration. Inference applies configurable confidence and IoU thresholds, then renders boxes and labels.

## System architecture

```text
RDD2022 subset -> validation/conversion -> train/val/test YOLO folders
                                      -> YOLO fine-tuning -> best.pt
road image -> OpenCV validation -> YOLO inference -> boxes/confidence -> Streamlit UI
```

## Implementation

The `src/road_damage` package isolates configuration, preprocessing, annotations, dataset checks, inference and visualization. Training and evaluation are command-line scripts. The Streamlit application handles unsupported images, missing checkpoints, inference failures and empty results without crashing.

## Results and discussion

Run `python scripts/evaluate.py ... --split test` and copy the generated values from `outputs/metrics.json` into this section. Include the generated confusion matrix, PR curves, loss plots and representative test images. Do not replace this section with estimates or metrics from a different dataset.

Suggested table:

| Metric | Held-out test result |
| --- | ---: |
| Precision | measured value |
| Recall | measured value |
| F1-score | calculate from measured precision and recall |
| mAP@0.5 | measured value |
| mAP@0.5:0.95 | measured value |

## Conclusion

The repository provides an auditable foundation for road-damage detection, with explicit separation between data preparation, model development, evaluation and user-facing inference. Final conclusions should be based on the completed held-out test evaluation and observed failure cases.

## Future scope

Future work may add video inference, temporal tracking, active-learning review, geographic metadata, uncertainty calibration and deployment optimization such as ONNX/TensorRT after baseline accuracy is established.

## References

1. Maeda et al., “Road Damage Detection and Classification Using Deep Neural Networks with Smartphone Images,” Computer-Aided Civil and Infrastructure Engineering, 2018.
2. Arya et al., “RDD2022: A Multi-national Image Dataset for Automatic Road Damage Detection,” Geoscience Data Journal, 2022, doi:10.1002/gdj3.260.
3. Ultralytics, YOLO documentation, https://docs.ultralytics.com/
4. PyTorch documentation, https://pytorch.org/docs/
