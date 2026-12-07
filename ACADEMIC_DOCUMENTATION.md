# Academic Project Report

## Abstract

This project presents a local road-surface inspection application based on classical computer vision. The system highlights crack-like and pothole-like regions in images, reports measurable region properties, estimates heuristic severity, and exports inspection reports. The design deliberately distinguishes image-derived candidates from verified road-damage classifications because no trained model or labelled accuracy study is used.

## Introduction and problem statement

Road inspections are often manual, slow and inconsistent. A lightweight screening tool can help prioritize images for human review. The challenge is that shadows, stains, lane markings and perspective can resemble damage. The proposed application therefore provides transparent intermediate masks and measurements instead of presenting uncertain image evidence as an AI diagnosis.

## Objectives

1. Build an offline, reproducible road-image analysis workflow.
2. Detect crack-like and pothole-like candidate regions with OpenCV.
3. Expose intermediate processing stages for education and debugging.
4. Support single-image and batch analysis, advanced computer vision, processing-lab, reports and local history workflows.
5. Add skeleton topology, texture, multi-scale, color-space and morphological inspection.
6. Document limitations without fabricating model metrics.

## Literature survey

The implementation uses established image-processing ideas: Canny edge detection for gradients, adaptive thresholding for uneven illumination, CLAHE for local contrast enhancement, morphological operators for shape cleanup, connected components/contours for region extraction, and geometric descriptors for candidate filtering. Advanced analysis adds morphological skeletonization, Local Binary Patterns, gray-level co-occurrence matrices, image pyramids, RGB/HSV/LAB channel analysis and configurable refinement. The project references Canny (1986), Zuiderveld (1994), scikit-image and the official OpenCV documentation. A trained-detector literature benchmark is intentionally outside this implementation's scope.

## Methodology

Images are validated and decoded with OpenCV, resized only when oversized, converted to grayscale, denoised and enhanced with CLAHE. Crack evidence combines Canny edges with adaptive Gaussian thresholding, followed by closing/opening operations. Pothole evidence uses a large elliptical black-hat transform to reveal dark local regions, followed by thresholding and morphology. Contours are filtered using minimum area, aspect ratio and elongation for crack-like regions and area/aspect constraints for pothole-like regions. Each region receives area, ratio, elongation, solidity, contrast, perimeter and pixel length/width estimates.

The advanced workflow skeletonizes the crack mask and uses distance-transform radii for width estimates; it counts endpoints and branch pixels from an eight-neighbourhood. LBP histograms and directional GLCM properties compare an ROI with surrounding texture. Pyramid detections are mapped back to the original canvas and overlap-merged. Color-space channels are independently thresholded. Erosion, dilation, opening and closing are applied with user-selected elliptical kernels. These analyses are complementary evidence streams and are not forced into one universal mask.

## System architecture

The Streamlit presentation layer calls `cv_engine.py` and `advanced_cv.py`; reporting and SQLite history are separate modules. All image analysis uses the same engine, so single-image and batch results are consistent. The Advanced Computer Vision page exposes five independent subsections plus a combined summary. The processing laboratory exposes the original image, grayscale, enhanced image, edges, threshold, masks and final annotation.

## Implementation

The project uses Python, OpenCV, NumPy, scikit-image, Pandas, Plotly, ReportLab, SQLite and Streamlit. The application has no network requirement after dependencies are installed. The main modules and their responsibilities are documented in the README.

## Results and discussion

The application produces candidate bounding boxes, segmentation masks, heatmaps, skeleton statistics and region measurements for a supplied image. Automated tests verify input validation, preprocessing, skeleton topology, texture features, multi-scale coordinate mapping, color masks, all four morphological operations, report generation, history operations, batch behavior and empty results. No precision, recall, F1, mAP or real-world accuracy is reported because this project does not include a labelled evaluation protocol. Synthetic test images are used only to test software behavior; a real photograph must be supplied by the user for field inspection.

## Conclusion

The completed system is a demonstrable and explainable local screening tool. Its strongest educational value is that every major processing stage can be inspected and its decisions are based on visible image features rather than an undisclosed model.

## Future scope

Future work may add a human annotation interface, a labelled local validation set, perspective correction, road-region segmentation, temporal tracking and comparison with a separately licensed trained detector.

## References

1. OpenCV Documentation, https://docs.opencv.org/
2. Canny, J. (1986), “A Computational Approach to Edge Detection,” IEEE Transactions on Pattern Analysis and Machine Intelligence.
3. Zuiderveld, K. (1994), “Contrast Limited Adaptive Histogram Equalization,” Graphics Gems IV.
4. NumPy Documentation, https://numpy.org/doc/
5. Streamlit Documentation, https://docs.streamlit.io/
