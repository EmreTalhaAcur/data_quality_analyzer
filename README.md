# Data Quality & Class Balance Analyzer for Computer Vision

This project implements an industry-grade **Data Quality & Structural Balance Analyzer** from scratch using Python and OpenCV. It scans image datasets for visual artifacts (blur, low-light, duplicates) while auditing class distribution health to prevent architectural risks like Data Leakage and Class Imbalance.

## 🧠 Core Engineering & Diagnostic Mechanics
Before feeding images into modern deep learning models (like YOLO), data integrity must be validated. This engine introduces automated multi-layered telemetry:
* **Laplacian Variance Blur Detection (`quality_engine.py`):** Computes the focus quality score of images via the variance of the Laplacian operator, isolating motion blur and focus drops.
* **Mean Luminescence Thresholding:** Audits the global brightness matrix to flag under-exposed or low-contrast operational frames.
* **Pixel-Level Duplicate Profiling (MSE):** Runs Mean Squared Error (MSE) cross-comparisons between image matrices to isolate duplicate samples and mitigate Data Leakage risks.
* **Equilibrium & Imbalance Auditing (`balance_engine.py`):** Calculates class boundary ratios ($Max/Min$) to detect aggressive distribution drops and streams conditional architectural solutions (e.g., Mosaic Augmentation, Stratified Splits).

## 🛠️ Tech Stack
* Python 3
* OpenCV (cv2)
* NumPy

## 📦 Installation & Usage
```bash
python3 main.py