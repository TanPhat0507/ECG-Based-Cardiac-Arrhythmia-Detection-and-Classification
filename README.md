# ECG-Based-Cardiac-Arrhythmia-Detection-and-Classification
<img width="5482" height="3877" alt="227_CC_page-0001" src="https://github.com/user-attachments/assets/eec6af1c-10f6-4f42-9f91-195fe6af0f11" />


**hi**

An image-based deep learning pipeline for **multi-label cardiac arrhythmia classification** from 12-lead ECG signals, built on the **CPSC2018** database. Raw ECG signals are denoised, normalized, converted into standardized 2D grayscale clinical-layout images, and classified using a **DenseNet201**-based convolutional neural network. Model predictions are made interpretable through **Grad-CAM** visualizations, and the system is deployed as a full-stack web application for ECG upload, digitization, and diagnosis.
 
> Bachelor's thesis project — University of Information Technology (UIT), VNU-HCM, Advanced Program in Information Systems, 2026.
> Authors: **Ly Tan Phat**, **Nguyen Kieu My** — Advisors: **Prof. (Ph.D.) Do Phuc**, **MSc. Nguyen Thi Kim Phung**
 
---
 
## Table of Contents
 
- [Overview](#overview)
- [Key Features](#key-features)
- [Dataset — CPSC2018](#dataset--cpsc2018)
- [Methodology](#methodology)
  - [1. Signal Preprocessing](#1-signal-preprocessing)
  - [2. ECG-to-Image Conversion](#2-ecg-to-image-conversion)
  - [3. Handling Class Imbalance](#3-handling-class-imbalance)
  - [4. Model Architecture](#4-model-architecture)
  - [5. Model Interpretability (Grad-CAM)](#5-model-interpretability-grad-cam)
- [Results](#results)
- [Web Application](#web-application)
- [Tech Stack](#tech-stack)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [References](#references)
- [Acknowledgements](#acknowledgements)
---
 
## Overview
 
Cardiac arrhythmias are a major contributor to heart failure, stroke, and sudden death, and manual ECG interpretation is time-consuming and error-prone at scale. This project proposes an automated, image-based deep learning framework that:
 
1. Cleans and standardizes raw 12-lead ECG signals from the CPSC2018 database.
2. Converts each ECG segment into a standardized clinical-style **2D grayscale image** (4×3 lead grid + a long Lead II rhythm strip).
3. Trains and compares several classifiers — **Random Forest, SVM, ResNet50, ResNet101, DenseNet121, DenseNet201** — for **multi-label** classification across 9 rhythm classes.
4. Uses **Grad-CAM / Grad-CAM++** to visualize which ECG regions drive each prediction, validated with occlusion tests.
5. Wraps the final model in a web system that allows clinicians to upload ECG files (signals, images, or PDFs), digitize them if needed, and view diagnosis results with heatmap overlays.
## Key Features
 
- 🫀 **Multi-label classification** of 9 cardiac rhythm classes (1 normal + 8 pathological).
- 🧹 **Robust signal preprocessing**: Butterworth bandpass filtering, statistical spike removal, Stationary Wavelet Transform (SWT) denoising, z-score normalization.
- 🖼️ **Signal-to-image conversion** preserving standard 12-lead clinical ECG layout, with a **dynamic R-peak-based window slicing** method to ensure complete wave capture.
- ⚖️ **Class imbalance handling** via targeted oversampling of rare classes and cost-sensitive (weighted BCE) loss.
- 🧠 **DenseNet201 backbone** (ImageNet-pretrained, adapted to single-channel input) with a custom classification head and per-class threshold tuning.
- 🔍 **Explainability** via Grad-CAM / Grad-CAM++ / LayerCAM with lead-wise attention aggregation and occlusion validation.
- 🌐 **Full-stack web system** (React + Flask) supporting raw signal files (`.mat`, `.dat`), tabular data (`.csv`), and scanned/paper ECG images or PDFs (auto-digitized via computer vision).
## Dataset — CPSC2018
 
The **China Physiological Signal Challenge 2018 (CPSC2018)** dataset consists of 12-lead ECG recordings collected from 11 hospitals in China.
 
| Property | Value |
|---|---|
| Subjects | 6,877 (3,699 male / 3,178 female) |
| Age range | 1–92 years |
| Sampling frequency | 500 Hz |
| Record duration | 6–60 s (a few up to 144 s) |
| ADC resolution | 16-bit |
| Leads | I, II, III, aVR, aVL, aVF, V1–V6 |
| Classes | 9 (see below) |
 
**Rhythm classes:**
 
| # | Abbreviation | Class | SNOMED-CT Code |
|---|---|---|---|
| 1 | NSR | Normal Sinus Rhythm | 426783006 |
| 2 | AF | Atrial Fibrillation | 164889003 |
| 3 | IAVB | First-degree Atrioventricular Block | 270492004 |
| 4 | LBBB | Left Bundle Branch Block | 164909002 |
| 5 | RBBB | Right Bundle Branch Block | 59118001 |
| 6 | PAC | Premature Atrial Contraction | 284470004 |
| 7 | VEB | Ventricular Ectopic Beat | 164884008 |
| 8 | STD | ST-segment Depression | 429622005 |
| 9 | STE | ST-segment Elevation | 164931005 |
 
Data volume through the pipeline: **7,359** raw labeled records → **18,463** preprocessed/segmented samples → split **60% train / 20% validation / 20% test** using stratified sampling.
 
## Methodology
 
### 1. Signal Preprocessing
 
- **Noise removal**: zero-phase 4th-order Butterworth bandpass filter (0.5–40 Hz) to remove baseline wander and high-frequency noise, forward–backward (`filtfilt`) to avoid phase distortion.
- **Spike suppression**: statistical thresholding (`|x(t)| > kσ`, k=5) with local median replacement.
- **Wavelet denoising**: Stationary Wavelet Transform (SWT) with cycle-spinning and soft-thresholding based on Median Absolute Deviation.
- **Normalization**: per-lead z-score normalization.
- **Segmentation**: fixed-length 10-second windows with 50% overlapping sliding windows to increase data utilization.
### 2. ECG-to-Image Conversion
 
- 12 leads arranged in a **4-column × 3-row grid** (I, aVR, V1, V4 / II, aVL, V2, V5 / III, aVF, V3, V6) plus a 4th row with a continuous **10-second Lead II rhythm strip**.
- Black signal traces on a white background, mimicking standard clinical ECG printouts.
- **Dynamic window slicing**: expands outward from a central R-peak (detected via NeuroKit2) until the window spans 2.5–3 seconds, ensuring complete wave capture; zero-padding applied where needed.
- Final images standardized to grayscale, exported at high DPI and resized (256×256 for baseline visualization, 512×1024 for model training).
### 3. Handling Class Imbalance
 
- **Rare-class oversampling**: duplication of minority-class samples (e.g., LBBB, STE) followed by shuffling.
- **Cost-sensitive loss**: `BCEWithLogitsLoss` with per-class `pos_weight` inversely proportional to class frequency, plus manual weight boosts for empirically difficult classes (PAC, VEB, STE).
- **Data augmentation** (training set only): color jitter, random affine (rotation/translation/scaling), random lead-band dropout, Gaussian noise injection.
### 4. Model Architecture
 
The final model is a **DenseNet201** backbone (ImageNet-pretrained, first conv layer adapted for single-channel input) with:
 
- Global Average Pooling → Flatten
- Fully connected head: `Linear → BatchNorm → ELU → Dropout(0.5) → Linear(9)`
- Multi-label output (sigmoid activation, `BCEWithLogitsLoss`)
**Training configuration:**
 
| Setting | Value |
|---|---|
| Optimizer | AdamW |
| Backbone LR | 3×10⁻⁵ – 5×10⁻⁵ |
| Head LR | 1×10⁻⁴ |
| Weight decay | 1×10⁻⁴ – 3×10⁻⁴ |
| LR scheduler | CosineAnnealingWarmRestarts (T₀=10, Tmult=2, min LR=1×10⁻⁶) |
| Batch size | 32 |
| Max epochs | 60 |
| Early stopping | patience = 20, monitored on validation macro F1 |
| Decision threshold | swept 0.1–0.9, optimized per validation macro F1 |
 
Baselines compared: **Random Forest**, **SVM** (linear kernel, PCA to 1,024 components), **ResNet50**, **ResNet101**, **DenseNet121**.
 
### 5. Model Interpretability (Grad-CAM)
 
- Grad-CAM (and Grad-CAM++ / LayerCAM as fallback) applied to the last convolutional layer of DenseNet201.
- Class-specific heatmaps generated per positive prediction and averaged across correctly classified samples.
- Lead-wise attention aggregation quantifies which of the 12 leads matter most per pathology.
- **Occlusion tests** confirm that masking high-activation regions significantly drops prediction confidence, validating that the model attends to clinically meaningful features (QRS complexes, ST segments, rhythm patterns).
## Results
 
**Per-class performance (DenseNet201, test set):**
 
| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| AF | 0.96 | 0.91 | 0.94 | 244 |
| RBBB | 0.89 | 0.94 | 0.91 | 372 |
| LBBB | 0.89 | 0.83 | 0.86 | 47 |
| IAVB | 0.87 | 0.87 | 0.87 | 144 |
| STD | 0.78 | 0.80 | 0.79 | 174 |
| NSR | 0.83 | 0.75 | 0.79 | 183 |
| VEB | 0.90 | 0.62 | 0.73 | 140 |
| PAC | 0.61 | 0.76 | 0.68 | 123 |
| STE | 0.68 | 0.59 | 0.63 | 44 |
| **Macro avg** | **0.82** | **0.79** | **0.80** | 1,471 |
 
**Model comparison:**
 
| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| SVM | 0.4688 | 0.5700 | 0.5955 | 0.5434 |
| Random Forest | 0.4971 | 0.6515 | 0.6170 | 0.5683 |
| ResNet | 0.7449 | 0.7615 | 0.7736 | 0.7651 |
| **DenseNet201** | **0.7747** | **0.8213** | **0.7851** | **0.7988** |
 
**Key takeaways:**
- DenseNet201 achieves the most balanced, stable performance across all 9 classes and the highest macro F1-score.
- Compared to ResNet, DenseNet improves accuracy by ~4% and precision by ~8%; compared to classical ML baselines, it improves performance by 40–65%.
- Classes with distinct, well-represented morphology (AF, RBBB) perform best; classes with transient patterns or limited samples (PAC, VEB, STE) remain the most challenging, primarily reflected in lower recall.
- Grad-CAM confirms the model attends to clinically relevant regions (e.g., fibrillatory baseline for AF, prolonged PR interval for IAVB, widened QRS for bundle branch blocks, ST-segment deviations for STD/STE).
## Web Application
 
A full-stack system for uploading ECG data and viewing AI-assisted diagnosis:
 
- **Frontend (React + Vite)**: file upload (drag-and-drop), sampling-rate/header input, diagnosis results view with paginated Grad-CAM heatmap overlays.
- **Backend (Python + Flask)**: PyTorch inference (DenseNet201), OpenCV-based ECG image digitization pipeline (auto-deskewing, grid removal, digitization & gap filling, output normalization), WFDB/SciPy-based signal processing, Grad-CAM generation.
**Supported inputs**: `.mat`, `.dat` (with `.hea` header), `.csv`, and scanned images/PDFs (`.png`, `.jpg`, `.jpeg`, `.pdf`) which are automatically digitized into signals.
 
**Workflow**: Upload file → (image/PDF digitization *or* direct signal parsing) → preprocessing → image conversion → DenseNet201 inference + Grad-CAM → diagnosis results with heatmap visualization.
 
## Tech Stack
 
| Layer | Technology |
|---|---|
| Deep learning | PyTorch, Torchvision (DenseNet, ResNet) |
| Signal processing | WFDB-python, SciPy, NumPy, Pandas, NeuroKit2 |
| Classical ML baselines | Scikit-learn |
| Visualization / CV | Matplotlib, OpenCV |
| Frontend | React (Vite) |
| Backend | Flask |
| Experiment hardware | NVIDIA RTX 3050 (local) / T4 ×2 (cloud), Python 3.11 |
 
## Limitations
 
- Severe class imbalance in CPSC2018 (e.g., STE and LBBB are heavily under-represented), limiting generalization on rare classes despite oversampling and loss re-weighting.
- Transient pathologies (PAC, VEB) are hard to detect consistently when they appear in only a few heartbeats within a segment.
- Image-based signal representation sacrifices some continuous long-term temporal dependency information.
- Evaluation limited to a single dataset (CPSC2018), collected under relatively controlled conditions.
- The model relies solely on ECG image data without additional clinical metadata.
## Future Work
 
- Combine image-based representations with sequence models (RNN/LSTM/Transformer) to capture long-range temporal dependencies.
- Expand and diversify training data across multiple sources/devices/recording conditions.
- Integrate an ECG digitizer module for converting paper/mobile ECG photos into clean digital signals at scale.
- Explore multi-modal learning by combining ECG signals with clinical metadata.
- Investigate knowledge distillation / model quantization for real-time, resource-constrained deployment.
## References
 
Key references (full list in the thesis report):
 
1. Liu, F. et al. "An Open Access Database for Evaluating the Algorithms of Electrocardiogram Rhythm and Morphology Abnormality Detection." *J. Med. Imaging Health Inform.*, 2018.
2. Huang, G. et al. "Densely Connected Convolutional Networks." *CVPR*, 2017.
3. He, K. et al. "Deep Residual Learning for Image Recognition." *CVPR*, 2016.
4. Selvaraju, R. R. et al. "Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization." *ICCV*, 2017.
5. Chattopadhay, A. et al. "Grad-CAM++: Improved Visual Explanations for Deep Convolutional Networks." *WACV*, 2018.
6. Pan, J., Tompkins, W. J. "A Real-Time QRS Detection Algorithm." *IEEE TBME*, 1985.
## Acknowledgements
 
This research was conducted as a graduation thesis at the **University of Information Technology (UIT), VNU-HCM**, supported by the VNUHCM-UIT Scientific Research Support Fund, under the guidance of **Prof. (Ph.D.) Do Phuc** and **MSc. Nguyen Thi Kim Phung**.
