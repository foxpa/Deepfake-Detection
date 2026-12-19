# Deep Learning-Based Detection of Fake Facial Images

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://alia-deepfake-detection.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00)
![Model](https://img.shields.io/badge/Backbone-ResNet50-green)

A deep learning web application built with **TensorFlow/Keras** and **Streamlit** to detect face-swapped facial still images and help combat non-consensual synthetic media misuse in Malaysia.

🔗 **Live Demo:** [https://alia-deepfake-detection.streamlit.app/](https://alia-deepfake-detection.streamlit.app/)

---

## Project Overview

Between January 2024 and March 2026, the Malaysian Communications and Multimedia Commission (MCMC) received over **6,987 takedown requests** involving AI-generated and deepfake content. Many existing detection systems are trained on Western-centric datasets and evaluated only on clean, uncompressed images—leaving a gap in regional demographic representation and real-world messaging platform robustness.

This Final Year Project (FYP) addresses those gaps by:
1. Constructing a **20,000-image hybrid dataset** combining global benchmarks with Southeast Asian facial images.
2. Comparing three transfer learning architectures (**EfficientNetB0**, **ResNet50**, and **VGG16**) under a unified two-stage fine-tuning strategy.
3. Evaluating robustness under **lossy JPEG compression** and **simulated WhatsApp/Telegram recompression**.
4. Deploying the selected **ResNet50** model into an accessible, privacy-preserving Streamlit web application.

---

## Dataset Composition

The hybrid dataset consists of **20,000 balanced facial images** (10,000 Real / 10,000 Fake), split into **70% Training (14,000)**, **15% Validation (3,000)**, and **15% Testing (3,000)**:

| Source | Content Type | Real | Fake | Total | Resolution |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Celeb-DF (v2)** | Global face-swapped video frames | 4,000 | 4,000 | 8,000 | 256 × 256 |
| **FaceForensics++ (c23)** | Extracted manipulated video frames (incl. 951 DFD-style fake images) | 4,000 | 4,000 | 8,000 | 224 × 224 |
| **FairFace (SEA Subset)** | Southeast Asian authentic faces + fake swaps via **InsightFace (`inswapper_128`)** | 2,000 | 2,000 | 4,000 | 224 × 224 |
| **Total** | | **10,000** | **10,000** | **20,000** | |

---

## Model Comparison & Selection

All three pretrained backbones were trained using a **two-stage transfer learning** workflow (Stage 1: frozen base at LR `1e-4`; Stage 2: top layers unfrozen at LR `1e-5` with Adam optimizer, binary cross-entropy loss, and early stopping). Decision thresholds were optimized on the validation set to maximize Fake-class F1-score.

### Clean Test Set Performance (3,000 images)

| Model | Threshold | Accuracy | Fake Precision | Fake Recall | Fake F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EfficientNetB0** | 0.41 | 73.10% | 70.74% | 78.80% | 74.55% | 81.58% |
| **ResNet50 (Selected)** | **0.39** | **78.60%** | **78.15%** | **79.40%** | **78.77%** | **87.17%** |
| **VGG16** | 0.40 | 79.73% | 83.84% | 73.67% | 78.42% | 88.38% |

> **Why ResNet50?** In the context of non-consensual media misuse, missing a manipulated image (False Negative) is more harmful than a false alarm. **ResNet50** achieved the highest **Fake-class recall (79.40%)** and **Fake F1-score (78.77%)**.

### Per-Source Performance (ResNet50)

| Source | Test Images | Accuracy | Real Recall | Fake Recall | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FairFace (SEA)** | 600 | 96.83% | 98.00% | 95.67% | 0.9955 |
| **Celeb-DF** | 1,200 | 80.08% | 70.50% | 89.67% | 0.8957 |
| **FaceForensics++ (excl. DFD)** | 1,121 | 65.92% | 75.00% | 55.47% | 0.6940 |

---

## Robustness Under Compression

Evaluated using the Pillow decoder pipeline across all 3,000 test images without retraining:

| Condition | Accuracy | Fake Precision | Fake Recall | Fake F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Clean (same pipeline) | 78.30% | 76.22% | 82.27% | 79.13% | 87.34% |
| JPEG Q90 | 78.80% | 78.27% | 79.73% | 79.00% | 86.94% |
| JPEG Q70 | 78.37% | 81.08% | 74.00% | 77.38% | 86.53% |
| JPEG Q50 | 75.97% | 84.68% | 63.40% | 72.51% | 85.94% |
| JPEG Q30 | 68.23% | 89.58% | 41.27% | 56.50% | 83.15% |
| **WhatsApp-like (1600px, Q75)** | 77.97% | 80.03% | 74.53% | 77.18% | 86.53% |
| **Telegram-like (1280px, Q85)** | 78.77% | 78.63% | 79.00% | 78.82% | 87.21% |

---

## Streamlit Web Application

The deployed app provides an intuitive interface for non-technical users:
- **Analyse Tab:** Upload a face-centred image (`JPG`, `JPEG`, or `PNG`) to view Real/Fake probabilities, image resolution/format metadata, and a colour-coded verdict:
  - **REAL** (`< 0.20`): No strong evidence of manipulation; not a guarantee of authenticity.
  - **BORDERLINE** (`0.20 – 0.38`): Inconclusive; below the decision threshold.
  - **FAKE** (`≥ 0.39`): Potentially manipulated.
- **About the Model Tab:** Visualizes dataset composition, sample images from each source, and model evaluation highlights.
- **Privacy-First:** Uploaded images are processed **in memory only** and are never saved, archived, or logged to disk.

---

## Local Setup

1. **Clone the repository** (with Git LFS for the `.keras` model):
   ```bash
   git lfs install
   git clone https://github.com/foxpa/Deepfake-Detection.git
   cd Deepfake-Detection
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the app**:
   ```bash
   streamlit run app.py
   ```

---

## Limitations & Disclaimer

- This prototype is an academic **research demonstration** and is **not** intended for forensic-grade or legal verification.
- The app does not perform automatic face detection/cropping; best results are obtained with tightly cropped, face-centred images.
- FairFace fake samples were generated using a single tool (`inswapper_128`), and the Celeb-DF subset inherited frame-level splitting from the source dataset.
- Heavy JPEG compression (e.g., Q30) reduces Fake-class recall by lowering predicted probabilities below the fixed decision threshold.

---

## Author

**Alia Afifah binti Hasbullah**  
Bachelor of Information Systems (Hons.) Intelligent Systems Engineering  
Faculty of Computer and Mathematical Sciences, Universiti Teknologi MARA (UiTM) Kedah  
*Supervised by Madam Jasmin Ilyani binti Ahmad*