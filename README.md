# LeafLens 🌿

**Plant Leaf Image Processing & Disease Classification**

LeafLens is a full-stack computer vision and deep learning web application built for educational purposes. It combines **traditional OpenCV image processing** with a **Convolutional Neural Network (CNN)** to inspect plant leaves, visualize image transformations, and classify healthy vs. diseased leaf samples across **6 PlantVillage classes**, achieving **86.69% test accuracy** on a held-out evaluation split.

---

## Table of Contents

- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Image Processing Pipeline](#image-processing-pipeline)
- [CNN Architecture & Training](#cnn-architecture--training)
- [Evaluation Results (86.69% Test Accuracy)](#evaluation-results-8669-test-accuracy)
- [API Endpoints](#api-endpoints)
- [Installation & Setup](#installation--setup)
- [Retraining the Model](#retraining-the-model)
- [Educational Disclaimer](#educational-disclaimer)

---

## Features

- **Drag-and-Drop Leaf Upload**: Supports JPG, JPEG, PNG, BMP, WebP, and TIFF images up to 10 MB with server-side validation.
- **Interactive Image Processing**: Apply Grayscale, HSV colour-space visualization, Gaussian Blur, and Unsharp-Mask Sharpening side-by-side against the original RGB image.
- **CNN Disease Classification**: Runs TensorFlow/Keras inference on `128 × 128` RGB inputs and displays the predicted class, confidence score, and probability bars.
- **Training & Evaluation Dashboard**: Visualizes model test accuracy, epoch count, training/validation curves, row-normalised confusion matrix, and per-class precision/recall/F1 metrics served directly from saved model artifacts.
- **Live Backend & Model Health Monitoring**: Polls `/api/health` to display server connectivity and model readiness in real time.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React 19, Vite 5, JavaScript (ES Modules), CSS3 |
| **Backend API** | Python 3, Flask, Flask-CORS |
| **Image Processing** | OpenCV (`opencv-python`), Pillow (`PIL`), NumPy |
| **Deep Learning** | TensorFlow / Keras |
| **Training & Metrics** | Google Colab (T4 GPU), scikit-learn, Matplotlib, Seaborn, Kaggle API |

---

## Project Structure

```text
LeafLens/
├── backend/
│   ├── app.py                        # Flask API server (/api/health, /api/predict, /api/process, etc.)
│   ├── image_utils.py                # OpenCV image processing operations & base64 encoding
│   ├── requirements.txt              # Python backend dependencies
│   ├── config/
│   │   └── classes.json              # Class list, display names, and input size configuration
│   └── models/
│       ├── leaflens_model.keras      # Saved Keras model used by Flask (~9.26 MB)
│       ├── best_model.keras          # Best validation-accuracy checkpoint (~5.32 MB)
│       ├── class_names.json          # Ordered class labels matching the output layer
│       ├── history.json              # Per-epoch training/validation accuracy, loss & LR
│       ├── metrics.json              # Test accuracy (86.69%), classification report & confusion matrix
│       ├── confusion_matrix.png      # Row-normalised confusion matrix plot
│       ├── training_curves.png       # Accuracy & loss curves across 30 epochs
│       └── README.md                 # Model artifacts guide
├── frontend/
│   ├── public/
│   │   ├── favicon.svg
│   │   └── icons.svg
│   ├── src/
│   │   ├── assets/                   # Static frontend images/icons
│   │   ├── api.js                    # Fetch wrapper for Flask API endpoints
│   │   ├── App.jsx                   # Main React UI (upload, processing, prediction, metrics)
│   │   ├── App.css                   # Component styles
│   │   ├── index.css                 # Design tokens & global styling
│   │   └── main.jsx                  # React entry point
│   ├── index.html                    # HTML shell & metadata
│   ├── package.json                  # Frontend dependencies & Vite scripts
│   ├── package-lock.json
│   ├── vite.config.js                # Vite config with /api proxy to localhost:5000
│   ├── .oxlintrc.json                # Oxlint configuration
│   ├── .gitignore
│   └── README.md
├── training/
│   ├── train_leaflens.ipynb          # Google Colab training & evaluation notebook
│   └── README.md                     # Step-by-step Colab training instructions
├── .gitignore                        # Root ignore rules (excludes venv, node_modules, datasets, secrets)
└── README.md                         # Project documentation
```

---

## Image Processing Pipeline

The Flask endpoint `POST /api/process` delegates to `backend/image_utils.py`, converting uploaded PIL images to RGB NumPy arrays and applying OpenCV operations before returning base64-encoded PNG results:

1. **Grayscale (`grayscale`)**  
   Converts RGB to single-channel luminance using `cv2.cvtColor(..., cv2.COLOR_RGB2GRAY)` ($R \times 0.299 + G \times 0.587 + B \times 0.114$).
2. **HSV Colour Space (`hsv`)**  
   Converts RGB → BGR → HSV (`cv2.COLOR_BGR2HSV`), scales the Hue channel from OpenCV's `[0, 179]` range to `[0, 255]` for full-spectrum display, and converts back to RGB. Separating Hue from Value helps isolate leaf pigmentation under varying lighting.
3. **Gaussian Blur (`gaussian_blur`)**  
   Applies `cv2.GaussianBlur` with a `15 × 15` kernel (validated as odd and clamped to `[3, 31]`) to smooth high-frequency noise while preserving macro leaf structure.
4. **Sharpen (`sharpen`)**  
   Applies an unsharp mask using a `9 × 9` Gaussian blur and `cv2.addWeighted(rgb, 1.5, blurred, -0.5, 0)` to accentuate leaf veins and disease lesions.

---

## CNN Architecture & Training

Training is defined in [`training/train_leaflens.ipynb`](training/train_leaflens.ipynb) using images from the **PlantVillage** dataset (subsampled up to `300` images per class, resized to `128 × 128` RGB).

### Dataset Split (Stratified)
- **Training set**: `1,156` images (~70%)
- **Validation set**: `248` images (~15%)
- **Held-out Test set**: `248` images (~15%)

### CNN Architecture (Trained from Scratch)
- **Input & Normalization**: `Input(128, 128, 3)` → `Rescaling(1./255)`
- **In-Model Augmentation** (active during training only):
  - `RandomFlip('horizontal')`
  - `RandomRotation(0.1)`
  - `RandomZoom(0.1)`
  - `RandomTranslation(0.1, 0.1)`
- **Feature Extractor (4 Conv Blocks)**:
  - `Conv2D(32, 3×3, relu, same)` → `BatchNormalization` → `MaxPooling2D(2×2)`
  - `Conv2D(64, 3×3, relu, same)` → `BatchNormalization` → `MaxPooling2D(2×2)`
  - `Conv2D(128, 3×3, relu, same)` → `BatchNormalization` → `MaxPooling2D(2×2)`
  - `Conv2D(256, 3×3, relu, same)` → `BatchNormalization` → `MaxPooling2D(2×2)`
- **Classifier Head**:
  - `GlobalAveragePooling2D` → `Dense(256, relu)` → `Dropout(0.5)` → `Dense(6, softmax)`

### Training Hyperparameters
- **Optimizer**: Adam (`learning_rate = 0.001`)
- **Loss Function**: `sparse_categorical_crossentropy`
- **Batch Size**: `32`
- **Epochs**: `30`
- **Callbacks**: `EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True)`, `ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6)`, `ModelCheckpoint`

> **Note on included model artifacts:** `backend/models/` already includes the trained `leaflens_model.keras` (~9.26 MB), `best_model.keras` (~5.32 MB), and all JSON/PNG evaluation artifacts so the application runs immediately after installation. Note that `backend/app.py` expects raw `[0–255]` RGB pixel values (`normalize = False`) because the `Rescaling` layer is built into the saved Keras model.

---

## Evaluation Results (86.69% Test Accuracy)

Evaluated on the **248** held-out test images (recorded in [`backend/models/metrics.json`](backend/models/metrics.json)):

- **Test Accuracy**: **86.69%** (`0.8669`)
- **Test Loss**: **0.6349**
- **Macro Avg F1-Score**: **85.78%**
- **Weighted Avg F1-Score**: **86.29%**

| Class Name | Display Label | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|---|
| `Pepper__bell___Bacterial_spot` | Pepper — Bacterial Spot | 97.8% | 97.8% | 97.8% | 45 |
| `Pepper__bell___healthy` | Pepper — Healthy | 97.6% | 88.9% | 93.0% | 45 |
| `Potato___Early_blight` | Potato — Early Blight | 95.2% | 88.9% | 92.0% | 45 |
| `Potato___Late_blight` | Potato — Late Blight | 96.0% | 53.3% | 68.6% | 45 |
| `Potato___healthy` | Potato — Healthy | 68.8% | 95.7% | 80.0% | 23 |
| `Tomato_healthy` | Tomato — Healthy | 71.4% | 100.0% | 83.3% | 45 |

*(The React UI focuses its score-breakdown display on three selected categories while running full 6-class inference on the backend.)*

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Returns backend status, model readiness, loaded classes, and artifact availability |
| `POST` | `/api/predict` | Accepts `image` (`multipart/form-data`) and returns predicted class, confidence, per-class scores, and resized `128×128` PNG |
| `POST` | `/api/process` | Accepts `image` and `operation` (`grayscale`, `hsv`, `gaussian_blur`, `sharpen`) and returns processed PNG + description |
| `GET` | `/api/training-data` | Returns `history.json` and `metrics.json` contents |
| `GET` | `/api/plot/<plot_name>` | Serves `training_curves` or `confusion_matrix` as a base64 PNG |

---

## Installation & Setup

### Prerequisites

- **Python** 3.10+ (tested with Python 3.12)
- **Node.js** 18+ and **npm**

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/LeafLens.git
cd LeafLens
```

### 2. Set Up & Start the Flask Backend

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
python backend\app.py
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
python backend/app.py
```

The backend runs on `http://localhost:5000`. Verify it is ready by visiting `http://localhost:5000/api/health` (`"model_ready": true`).

Optional backend environment variables:
- `LEAFLENS_MODEL_DIR`: Custom path to model artifacts (defaults to `backend/models`)
- `FLASK_PORT`: Server port (defaults to `5000`)
- `FLASK_DEBUG`: Set to `1` to enable Flask debug mode

### 3. Set Up & Start the React Frontend

In a separate terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. Vite automatically proxies `/api/*` requests to `http://localhost:5000`.

To create a production build:

```bash
cd frontend
npm run build
```

*(Optionally set `VITE_API_BASE` if deploying the frontend separately from the backend.)*

---

## Retraining the Model

To retrain the CNN from scratch or add new leaf disease classes:

1. Open [`training/train_leaflens.ipynb`](training/train_leaflens.ipynb) in Google Colab and enable a **T4 GPU** runtime.
2. Provide your Kaggle API token (`kaggle.json`, never committed to Git) to download the PlantVillage dataset.
3. Update `CLASS_NAMES` in the notebook and [`backend/config/classes.json`](backend/config/classes.json) if modifying classes.
4. Run all cells, download `leaflens_artifacts.zip`, and extract its contents into `backend/models/`.

See [`training/README.md`](training/README.md) for detailed instructions.

---

## Educational Disclaimer

This project was created strictly for **educational and academic demonstration purposes**. It is **not** a certified agricultural or plant pathology diagnostic tool—do not rely on its predictions for crop management decisions.
