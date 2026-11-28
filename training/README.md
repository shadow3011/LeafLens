# LeafLens — Training Guide

## Overview

The CNN is trained in Google Colab using `train_leaflens.ipynb`.
Colab provides a free GPU (T4 or A100) that makes training much faster than a CPU.

## Step-by-step Instructions

### 1. Open Google Colab

Go to [https://colab.research.google.com](https://colab.research.google.com)

### 2. Upload the notebook

- Click **File → Upload notebook**
- Select `training/train_leaflens.ipynb` from this project

### 3. Enable GPU runtime

- Click **Runtime → Change runtime type**
- Set **Hardware accelerator** to **T4 GPU**
- Click **Save**

### 4. Run all cells

- Click **Runtime → Run all**  (or press Shift+Enter cell by cell)

The notebook will:
1. Install kaggle (for PlantVillage dataset download)
2. Download and extract the six selected classes
3. Build the CNN from scratch with augmentation layers
4. Train for the configured number of epochs
5. Evaluate on the held-out test set
6. Save all artifacts to `/content/leaflens_artifacts/`
7. Zip and provide a download link

### 5. Download the artifacts ZIP

At the end of training, the last cell prints a download path.
Click **Files** (folder icon on left sidebar) → navigate to `/content/` → download `leaflens_artifacts.zip`.

### 6. Copy artifacts into the project

Extract the ZIP and copy the files into `backend/models/`:

```powershell
# From the LeafLens project root (adjust path to where you extracted)
Copy-Item -Path "C:\Users\YourName\Downloads\leaflens_artifacts\*" `
          -Destination "backend\models\" -Force
```

Expected files:
- `leaflens_model.keras`
- `class_names.json`
- `history.json`
- `metrics.json`
- `confusion_matrix.png`
- `training_curves.png`

### 7. Restart Flask

```powershell
.\.venv\Scripts\python.exe backend\app.py
```

The health endpoint (`GET http://localhost:5000/api/health`) will confirm `"model_ready": true`.

---

## Configurable parameters in the notebook

| Parameter         | Default | Meaning                                      |
|-------------------|---------|----------------------------------------------|
| `SAMPLES_PER_CLASS` | 300   | Images per class (lower = faster, less accurate) |
| `EPOCHS`          | 30      | Training epochs (more = potentially better)  |
| `BATCH_SIZE`      | 32      | Images per training step                     |
| `IMG_SIZE`        | 128     | Input image size (must match backend)        |
| `LEARNING_RATE`   | 0.001   | Adam optimizer learning rate                 |

---

## How to add a new class

1. Collect at least 200–500 labelled images of the new class.
2. Add the class name to `backend/config/classes.json` (in the `classes` array).
3. Update the notebook's `CLASS_NAMES` list to match.
4. Re-run the full training pipeline.
5. Replace the model artifacts in `backend/models/`.

---

## Kaggle API token

The notebook downloads the PlantVillage dataset from Kaggle.
You need a free Kaggle account and API token:

1. Go to [https://www.kaggle.com/settings](https://www.kaggle.com/settings)
2. Scroll to **API** → click **Create New Token**
3. Download `kaggle.json`
4. Upload it when the notebook prompts you (or mount Google Drive)

Alternatively, the notebook also accepts the dataset manually uploaded to Colab.
