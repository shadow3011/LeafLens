# LeafLens — Model Artifacts

This directory holds all files produced by the training notebook.
Copy them here after training in Google Colab.

## Required Files

| File                  | Description                                               |
|-----------------------|-----------------------------------------------------------|
| `leaflens_model.keras`| Trained Keras model (CNN trained from scratch)            |
| `class_names.json`    | Ordered list of class names matching model output layer   |
| `history.json`        | Training history (accuracy & loss per epoch)              |
| `metrics.json`        | Test accuracy, per-class metrics, confusion matrix data   |
| `confusion_matrix.png`| Confusion matrix plot (PNG)                               |
| `training_curves.png` | Training & validation accuracy/loss curves (PNG)          |

## Status

⚠️  **No model has been trained yet.**

The Flask backend will report this clearly via `/api/health`.
Follow the instructions in `training/README.md` to train the model in Google Colab,
then copy these files into this directory.

## Quick Copy Command (after Colab training)

After downloading the ZIP from Colab, extract and copy the files:

```powershell
# From the LeafLens project root
Copy-Item -Path "path\to\downloaded\artifacts\*" -Destination "backend\models\" -Recurse
```
