"""
LeafLens — Flask Backend
=========================
Serves the React frontend via three API routes:

  GET  /api/health   → server and model status
  POST /api/predict  → CNN classification of an uploaded leaf image
  POST /api/process  → image processing (grayscale, HSV, blur, sharpen)

Run with:
  .venv/Scripts/python.exe backend/app.py

Environment variables (optional):
  LEAFLENS_MODEL_DIR  – path to the directory containing model artifacts
                        (default: backend/models relative to this file)
  FLASK_PORT          – port to listen on (default: 5000)
  FLASK_DEBUG         – set to '1' to enable Flask debug mode
"""

import os
import io
import json
import base64
import logging

import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("leaflens")

# ── Paths ─────────────────────────────────────────────────────────────────────
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR   = os.environ.get(
    "LEAFLENS_MODEL_DIR",
    os.path.join(BACKEND_DIR, "models")
)
CONFIG_DIR  = os.path.join(BACKEND_DIR, "config")

MODEL_PATH          = os.path.join(MODEL_DIR, "leaflens_model.keras")
CLASS_NAMES_PATH    = os.path.join(MODEL_DIR, "class_names.json")
HISTORY_PATH        = os.path.join(MODEL_DIR, "history.json")
METRICS_PATH        = os.path.join(MODEL_DIR, "metrics.json")
CONFUSION_MATRIX_PATH = os.path.join(MODEL_DIR, "confusion_matrix.png")
TRAINING_CURVES_PATH  = os.path.join(MODEL_DIR, "training_curves.png")
CLASSES_CONFIG_PATH = os.path.join(CONFIG_DIR, "classes.json")

# ── Constants ─────────────────────────────────────────────────────────────────
IMAGE_SIZE      = (128, 128)   # must match training
MAX_FILE_SIZE   = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTS    = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}

# ── App ───────────────────────────────────────────────────────────────────────
app = Flask(__name__)

# Allow requests from the Vite dev server (port 5173) and any localhost port
CORS(app, origins=["http://localhost:5173", "http://127.0.0.1:5173",
                   "http://localhost:3000", "http://127.0.0.1:3000"])

# ── Global state ──────────────────────────────────────────────────────────────
model        = None   # Keras model loaded at startup
class_names  = []     # ordered list matching model output layer
display_names = {}    # human-readable labels for the frontend

# ── Model loading ─────────────────────────────────────────────────────────────

def load_model_and_classes():
    """
    Load the Keras model and class names from disk.
    Called once at startup.  Missing files are handled gracefully —
    the app runs but returns clear errors from the predict endpoint.
    """
    global model, class_names, display_names

    # Load class config (display names) — this should always be present
    if os.path.isfile(CLASSES_CONFIG_PATH):
        with open(CLASSES_CONFIG_PATH, "r") as f:
            cfg = json.load(f)
        display_names = cfg.get("display_names", {})
        logger.info("Loaded class config from %s", CLASSES_CONFIG_PATH)
    else:
        logger.warning("classes.json config not found at %s", CLASSES_CONFIG_PATH)

    # Load trained class names (produced by training notebook)
    if os.path.isfile(CLASS_NAMES_PATH):
        with open(CLASS_NAMES_PATH, "r") as f:
            class_names = json.load(f)
        logger.info("Loaded %d class names: %s", len(class_names), class_names)
    else:
        logger.warning(
            "class_names.json not found at %s — model not trained yet.", CLASS_NAMES_PATH
        )
        return  # model won't work without class names either

    # Load Keras model — import TF here to keep startup fast if model is missing
    if os.path.isfile(MODEL_PATH):
        try:
            import tensorflow as tf
            model = tf.keras.models.load_model(MODEL_PATH)
            logger.info("Model loaded from %s", MODEL_PATH)
            logger.info("Input shape: %s", model.input_shape)
        except Exception as exc:
            logger.error("Failed to load model: %s", exc)
            model = None
    else:
        logger.warning(
            "leaflens_model.keras not found at %s — train the model first.", MODEL_PATH
        )


# ── Image validation ──────────────────────────────────────────────────────────

def validate_and_open_image(file_storage) -> Image.Image:
    """
    Validate an uploaded FileStorage object and return a PIL Image.
    Raises ValueError with a human-readable message on failure.
    """
    if file_storage is None or file_storage.filename == "":
        raise ValueError("No image file provided.")

    ext = os.path.splitext(file_storage.filename)[1].lower()
    if ext not in ALLOWED_EXTS:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Allowed: {', '.join(sorted(ALLOWED_EXTS))}"
        )

    # Read bytes and check size
    raw_bytes = file_storage.read()
    if len(raw_bytes) > MAX_FILE_SIZE:
        raise ValueError(
            f"File too large ({len(raw_bytes) // 1024} KB). "
            f"Maximum allowed: {MAX_FILE_SIZE // 1024 // 1024} MB."
        )

    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img.verify()               # detects corrupt headers
        pil_img = Image.open(io.BytesIO(raw_bytes))  # reopen after verify
        pil_img.load()                 # force decode
    except (UnidentifiedImageError, Exception) as exc:
        raise ValueError(f"Could not open image: {exc}")

    return pil_img


# ── Preprocessing (must match training exactly) ───────────────────────────────

def preprocess_for_model(pil_img: Image.Image) -> np.ndarray:
    """
    Resize to IMAGE_SIZE and convert to a float32 array in [0, 1].

    IMPORTANT: During training the model includes a Rescaling(1./255) layer
    as its first layer.  Therefore we pass the raw [0–255] pixel values here
    and let the model layer do the normalisation.  If the training script
    does NOT include a Rescaling layer, flip the 'normalize' flag below.

    normalize = False  →  pass [0–255] values (model has Rescaling layer)
    normalize = True   →  pass [0.0–1.0] values (model has no Rescaling layer)
    """
    normalize = False   # ← matches the training notebook (model includes Rescaling)

    img = pil_img.convert("RGB")
    img = img.resize(IMAGE_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32)  # shape (128, 128, 3), values [0–255]

    if normalize:
        arr = arr / 255.0

    return np.expand_dims(arr, axis=0)  # shape (1, 128, 128, 3)


def image_to_base64_png(pil_img: Image.Image) -> str:
    """Encode a PIL image as a base64 PNG string."""
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health():
    """Report server status and whether the model is ready."""
    artifacts = {
        "model":           os.path.isfile(MODEL_PATH),
        "class_names":     os.path.isfile(CLASS_NAMES_PATH),
        "history":         os.path.isfile(HISTORY_PATH),
        "metrics":         os.path.isfile(METRICS_PATH),
        "confusion_matrix": os.path.isfile(CONFUSION_MATRIX_PATH),
        "training_curves":  os.path.isfile(TRAINING_CURVES_PATH),
    }
    model_ready = model is not None and len(class_names) > 0

    return jsonify({
        "status":      "ok",
        "model_ready": model_ready,
        "class_names": class_names,
        "num_classes": len(class_names),
        "image_size":  list(IMAGE_SIZE),
        "artifacts":   artifacts,
        "message": (
            "Model loaded and ready for inference."
            if model_ready
            else "Model not loaded. Please train the CNN and copy artifacts to backend/models/."
        )
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Accept an uploaded image and return the CNN classification result.

    Form field: 'image' (multipart/form-data)

    Response JSON:
      {
        "predicted_class":  "Apple___healthy",
        "display_name":     "Apple — Healthy",
        "confidence":       0.923,
        "all_scores": [
          {"class": "Apple___healthy", "display_name": "...", "score": 0.923},
          ...
        ],
        "original_image":   "<base64 PNG of the 128x128 resized input>"
      }
    """
    # ── Guard: model not ready ────────────────────────────────────────────────
    if model is None:
        return jsonify({
            "error": "model_not_loaded",
            "message": (
                "The trained model is not available. "
                "Please train the CNN using the Google Colab notebook in the "
                "'training/' folder and copy the artifacts to 'backend/models/'."
            )
        }), 503

    if not class_names:
        return jsonify({
            "error": "class_names_missing",
            "message": "class_names.json is missing from backend/models/."
        }), 503

    # ── Validate upload ───────────────────────────────────────────────────────
    try:
        pil_img = validate_and_open_image(request.files.get("image"))
    except ValueError as e:
        return jsonify({"error": "invalid_image", "message": str(e)}), 400

    # ── Preprocess ────────────────────────────────────────────────────────────
    try:
        input_tensor = preprocess_for_model(pil_img)
    except Exception as e:
        logger.error("Preprocessing failed: %s", e)
        return jsonify({"error": "preprocessing_failed", "message": str(e)}), 500

    # ── Inference ─────────────────────────────────────────────────────────────
    try:
        predictions = model.predict(input_tensor, verbose=0)  # shape (1, num_classes)
        scores = predictions[0].tolist()
    except Exception as e:
        logger.error("Model inference failed: %s", e)
        return jsonify({"error": "inference_failed", "message": str(e)}), 500

    # ── Build response ────────────────────────────────────────────────────────
    best_idx        = int(np.argmax(scores))
    predicted_class = class_names[best_idx]
    confidence      = float(scores[best_idx])
    disp_name       = display_names.get(predicted_class, predicted_class)

    all_scores = [
        {
            "class":        class_names[i],
            "display_name": display_names.get(class_names[i], class_names[i]),
            "score":        round(float(scores[i]), 6)
        }
        for i in range(len(class_names))
    ]

    # Encode the resized (128×128) input image for display
    resized_pil = pil_img.convert("RGB").resize(IMAGE_SIZE, Image.LANCZOS)
    original_b64 = image_to_base64_png(resized_pil)

    return jsonify({
        "predicted_class": predicted_class,
        "display_name":    disp_name,
        "confidence":      round(confidence, 6),
        "all_scores":      all_scores,
        "original_image":  original_b64
    })


@app.route("/api/process", methods=["POST"])
def process():
    """
    Accept an uploaded image and apply an image-processing operation.

    Form fields:
      'image'     (multipart/form-data)
      'operation' (string): one of grayscale | hsv | gaussian_blur | sharpen

    Response JSON:
      {
        "operation":   "grayscale",
        "image":       "<base64 PNG>",
        "description": "human-readable explanation"
      }
    """
    # ── Import here to avoid loading OpenCV at startup unnecessarily ──────────
    from image_utils import process_image, SUPPORTED_OPERATIONS

    operation = request.form.get("operation", "").strip().lower()
    if not operation:
        return jsonify({
            "error": "missing_operation",
            "message": f"Provide 'operation' field. Supported: {sorted(SUPPORTED_OPERATIONS)}"
        }), 400

    if operation not in SUPPORTED_OPERATIONS:
        return jsonify({
            "error": "unsupported_operation",
            "message": f"Operation '{operation}' is not supported. "
                       f"Choose from: {sorted(SUPPORTED_OPERATIONS)}"
        }), 400

    try:
        pil_img = validate_and_open_image(request.files.get("image"))
    except ValueError as e:
        return jsonify({"error": "invalid_image", "message": str(e)}), 400

    try:
        result = process_image(pil_img, operation)
    except Exception as e:
        logger.error("Image processing failed: %s", e)
        return jsonify({"error": "processing_failed", "message": str(e)}), 500

    return jsonify({
        "operation":   operation,
        "image":       result["image"],
        "description": result["description"]
    })


@app.route("/api/training-data", methods=["GET"])
def training_data():
    """
    Return training history and test metrics if available.
    Also returns the paths of plot images (served separately if needed).
    """
    response = {
        "history_available": False,
        "metrics_available": False,
        "history":  None,
        "metrics":  None,
        "plots": {
            "training_curves":  os.path.isfile(TRAINING_CURVES_PATH),
            "confusion_matrix": os.path.isfile(CONFUSION_MATRIX_PATH),
        }
    }

    if os.path.isfile(HISTORY_PATH):
        with open(HISTORY_PATH, "r") as f:
            response["history"] = json.load(f)
        response["history_available"] = True

    if os.path.isfile(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            response["metrics"] = json.load(f)
        response["metrics_available"] = True

    return jsonify(response)


@app.route("/api/plot/<plot_name>", methods=["GET"])
def serve_plot(plot_name: str):
    """Serve a training plot image as base64 PNG."""
    allowed_plots = {
        "training_curves":  TRAINING_CURVES_PATH,
        "confusion_matrix": CONFUSION_MATRIX_PATH,
    }
    if plot_name not in allowed_plots:
        return jsonify({"error": "unknown_plot",
                        "message": f"Available plots: {list(allowed_plots.keys())}"}), 404

    path = allowed_plots[plot_name]
    if not os.path.isfile(path):
        return jsonify({
            "error": "plot_not_found",
            "message": f"Plot '{plot_name}' has not been generated yet. Train the model first."
        }), 404

    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")

    return jsonify({"plot": plot_name, "image": data})


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    load_model_and_classes()

    port  = int(os.environ.get("FLASK_PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"

    logger.info("Starting LeafLens backend on http://localhost:%d", port)
    app.run(host="0.0.0.0", port=port, debug=debug)
