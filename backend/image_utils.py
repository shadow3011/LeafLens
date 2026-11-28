"""
LeafLens — Image Processing Utilities
======================================
Handles all OpenCV-based image transformations used by the /api/process endpoint.

Important BGR/RGB note:
  - OpenCV reads images in BGR order internally.
  - We always work with RGB arrays (from PIL/frontend) and convert to BGR only
    when an OpenCV function requires it, then convert back to RGB before encoding.
  - Images are returned as base64-encoded PNG strings so the frontend can display them.
"""

import cv2
import numpy as np
import base64
import io
from PIL import Image


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def pil_to_numpy_rgb(pil_image: Image.Image) -> np.ndarray:
    """Convert a PIL image to an RGB numpy array (H, W, 3) uint8."""
    return np.array(pil_image.convert("RGB"), dtype=np.uint8)


def numpy_rgb_to_base64_png(rgb_array: np.ndarray) -> str:
    """Encode an RGB numpy array as a base64 PNG string for the frontend."""
    pil_img = Image.fromarray(rgb_array.astype(np.uint8))
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def numpy_gray_to_base64_png(gray_array: np.ndarray) -> str:
    """Encode a 2-D grayscale numpy array as a base64 PNG string."""
    pil_img = Image.fromarray(gray_array.astype(np.uint8), mode="L")
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


# ---------------------------------------------------------------------------
# Processing operations
# ---------------------------------------------------------------------------

def to_grayscale(pil_image: Image.Image) -> dict:
    """
    Convert image to grayscale.
    Returns a dict with base64 image and metadata.
    """
    rgb = pil_to_numpy_rgb(pil_image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)  # RGB → grayscale
    return {
        "image": numpy_gray_to_base64_png(gray),
        "description": "Grayscale: converts each pixel to a single brightness value "
                       "using luminance weights (R×0.299 + G×0.587 + B×0.114)."
    }


def to_hsv(pil_image: Image.Image) -> dict:
    """
    Convert image to HSV and return a viewable representation.

    OpenCV HSV ranges: H in [0,179], S in [0,255], V in [0,255].
    For display we scale H to [0,255] so the full colour wheel is visible.
    The returned image is converted back to RGB so browsers can render it.
    """
    rgb = pil_to_numpy_rgb(pil_image)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)        # OpenCV needs BGR
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)        # → HSV

    # Scale H channel from [0,179] to [0,255] for a full-range display
    hsv_display = hsv.copy().astype(np.float32)
    hsv_display[:, :, 0] = hsv_display[:, :, 0] * (255.0 / 179.0)
    hsv_display = np.clip(hsv_display, 0, 255).astype(np.uint8)

    # Convert the displayable HSV back to BGR then to RGB for PNG encoding
    bgr_display = cv2.cvtColor(hsv_display, cv2.COLOR_HSV2BGR)
    rgb_display = cv2.cvtColor(bgr_display, cv2.COLOR_BGR2RGB)

    return {
        "image": numpy_rgb_to_base64_png(rgb_display),
        "description": (
            "HSV (Hue, Saturation, Value): separates colour information (H) from "
            "lighting (V). Useful for isolating leaf colour under varying illumination. "
            "The H channel is scaled to [0–255] for display."
        )
    }


def apply_gaussian_blur(pil_image: Image.Image, kernel_size: int = 15) -> dict:
    """
    Apply Gaussian blur to smooth the image and reduce noise.
    kernel_size must be a positive odd integer.
    """
    if kernel_size % 2 == 0:
        kernel_size += 1  # ensure odd
    kernel_size = max(3, min(kernel_size, 31))  # clamp to [3, 31]

    rgb = pil_to_numpy_rgb(pil_image)
    blurred = cv2.GaussianBlur(rgb, (kernel_size, kernel_size), 0)
    return {
        "image": numpy_rgb_to_base64_png(blurred),
        "description": (
            f"Gaussian Blur (kernel {kernel_size}×{kernel_size}): averages each pixel "
            "with its neighbours using a bell-curve (Gaussian) weighting. "
            "Reduces noise and fine texture while preserving overall structure."
        )
    }


def apply_sharpen(pil_image: Image.Image) -> dict:
    """
    Apply an unsharp-mask-style sharpening filter.
    Uses a Laplacian-based kernel to enhance edges.
    """
    rgb = pil_to_numpy_rgb(pil_image)

    # Unsharp mask: sharpened = original + (original - blurred) * amount
    blurred = cv2.GaussianBlur(rgb, (9, 9), 0)
    sharpened = cv2.addWeighted(rgb, 1.5, blurred, -0.5, 0)
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)

    return {
        "image": numpy_rgb_to_base64_png(sharpened),
        "description": (
            "Sharpening (unsharp mask): enhances edges by amplifying the difference "
            "between the original and a blurred version. "
            "Makes leaf veins and disease spots more prominent."
        )
    }


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

SUPPORTED_OPERATIONS = {"grayscale", "hsv", "gaussian_blur", "sharpen"}


def process_image(pil_image: Image.Image, operation: str) -> dict:
    """
    Dispatch to the appropriate processing function.

    Parameters
    ----------
    pil_image : PIL.Image.Image
        The uploaded image (any mode; will be converted internally).
    operation : str
        One of: 'grayscale', 'hsv', 'gaussian_blur', 'sharpen'.

    Returns
    -------
    dict with keys:
        image       – base64-encoded PNG string
        description – human-readable explanation of the operation
    """
    if operation not in SUPPORTED_OPERATIONS:
        raise ValueError(
            f"Unknown operation '{operation}'. "
            f"Supported: {sorted(SUPPORTED_OPERATIONS)}"
        )

    if operation == "grayscale":
        return to_grayscale(pil_image)
    elif operation == "hsv":
        return to_hsv(pil_image)
    elif operation == "gaussian_blur":
        return apply_gaussian_blur(pil_image)
    elif operation == "sharpen":
        return apply_sharpen(pil_image)
