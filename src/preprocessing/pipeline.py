from __future__ import annotations

from typing import Optional
import cv2
import numpy as np
from PIL import Image

PREPROCESS_MODES = ("baseline", "clahe", "gaussian_clahe")


def _validate_mode(mode: str) -> str:
    if mode not in PREPROCESS_MODES:
        raise ValueError(f"Unknown preprocessing mode {mode!r}; choose from {PREPROCESS_MODES}")
    return mode


def _enhance_and_resize(gray: np.ndarray, output_size: int, mode: str) -> dict:
    """Common deterministic path after grayscale conversion / optional face crop."""
    mode = _validate_mode(mode)
    if gray is None or gray.size == 0:
        raise ValueError("The input image is empty or invalid")
    if gray.ndim != 2:
        raise ValueError("Expected a single-channel grayscale image")

    # Keep the same 48x48 bilinear resize used by the original CNN training.
    resized = np.asarray(Image.fromarray(gray).resize((output_size, output_size), Image.Resampling.BILINEAR), dtype=np.uint8)
    gaussian = resized.copy()
    enhanced = resized.copy()

    if mode == "gaussian_clahe":
        gaussian = cv2.GaussianBlur(resized, (3, 3), sigmaX=0.8)

    if mode in ("clahe", "gaussian_clahe"):
        source = gaussian if mode == "gaussian_clahe" else resized
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        enhanced = clahe.apply(source)

    normalized_01 = enhanced.astype(np.float32) / 255.0
    normalized = (normalized_01 - 0.5) / 0.5
    return {
        "resized": resized,
        "gaussian": gaussian,
        "enhanced": enhanced,
        "model_input": normalized.astype(np.float32),
        "mode": mode,
    }


def preprocess_dataset_image(image: Image.Image, output_size: int = 48, mode: str = "baseline") -> dict:
    """Preprocess FER-style dataset images. Dataset images are already face crops."""
    if image is None:
        raise ValueError("Dataset image is missing")
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    return _enhance_and_resize(gray, output_size, mode)


def preprocess_external_image(
    image_bgr_or_gray: np.ndarray,
    face_box: Optional[tuple] = None,
    output_size: int = 48,
    mode: str = "baseline",
) -> dict:
    """Preprocess upload/webcam image; optionally crop detected face, then use same path."""
    if image_bgr_or_gray is None or image_bgr_or_gray.size == 0:
        raise ValueError("Input image is empty")
    if image_bgr_or_gray.ndim == 3:
        gray = cv2.cvtColor(image_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    elif image_bgr_or_gray.ndim == 2:
        gray = image_bgr_or_gray.copy()
    else:
        raise ValueError("Expected a grayscale or BGR image")

    original_gray = gray.copy()
    cropped = gray.copy()
    if face_box is not None:
        x, y, w, h = map(int, face_box)
        if w <= 0 or h <= 0:
            raise ValueError("Invalid face bounding box")
        # Add a modest border, clipped safely to image boundaries.
        pad_x, pad_y = int(0.12 * w), int(0.12 * h)
        x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
        x1, y1 = min(gray.shape[1], x + w + pad_x), min(gray.shape[0], y + h + pad_y)
        cropped = gray[y0:y1, x0:x1]
        if cropped.size == 0:
            raise ValueError("Detected face crop is empty")

    stages = _enhance_and_resize(cropped, output_size, mode)
    stages.update({"gray": original_gray, "face_crop": cropped})
    return stages
