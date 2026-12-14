"""DIP utilities. Model-facing transforms live in the shared preprocessing pipeline."""
from functools import lru_cache
import cv2
from .preprocessing.pipeline import preprocess_external_image


def process_face(image_bgr_or_gray, face_box=None, output_size=48, mode="baseline"):
    return preprocess_external_image(image_bgr_or_gray, face_box, output_size, mode)


@lru_cache(maxsize=1)
def _face_detector():
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f"Could not load Haar Cascade: {cascade_path}")
    return detector


def detect_largest_face(frame_bgr):
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Input frame is empty")
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    faces = _face_detector().detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(35, 35)
    )
    if len(faces) == 0:
        return None
    return tuple(max(faces, key=lambda b: b[2] * b[3]))
