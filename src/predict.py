import cv2
import numpy as np
import torch
import joblib
from PIL import Image
from skimage.feature import hog

from .config import MODEL_DIR, CLASSES
from .model import EmotionCNN
from .dip import detect_largest_face
from .preprocessing.pipeline import preprocess_external_image


def load_cnn(model_name="emotion_cnn_baseline.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = MODEL_DIR / model_name
    if not path.exists():
        raise FileNotFoundError(f"CNN checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location=device)
    if "model_state" not in checkpoint:
        raise ValueError(f"Invalid CNN checkpoint (missing model_state): {path}")
    model = EmotionCNN().to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    model.preprocess_mode = checkpoint.get("preprocess_mode", "baseline")
    model.checkpoint_classes = checkpoint.get("classes", CLASSES)
    if list(model.checkpoint_classes) != list(CLASSES):
        raise ValueError("Checkpoint class order does not match project classes")
    return model, device


def predict_bgr(frame, model, device, use_face_detection=True):
    if frame is None or frame.size == 0:
        raise ValueError("Invalid input frame")
    box = detect_largest_face(frame) if use_face_detection else None
    stages = preprocess_external_image(
        frame, face_box=box, output_size=48,
        mode=getattr(model, "preprocess_mode", "baseline")
    )
    tensor = torch.from_numpy(stages["model_input"]).float().unsqueeze(0).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(tensor)
        scores = torch.softmax(logits, dim=1)[0].cpu().numpy()
    idx = int(scores.argmax())
    return CLASSES[idx], float(scores[idx]), scores, stages, box


def predict_pil(pil_image, model, device):
    rgb = np.asarray(pil_image.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return predict_bgr(bgr, model, device, use_face_detection=True)


def load_classical(name, preprocess_mode="baseline"):
    if name not in ("svm_hog", "knn_hog"):
        raise ValueError("Model name must be svm_hog or knn_hog")
    path = MODEL_DIR / f"{name}_{preprocess_mode}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Classical model not found: {path}")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(f"Invalid classical model bundle: {path}")
    if list(bundle.get("classes", CLASSES)) != list(CLASSES):
        raise ValueError("Classical model class order does not match project classes")
    return bundle


def predict_classical_bgr(frame, classifier_bundle):
    if frame is None or frame.size == 0:
        raise ValueError("Invalid input frame")
    box = detect_largest_face(frame)
    mode = classifier_bundle.get("preprocess_mode", "baseline")
    stages = preprocess_external_image(frame, face_box=box, output_size=48, mode=mode)
    hp = classifier_bundle.get("hog", {})
    feat = hog(
        stages["enhanced"], orientations=hp.get("orientations", 9),
        pixels_per_cell=tuple(hp.get("pixels_per_cell", [8, 8])),
        cells_per_block=tuple(hp.get("cells_per_block", [2, 2])),
        block_norm="L2-Hys", feature_vector=True
    ).astype(np.float32).reshape(1, -1)
    classifier = classifier_bundle["model"]
    pred = int(classifier.predict(feat)[0])
    # These are decision values, not calibrated probabilities.
    raw_scores = None
    if hasattr(classifier, "decision_function"):
        raw_scores = np.asarray(classifier.decision_function(feat)).reshape(-1)
    elif hasattr(classifier, "predict_proba"):
        raw_scores = np.asarray(classifier.predict_proba(feat)).reshape(-1)
    return CLASSES[pred], stages, box, raw_scores
