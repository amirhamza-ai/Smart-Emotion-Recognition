"""Final held-out test evaluation for the selected CNN, SVM-HOG and KNN-HOG models.

Model/preprocessing selection is made from saved validation results only. The test
split is loaded here once for final reporting and is never used for selection.
"""
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from skimage.feature import hog
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader

from .config import TEST_DIR, OUTPUT_DIR, CLASSES, IMG_SIZE
from .data import collect_samples, FERImageDataset
from .predict import load_cnn, load_classical
from .preprocessing.pipeline import preprocess_dataset_image
from PIL import Image


def _read_json(path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _choose_cnn_mode():
    candidates = []
    for mode in ("baseline", "clahe", "gaussian_clahe"):
        d = _read_json(OUTPUT_DIR / f"cnn_results_{mode}.json")
        if d and "best_validation_macro_f1" in d:
            candidates.append((d["best_validation_macro_f1"], d.get("validation_accuracy_at_best_f1", 0), mode))
    if not candidates:
        raise FileNotFoundError("No CNN validation result files found in outputs/")
    return max(candidates)[2]


def _choose_classical_mode(model_name):
    candidates = []
    for mode in ("baseline", "clahe", "gaussian_clahe"):
        d = _read_json(OUTPUT_DIR / f"classical_validation_results_{mode}.json")
        if d and model_name in d:
            m = d[model_name]
            candidates.append((m["validation_macro_f1"], m.get("validation_accuracy", 0), mode))
    if not candidates:
        raise FileNotFoundError(f"No validation results found for {model_name}")
    return max(candidates)[2]


def _save_confusion(name, y_true, y_pred, accuracy, macro_f1):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES)))
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"{name} Test Confusion Matrix | Acc={accuracy:.3f} | Macro-F1={macro_f1:.3f}")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"confusion_matrix_{name.lower()}.png", dpi=160)
    plt.close(fig)


def _record(name, mode, y_true, y_pred):
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    report = classification_report(y_true, y_pred, labels=range(len(CLASSES)),
                                   target_names=CLASSES, zero_division=0)
    (OUTPUT_DIR / f"classification_report_{name.lower()}.txt").write_text(report, encoding="utf-8")
    _save_confusion(name, y_true, y_pred, acc, macro_f1)
    return {"model": name, "preprocess_mode": mode, "test_accuracy": acc,
            "test_macro_f1": macro_f1, "test_images": len(y_true)}


def main():
    samples = collect_samples(TEST_DIR)
    y_true = np.asarray([label for _, label in samples], dtype=np.int64)
    results = {}

    cnn_mode = _choose_cnn_mode()
    cnn, device = load_cnn(f"emotion_cnn_{cnn_mode}.pth")
    loader = DataLoader(
        FERImageDataset(samples, train=False, preprocess_mode=cnn_mode),
        batch_size=256, shuffle=False, num_workers=0
    )
    preds = []
    cnn.eval()
    with torch.inference_mode():
        for x, _ in loader:
            logits = cnn(x.to(device))
            preds.extend(logits.argmax(1).cpu().numpy().tolist())
    results["CNN"] = _record("CNN", cnn_mode, y_true, np.asarray(preds))

    for model_name, display_name in (("svm_hog", "SVM-HOG"), ("knn_hog", "KNN-HOG")):
        mode = _choose_classical_mode(model_name)
        bundle = load_classical(model_name, mode)
        hp = bundle.get("hog", {})
        features = []
        for path, _ in samples:
            with Image.open(path) as im:
                stages = preprocess_dataset_image(im, IMG_SIZE, mode)
            features.append(hog(
                stages["enhanced"], orientations=hp.get("orientations", 9),
                pixels_per_cell=tuple(hp.get("pixels_per_cell", [8, 8])),
                cells_per_block=tuple(hp.get("cells_per_block", [2, 2])),
                block_norm="L2-Hys", feature_vector=True
            ))
        X = np.asarray(features, dtype=np.float32)
        pred = bundle["model"].predict(X)
        results[display_name] = _record(display_name, mode, y_true, pred)

    payload = {"test_images": len(samples), "classes": CLASSES, "models": results,
               "selection_basis": "validation_macro_f1", "test_used_for_selection": False}
    (OUTPUT_DIR / "final_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print("Final reports and confusion matrices saved in outputs/")


if __name__ == "__main__":
    main()
