import argparse
import json
import random

import joblib
import numpy as np
from PIL import Image
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .config import TRAIN_DIR, MODEL_DIR, OUTPUT_DIR, CLASSES, IMG_SIZE
from .data import collect_samples
from .preprocessing.pipeline import preprocess_dataset_image, PREPROCESS_MODES


def stratified_sample(samples, limit, seed=42):
    """Return exactly `limit` samples with proportional per-class quotas."""
    if limit is None or limit <= 0 or len(samples) <= limit:
        return list(samples)
    if limit < len(CLASSES):
        raise ValueError(f"limit must be at least {len(CLASSES)} to represent every class")

    groups = {i: [sample for sample in samples if sample[1] == i] for i in range(len(CLASSES))}
    total = len(samples)
    exact = {label: limit * len(group) / total for label, group in groups.items()}
    quotas = {label: int(exact[label]) for label in groups}
    remaining = limit - sum(quotas.values())
    order = sorted(groups, key=lambda label: exact[label] - quotas[label], reverse=True)
    for label in order[:remaining]:
        quotas[label] += 1

    rng = random.Random(seed)
    chosen = []
    for label, group in groups.items():
        n = min(quotas[label], len(group))
        chosen.extend(rng.sample(group, n))
    rng.shuffle(chosen)
    if len(chosen) != limit:
        raise RuntimeError(f"Stratified sampler returned {len(chosen)} samples; expected {limit}")
    return chosen


def load_features(samples, mode, limit=None, seed=42):
    samples = stratified_sample(samples, limit, seed)
    X, y = [], []
    for path, label in samples:
        with Image.open(path) as im:
            stages = preprocess_dataset_image(im, IMG_SIZE, mode)
        X.append(stages["enhanced"])
        y.append(label)
    return np.asarray(X, dtype=np.uint8), np.asarray(y, dtype=np.int64)


def hog_features(images):
    return np.asarray([
        hog(im, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
            block_norm="L2-Hys", feature_vector=True)
        for im in images
    ], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description="Train HOG + classical Pattern Recognition models")
    parser.add_argument("--preprocess", choices=PREPROCESS_MODES, default="baseline")
    parser.add_argument("--limit", type=int, default=9000,
                        help="Training subset size; use 0 for all training samples")
    args = parser.parse_args()

    all_samples = collect_samples(TRAIN_DIR)
    train_samples, val_samples = train_test_split(
        all_samples, test_size=0.12, random_state=42,
        stratify=[label for _, label in all_samples]
    )
    limit = args.limit if args.limit > 0 else None
    Xtr, ytr = load_features(train_samples, args.preprocess, limit=limit)
    Xval, yval = load_features(val_samples, args.preprocess)
    print(f"Preprocessing: {args.preprocess} | train={len(ytr)} | validation={len(yval)}")
    print("Extracting HOG features...")
    Ftr, Fval = hog_features(Xtr), hog_features(Xval)
    n_components = min(96, Ftr.shape[0] - 1, Ftr.shape[1])
    if n_components < 1:
        raise RuntimeError("Not enough training samples to fit PCA")

    models = {
        "svm_hog": make_pipeline(
            StandardScaler(), PCA(n_components=n_components, random_state=42),
            LinearSVC(C=0.8, class_weight="balanced", dual="auto", max_iter=8000, random_state=42)
        ),
        "knn_hog": make_pipeline(
            StandardScaler(), PCA(n_components=n_components, random_state=42),
            KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1)
        ),
    }
    results = {}
    for name, model in models.items():
        print("Training", name)
        model.fit(Ftr, ytr)
        pred = model.predict(Fval)
        metrics = {
            "model": name, "preprocess_mode": args.preprocess,
            "validation_accuracy": float(accuracy_score(yval, pred)),
            "validation_macro_f1": float(f1_score(yval, pred, average="macro")),
            "train_subset_size": int(len(ytr)), "validation_size": int(len(yval)),
            "hog_feature_count": int(Ftr.shape[1]), "pca_components": int(n_components),
        }
        results[name] = metrics
        bundle = {
            "model": model, "preprocess_mode": args.preprocess,
            "classes": CLASSES,
            "hog": {"orientations": 9, "pixels_per_cell": [8, 8], "cells_per_block": [2, 2]},
        }
        # Always write the mode-specific checkpoint. The generic alias is only updated by baseline.
        joblib.dump(bundle, MODEL_DIR / f"{name}_{args.preprocess}.joblib")
        if args.preprocess == "baseline":
            joblib.dump(bundle, MODEL_DIR / f"{name}.joblib")
        report = classification_report(yval, pred, labels=range(len(CLASSES)),
                                       target_names=CLASSES, zero_division=0)
        (OUTPUT_DIR / f"{name}_validation_report_{args.preprocess}.txt").write_text(report, encoding="utf-8")
        print(json.dumps(metrics, indent=2))

    result_path = OUTPUT_DIR / f"classical_validation_results_{args.preprocess}.json"
    result_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    # This convenience file represents baseline only; do not let later experiments silently replace it.
    if args.preprocess == "baseline":
        (OUTPUT_DIR / "classical_validation_results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
