import argparse, random
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from .config import TRAIN_DIR, OUTPUT_DIR, CLASSES
from .data import collect_samples
from .preprocessing.pipeline import PREPROCESS_MODES, preprocess_dataset_image


def main():
    parser = argparse.ArgumentParser(description="Create a visual comparison of DIP preprocessing variants")
    parser.add_argument("--class-name", choices=CLASSES, default="happy")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    samples = [s for s in collect_samples(TRAIN_DIR) if CLASSES[s[1]] == args.class_name]
    if not samples:
        raise RuntimeError("No sample found for selected class")
    path, _ = random.Random(args.seed).choice(samples)
    with Image.open(path) as im:
        variants = [preprocess_dataset_image(im, 48, mode) for mode in PREPROCESS_MODES]
    panels = []
    for mode, result in zip(PREPROCESS_MODES, variants):
        enlarged = cv2.resize(result["enhanced"], (240, 240), interpolation=cv2.INTER_NEAREST)
        panel = cv2.cvtColor(enlarged, cv2.COLOR_GRAY2BGR)
        cv2.putText(panel, mode, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1, cv2.LINE_AA)
        panels.append(panel)
    original = np.asarray(Image.open(path).convert("L"))
    original = cv2.resize(original, (240, 240), interpolation=cv2.INTER_NEAREST)
    original = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
    cv2.putText(original, "original", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1, cv2.LINE_AA)
    canvas = np.hstack([original] + panels)
    out = OUTPUT_DIR / f"preprocessing_comparison_{args.class_name}.png"
    cv2.imwrite(str(out), canvas)
    print(f"Saved preprocessing comparison: {out}")
    print("Columns: original | baseline | clahe | gaussian_clahe")

if __name__ == "__main__":
    main()
