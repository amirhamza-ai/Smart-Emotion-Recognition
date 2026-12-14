import random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageEnhance, ImageOps
from .config import IMG_SIZE, CLASSES
from .preprocessing.pipeline import preprocess_dataset_image, PREPROCESS_MODES


class FERImageDataset(Dataset):
    def __init__(self, samples, train=False, preprocess_mode="baseline"):
        if preprocess_mode not in PREPROCESS_MODES:
            raise ValueError(f"Unsupported preprocessing mode: {preprocess_mode}")
        self.samples = samples
        self.train = train
        self.preprocess_mode = preprocess_mode

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("L")

        # Augmentation is applied only to training samples and before deterministic DIP.
        if self.train:
            if random.random() < 0.5:
                image = ImageOps.mirror(image)
            if random.random() < 0.30:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
            if random.random() < 0.25:
                image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))

        stages = preprocess_dataset_image(image, IMG_SIZE, self.preprocess_mode)
        tensor = torch.from_numpy(stages["model_input"]).unsqueeze(0)
        return tensor, int(label)


def collect_samples(root):
    samples = []
    for label, class_name in enumerate(CLASSES):
        folder = root / class_name
        if not folder.exists():
            raise FileNotFoundError(f"Missing class folder: {folder}")
        paths = sorted([p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}])
        samples.extend((p, label) for p in paths)
    if not samples:
        raise RuntimeError(f"No images found in {root}")
    return samples
