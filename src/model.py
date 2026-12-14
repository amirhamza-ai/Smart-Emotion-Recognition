import torch
from torch import nn
from .config import NUM_CLASSES

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout) if dropout else nn.Identity(),
        )

    def forward(self, x):
        return self.block(x)

class EmotionCNN(nn.Module):
    """Compact CNN for 48x48 grayscale FER images."""
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 64, 0.08),       # 48 -> 24
            ConvBlock(64, 128, 0.12),     # 24 -> 12
            ConvBlock(128, 256, 0.18),    # 12 -> 6
            nn.Conv2d(256, 384, 3, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(384, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.45),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
