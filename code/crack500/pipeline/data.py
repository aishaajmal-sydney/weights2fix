"""Data loading for list-file datasets (Crack500 format):
each line of train.txt / val.txt / test.txt is "image_path mask_path", relative to data_root.
Images and masks are resized to the fixed protocol size (448x448), as in Chen et al."""
from __future__ import annotations

import os

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def read_pairs(data_root: str, list_file: str, limit: int | None = None) -> list[tuple[str, str]]:
    pairs = []
    with open(os.path.join(data_root, list_file)) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                pairs.append((os.path.join(data_root, parts[0]), os.path.join(data_root, parts[1])))
    return pairs[:limit] if limit else pairs


def load_image(path: str, size: int) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)


def load_mask(path: str, size: int) -> np.ndarray:
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    m = cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
    return (m > 127).astype(np.uint8)


def normalize(img_rgb: np.ndarray) -> np.ndarray:
    return (img_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD


class CrackPairs:
    """torch-style dataset; augmentation = the fixed protocol (colour jitter + horizontal flip)."""

    def __init__(self, pairs, size: int, augment: list[str] | None = None):
        self.pairs, self.size, self.augment = pairs, size, set(augment or [])

    def __len__(self):
        return len(self.pairs)

    @staticmethod
    def _rand(n=1):
        import torch  # torch RNG is seeded correctly in every DataLoader worker
        return torch.rand(n).numpy()

    def _color_jitter(self, img):
        # brightness / contrast / saturation in [0.8, 1.2] (torchvision ColorJitter(0.2, 0.2, 0.2) style)
        img = img.astype(np.float32)
        b, c, s = 0.8 + 0.4 * self._rand(3)
        img = img * b
        mean = img.mean()
        img = (img - mean) * c + mean
        gray = img.mean(axis=2, keepdims=True)
        img = (img - gray) * s + gray
        return np.clip(img, 0, 255).astype(np.uint8)

    def __getitem__(self, i):
        import torch
        ip, mp = self.pairs[i]
        img, m = load_image(ip, self.size), load_mask(mp, self.size)
        if "hflip" in self.augment and self._rand()[0] < 0.5:
            img, m = img[:, ::-1], m[:, ::-1]
        if "color_jitter" in self.augment:
            img = self._color_jitter(img)
        x = torch.from_numpy(normalize(np.ascontiguousarray(img)).transpose(2, 0, 1))
        y = torch.from_numpy(np.ascontiguousarray(m)[None].astype(np.float32))
        return x, y
