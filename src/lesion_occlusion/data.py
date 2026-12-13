"""Datasets over the preprocessed cache."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = 0.449
IMAGENET_STD = 0.226


def read_mask(path: Path) -> np.ndarray:
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 127


def to_tensor(image: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(image.astype(np.float32) / 255.0)
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x.unsqueeze(0).repeat(3, 1, 1)


class MammogramDataset(Dataset):
    """Images, labels and masks from the cache.

    ``transform`` acts on the uint8 image, lesion mask and tissue mask
    together and returns the image to be fed to the model.
    """

    def __init__(self, cache_dir: Path, split: str | None = None, transform: Callable | None = None):
        self.cache_dir = Path(cache_dir)
        table = pd.read_csv(self.cache_dir / "metadata.csv")
        self.table = table if split is None else table[table["split"] == split].reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.table)

    def load(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        name = self.table.at[index, "file"]
        image = cv2.imread(str(self.cache_dir / "images" / name), cv2.IMREAD_GRAYSCALE)
        lesion = read_mask(self.cache_dir / "lesions" / name)
        tissue = read_mask(self.cache_dir / "tissue" / name)
        return image, lesion, tissue

    def __getitem__(self, index: int):
        image, lesion, tissue = self.load(index)
        if self.transform is not None:
            image = self.transform(image, lesion, tissue)
        label = torch.tensor(float(self.table.at[index, "malignant"]))
        return to_tensor(image), label


class TrainAugment:
    """Light geometric and intensity augmentation suited to mammograms."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, image: np.ndarray, lesion: np.ndarray, tissue: np.ndarray) -> np.ndarray:
        if self.rng.random() < 0.5:
            image = image[::-1]
        height, width = image.shape
        angle = self.rng.uniform(-10, 10)
        scale = self.rng.uniform(0.9, 1.1)
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
        image = cv2.warpAffine(np.ascontiguousarray(image), matrix, (width, height), borderValue=0)
        gamma = self.rng.uniform(0.8, 1.25)
        image = (255.0 * (image / 255.0) ** gamma).astype(np.uint8)
        return image
