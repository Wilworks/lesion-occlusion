"""Mammogram loading, orientation, cropping and resizing."""

from __future__ import annotations

import cv2
import numpy as np

IMAGE_SIZE = (1024, 512)


def breast_mask(image: np.ndarray) -> np.ndarray:
    """Segment the breast as the largest bright connected region."""
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if count <= 1:
        return np.ones_like(image, dtype=bool)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest


def prepare(image: np.ndarray, mask: np.ndarray, side: str, size: tuple[int, int] = IMAGE_SIZE):
    """Flip to a left-facing breast, crop to the breast and resize.

    Returns the image, the lesion mask and the breast mask at ``size``
    (height, width).
    """
    if side.upper().startswith("R"):
        image = np.ascontiguousarray(image[:, ::-1])
        mask = np.ascontiguousarray(mask[:, ::-1])

    tissue = breast_mask(image)
    rows = np.flatnonzero(tissue.any(axis=1))
    cols = np.flatnonzero(tissue.any(axis=0))
    top, bottom = rows[0], rows[-1] + 1
    left, right = cols[0], cols[-1] + 1

    height, width = size
    crop = slice(top, bottom), slice(left, right)
    image = cv2.resize(image[crop], (width, height), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask[crop].astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
    tissue = cv2.resize(tissue[crop].astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
    return image, mask, tissue
