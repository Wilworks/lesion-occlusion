"""Mammogram loading, orientation, cropping and resizing."""

from __future__ import annotations

import cv2
import numpy as np

IMAGE_SIZE = (1024, 512)


def crop_mask(image: np.ndarray) -> np.ndarray:
    """Region used to crop each mammogram: Otsu threshold and the largest bright component.

    Kept unchanged so that the cache, and so the trained models' inputs, stay
    reproducible. It can include film border strips and miss fatty tissue, so
    it is not used as the breast mask; see ``breast_mask``.
    """
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if count <= 1:
        return np.ones_like(image, dtype=bool)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest


def chest_wall_on_left(foreground: np.ndarray) -> bool:
    """Whether the chest wall is on the left, judged by which outer tenth holds more tissue."""
    band = max(1, foreground.shape[1] // 10)
    return foreground[:, :band].mean() >= foreground[:, -band:].mean()


def _edge_run(coverage: np.ndarray, threshold: float, limit: int) -> int:
    """Length of the run of near-full lines from an edge, or 0 if it is too deep to be a film strip."""
    n = 0
    while n < len(coverage) and coverage[n] > threshold:
        n += 1
    return n if n <= limit else 0


def remove_border_strips(foreground: np.ndarray, coverage: float = 0.8, max_fraction: float = 0.06) -> np.ndarray:
    """Clear thin bands along the top, bottom and non-chest-wall edges that are almost fully on.

    Film borders show up as such bands; breast tissue rarely spans a whole row
    or column at the edge, and when it does (a large breast filling the frame)
    the run is deeper than ``max_fraction`` and is kept.
    """
    out = foreground.copy()
    height, width = foreground.shape
    rows, cols = foreground.mean(axis=1), foreground.mean(axis=0)
    top = _edge_run(rows, coverage, int(max_fraction * height))
    bottom = _edge_run(rows[::-1], coverage, int(max_fraction * height))
    out[:top] = False
    out[height - bottom :] = False
    if chest_wall_on_left(foreground):
        side = _edge_run(cols[::-1], coverage, int(max_fraction * width))
        out[:, width - side :] = False
    else:
        side = _edge_run(cols, coverage, int(max_fraction * width))
        out[:, :side] = False
    return out


def breast_mask(image: np.ndarray, threshold: int = 20, strip_fraction: float = 0.05, regrow: int = 12) -> np.ndarray:
    """Segment the breast in a cached mammogram.

    The background of the digitised films is close to zero, so a low fixed
    threshold separates breast, fat included, from background. Film border
    strips are removed, thin attachments are cut by an opening whose width is
    ``strip_fraction`` of the image width, the largest component is kept, the
    skin edge is regrown within the thresholded image and holes are filled.
    """
    height, width = image.shape
    foreground = cv2.GaussianBlur(image, (5, 5), 0) > threshold
    foreground = remove_border_strips(foreground)
    size = max(3, int(round(strip_fraction * width)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    opened = cv2.morphologyEx(foreground.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(opened)
    if count <= 1:
        return foreground
    mask = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)

    step = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    allowed = foreground.astype(np.uint8)
    for _ in range(regrow // 2):
        mask = cv2.dilate(mask, step) & allowed

    count, labels = cv2.connectedComponents((1 - mask).astype(np.uint8))
    outside = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    holes = ~np.isin(labels, outside) & (labels > 0)
    return (mask > 0) | holes


def prepare(image: np.ndarray, mask: np.ndarray, side: str, size: tuple[int, int] = IMAGE_SIZE):
    """Flip to a left-facing breast, crop to the breast and resize.

    Returns the image, the lesion mask and the breast mask at ``size``
    (height, width). The breast mask always contains the lesion.
    """
    if side.upper().startswith("R"):
        image = np.ascontiguousarray(image[:, ::-1])
        mask = np.ascontiguousarray(mask[:, ::-1])

    region = crop_mask(image)
    rows = np.flatnonzero(region.any(axis=1))
    cols = np.flatnonzero(region.any(axis=0))
    top, bottom = rows[0], rows[-1] + 1
    left, right = cols[0], cols[-1] + 1

    height, width = size
    crop = slice(top, bottom), slice(left, right)
    image = cv2.resize(image[crop], (width, height), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask[crop].astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
    return image, mask, breast_mask(image) | mask
