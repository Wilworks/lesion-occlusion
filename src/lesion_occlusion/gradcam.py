"""Grad-CAM for the malignant output and measures of where its weight falls."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class GradCAM:
    def __init__(self, model: nn.Module, layer: nn.Module):
        self.model = model
        self._activations = None
        self._gradients = None
        layer.register_forward_hook(self._save_activations)

    def _save_activations(self, module, inputs, output):
        self._activations = output.detach()
        if output.requires_grad:
            output.register_hook(self._save_gradients)

    def _save_gradients(self, grad):
        self._gradients = grad.detach()

    def __call__(self, images: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Return malignancy probabilities and Grad-CAM maps at input resolution.

        Every map explains the malignant logit, whatever the prediction, so
        maps from different conditions answer the same question. Maps are
        rectified and scaled to a maximum of 1; a map with no positive
        evidence is all zeros.
        """
        self.model.zero_grad(set_to_none=True)
        logits = self.model(images).squeeze(1)
        logits.sum().backward()
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=images.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
        cam = cam / cam.flatten(1).amax(dim=1).clamp_min(1e-8)[:, None, None]
        return torch.sigmoid(logits).detach().float().cpu().numpy(), cam.float().cpu().numpy()


def cam_share(cam: np.ndarray, region: np.ndarray, tissue: np.ndarray) -> float:
    """Share of the map's weight inside the breast that falls in ``region``; NaN for an empty map."""
    total = cam[tissue].sum()
    return float(cam[region & tissue].sum() / total) if total > 0 else float("nan")


def cam_ratio(cam: np.ndarray, region: np.ndarray, tissue: np.ndarray) -> float:
    """``cam_share`` divided by the region's share of the breast area; 1 means no more than chance."""
    area = (region & tissue).sum() / tissue.sum()
    return cam_share(cam, region, tissue) / area if area > 0 else float("nan")


def peak_in(cam: np.ndarray, region: np.ndarray, tissue: np.ndarray) -> float:
    """1 if the map's maximum within the breast lies in ``region``, 0 if not, NaN for an empty map."""
    inside = np.where(tissue, cam, -1.0)
    if inside.max() <= 0:
        return float("nan")
    return float(region.flat[int(np.argmax(inside))])


def hotspot(cam: np.ndarray, tissue: np.ndarray, exclude: np.ndarray, area: int) -> np.ndarray:
    """The ``area`` breast pixels with the highest map values, outside ``exclude``.

    Returns an empty mask for an empty map.
    """
    allowed = tissue & ~exclude
    values = np.where(allowed, cam, -1.0).ravel()
    area = min(int(area), int(allowed.sum()))
    region = np.zeros(cam.size, dtype=bool)
    if area <= 0 or values.max() <= 0:
        return region.reshape(cam.shape)
    top = np.argpartition(values, -area)[-area:]
    region[top[values[top] > 0]] = True
    return region.reshape(cam.shape)
