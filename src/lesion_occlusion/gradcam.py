"""Grad-CAM and the share of its mass that falls on the lesion."""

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
        layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, inputs, output):
        self._activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self._gradients = grad_output[0].detach()

    def __call__(self, images: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Return the malignancy scores and Grad-CAM maps at input resolution.

        Each map explains the predicted class: malignant when the logit is
        positive, benign otherwise.
        """
        self.model.zero_grad(set_to_none=True)
        logits = self.model(images).squeeze(1)
        (logits * torch.sign(logits.detach())).sum().backward()
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=images.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
        cam = cam / cam.flatten(1).amax(dim=1).clamp_min(1e-8)[:, None, None]
        return torch.sigmoid(logits).detach().cpu().numpy(), cam.cpu().numpy()


def mass_in_region(cam: np.ndarray, region: np.ndarray) -> float:
    total = cam.sum()
    return float(cam[region].sum() / total) if total > 0 else 0.0
