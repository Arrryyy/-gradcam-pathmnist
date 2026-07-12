"""One interface over three attribution methods (GradCAM, Integrated
Gradients, Occlusion), all backed by captum, so callers don't need to know
the per-method API differences.
"""

import matplotlib.cm as cm
import numpy as np
import torch
from captum.attr import IntegratedGradients, LayerAttribution, LayerGradCam, Occlusion

from src.data import IMAGENET_MEAN, IMAGENET_STD

METHODS = ("gradcam", "integrated_gradients", "occlusion")


def _normalize(attr: np.ndarray) -> np.ndarray:
    """Clip to non-negative and rescale so the map sums to 1 (a probability
    mass over pixels), which is what the pointing-game metric expects."""
    attr = np.clip(attr, a_min=0, a_max=None)
    total = attr.sum()
    if total <= 0:
        return np.full_like(attr, 1.0 / attr.size)
    return attr / total


def get_attribution(method: str, model: torch.nn.Module, input_tensor: torch.Tensor,
                     target: int = 0, target_layer=None) -> np.ndarray:
    """Compute a pixel attribution map for a single image.

    input_tensor: 1xCxHxW, already normalized, on the same device as model.
    target: output index to explain (0 for a single-logit binary classifier).
    Returns an HxW numpy array, non-negative, summing to 1.
    """
    model.eval()
    input_tensor = input_tensor.clone().requires_grad_(True)
    h, w = input_tensor.shape[-2:]

    if method == "gradcam":
        layer = target_layer or model.layer4[-1]
        attr = LayerGradCam(model, layer).attribute(input_tensor, target=target, relu_attributions=True)
        attr = LayerAttribution.interpolate(attr, (h, w))
        attr = attr.squeeze().detach().cpu().numpy()
    elif method == "integrated_gradients":
        ig = IntegratedGradients(model)
        attr = ig.attribute(input_tensor, target=target,
                             baselines=torch.zeros_like(input_tensor), n_steps=32)
        attr = attr.squeeze(0).abs().sum(0).detach().cpu().numpy()
    elif method == "occlusion":
        occ = Occlusion(model)
        attr = occ.attribute(input_tensor, target=target,
                              sliding_window_shapes=(3, 32, 32), strides=(3, 16, 16))
        attr = attr.squeeze(0).abs().sum(0).detach().cpu().numpy()
    else:
        raise ValueError(f"unknown attribution method: {method!r}, expected one of {METHODS}")

    return _normalize(attr)


def denormalize(image_tensor: torch.Tensor) -> np.ndarray:
    """CxHxW ImageNet-normalized tensor -> HxWx3 numpy array in [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    image = image_tensor.detach().cpu() * std + mean
    return image.clamp(0, 1).permute(1, 2, 0).numpy()


def overlay_heatmap(image: np.ndarray, attribution: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """image: HxWx3 in [0,1]. attribution: HxW, any non-negative scale.
    Returns an HxWx3 heatmap-over-image blend in [0,1]."""
    peak = attribution.max()
    scaled = attribution / peak if peak > 0 else attribution
    heatmap = cm.jet(scaled)[..., :3]
    return np.clip((1 - alpha) * image + alpha * heatmap, 0, 1)
