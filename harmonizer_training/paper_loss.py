"""DiffusionHarmonizer arXiv:2602.24096v2, equations (4) through (6)."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

# VGG16's last ReLU in each convolutional block. Equation (4) leaves the
# feature layers, their relative weights, and feature-size normalization open.
VGG16_LAYER_WEIGHTS = {3: 0.2, 8: 0.2, 15: 0.2, 22: 0.2, 29: 0.2}


@dataclass(frozen=True)
class TemporalFlow:
    """GT flow in pixels from t to t-1 and a [B, 1, H, W] visibility mask."""

    to_previous: Tensor
    visible: Tensor


def _backward_grid(flow: Tensor) -> tuple[Tensor, Tensor]:
    _, _, height, width = flow.shape
    x = torch.arange(width, device=flow.device, dtype=flow.dtype) + flow[:, 0]
    y = torch.arange(height, device=flow.device, dtype=flow.dtype)[:, None] + flow[:, 1]
    inside = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    x_normalized = x * (2.0 / max(width - 1, 1)) - 1
    y_normalized = y * (2.0 / max(height - 1, 1)) - 1
    grid = torch.stack((x_normalized, y_normalized), dim=-1)
    grid = grid.nan_to_num(nan=2.0, posinf=2.0, neginf=-2.0)
    return grid, inside.unsqueeze(1)


def _sample(image: Tensor, grid: Tensor) -> Tensor:
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


@torch.no_grad()
def flow_with_visibility(to_previous: Tensor, to_current: Tensor) -> TemporalFlow:
    """Use forward/backward consistency to approximate non-occlusion in Eq. (5)."""
    if to_previous.ndim != 4 or to_previous.shape[1] != 2 or to_previous.shape != to_current.shape:
        raise ValueError("Both flows must have the same [B, 2, H, W] shape")

    backward = to_previous.detach().float()
    grid, in_bounds = _backward_grid(backward)
    forward_at_match = _sample(to_current.detach().float(), grid)
    error = (backward + forward_at_match).square().sum(dim=1, keepdim=True)
    motion = (backward.square() + forward_at_match.square()).sum(dim=1, keepdim=True)
    consistent = torch.isfinite(error) & (error <= 0.01 * motion + 0.5)
    return TemporalFlow(backward, in_bounds & consistent)


def load_raft(device: torch.device | str) -> nn.Module:
    """Load the fixed Torchvision RAFT model used to construct visibility."""
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    raft = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2)
    return raft.to(device=device, dtype=torch.float32).eval().requires_grad_(False)


@torch.no_grad()
def estimate_gt_flow(raft: nn.Module, current_gt: Tensor, previous_gt: Tensor) -> TemporalFlow:
    """Use adjacent GT in [-1, 1]. The returned flow can be cached for training."""
    _check_rgb_pair(current_gt, previous_gt)
    with torch.autocast(device_type=current_gt.device.type, enabled=False):
        current = current_gt.float()
        previous = previous_gt.float()
        return flow_with_visibility(raft(current, previous)[-1], raft(previous, current)[-1])


def _check_rgb_pair(current: Tensor, other: Tensor) -> None:
    if current.ndim != 4 or current.shape[0] == 0 or current.shape[1] != 3 or current.shape != other.shape:
        raise ValueError("Paired images must have the same [B, 3, H, W] shape")


class HarmonizerPaperLoss(nn.Module):
    """Current RGB/VGG loss and optional adjacent-prediction temporal loss."""

    def __init__(self, vgg_features: nn.Sequential, layer_weights: Mapping[int, float] | None = None):
        super().__init__()
        weights = dict(VGG16_LAYER_WEIGHTS if layer_weights is None else layer_weights)
        if not weights or min(weights) < 0 or max(weights) >= len(vgg_features):
            raise ValueError("Select one or more valid indices in the VGG feature layers")
        if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()) or not any(weights.values()):
            raise ValueError("Layer weights must be finite, nonnegative, and include a positive weight")

        self.layer_weights = weights
        self.features = vgg_features[: max(weights) + 1].float().eval().requires_grad_(False)
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @classmethod
    def from_torchvision(cls, device: torch.device | str) -> "HarmonizerPaperLoss":
        from torchvision.models import VGG16_Weights, vgg16

        model = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        return cls(model.features).to(device=device)

    def _perceptual_loss(self, prediction: Tensor, target: Tensor, generator: torch.Generator | None) -> Tensor:
        height, width = prediction.shape[-2:]
        upper = min(512, height, width)
        if upper < 128:
            raise ValueError("Multi-scale perceptual crops require both image dimensions to be at least 128")

        rng_device = generator.device if generator is not None else "cpu"
        losses = []
        for pred, gt in zip(prediction.split(1), target.split(1), strict=True):
            size = int(torch.randint(128, upper + 1, (), device=rng_device, generator=generator))
            top = int(torch.randint(0, height - size + 1, (), device=rng_device, generator=generator))
            left = int(torch.randint(0, width - size + 1, (), device=rng_device, generator=generator))
            crop = (..., slice(top, top + size), slice(left, left + size))
            pred = (pred[crop].mul(0.5).add(0.5) - self.rgb_mean) / self.rgb_std
            gt = (gt[crop].mul(0.5).add(0.5) - self.rgb_mean) / self.rgb_std

            patch_loss = pred.new_zeros(())
            for index, layer in enumerate(self.features):
                pred = layer(pred)
                with torch.no_grad():
                    gt = layer(gt)
                if index in self.layer_weights:
                    patch_loss = patch_loss + self.layer_weights[index] * F.mse_loss(pred, gt)
            losses.append(patch_loss)
        return torch.stack(losses).mean()

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
        *,
        previous_prediction: Tensor | None = None,
        flow: TemporalFlow | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Use slot-0 predictions from t and, for temporal samples, from t-1."""
        _check_rgb_pair(prediction, target)
        if (previous_prediction is None) != (flow is None):
            raise ValueError("A temporal sample requires both an adjacent prediction and its GT flow")

        with torch.autocast(device_type=prediction.device.type, enabled=False):
            current = prediction.float()
            gt = target.detach().float()
            pixel = F.mse_loss(current, gt)
            perceptual = self._perceptual_loss(current, gt, generator)
            temporal = current.new_zeros(())
            if previous_prediction is not None and flow is not None:
                _check_rgb_pair(current, previous_prediction)
                batch, _, height, width = current.shape
                flow_shape = (batch, 2, height, width)
                mask_shape = (batch, 1, height, width)
                if flow.to_previous.shape != flow_shape or flow.visible.shape != mask_shape:
                    raise ValueError("GT flow and visibility must use the prediction grid")
                grid, in_bounds = _backward_grid(flow.to_previous.detach().float())
                visible = flow.visible.detach().bool() & in_bounds
                warped = _sample(previous_prediction.float(), grid)
                squared_error = (current - warped).square().sum(dim=1, keepdim=True)
                masked_error = torch.where(visible, squared_error, 0.0)
                valid_pixels = visible.sum(dim=(1, 2, 3))
                temporal = (masked_error.sum(dim=(1, 2, 3)) / valid_pixels.clamp_min(1)).mean()

        return pixel + perceptual + temporal, {"l2": pixel, "perceptual": perceptual, "temporal": temporal}
