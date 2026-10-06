"""Pixel-tolerance curriculum from TPQ-DETR, manuscript equations (9)--(13).

Boxes are normalized ``(cx, cy, w, h)`` relative to the model input. Tolerance
is specified in ORIGINAL-image pixels, not feature-map pixels. Translated GT
boxes are used for training quality only; never replace regression/evaluation
targets with these boxes. In particular, L1 and GIoU remain strict.

The matcher subtracts ``lambda_tol * result['reward']`` from its original
classification + L1 + GIoU cost. For matched positives, MAL uses
``result['qbar'].detach().pow(gamma)`` as the BCE soft target. Negatives retain
``sigmoid(logit).pow(gamma) * BCEWithLogits(logit, 0)``; merely weighting positive
BCE by tolerant IoU would NOT implement manuscript equations (14)--(15).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Union

import torch
from torch import Tensor, nn

Size = Union[Tensor, Sequence[float]]


def _positive_pair(value: Size, name: str, device: torch.device) -> Tensor:
    result = torch.as_tensor(value, device=device, dtype=torch.float32)
    if result.ndim != 1 or result.numel() != 2:
        raise ValueError(f"{name} must be a pair, got shape {tuple(result.shape)}")
    if not torch.isfinite(result).all() or not (result > 0).all():
        raise ValueError(f"{name} must contain two finite positive values")
    return result


def _validate_boxes(boxes: Tensor, name: str) -> None:
    if not isinstance(boxes, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if boxes.ndim != 2 or boxes.shape[-1] != 4:
        raise ValueError(f"{name} must have shape [N, 4]")
    if not boxes.is_floating_point():
        raise TypeError(f"{name} must use a floating-point dtype")
    if not torch.isfinite(boxes).all():
        raise ValueError(f"{name} contains non-finite coordinates")
    if (boxes[..., 2:] < 0).any():
        raise ValueError(f"{name} widths and heights must be nonnegative")


def _iou_center_size(
    pred_centers: Tensor, pred_wh: Tensor, gt_centers: Tensor, gt_wh: Tensor
) -> Tensor:
    """Broadcastable IoU, including well-defined zero for zero-area boxes."""
    # Center-distance form avoids subtracting two nearly equal absolute corner
    # coordinates for tiny boxes. It is algebraically identical to xyxy IoU.
    overlap = torch.minimum(
        torch.minimum(pred_wh, gt_wh),
        (pred_wh + gt_wh) * 0.5 - (pred_centers - gt_centers).abs(),
    ).clamp_min(0)
    intersection = overlap.prod(dim=-1)
    union = pred_wh.prod(dim=-1) + gt_wh.prod(dim=-1) - intersection
    return (intersection / union.clamp_min(torch.finfo(torch.float32).tiny)).clamp(0, 1)


class PixelToleranceCurriculum(nn.Module):
    """Bounded GT translation with a target-size and training-time curriculum.

    Args:
        delta_pixels: Maximum translation on each ORIGINAL-image axis.
        rho_max: Maximum mixture weight, in [0, 1), preserving strict quality.
        tiny_size: Square-root target area threshold, in model-input pixels.
        decay_end: Training progress at which tolerance becomes exactly zero.

    ``quality`` calculates in float32 even under autocast. It does not detach
    the result: callers must detach classification quality targets and compute
    Hungarian matching under ``torch.no_grad()``. This class owns no parameters.
    """

    def __init__(
        self,
        delta_pixels: float = 1.0,
        rho_max: float = 0.5,
        tiny_size: float = 16.0,
        decay_end: float = 0.8,
    ) -> None:
        super().__init__()
        values = (delta_pixels, rho_max, tiny_size, decay_end)
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("All PTC hyperparameters must be finite")
        if delta_pixels < 0:
            raise ValueError("delta_pixels must be nonnegative")
        if not 0 <= rho_max < 1:
            raise ValueError("rho_max must be in [0, 1)")
        if tiny_size <= 0:
            raise ValueError("tiny_size must be positive")
        if not 0 < decay_end <= 1:
            raise ValueError("decay_end must be in (0, 1]")
        self.delta_pixels = float(delta_pixels)
        self.rho_max = float(rho_max)
        self.tiny_size = float(tiny_size)
        self.decay_end = float(decay_end)

    def quality(
        self,
        pred_boxes: Tensor,
        gt_boxes: Tensor,
        orig_size: Size,
        input_size: Size,
        progress: Union[float, Tensor],
        scale_xy: Optional[Size] = None,
        pairwise: bool = True,
    ) -> Dict[str, Tensor]:
        """Return strict/tolerant IoU and its curriculum-adjusted mixture.

        Args:
            pred_boxes: [N, 4] normalized cxcywh boxes.
            gt_boxes: [M, 4] normalized cxcywh ORIGINAL annotations after input
                preprocessing (not tolerance-translated annotations).
            orig_size: Original image (height, width).
            input_size: Model input (height, width), including letterbox padding.
            progress: Nonnegative training fraction t/T; values >= decay_end
                give strictly zero reward.
            scale_xy: Actual original-to-input geometric scale (sx, sy).
                Supply this for letterbox/crop pipelines. If omitted, full
                anisotropic resize from orig_size to input_size is assumed.
                Padding offsets do not change tolerance magnitude.
            pairwise: True returns [N, M] matrices for matching. False requires
                N == M and returns [N] aligned values for matched predictions.

        Returns:
            All float32 tensors with identical shape: q0, q_delta, rho, qbar,
            reward, where reward = rho * (q_delta - q0).
        """
        _validate_boxes(pred_boxes, "pred_boxes")
        _validate_boxes(gt_boxes, "gt_boxes")
        if pred_boxes.device != gt_boxes.device:
            raise ValueError("pred_boxes and gt_boxes must be on the same device")
        if not pairwise and pred_boxes.shape[0] != gt_boxes.shape[0]:
            raise ValueError("Aligned quality requires equal prediction/GT counts")

        device = pred_boxes.device
        with torch.autocast(device_type=device.type, enabled=False):
            original_hw = _positive_pair(orig_size, "orig_size (H, W)", device)
            input_hw = _positive_pair(input_size, "input_size (H, W)", device)
            input_wh = input_hw.flip(0)
            scale = (
                input_wh / original_hw.flip(0)
                if scale_xy is None
                else _positive_pair(scale_xy, "scale_xy (sx, sy)", device)
            )
            step = torch.as_tensor(progress, dtype=torch.float32, device=device)
            if step.ndim != 0 or not torch.isfinite(step) or step < 0:
                raise ValueError("progress must be a finite nonnegative scalar")

            pred = pred_boxes.float()
            gt = gt_boxes.float()
            delta = self.delta_pixels * scale / input_wh
            if pairwise:
                pred = pred[:, None, :]
                gt = gt[None, :, :]
            pred_center, pred_wh = pred[..., :2], pred[..., 2:]
            gt_center, gt_wh = gt[..., :2], gt[..., 2:]
            shift = torch.maximum(torch.minimum(pred_center - gt_center, delta), -delta)
            q0 = _iou_center_size(pred_center, pred_wh, gt_center, gt_wh)
            q_delta = _iou_center_size(pred_center, pred_wh, gt_center + shift, gt_wh)
            # Translation preserves box area. Do not clamp shifted coordinates
            # to [0, 1], which would change their geometry near image boundaries.
            # The maximum only protects the analytical q_delta >= q0 guarantee
            # against floating-point roundoff.
            q_delta = torch.maximum(q_delta, q0)
            input_area = (gt_wh * input_wh).prod(dim=-1)
            size_factor = (1.0 - input_area.sqrt() / self.tiny_size).clamp(0, 1)
            time_factor = (1.0 - step / self.decay_end).clamp(0, 1)
            rho = (self.rho_max * size_factor * time_factor).expand_as(q0)
            reward = rho * (q_delta - q0)
            return {
                "q0": q0,
                "q_delta": q_delta,
                "rho": rho,
                "qbar": q0 + reward,
                "reward": reward,
            }

    def forward(self, *args, **kwargs) -> Dict[str, Tensor]:
        return self.quality(*args, **kwargs)
