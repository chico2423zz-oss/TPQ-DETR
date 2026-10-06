"""Target-preserving background suppression (TBS), manuscript Sec. 3.2.

Implementation choices not fixed by the manuscript:
* The prior head is depthwise 3x3 -> pointwise 1x1 -> SiLU -> 1-channel 1x1.
* U is depthwise 3x3, stride 2 -> pointwise 1x1, without normalization.
* Heatmaps sample pixel centers (u + 0.5, v + 0.5); box coordinates are
  normalized cxcywh in the current transformed input, including any padding.
* Heatmap foreground/background terms normalize per image, then average over
  the batch. valid_mask may exclude padded feature positions from both terms.

These choices should be kept fixed across the baseline and module ablations.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _bounded_logit(value: float) -> Tensor:
    if not 0.0 < value < 0.5:
        raise ValueError("Coefficient initialization must be strictly between 0 and 0.5.")
    probability = value / 0.5
    return torch.tensor(math.log(probability / (1.0 - probability)), dtype=torch.float32)


class TargetPreservingSuppression(nn.Module):
    """Produce a modified stride-8 feature and stride-4 foreground logits.

    The sigmoid parameterization bounds alpha, beta and eta to [0, 0.5].
    ``enable_modulation=False`` keeps C3 exactly unchanged while computing the
    prior for WQC-only and supervision-only controls. C4/C5 are not inputs and
    remain unchanged at the detector integration site.
    """

    def __init__(
        self,
        c2_channels: int = 64,
        c3_channels: int = 128,
        hidden_dim: int = 64,
        enable_modulation: bool = True,
        alpha_init: float = 0.001,
        beta_init: float = 0.001,
        eta_init: float = 0.001,
    ) -> None:
        super().__init__()
        if min(c2_channels, c3_channels, hidden_dim) <= 0:
            raise ValueError("Feature channel counts must be positive.")
        self.c2_channels = c2_channels
        self.c3_channels = c3_channels
        self.hidden_dim = hidden_dim
        self.enable_modulation = enable_modulation
        self.project_c2 = nn.Conv2d(c2_channels, hidden_dim, 1)
        self.project_c3 = nn.Conv2d(c3_channels, hidden_dim, 1)
        self.prior_head = nn.Sequential(
            nn.Conv2d(4 * hidden_dim, 4 * hidden_dim, 3, padding=1,
                      groups=4 * hidden_dim, bias=False),
            nn.Conv2d(4 * hidden_dim, hidden_dim, 1),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, 1, 1),
        )
        self.downsample = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride=2, padding=1,
                      groups=hidden_dim, bias=False),
            nn.Conv2d(hidden_dim, c3_channels, 1),
        )
        self.alpha_logit = nn.Parameter(_bounded_logit(alpha_init))
        self.beta_logit = nn.Parameter(_bounded_logit(beta_init))
        self.eta_logit = nn.Parameter(_bounded_logit(eta_init))
        axis = torch.arange(-2, 3, dtype=torch.float32)
        one_d = torch.exp(-0.5 * axis.square())
        kernel = one_d[:, None] * one_d[None, :]
        self.register_buffer("gaussian_kernel", (kernel / kernel.sum())[None, None])

    @property
    def alpha(self) -> Tensor:
        return 0.5 * self.alpha_logit.sigmoid()

    @property
    def beta(self) -> Tensor:
        return 0.5 * self.beta_logit.sigmoid()

    @property
    def eta(self) -> Tensor:
        return 0.5 * self.eta_logit.sigmoid()

    def gaussian_smooth(self, x: Tensor) -> Tensor:
        """Apply the fixed normalized sigma=1 filter independently per channel."""
        if x.ndim != 4 or min(x.shape[-2:]) <= 2:
            raise ValueError("Gaussian reflection padding requires BCHW with H,W >= 3.")
        weight = self.gaussian_kernel.to(dtype=x.dtype, device=x.device)
        return F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"),
                        weight.expand(x.shape[1], 1, 5, 5), groups=x.shape[1])

    def forward(self, c2: Tensor, c3: Tensor) -> tuple[Tensor, Tensor]:
        if c2.ndim != 4 or c3.ndim != 4:
            raise ValueError("C2 and C3 must both be BCHW tensors.")
        if c2.shape[0] != c3.shape[0]:
            raise ValueError("C2 and C3 must have the same batch size.")
        if c2.shape[1] != self.c2_channels or c3.shape[1] != self.c3_channels:
            raise ValueError("Input channel counts differ from the TBS configuration.")
        expected_hw = tuple((size + 1) // 2 for size in c2.shape[-2:])
        if tuple(c3.shape[-2:]) != expected_hw:
            raise ValueError(f"C3 must be stride 2 relative to C2: expected {expected_hw}.")
        x = self.project_c2(c2)
        z = F.interpolate(self.project_c3(c3), size=x.shape[-2:],
                          mode="bilinear", align_corners=False)
        low = self.gaussian_smooth(x)
        high = x - low
        prior_logits = self.prior_head(torch.cat((x, low, high.abs(), z), dim=1))
        if not self.enable_modulation:
            return c3, prior_logits
        prior = prior_logits.sigmoid()
        modulated = x - self.alpha * (1.0 - prior) * high + self.beta * prior * high
        return c3 + self.eta * self.downsample(modulated), prior_logits


@torch.no_grad()
def box_heatmap_targets(
    targets: Sequence[Mapping[str, Tensor]],
    heatmap_hw: tuple[int, int],
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Build Bx1xHxW soft centers from normalized transformed-input cxcywh boxes.

    Width/height standard deviations are half the box extent on the feature
    grid, floored at one grid unit. Overlapping objects use a maximum, never
    a sum. Empty-image targets are identically zero.
    """
    height, width = heatmap_hw
    if height <= 0 or width <= 0:
        raise ValueError("Heatmap height and width must be positive.")
    if not dtype.is_floating_point:
        raise ValueError("Heatmap dtype must be floating point.")
    y_grid = torch.arange(height, device=device, dtype=torch.float32)[:, None] + 0.5
    x_grid = torch.arange(width, device=device, dtype=torch.float32)[None, :] + 0.5
    result = torch.zeros(len(targets), 1, height, width, device=device, dtype=torch.float32)
    scale = torch.tensor((width, height, width, height), device=device, dtype=torch.float32)
    for image_index, target in enumerate(targets):
        boxes = target["boxes"].detach().to(device=device, dtype=torch.float32)
        if boxes.ndim != 2 or boxes.shape[-1] != 4:
            raise ValueError("Each targets['boxes'] must have shape [N, 4] in cxcywh format.")
        if not torch.isfinite(boxes).all() or (boxes[:, 2:] < 0).any():
            raise ValueError("Target boxes must be finite and have nonnegative width/height.")
        for box in boxes * scale:
            center_x, center_y, box_width, box_height = box.unbind()
            sigma_x = (0.5 * box_width).clamp_min(1.0)
            sigma_y = (0.5 * box_height).clamp_min(1.0)
            gaussian = torch.exp(-0.5 * (((x_grid - center_x) / sigma_x).square()
                                         + ((y_grid - center_y) / sigma_y).square()))
            result[image_index, 0] = torch.maximum(result[image_index, 0], gaussian)
    return result.to(dtype=dtype)


def heatmap_loss(
    prior_logits: Tensor,
    targets: Sequence[Mapping[str, Tensor]],
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Numerically stable manuscript Eq. (6), averaged over images.

    ``valid_mask`` has shape BxHxW or Bx1xHxW and contains true/1 at valid
    positions. All-padding and empty-GT images are well-defined. Softplus on
    logits is the stable equivalent of -log(sigmoid) and -log(1-sigmoid), so
    clipping probabilities is unnecessary and gradient saturation is avoided.
    """
    if prior_logits.ndim != 4 or prior_logits.shape[1] != 1:
        raise ValueError("Prior logits must have shape [B, 1, H, W].")
    if len(targets) != prior_logits.shape[0] or len(targets) == 0:
        raise ValueError("There must be one target dictionary per nonempty batch entry.")
    # Compute reductions in FP32 under autocast, while retaining the logit graph.
    logits = prior_logits.float()
    heatmap = box_heatmap_targets(targets, tuple(logits.shape[-2:]),
                                  device=logits.device, dtype=logits.dtype)
    if valid_mask is None:
        valid = torch.ones_like(logits)
    else:
        if valid_mask.ndim == 3:
            valid_mask = valid_mask.unsqueeze(1)
        if valid_mask.shape != logits.shape:
            raise ValueError("valid_mask must match the batch and spatial extent of the prior.")
        valid = valid_mask.detach().to(device=logits.device, dtype=logits.dtype)
        if not torch.isfinite(valid).all() or ((valid < 0) | (valid > 1)).any():
            raise ValueError("valid_mask values must be finite and between zero and one.")
    positive = heatmap * valid
    negative = (1.0 - heatmap) * valid
    axes = (1, 2, 3)
    foreground = (positive * F.softplus(-logits)).sum(axes) / positive.sum(axes).clamp_min(1.0)
    background = (negative * F.softplus(logits)).sum(axes) / negative.sum(axes).clamp_min(1.0)
    return (foreground + background).mean()
