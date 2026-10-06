"""TPQ-DETR on the pinned, unmodified official RT-DETRv2-S (ResNet-18).

The baseline path uses the official encoder, decoder selection and detach rules.
Only WQC replaces encoder-query selection; TBS injects a residual into C3.
No network access or pretrained download is performed during construction.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn

from .upstream import ensure_upstream

ensure_upstream()
from src.nn.backbone.presnet import PResNet  # noqa: E402
from src.zoo.rtdetr.hybrid_encoder import HybridEncoder  # noqa: E402
from src.zoo.rtdetr.rtdetrv2_decoder import RTDETRTransformerv2  # noqa: E402

from .tbs import TargetPreservingSuppression
from .wqc import select_wqc_indices


class TPQDecoder(RTDETRTransformerv2):
    """Official decoder with optional fixed-budget, predicted-prior WQC."""

    def __init__(self, *args, use_wqc=False, rescue_slots=60, threshold=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_wqc = bool(use_wqc)
        self.rescue_slots = int(rescue_slots)
        self.threshold = float(threshold)
        self._prior = None
        self._diagnostics = None
        self._want_diagnostics = False
        if self.use_wqc and not 0 <= self.rescue_slots <= self.num_queries:
            raise ValueError("WQC rescue_slots must lie between zero and num_queries.")

    def forward(self, feats, targets=None, prior=None, return_diagnostics=False):
        if self.use_wqc and prior is None:
            raise ValueError("WQC requires the predicted foreground prior.")
        self._prior = prior
        self._want_diagnostics = return_diagnostics
        self._diagnostics = None
        try:
            outputs = super().forward(feats, targets)
            if return_diagnostics and self._diagnostics is not None:
                outputs["wqc_diagnostics"] = self._diagnostics
            return outputs
        finally:
            # Do not retain a prior's computation graph across forward calls.
            self._prior = None
            self._diagnostics = None

    def _get_decoder_input(self, memory, spatial_shapes,
                           denoising_logits=None, denoising_bbox_unact=None):
        if not self.use_wqc:
            return super()._get_decoder_input(
                memory, spatial_shapes, denoising_logits, denoising_bbox_unact)
        if self.training or self.eval_spatial_size is None:
            anchors, valid_mask = self._generate_anchors(spatial_shapes, device=memory.device)
        else:
            anchors, valid_mask = self.anchors, self.valid_mask
        output_memory = self.enc_output(valid_mask.to(memory.dtype) * memory)
        logits = self.enc_score_head(output_memory)
        coords = self.enc_bbox_head(output_memory) + anchors
        valid = valid_mask.squeeze(-1).expand(memory.shape[0], -1)
        valid = valid & torch.isfinite(coords).all(-1)
        selection = select_wqc_indices(
            logits.detach().float().sigmoid().amax(-1), self._prior.detach().float(),
            spatial_shapes, num_queries=self.num_queries,
            rescue_slots=self.rescue_slots, threshold=self.threshold, valid_mask=valid,
            return_diagnostics=self._want_diagnostics)
        if self._want_diagnostics:
            indices, self._diagnostics = selection
        else:
            indices = selection

        def gather(tensor):
            return tensor.gather(1, indices.unsqueeze(-1).expand(-1, -1, tensor.shape[-1]))

        selected_memory, selected_logits, selected_coords = map(gather, (output_memory, logits, coords))
        enc_boxes = [selected_coords.sigmoid()] if self.training else []
        enc_logits = [selected_logits] if self.training else []
        content = (self.tgt_embed.weight.unsqueeze(0).expand(memory.shape[0], -1, -1)
                   if self.learn_query_content else selected_memory.detach())
        selected_coords = selected_coords.detach()
        if denoising_bbox_unact is not None:
            selected_coords = torch.cat((denoising_bbox_unact, selected_coords), dim=1)
            content = torch.cat((denoising_logits, content), dim=1)
        return content, selected_coords, enc_boxes, enc_logits


class TPQDETR(nn.Module):
    def __init__(self, *, use_tbs=True, use_wqc=True, supervision_only=False,
                 num_classes=1, num_queries=300, hidden_dim=256,
                 num_decoder_layers=3, num_denoising=100, dim_feedforward=1024,
                 tbs_hidden_dim=64, wqc_rescue_slots=60, wqc_threshold=0.5,
                 alpha_init=0.001, beta_init=0.001, eta_init=0.001):
        super().__init__()
        if num_classes != 1:
            raise ValueError("This paper implementation supports one foreground UAV class.")
        if hidden_dim < 16 or hidden_dim % 8:
            raise ValueError("hidden_dim must be >=16 and divisible by 8.")
        if supervision_only and (use_tbs or use_wqc):
            raise ValueError("supervision_only requires use_tbs=False and use_wqc=False.")
        self.use_tbs, self.use_wqc = bool(use_tbs), bool(use_wqc)
        self.backbone = PResNet(depth=18, variant="d", num_stages=4,
                               return_idx=[0, 1, 2, 3], freeze_at=-1,
                               freeze_norm=False, pretrained=False)
        self.encoder = HybridEncoder(
            in_channels=[128, 256, 512], feat_strides=[8, 16, 32],
            hidden_dim=hidden_dim, nhead=8, dim_feedforward=dim_feedforward,
            expansion=0.5, depth_mult=1.0, eval_spatial_size=None, version="v2")
        self.decoder = TPQDecoder(
            num_classes=1, hidden_dim=hidden_dim, num_queries=num_queries,
            feat_channels=[hidden_dim] * 3, feat_strides=[8, 16, 32],
            num_levels=3, num_points=[4, 4, 4], nhead=8,
            num_layers=num_decoder_layers, dim_feedforward=dim_feedforward,
            num_denoising=num_denoising, eval_spatial_size=None, aux_loss=True,
            use_wqc=use_wqc, rescue_slots=wqc_rescue_slots, threshold=wqc_threshold)
        self.tbs = (TargetPreservingSuppression(
            c2_channels=64, c3_channels=128, hidden_dim=tbs_hidden_dim,
            enable_modulation=use_tbs, alpha_init=alpha_init,
            beta_init=beta_init, eta_init=eta_init)
            if (use_tbs or use_wqc or supervision_only) else None)
        if self.tbs is not None and not use_tbs:
            # The prior-only controls should not count unused residual parameters.
            self.tbs.downsample = nn.Identity()
            for name in ("alpha_logit", "beta_logit", "eta_logit"):
                self.tbs.register_parameter(name, None)

    def forward(self, images, targets=None, return_diagnostics=False):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("images must be Bx3xHxW RGB tensors in [0,1].")
        if min(images.shape[-2:]) < 64 or any(n % 32 for n in images.shape[-2:]):
            raise ValueError("Input H/W must be >=64 and multiples of 32.")
        if self.training and self.decoder.num_denoising > 0 and targets is None:
            raise ValueError("Training with denoising requires targets, including empty targets.")
        c2, c3, c4, c5 = self.backbone(images)
        prior_logits = None
        if self.tbs is not None:
            c3, prior_logits = self.tbs(c2, c3)
        encoded = self.encoder([c3, c4, c5])
        outputs = self.decoder(encoded, targets,
                               prior=prior_logits.sigmoid() if self.use_wqc else None,
                               return_diagnostics=return_diagnostics)
        if prior_logits is not None and self.training:
            outputs["heatmap_logits"] = prior_logits
        return outputs


def build_model(config: Mapping | None = None) -> TPQDETR:
    return TPQDETR(**dict(config or {}))


def load_weights(model: nn.Module, path: str | Path, strict=False) -> dict:
    """Load a trusted weights-only checkpoint, including official COCO EMA.

    With strict=False, COCO's 80-class classifier and denoising class embedding
    are deliberately reinitialized for the single UAV class. Unexpected other
    shape mismatches raise an error rather than silently loading a wrong model.
    """
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    state = checkpoint
    if isinstance(checkpoint, Mapping):
        if isinstance(checkpoint.get("ema"), Mapping):
            state = checkpoint["ema"]
        elif isinstance(checkpoint.get("model"), Mapping):
            state = checkpoint["model"]
        elif isinstance(checkpoint.get("state_dict"), Mapping):
            state = checkpoint["state_dict"]
    if isinstance(state, Mapping) and isinstance(state.get("module"), Mapping):
        state = state["module"]
    if not isinstance(state, Mapping) or not state:
        raise ValueError("Checkpoint does not contain a model state dictionary.")
    state = {k.removeprefix("module."): v for k, v in state.items()}
    current = model.state_dict()
    skipped, matched, unexpected = {}, {}, []
    for key, value in state.items():
        if not torch.is_tensor(value):
            raise ValueError(f"Model state contains a non-tensor value: {key}")
        if key not in current:
            unexpected.append(key)
        elif value.shape != current[key].shape:
            skipped[key] = {"checkpoint": list(value.shape), "model": list(current[key].shape)}
            allowed = any(x in key for x in ("enc_score_head", "dec_score_head", "denoising_class_embed"))
            if strict or not allowed:
                raise ValueError(f"Architecture mismatch at {key}: {skipped[key]}")
        else:
            matched[key] = value
    fraction = sum(v.numel() for v in matched.values()) / max(1, sum(v.numel() for v in current.values()))
    if fraction < 0.8:
        raise ValueError(f"Only {fraction:.1%} of model state elements match; incorrect checkpoint architecture.")
    missing = [key for key in current if key not in matched]
    missing_core = [key for key in missing if not key.startswith("tbs.")
                    and not any(token in key for token in
                                ("enc_score_head", "dec_score_head", "denoising_class_embed"))]
    if missing_core:
        raise ValueError(f"Checkpoint is missing baseline architecture weights: {missing_core}")
    if strict and (missing or unexpected):
        raise ValueError(f"Strict checkpoint mismatch: missing={missing}; unexpected={unexpected}")
    model.load_state_dict(matched, strict=False)
    return {"path": str(Path(path).resolve()), "loaded_tensors": len(matched),
            "loaded_fraction": fraction, "missing_keys": missing,
            "unexpected_keys": unexpected, "skipped_shapes": skipped}
