"""RT-DETRv2 losses with optional PTC matching and manuscript MAL supervision.

The VFL/no-PTC configuration calls the pinned official criterion unchanged.
PTC modifies main, decoder-auxiliary and encoder-auxiliary supervision only.
Denoising retains official VFL and strict box regression, including its group
normalization. Regression always uses original targets, never shifted boxes.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from .upstream import ensure_upstream

ensure_upstream()
from src.zoo.rtdetr.rtdetrv2_criterion import RTDETRCriterionv2  # noqa: E402
from src.zoo.rtdetr.matcher import HungarianMatcher  # noqa: E402
from src.zoo.rtdetr.box_ops import box_cxcywh_to_xyxy, box_iou, generalized_box_iou  # noqa: E402
from src.misc.dist_utils import get_world_size, is_dist_available_and_initialized  # noqa: E402

from .ptc import PixelToleranceCurriculum
from .tbs import heatmap_loss


MATCH_WEIGHTS = {"cost_class": 2.0, "cost_bbox": 5.0, "cost_giou": 2.0}
LOSS_WEIGHTS = {"loss_vfl": 1.0, "loss_mal": 1.0, "loss_bbox": 5.0, "loss_giou": 2.0}


def _geometry(target: Mapping[str, Tensor]) -> Dict:
    missing = [name for name in ("orig_size", "input_size") if name not in target]
    if missing:
        raise ValueError(f"PTC requires geometric metadata in each target: missing {missing}")
    return dict(
        orig_size=target["orig_size"], input_size=target["input_size"],
        scale_xy=target.get("scale_xy"),
    )


class PTCMatcher(HungarianMatcher):
    """Original focal/L1/GIoU Hungarian cost minus a bounded tolerance reward."""

    def __init__(self, curriculum: PixelToleranceCurriculum, lambda_tol: float = 1.0):
        super().__init__(MATCH_WEIGHTS.copy(), use_focal_loss=True, alpha=0.25, gamma=2.0)
        if not math.isfinite(lambda_tol) or lambda_tol < 0:
            raise ValueError("lambda_tol must be finite and nonnegative")
        self.curriculum = curriculum
        self.lambda_tol = float(lambda_tol)

    @torch.no_grad()
    def forward(self, outputs, targets, progress: float = 0.0):
        logits = outputs["pred_logits"]
        boxes = outputs["pred_boxes"]
        if logits.shape[0] != len(targets):
            raise ValueError("Matcher requires one target dictionary per image")
        indices = []
        with torch.autocast(device_type=logits.device.type, enabled=False):
            for image_index, target in enumerate(targets):
                gt_boxes = target["boxes"].float()
                if len(gt_boxes) == 0:
                    indices.append((torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int64)))
                    continue
                pred_boxes = boxes[image_index].float()
                probability = logits[image_index].float().sigmoid()[:, target["labels"]]
                negative = (1 - self.alpha) * probability.pow(self.gamma) * (-(1 - probability + 1e-8).log())
                positive = self.alpha * (1 - probability).pow(self.gamma) * (-(probability + 1e-8).log())
                cost_class = positive - negative
                cost_bbox = torch.cdist(pred_boxes, gt_boxes, p=1)
                cost_giou = -generalized_box_iou(
                    box_cxcywh_to_xyxy(pred_boxes), box_cxcywh_to_xyxy(gt_boxes)
                )
                quality = self.curriculum.quality(
                    pred_boxes, gt_boxes, progress=progress, **_geometry(target)
                )
                cost = (self.cost_class * cost_class + self.cost_bbox * cost_bbox
                        + self.cost_giou * cost_giou - self.lambda_tol * quality["reward"])
                prediction_ids, gt_ids = linear_sum_assignment(cost.cpu())
                indices.append((torch.as_tensor(prediction_ids, dtype=torch.int64),
                                torch.as_tensor(gt_ids, dtype=torch.int64)))
        return {"indices": indices}


class TPQCriterion(nn.Module):
    """Weighted detector losses, supporting fair VFL, MAL-only and PTC ablations.

    ``classification='mal', use_ptc=False`` is the required strict-IoU MAL
    baseline. ``classification='mal', use_ptc=True`` enables manuscript PTC.
    The independent matching/quality switches support mechanism ablations.
    A VFL/PTC combination is supported as an explicit alternative ablation,
    but is not the manuscript's full MAL-based PTC configuration.

    MAL convention: stop-gradient applies to positive quality targets only.
    The negative ``p**gamma`` factor remains differentiable, as in equation
    (15); it is not detached like the official VFL weighting factor.

    Forward returns ALREADY WEIGHTED losses; sum dictionary values directly.
    ``progress`` is t/T, not the epoch index.
    """

    def __init__(
        self, num_classes: int = 1, classification: str = "vfl", use_ptc: bool = False,
        ptc_matching: bool = True, ptc_quality: bool = True,
        delta_pixels: float = 1.0, rho_max: float = 0.5, tiny_size: float = 16.0,
        decay_end: float = 0.8, lambda_tol: float = 1.0, gamma: float = 2.0,
        heatmap_weight: float = 1.0,
    ) -> None:
        super().__init__()
        if not isinstance(num_classes, int) or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")
        if classification not in ("vfl", "mal"):
            raise ValueError("classification must be 'vfl' or 'mal'")
        if not math.isfinite(gamma) or gamma <= 0:
            raise ValueError("gamma must be finite and positive")
        if not math.isfinite(heatmap_weight) or heatmap_weight < 0:
            raise ValueError("heatmap_weight must be finite and nonnegative")
        self.num_classes = num_classes
        self.classification = classification
        self.use_ptc = bool(use_ptc)
        self.ptc_matching = bool(ptc_matching)
        self.ptc_quality = bool(ptc_quality)
        self.gamma = float(gamma)
        self.heatmap_weight = float(heatmap_weight)
        self.curriculum = PixelToleranceCurriculum(delta_pixels, rho_max, tiny_size, decay_end)
        self.baseline = RTDETRCriterionv2(
            matcher=HungarianMatcher(MATCH_WEIGHTS.copy(), use_focal_loss=True, alpha=0.25, gamma=2.0),
            weight_dict={key: value for key, value in LOSS_WEIGHTS.items() if key != "loss_mal"},
            losses=["vfl", "boxes"], alpha=0.75, gamma=gamma, num_classes=num_classes,
        )
        self.ptc_matcher = PTCMatcher(self.curriculum, lambda_tol=lambda_tol)

    def _match(self, outputs, targets, progress):
        if self.use_ptc and self.ptc_matching:
            return self.ptc_matcher(outputs, targets, progress=progress)["indices"]
        return self.baseline.matcher(outputs, targets)["indices"]

    @torch.no_grad()
    def _matched_quality(self, outputs, targets, indices, progress):
        values = []
        for image_index, (target, (pred_ids, gt_ids)) in enumerate(zip(targets, indices)):
            pred = outputs["pred_boxes"][image_index, pred_ids].detach().float()
            gt = target["boxes"][gt_ids].float()
            if len(gt) == 0:
                values.append(pred.new_empty(0))
            elif self.use_ptc and self.ptc_quality:
                values.append(self.curriculum.quality(
                    pred, gt, progress=progress, pairwise=False, **_geometry(target)
                )["qbar"])
            else:
                values.append(box_iou(box_cxcywh_to_xyxy(pred), box_cxcywh_to_xyxy(gt))[0].diagonal())
        return torch.cat(values).detach()

    def loss_mal(self, outputs, targets, indices, num_boxes, progress=0.0):
        """Equation (14) positive soft BCE and equation (15) negative loss."""
        logits = outputs["pred_logits"].float()
        target_score = torch.zeros_like(logits)
        positive = torch.zeros_like(logits, dtype=torch.bool)
        batch_ids, pred_ids = self.baseline._get_src_permutation_idx(indices)
        labels = torch.cat([target["labels"][gt_ids] for target, (_, gt_ids) in zip(targets, indices)])
        quality = self._matched_quality(outputs, targets, indices, progress)
        target_score[batch_ids, pred_ids, labels] = quality.pow(self.gamma)
        positive[batch_ids, pred_ids, labels] = True
        bce = F.binary_cross_entropy_with_logits(logits, target_score, reduction="none")
        weight = torch.where(positive, torch.ones_like(logits), logits.sigmoid().pow(self.gamma))
        return {"loss_mal": (weight * bce).sum() / num_boxes}

    def _layer_losses(self, outputs, targets, indices, num_boxes, progress, dn=False):
        losses = self.baseline.loss_boxes(outputs, targets, indices, num_boxes)
        if dn:
            losses.update(self.baseline.loss_labels_vfl(outputs, targets, indices, num_boxes))
        elif self.classification == "mal":
            losses.update(self.loss_mal(outputs, targets, indices, num_boxes, progress))
        else:
            values = self._matched_quality(outputs, targets, indices, progress) if self.use_ptc and self.ptc_quality else None
            losses.update(self.baseline.loss_labels_vfl(outputs, targets, indices, num_boxes, values=values))
        return {key: value * LOSS_WEIGHTS[key] for key, value in losses.items()}

    def forward(self, outputs, targets, progress: float = 0.0):
        allowed = ("pred_logits", "pred_boxes", "aux_outputs", "enc_aux_outputs", "enc_meta", "dn_aux_outputs", "dn_meta")
        clean = {key: outputs[key] for key in allowed if key in outputs}
        if not targets or clean["pred_logits"].shape[0] != len(targets):
            raise ValueError("A nonempty batch needs one target dictionary per image")
        if clean["pred_logits"].shape[1] == 0:
            raise ValueError("Detector outputs must have at least one query")
        if self.classification == "vfl" and not self.use_ptc:
            losses = self.baseline(clean, targets)
        else:
            num_boxes = torch.as_tensor(
                sum(len(target["labels"]) for target in targets),
                dtype=torch.float32, device=clean["pred_logits"].device,
            )
            if is_dist_available_and_initialized():
                torch.distributed.all_reduce(num_boxes)
            num_boxes = (num_boxes / get_world_size()).clamp_min(1)
            indices = self._match(clean, targets, progress)
            losses = self._layer_losses(clean, targets, indices, num_boxes, progress)
            for index, layer in enumerate(clean.get("aux_outputs", [])):
                indices = self._match(layer, targets, progress)
                losses.update({f"{key}_aux_{index}": value for key, value in
                               self._layer_losses(layer, targets, indices, num_boxes, progress).items()})
            for index, layer in enumerate(clean.get("enc_aux_outputs", [])):
                agnostic = clean["enc_meta"]["class_agnostic"]
                enc_targets = [dict(target, labels=torch.zeros_like(target["labels"])) for target in targets] if agnostic else targets
                indices = self._match(layer, enc_targets, progress)
                # MAL infers its class count from logits. Official VFL needs its
                # configured count temporarily adjusted for agnostic encoders.
                original_classes = self.baseline.num_classes
                try:
                    if agnostic:
                        self.baseline.num_classes = 1
                    enc_losses = self._layer_losses(layer, enc_targets, indices, num_boxes, progress)
                finally:
                    self.baseline.num_classes = original_classes
                losses.update({f"{key}_enc_{index}": value for key, value in enc_losses.items()})
            if "dn_aux_outputs" in clean:
                dn_meta = clean["dn_meta"]
                indices = self.baseline.get_cdn_matched_indices(dn_meta, targets)
                dn_num_boxes = num_boxes * dn_meta["dn_num_group"]
                for index, layer in enumerate(clean["dn_aux_outputs"]):
                    losses.update({f"{key}_dn_{index}": value for key, value in
                                   self._layer_losses(layer, targets, indices, dn_num_boxes, progress, dn=True).items()})
        if "heatmap_logits" in outputs and self.heatmap_weight:
            losses["loss_heatmap"] = self.heatmap_weight * heatmap_loss(
                outputs["heatmap_logits"], targets, valid_mask=outputs.get("heatmap_valid_mask")
            )
        return losses
