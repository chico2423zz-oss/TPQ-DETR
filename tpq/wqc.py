"""Fixed-budget weak-candidate query compensation (WQC).

This module selects encoder indices only. The caller gathers features, logits and
reference boxes with those same indices and keeps the baseline's detach rules.
``prior`` must be the *predicted* TBS foreground probability, never a GT heatmap.
"""

from __future__ import annotations

from numbers import Integral
from typing import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F


@torch.no_grad()
def select_wqc_indices(
    scores: Tensor,
    prior: Tensor,
    spatial_shapes: Sequence[Sequence[int]],
    num_queries: int = 300,
    rescue_slots: int = 60,
    threshold: float = 0.5,
    valid_mask: Tensor | None = None,
    block_size: int = 2,
    return_diagnostics: bool = False,
) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
    """Select exactly ``num_queries`` distinct valid encoder candidates.

    Args:
        scores: Semantic probabilities ``[B, N]``, not logits. For multiclass
            detection, reduce the class probabilities to one score per token.
        prior: Predicted foreground probabilities ``[B, 1, H4, W4]``.
        spatial_shapes: Encoder grids in their flattening order. The first is
            the stride-8 level; subsequent levels are stride 16 and 32. Flatten
            each grid row-major, then concatenate levels.
        num_queries: Total query budget K.
        rescue_slots: Maximum compensation budget Kr, between 0 and K.
        threshold: Minimum aligned foreground probability for rescue.
        valid_mask: Boolean mask broadcastable to ``[B, N]``; True denotes a
            valid candidate. Include padding and invalid-anchor exclusions.
        block_size: At most one *rescued* candidate per non-overlapping spatial
            block on the first grid. This does not constrain retained queries.
        return_diagnostics: Also return original/retained indices, rescued-query
            mask, and per-image rescued/backfilled counts.

    Equal semantic or rescue scores are resolved by smaller flattened indices.
    The result is ordered as retained queries, rescued queries, then backfills.
    Selection is discrete and intentionally receives no gradient.

    Raises:
        ValueError: Invalid dimensions/probabilities/budgets, or fewer than K
            valid candidates in any image. Candidates are never duplicated to
            hide an insufficient valid query pool.
    """
    if scores.ndim != 2 or not scores.is_floating_point():
        raise ValueError("scores must be a floating-point [B, N] tensor")
    batch_size, num_candidates = scores.shape
    if batch_size == 0 or num_candidates == 0:
        raise ValueError("scores must contain a nonempty batch and candidate pool")
    for name, value in (("num_queries", num_queries), ("rescue_slots", rescue_slots),
                        ("block_size", block_size)):
        if not isinstance(value, Integral) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer")
    if not 0 < num_queries <= num_candidates:
        raise ValueError("num_queries must be positive and no larger than N")
    if not 0 <= rescue_slots <= num_queries:
        raise ValueError("rescue_slots must be between zero and num_queries")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    if prior.ndim != 4 or prior.shape[:2] != (batch_size, 1):
        raise ValueError("prior must have shape [B, 1, H4, W4]")
    if min(prior.shape[-2:]) <= 0 or not prior.is_floating_point():
        raise ValueError("prior must be floating-point with nonempty spatial axes")
    if prior.device != scores.device:
        raise ValueError("scores and prior must be on the same device")

    grids: list[tuple[int, int]] = []
    for shape in spatial_shapes:
        if len(shape) != 2:
            raise ValueError("every spatial shape must be a (height, width) pair")
        height, width = int(shape[0]), int(shape[1])
        if height <= 0 or width <= 0 or height != shape[0] or width != shape[1]:
            raise ValueError("spatial dimensions must be positive integers")
        grids.append((height, width))
    if not grids or sum(h * w for h, w in grids) != num_candidates:
        raise ValueError("spatial_shapes must sum to the encoder candidate count N")

    if valid_mask is None:
        valid = torch.ones_like(scores, dtype=torch.bool)
    else:
        if valid_mask.dtype != torch.bool or valid_mask.device != scores.device:
            raise ValueError("valid_mask must be boolean and on the scores device")
        try:
            valid = torch.broadcast_to(valid_mask, scores.shape)
        except RuntimeError as exc:
            raise ValueError("valid_mask must broadcast to [B, N]") from exc
    if torch.any(valid.sum(dim=1) < num_queries):
        raise ValueError("each image must have at least num_queries valid candidates")
    if torch.any(valid & (~torch.isfinite(scores) | (scores < 0) | (scores > 1))):
        raise ValueError("valid scores must be finite probabilities in [0, 1]")
    if torch.any(~torch.isfinite(prior) | (prior < 0) | (prior > 1)):
        raise ValueError("prior must contain finite probabilities in [0, 1]")

    # Stable sorting makes tie-breaking explicit, unlike torch.topk's tie order.
    score_order = torch.argsort(scores.masked_fill(~valid, -torch.inf), dim=1,
                               descending=True, stable=True)
    original = score_order[:, :num_queries]
    retained_count = num_queries - rescue_slots
    retained = original[:, :retained_count]
    if rescue_slots == 0:
        if not return_diagnostics:
            return original
        zero = torch.zeros(batch_size, dtype=torch.long, device=scores.device)
        return original, {
            "original_indices": original,
            "retained_indices": retained,
            "rescue_mask": torch.zeros_like(original, dtype=torch.bool),
            "num_rescued": zero,
            "num_backfilled": zero.clone(),
        }

    height8, width8 = grids[0]
    count8 = height8 * width8
    # Rank in FP32 under autocast; preserve FP64 when explicitly requested.
    work_dtype = torch.float64 if scores.dtype == torch.float64 else torch.float32
    aligned = F.interpolate(prior.to(work_dtype), size=(height8, width8),
                            mode="bilinear", align_corners=False).flatten(1)
    in_original = torch.zeros_like(valid)
    in_original.scatter_(1, original, True)
    eligible = valid[:, :count8] & ~in_original[:, :count8] & (aligned >= threshold)
    rescue_scores = aligned * (1.0 - scores[:, :count8].to(work_dtype))
    rescue_scores = rescue_scores.masked_fill(~eligible, -torch.inf)

    # Keep a single best candidate in every non-overlapping block. Taking the
    # globally best block winners is equivalent to greedy descending-r rescue
    # with a one-per-block constraint, including partial blocks on odd grids.
    columns_of_blocks = (width8 + block_size - 1) // block_size
    row = torch.arange(height8, device=scores.device)[:, None]
    col = torch.arange(width8, device=scores.device)[None, :]
    block_ids = ((row // block_size) * columns_of_blocks + col // block_size).flatten()
    num_blocks = ((height8 + block_size - 1) // block_size) * columns_of_blocks
    block_ids = block_ids.unsqueeze(0).expand(batch_size, -1)
    best_score = torch.full((batch_size, num_blocks), -torch.inf,
                            dtype=work_dtype, device=scores.device)
    best_score.scatter_reduce_(1, block_ids, rescue_scores, reduce="amax")
    index8 = torch.arange(count8, device=scores.device).expand(batch_size, -1)
    tied_best = eligible & (rescue_scores == best_score.gather(1, block_ids))
    best_index = torch.full((batch_size, num_blocks), count8,
                            dtype=torch.long, device=scores.device)
    best_index.scatter_reduce_(1, block_ids, index8.masked_fill(~tied_best, count8),
                               reduce="amin")
    winners = eligible & (index8 == best_index.gather(1, block_ids))
    winning_scores = rescue_scores.masked_fill(~winners, -torch.inf)
    rescue_count_max = min(rescue_slots, count8)
    rescue = torch.argsort(winning_scores, dim=1, descending=True,
                           stable=True)[:, :rescue_count_max]
    rescue_valid = winners.gather(1, rescue)

    # All rescues are outside S0, so these three segments are intrinsically
    # disjoint. Stable compaction removes invalid rescue padding before taking
    # K, and uses the original S0 order to fill every unused rescue slot.
    backfill = original[:, retained_count:]
    candidates = torch.cat((retained, rescue, backfill), dim=1)
    keep = torch.cat((torch.ones_like(retained, dtype=torch.bool), rescue_valid,
                      torch.ones_like(backfill, dtype=torch.bool)), dim=1)
    compact_order = torch.argsort((~keep).to(torch.int8), dim=1, stable=True)[:, :num_queries]
    selected = candidates.gather(1, compact_order)
    if not return_diagnostics:
        return selected
    is_rescue = torch.cat((torch.zeros_like(retained, dtype=torch.bool), rescue_valid,
                           torch.zeros_like(backfill, dtype=torch.bool)), dim=1)
    rescued_counts = rescue_valid.sum(dim=1)
    return selected, {
        "original_indices": original,
        "retained_indices": retained,
        "rescue_mask": is_rescue.gather(1, compact_order),
        "num_rescued": rescued_counts,
        "num_backfilled": rescue_slots - rescued_counts,
    }
