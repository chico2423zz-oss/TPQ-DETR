"""Single-GPU training helpers with explicit validation and resumable state."""

from __future__ import annotations

import copy
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def capture_rng() -> dict:
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [numpy_state[0], numpy_state[1].tolist(), int(numpy_state[2]),
                  int(numpy_state[3]), float(numpy_state[4])],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    item = state["numpy"]
    np.random.set_state((item[0], np.asarray(item[1], dtype=np.uint32),
                         item[2], item[3], item[4]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def move_to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    return value


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = .9999):
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must lie in [0, 1)")
        self.module = copy.deepcopy(model).eval()
        self.module.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.updates += 1
        # Gradually introduce averaging rather than over-weight random startup.
        decay = self.decay * (1 - math.exp(-self.updates / 2000))
        source = model.state_dict()
        for name, value in self.module.state_dict().items():
            if value.is_floating_point():
                value.mul_(decay).add_(source[name].detach(), alpha=1 - decay)
            else:
                value.copy_(source[name])


def build_optimizer(model, training: dict):
    grouped = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        is_backbone = name.startswith("backbone.") or ".backbone." in name
        decay = 0.0 if parameter.ndim <= 1 or name.endswith(".bias") else float(training.get("weight_decay", 1e-4))
        lr = float(training.get("backbone_lr", training.get("lr", 1e-4))) if is_backbone else float(training.get("lr", 1e-4))
        grouped.setdefault((lr, decay), []).append(parameter)
    if not grouped:
        raise ValueError("model has no trainable parameters")
    return torch.optim.AdamW([{"params": parameters, "lr": lr, "weight_decay": decay}
                              for (lr, decay), parameters in grouped.items()])


def build_scheduler(optimizer, epochs: int, steps_per_epoch: int, warmup_epochs: float = 1):
    total = max(1, epochs * steps_per_epoch)
    warmup = min(total, max(0, round(warmup_epochs * steps_per_epoch)))

    def multiplier(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
        return .5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def save_checkpoint(path, state):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, destination)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")


def append_jsonl(path, value):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def train_one_epoch(model, criterion, loader, optimizer, scaler, scheduler, device,
                    epoch, epochs, global_step=0, amp=True, clip_max_norm=.1,
                    ema=None, max_steps=None):
    model.train()
    criterion.train()
    totals = {}
    batches = 0
    optimizer_updates = 0
    completed = True
    amp_enabled = bool(amp and device.type == "cuda")
    for batch_index, (images, targets) in enumerate(loader):
        if max_steps is not None and global_step >= max_steps:
            completed = False
            break
        images = move_to_device(images, device)
        targets = move_to_device(targets, device)
        progress = min(1.0, (epoch + batch_index / max(1, len(loader))) / max(1, epochs))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            outputs = model(images, targets)
            losses = criterion(outputs, targets, progress=progress)
            loss = sum(losses.values())
        if not isinstance(loss, torch.Tensor) or not torch.isfinite(loss):
            values = {key: float(value.detach()) for key, value in losses.items()}
            raise FloatingPointError(f"Nonfinite training loss at step {global_step}: {values}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm,
                                           error_if_nonfinite=not amp_enabled)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        stepped = not amp_enabled or scaler.get_scale() >= old_scale
        if stepped:
            optimizer_updates += 1
            scheduler.step()
            if ema is not None:
                ema.update(model)
        global_step += 1
        batches += 1
        for key, value in {**losses, "loss_total": loss}.items():
            totals[key] = totals.get(key, 0.) + float(value.detach())
        if batches == 1 or batches % 20 == 0:
            print(f"epoch {epoch + 1}/{epochs} batch {batch_index + 1}/{len(loader)} "
                  f"loss={float(loss.detach()):.5f} step={global_step}", flush=True)
    if not batches:
        raise RuntimeError("No training batches were processed")
    metrics = {key: value / batches for key, value in totals.items()}
    metrics.update(optimizer_updates=optimizer_updates, skipped_updates=batches - optimizer_updates,
                   grad_scale=float(scaler.get_scale()))
    return metrics, global_step, completed


@torch.inference_mode()
def evaluate_model(model, loader, dataset, device, evaluation=None):
    from .evaluation import predictions_to_coco, evaluate_coco, precision_recall_f1

    settings = evaluation or {}
    model.eval()
    predictions = []
    for images, targets in loader:
        outputs = model(move_to_device(images, device))
        predictions.extend(predictions_to_coco(
            outputs, targets, category_id=dataset.category_id, score_threshold=0.,
            max_detections=int(settings.get("max_detections", 100))))
    metrics = evaluate_coco(dataset.annotations_path, predictions, image_ids=dataset.image_ids)
    metrics.update(precision_recall_f1(
        dataset.annotations_path, predictions, image_ids=dataset.image_ids,
        confidence=float(settings.get("confidence_threshold", .25)),
        iou_threshold=float(settings.get("iou_threshold", .5))))
    return metrics, predictions
