"""State continuity and training-helper regression tests."""

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from tpq.engine import (ModelEMA, build_optimizer, build_scheduler, capture_rng,
                        restore_rng, save_checkpoint, seed_everything, train_one_epoch)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(3, 4)
        self.norm = nn.BatchNorm1d(4)
        self.head = nn.Linear(4, 1)

    def forward(self, images, targets=None):
        return self.head(self.norm(self.backbone(images)))


class ToyCriterion(nn.Module):
    def forward(self, outputs, targets, progress=0.):
        return {"loss": outputs.square().mean()}


class EngineTests(unittest.TestCase):
    def test_rng_round_trip_survives_safe_checkpoint(self):
        seed_everything(23)
        state = capture_rng()
        expected = (random.random(), np.random.rand(), torch.rand(3))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rng.pth"
            save_checkpoint(path, {"rng": state})
            restored = torch.load(path, weights_only=True)
        restore_rng(restored["rng"])
        self.assertEqual(random.random(), expected[0])
        self.assertEqual(np.random.rand(), expected[1])
        self.assertTrue(torch.equal(torch.rand(3), expected[2]))

    def test_ema_updates_float_and_copies_integer_buffers(self):
        model = ToyModel()
        ema = ModelEMA(model, .9)
        before = ema.module.head.weight.clone()
        with torch.no_grad():
            model.head.weight.add_(1)
            model.norm.num_batches_tracked.fill_(7)
        ema.update(model)
        self.assertTrue(torch.all(ema.module.head.weight > before))
        self.assertTrue(torch.all(ema.module.head.weight < model.head.weight))
        self.assertEqual(ema.module.norm.num_batches_tracked.item(), 7)
        self.assertTrue(all(not p.requires_grad for p in ema.module.parameters()))
        self.assertFalse(ema.module.training)

    def test_optimizer_bias_norm_no_decay_and_backbone_lr(self):
        model = ToyModel()
        optimizer = build_optimizer(model, {"lr": 1e-3, "backbone_lr": 1e-4, "weight_decay": .01})
        lookup = {id(p): group for group in optimizer.param_groups for p in group["params"]}
        self.assertEqual(lookup[id(model.backbone.weight)]["lr"], 1e-4)
        self.assertEqual(lookup[id(model.head.weight)]["lr"], 1e-3)
        self.assertEqual(lookup[id(model.head.weight)]["weight_decay"], .01)
        for parameter in (model.backbone.bias, model.head.bias, model.norm.weight, model.norm.bias):
            self.assertEqual(lookup[id(parameter)]["weight_decay"], 0.)

    def test_training_steps_clip_and_truncation(self):
        model = ToyModel()
        optimizer = build_optimizer(model, {"lr": .01})
        scheduler = build_scheduler(optimizer, 2, 3, .5)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        ema = ModelEMA(model)
        loader = [(torch.randn(2, 3), [{}, {}]) for _ in range(3)]
        before = model.head.weight.clone()
        metrics, step, complete = train_one_epoch(
            model, ToyCriterion(), loader, optimizer, scaler, scheduler,
            torch.device("cpu"), 0, 2, amp=False, ema=ema, max_steps=2)
        self.assertEqual(step, 2)
        self.assertEqual(ema.updates, 2)
        self.assertFalse(complete)
        self.assertTrue(np.isfinite(metrics["loss_total"]))
        self.assertFalse(torch.equal(before, model.head.weight))

    def test_scheduler_state_restores_next_lr(self):
        model = ToyModel()
        optimizer = build_optimizer(model, {"lr": .001})
        scheduler = build_scheduler(optimizer, 4, 3, 1)
        for _ in range(5):
            optimizer.step()
            scheduler.step()
        restored_optimizer = build_optimizer(model, {"lr": .001})
        restored_scheduler = build_scheduler(restored_optimizer, 4, 3, 1)
        restored_optimizer.load_state_dict(optimizer.state_dict())
        restored_scheduler.load_state_dict(scheduler.state_dict())
        optimizer.step()
        scheduler.step()
        restored_optimizer.step()
        restored_scheduler.step()
        self.assertEqual(scheduler.get_last_lr(), restored_scheduler.get_last_lr())


if __name__ == "__main__":
    unittest.main()
