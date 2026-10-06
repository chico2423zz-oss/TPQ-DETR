"""Behavioral checks of the manuscript's TBS and box-supervision invariants."""

import math
import unittest

import torch

from tpq.tbs import TargetPreservingSuppression, box_heatmap_targets, heatmap_loss


class TestTBS(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_constant_feature_has_no_gaussian_residual(self):
        module = TargetPreservingSuppression(4, 8, 4)
        constant = torch.full((2, 4, 11, 13), 3.25)
        torch.testing.assert_close(module.gaussian_smooth(constant), constant)
        self.assertFalse(module.gaussian_kernel.requires_grad)
        self.assertAlmostEqual(module.gaussian_kernel.sum().item(), 1.0, places=6)

    def test_shapes_bounds_and_full_backward(self):
        torch.manual_seed(21)
        module = TargetPreservingSuppression(4, 8, 4)
        c2 = torch.randn(2, 4, 15, 17, requires_grad=True)
        c3 = torch.randn(2, 8, 8, 9, requires_grad=True)
        feature, logits = module(c2, c3)
        self.assertEqual(feature.shape, c3.shape)
        self.assertEqual(logits.shape, (2, 1, 15, 17))
        for coefficient in (module.alpha, module.beta, module.eta):
            self.assertAlmostEqual(coefficient.item(), 0.001, places=7)
        targets = [{"boxes": torch.tensor([[0.5, 0.5, 0.12, 0.08]])},
                   {"boxes": torch.empty(0, 4)}]
        (feature.square().mean() + heatmap_loss(logits, targets)).backward()
        for parameter in (module.alpha_logit, module.beta_logit, module.eta_logit,
                          module.prior_head[-1].weight, module.project_c2.weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0.0)
        with torch.no_grad():
            module.alpha_logit.fill_(-100)
            module.beta_logit.fill_(100)
        for coefficient in (module.alpha, module.beta, module.eta):
            self.assertTrue(0.0 <= coefficient.item() <= 0.5)

    def test_wqc_only_leaves_features_exactly_unchanged(self):
        module = TargetPreservingSuppression(4, 8, 4, enable_modulation=False)
        c2, c3 = torch.randn(1, 4, 12, 16), torch.randn(1, 8, 6, 8)
        feature, logits = module(c2, c3)
        self.assertIs(feature, c3)
        self.assertEqual(logits.shape, (1, 1, 12, 16))
        heatmap_loss(logits, [{"boxes": torch.empty(0, 4)}]).backward()
        self.assertIsNotNone(module.prior_head[-1].weight.grad)
        self.assertIsNone(module.downsample[-1].weight.grad)

    def test_wrong_stride_is_rejected(self):
        module = TargetPreservingSuppression(4, 8, 4)
        with self.assertRaisesRegex(ValueError, "stride 2"):
            module(torch.randn(1, 4, 12, 12), torch.randn(1, 8, 7, 7))


class TestHeatmapSupervision(unittest.TestCase):
    def test_pixel_center_and_maximum_over_objects(self):
        box = torch.tensor([[0.5, 0.5, 0.2, 0.2]], requires_grad=True)
        one = box_heatmap_targets([{"boxes": box}], (5, 5), "cpu", torch.float32)
        repeated = box_heatmap_targets([{"boxes": box.repeat(2, 1)}], (5, 5), "cpu")
        torch.testing.assert_close(one, repeated)
        self.assertEqual(one[0, 0, 2, 2].item(), 1.0)
        self.assertAlmostEqual(one[0, 0, 2, 3].item(), math.exp(-0.5), places=6)
        self.assertFalse(one.requires_grad)

    def test_empty_ground_truth_is_finite_and_learns_background(self):
        logits = torch.zeros(2, 1, 4, 6, requires_grad=True)
        targets = [{"boxes": torch.empty(0, 4)} for _ in range(2)]
        loss = heatmap_loss(logits, targets)
        self.assertAlmostEqual(loss.item(), math.log(2.0), places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue((logits.grad > 0).all())

    def test_foreground_background_are_separately_normalized(self):
        logits = torch.zeros(1, 1, 9, 9)
        targets = [{"boxes": torch.tensor([[0.5, 0.5, 0.1, 0.1]])}]
        self.assertAlmostEqual(heatmap_loss(logits, targets).item(), 2 * math.log(2), places=6)

    def test_mask_excludes_loss_and_gradients(self):
        logits = torch.zeros(1, 1, 5, 5, requires_grad=True)
        valid = torch.ones(1, 5, 5, dtype=torch.bool)
        valid[:, :, 0] = False
        targets = [{"boxes": torch.empty(0, 4)}]
        heatmap_loss(logits, targets, valid).backward()
        self.assertTrue((logits.grad[:, :, :, 0] == 0).all())
        self.assertTrue((logits.grad[:, :, :, 1:] > 0).all())
        all_invalid = heatmap_loss(logits, targets, torch.zeros_like(valid))
        self.assertEqual(all_invalid.item(), 0.0)

    def test_extreme_logits_keep_finite_loss_and_gradients(self):
        logits = torch.tensor([1000.0, -1000.0] * 8).reshape(1, 1, 4, 4).requires_grad_()
        targets = [{"boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]])}]
        loss = heatmap_loss(logits, targets)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
