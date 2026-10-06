"""Geometric and curriculum invariants for PTC; run with unittest discovery."""

import unittest

import torch

from tpq.ptc import PixelToleranceCurriculum


class PixelToleranceCurriculumTests(unittest.TestCase):
    def setUp(self):
        self.ptc = PixelToleranceCurriculum()
        self.gt = torch.tensor([[0.50, 0.50, 0.04, 0.04]])
        self.pred = torch.tensor([[0.51, 0.51, 0.04, 0.04]])

    def quality(self, pred=None, gt=None, **kwargs):
        arguments = dict(orig_size=(100, 100), input_size=(100, 100), progress=0.0)
        arguments.update(kwargs)
        return self.ptc.quality(
            self.pred if pred is None else pred,
            self.gt if gt is None else gt,
            **arguments,
        )

    def test_four_pixel_boxes_diagonal_one_pixel_offset(self):
        result = self.quality()
        self.assertAlmostEqual(result["q0"].item(), 9 / 23, places=5)
        self.assertAlmostEqual(result["q_delta"].item(), 1, places=5)
        self.assertAlmostEqual(result["rho"].item(), 0.5 * (1 - 4 / 16), places=6)
        expected = 9 / 23 + 0.375 * (1 - 9 / 23)
        self.assertAlmostEqual(result["qbar"].item(), expected, places=5)

    def test_tolerant_quality_never_decreases(self):
        generator = torch.Generator().manual_seed(74)
        pred = torch.rand((17, 4), generator=generator)
        gt = torch.rand((11, 4), generator=generator)
        result = self.quality(pred, gt)
        self.assertEqual(result["q0"].shape, (17, 11))
        self.assertTrue(torch.all(result["q_delta"] >= result["q0"]))
        self.assertTrue(torch.all(result["qbar"] >= result["q0"]))
        self.assertTrue(torch.all(result["qbar"] <= result["q_delta"] + 1e-7))

    def test_zero_tolerance_is_exactly_strict(self):
        self.ptc = PixelToleranceCurriculum(delta_pixels=0)
        result = self.quality()
        self.assertTrue(torch.equal(result["q0"], result["q_delta"]))
        self.assertTrue(torch.equal(result["q0"], result["qbar"]))

    def test_final_twenty_percent_is_strict(self):
        for progress in (0.8, 0.9, 1.0, 1.1):
            with self.subTest(progress=progress):
                result = self.quality(progress=progress)
                self.assertEqual(result["reward"].item(), 0)
                self.assertTrue(torch.equal(result["q0"], result["qbar"]))
        early = self.quality(progress=0)["reward"]
        half = self.quality(progress=0.4)["reward"]
        torch.testing.assert_close(half, early / 2)

    def test_large_target_does_not_get_tolerance_reward(self):
        result = self.quality(gt=torch.tensor([[0.5, 0.5, 0.2, 0.2]]))
        self.assertEqual(result["rho"].item(), 0)
        self.assertEqual(result["reward"].item(), 0)

    def test_anisotropic_resize_transforms_original_pixels(self):
        # Original size 100x200 -> input 200x100: sx=.5, sy=2.
        # One original pixel means .005 and .01 in normalized input axes.
        gt = torch.tensor([[0.5, 0.5, 0.02, 0.04]])
        pred = torch.tensor([[0.505, 0.51, 0.02, 0.04]])
        result = self.quality(pred, gt, orig_size=(100, 200), input_size=(200, 100))
        self.assertAlmostEqual(result["q0"].item(), 9 / 23, places=5)
        self.assertAlmostEqual(result["q_delta"].item(), 1, places=5)
        explicit = self.quality(
            pred, gt, orig_size=(100, 200), input_size=(200, 100), scale_xy=(0.5, 2)
        )
        for key in result:
            torch.testing.assert_close(result[key], explicit[key])

    def test_letterbox_uses_actual_scale_not_padded_size(self):
        # 100x200 image -> 200x400 content in 400x400 padded input.
        gt = torch.tensor([[0.5, 0.5, 0.02, 0.02]])
        pred = torch.tensor([[0.505, 0.505, 0.02, 0.02]])
        result = self.quality(
            pred, gt, orig_size=(100, 200), input_size=(400, 400), scale_xy=(2, 2)
        )
        self.assertAlmostEqual(result["q_delta"].item(), 1, places=5)
        # Two original pixels vertically cannot be fully corrected by delta=1.
        pred[:, 1] = 0.51
        result = self.quality(
            pred, gt, orig_size=(100, 200), input_size=(400, 400), scale_xy=(2, 2)
        )
        self.assertAlmostEqual(result["q_delta"].item(), 0.6, places=5)

    def test_shifted_box_is_not_clipped_at_image_boundary(self):
        gt = torch.tensor([[0.02, 0.02, 0.04, 0.04]])
        pred = torch.tensor([[0.01, 0.01, 0.04, 0.04]])
        result = self.quality(pred, gt)
        self.assertAlmostEqual(result["q_delta"].item(), 1, places=5)

    def test_aligned_matches_diagonal_of_pairwise(self):
        pred = self.pred.repeat(3, 1)
        gt = self.gt.repeat(3, 1)
        pred[:, 0] += torch.tensor([0.0, 0.02, -0.03])
        pairwise = self.quality(pred, gt)
        aligned = self.quality(pred, gt, pairwise=False)
        for key in pairwise:
            self.assertEqual(aligned[key].shape, (3,))
            torch.testing.assert_close(aligned[key], pairwise[key].diagonal())

    def test_empty_inputs(self):
        empty = torch.empty((0, 4))
        for pred, gt, shape in ((empty, self.gt, (0, 1)), (self.pred, empty, (1, 0)), (empty, empty, (0, 0))):
            result = self.quality(pred, gt)
            for value in result.values():
                self.assertEqual(value.shape, shape)
        result = self.quality(empty, empty, pairwise=False)
        self.assertEqual(result["qbar"].shape, (0,))

    def test_degenerate_boxes_stay_finite(self):
        result = self.quality(torch.zeros((1, 4)), torch.zeros((1, 4)))
        for value in result.values():
            self.assertTrue(torch.isfinite(value).all())
        self.assertEqual(result["q0"].item(), 0)

    def test_identical_tiny_boxes_keep_unit_iou(self):
        boxes = torch.tensor([[.9, .9, 1e-6, 1e-6]])
        result = self.quality(boxes, boxes)
        self.assertEqual(result["q0"].item(), 1)
        self.assertEqual(result["q_delta"].item(), 1)

    def test_float32_output_under_amp_and_backpropagation(self):
        pred = self.pred.clone().requires_grad_(True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            result = self.quality(pred, self.gt)
        self.assertEqual(result["qbar"].dtype, torch.float32)
        result["qbar"].sum().backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        result = self.quality(self.pred.half(), self.gt.half())
        self.assertEqual(result["qbar"].dtype, torch.float32)

    def test_invalid_hyperparameters(self):
        for kwargs in (
            {"delta_pixels": -1}, {"rho_max": 1}, {"rho_max": -0.1},
            {"tiny_size": 0}, {"decay_end": 0}, {"decay_end": 1.1},
            {"delta_pixels": float("nan")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                PixelToleranceCurriculum(**kwargs)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.quality(pred=torch.zeros(4))
        with self.assertRaises(ValueError):
            self.quality(pred=torch.tensor([[float("nan"), 0.5, 0.1, 0.1]]))
        with self.assertRaises(ValueError):
            self.quality(gt=torch.tensor([[0.5, 0.5, -0.1, 0.1]]))
        with self.assertRaises(ValueError):
            self.quality(pred=self.pred.repeat(2, 1), pairwise=False)
        for kwargs in ({"orig_size": (0, 100)}, {"input_size": (100,)}, {"scale_xy": (-1, 1)}, {"progress": -0.1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.quality(**kwargs)


if __name__ == "__main__":
    unittest.main()
