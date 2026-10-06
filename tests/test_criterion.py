"""Criterion regression tests against the pinned official RT-DETRv2 losses."""

import unittest

import torch
import torch.nn.functional as F

from tpq.criterion import (
    TPQCriterion, PTCMatcher, PixelToleranceCurriculum,
    RTDETRCriterionv2, HungarianMatcher, MATCH_WEIGHTS,
)


def sample(empty=False, all_branches=False):
    generator = torch.Generator().manual_seed(903)

    def layer(queries=5):
        return {"pred_logits": torch.randn(2, queries, 1, generator=generator, requires_grad=True),
                "pred_boxes": torch.rand(2, queries, 4, generator=generator, requires_grad=True)}

    outputs = layer()
    gt = torch.empty((0, 4)) if empty else torch.tensor([[0.5, 0.5, 0.04, 0.04]])
    targets = [dict(boxes=gt, labels=torch.zeros(len(gt), dtype=torch.int64),
                    orig_size=torch.tensor([100, 100]), input_size=torch.tensor([100, 100]),
                    scale_xy=torch.tensor([1., 1.])),
               dict(boxes=torch.empty((0, 4)), labels=torch.empty(0, dtype=torch.int64),
                    orig_size=torch.tensor([100, 100]), input_size=torch.tensor([100, 100]),
                    scale_xy=torch.tensor([1., 1.]))]
    if all_branches:
        outputs["aux_outputs"] = [layer(), layer()]
        outputs["enc_aux_outputs"] = [layer()]
        outputs["enc_meta"] = {"class_agnostic": False}
        outputs["dn_aux_outputs"] = [layer(4), layer(4)]
        outputs["dn_meta"] = {"dn_num_group": 2,
                              "dn_positive_idx": [torch.tensor([0, 2]) if len(gt) else torch.empty(0, dtype=torch.int64),
                                                  torch.empty(0, dtype=torch.int64)]}
    return outputs, targets


class TPQCriterionTests(unittest.TestCase):
    def test_baseline_vfl_is_exact_official_criterion(self):
        outputs, targets = sample(all_branches=True)
        official = RTDETRCriterionv2(
            matcher=HungarianMatcher(MATCH_WEIGHTS.copy(), use_focal_loss=True, alpha=.25, gamma=2),
            weight_dict={"loss_vfl": 1, "loss_bbox": 5, "loss_giou": 2},
            losses=["vfl", "boxes"], alpha=.75, gamma=2, num_classes=1,
        )
        expected = official(outputs, targets)
        actual = TPQCriterion(classification="vfl", use_ptc=False)(outputs, targets)
        self.assertEqual(expected.keys(), actual.keys())
        for key in expected:
            self.assertTrue(torch.equal(expected[key], actual[key]), key)

    def test_empty_gt_all_branches_stay_finite(self):
        outputs, targets = sample(empty=True, all_branches=True)
        for classification, enabled in (("vfl", False), ("mal", False), ("mal", True)):
            with self.subTest(classification=classification, enabled=enabled):
                losses = TPQCriterion(classification=classification, use_ptc=enabled)(outputs, targets)
                self.assertTrue(all(torch.isfinite(value) for value in losses.values()))
                for key, value in losses.items():
                    if "bbox" in key or "giou" in key:
                        self.assertEqual(value.item(), 0)
        sum(losses.values()).backward()
        self.assertTrue(torch.isfinite(outputs["pred_logits"].grad).all())

    def test_strict_regression_unaffected_by_tolerance_for_fixed_matching(self):
        gt = torch.tensor([[.50, .50, .04, .04]])
        pred = torch.tensor([[[.51, .51, .04, .04]]], requires_grad=True)
        outputs = {"pred_logits": torch.zeros(1, 1, 1, requires_grad=True), "pred_boxes": pred}
        targets = [{"boxes": gt, "labels": torch.zeros(1, dtype=torch.int64),
                    "orig_size": (100, 100), "input_size": (100, 100)}]
        strict = TPQCriterion(classification="mal", use_ptc=True, delta_pixels=0)(outputs, targets)
        tolerant = TPQCriterion(classification="mal", use_ptc=True, delta_pixels=2)(outputs, targets)
        torch.testing.assert_close(strict["loss_bbox"], tolerant["loss_bbox"], rtol=0, atol=0)
        torch.testing.assert_close(strict["loss_giou"], tolerant["loss_giou"], rtol=0, atol=0)

    def test_denoising_is_original_vfl_and_independent_of_ptc(self):
        outputs, targets = sample(all_branches=True)
        baseline = TPQCriterion()(outputs, targets)
        ptc = TPQCriterion(classification="mal", use_ptc=True)(outputs, targets)
        dn_keys = [key for key in baseline if "_dn_" in key]
        self.assertTrue(dn_keys)
        self.assertFalse(any("mal_dn" in key for key in ptc))
        for key in dn_keys:
            torch.testing.assert_close(baseline[key], ptc[key])

    def test_mal_positive_soft_target_and_stop_gradient(self):
        outputs = {"pred_logits": torch.tensor([[[1.0], [-0.7]]], requires_grad=True),
                   "pred_boxes": torch.tensor([[[.51, .51, .04, .04], [.9, .9, .1, .1]]], requires_grad=True)}
        targets = [{"boxes": torch.tensor([[.5, .5, .04, .04]]), "labels": torch.tensor([0]),
                    "orig_size": (100, 100), "input_size": (100, 100)}]
        indices = [(torch.tensor([0]), torch.tensor([0]))]
        criterion = TPQCriterion(classification="mal", use_ptc=True)
        actual = criterion.loss_mal(outputs, targets, indices, num_boxes=1)["loss_mal"]
        qbar = 9 / 23 + .375 * (1 - 9 / 23)
        expected_positive = F.binary_cross_entropy_with_logits(torch.tensor(1.), torch.tensor(qbar ** 2))
        negative_logit = torch.tensor(-.7, requires_grad=True)
        expected_negative = negative_logit.sigmoid().square() * F.softplus(negative_logit)
        torch.testing.assert_close(actual, expected_positive + expected_negative)
        expected_negative.backward()
        actual.backward()
        self.assertIsNone(outputs["pred_boxes"].grad)
        torch.testing.assert_close(outputs["pred_logits"].grad[0, 1, 0], negative_logit.grad)

    def test_mal_only_requires_no_ptc_metadata(self):
        outputs, targets = sample()
        targets = [{"boxes": t["boxes"], "labels": t["labels"]} for t in targets]
        losses = TPQCriterion(classification="mal", use_ptc=False)(outputs, targets)
        self.assertIn("loss_mal", losses)
        self.assertTrue(torch.isfinite(losses["loss_mal"]))

    def test_end_of_curriculum_recovers_mal_only(self):
        outputs, targets = sample(all_branches=True)
        strict = TPQCriterion(classification="mal", use_ptc=False)(outputs, targets)
        ptc = TPQCriterion(classification="mal", use_ptc=True)(outputs, targets, progress=.8)
        self.assertEqual(strict.keys(), ptc.keys())
        for key in strict:
            torch.testing.assert_close(strict[key], ptc[key])

    def test_matcher_zero_reward_matches_original(self):
        outputs, targets = sample()
        expected = HungarianMatcher(MATCH_WEIGHTS, use_focal_loss=True, alpha=.25, gamma=2)(outputs, targets)
        actual = PTCMatcher(PixelToleranceCurriculum())(outputs, targets, progress=1)
        for pair_actual, pair_expected in zip(actual["indices"], expected["indices"]):
            for actual_ids, expected_ids in zip(pair_actual, pair_expected):
                self.assertTrue(torch.equal(actual_ids, expected_ids))

    def test_tolerance_reward_can_change_one_to_one_assignment(self):
        # A translated, correctly sized candidate can receive a reward; an
        # already-centered larger box cannot. Strong reward should prefer A.
        outputs = {"pred_logits": torch.zeros(1, 2, 1),
                   "pred_boxes": torch.tensor([[[.51, .51, .04, .04], [.5, .5, .05, .05]]])}
        targets = [{"boxes": torch.tensor([[.5, .5, .04, .04]]), "labels": torch.tensor([0]),
                    "orig_size": (100, 100), "input_size": (100, 100)}]
        baseline = HungarianMatcher(MATCH_WEIGHTS, use_focal_loss=True, alpha=.25, gamma=2)(outputs, targets)
        tolerant = PTCMatcher(PixelToleranceCurriculum(), lambda_tol=10)(outputs, targets)
        self.assertEqual(baseline["indices"][0][0].tolist(), [1])
        self.assertEqual(tolerant["indices"][0][0].tolist(), [0])
        self.assertEqual(tolerant["indices"][0][1].tolist(), [0])

    def test_heatmap_is_separate_and_metadata_does_not_change_detection_losses(self):
        outputs, targets = sample()
        criterion = TPQCriterion()
        baseline = criterion(outputs, targets)
        outputs["heatmap_logits"] = torch.zeros(2, 1, 8, 8, requires_grad=True)
        outputs["wqc_stats"] = {"not_a_tensor": 3}
        result = criterion(outputs, targets)
        self.assertIn("loss_heatmap", result)
        for key in baseline:
            self.assertTrue(torch.equal(result[key], baseline[key]))
        sum(result.values()).backward()
        self.assertTrue(torch.isfinite(outputs["heatmap_logits"].grad).all())

    def test_agnostic_encoder_does_not_mutate_targets(self):
        outputs, targets = sample(all_branches=True)
        outputs["enc_meta"]["class_agnostic"] = True
        original = targets[0]["labels"].clone()
        criterion = TPQCriterion(classification="mal", use_ptc=True)
        losses = criterion(outputs, targets)
        self.assertTrue(torch.equal(original, targets[0]["labels"]))
        self.assertIn("loss_mal_enc_0", losses)

    def test_multiclass_agnostic_encoder_uses_zero_labels_only_inside_branch(self):
        outputs, targets = sample()
        outputs["pred_logits"] = outputs["pred_logits"].repeat(1, 1, 2)
        outputs["enc_aux_outputs"] = [{"pred_logits": outputs["pred_logits"][..., :1],
                                        "pred_boxes": outputs["pred_boxes"]}]
        outputs["enc_meta"] = {"class_agnostic": True}
        targets[0]["labels"].fill_(1)
        for classification in ("mal", "vfl"):
            criterion = TPQCriterion(num_classes=2, classification=classification, use_ptc=True)
            losses = criterion(outputs, targets)
            self.assertTrue(all(torch.isfinite(value) for value in losses.values()))
            self.assertEqual(criterion.baseline.num_classes, 2)
            self.assertEqual(targets[0]["labels"].item(), 1)

    def test_missing_metadata_fails_for_ptc(self):
        outputs, targets = sample()
        targets[0].pop("orig_size")
        with self.assertRaisesRegex(ValueError, "metadata"):
            TPQCriterion(classification="mal", use_ptc=True)(outputs, targets)


if __name__ == "__main__":
    unittest.main()
