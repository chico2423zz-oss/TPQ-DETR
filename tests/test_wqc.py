"""WQC invariants and agreement with an independent greedy reference."""

import unittest

import torch
from torch.nn import functional as F

from tpq.wqc import select_wqc_indices


def greedy_reference(scores, prior, shapes, k, kr, threshold, mask, block_size=2):
    """Deliberately simple per-image oracle; not used by the implementation."""
    h, w = shapes[0]
    aligned = F.interpolate(prior.float(), size=(h, w), mode="bilinear",
                            align_corners=False).flatten(1)
    result = []
    for batch in range(scores.shape[0]):
        p = scores[batch].tolist()
        m = aligned[batch].tolist()
        valid = mask[batch].tolist()
        order = sorted((i for i in range(len(p)) if valid[i]), key=lambda i: (-p[i], i))
        original = order[:k]
        eligible = [i for i in range(h * w)
                    if valid[i] and i not in original and m[i] >= threshold]
        eligible.sort(key=lambda i: (-m[i] * (1 - p[i]), i))
        rescue, blocks = [], set()
        for i in eligible:
            if len(rescue) >= kr:
                break
            block = (i // w // block_size, i % w // block_size)
            if block not in blocks:
                rescue.append(i)
                blocks.add(block)
        selected = original[:k - kr] + rescue
        for i in order:
            if len(selected) >= k:
                break
            if i not in selected:
                selected.append(i)
        result.append(selected)
    return torch.tensor(result, dtype=torch.long)


class WQCTests(unittest.TestCase):
    def setUp(self):
        self.shapes = [(4, 4), (2, 2), (1, 1)]
        self.scores = torch.linspace(.99, .01, 21).unsqueeze(0)
        self.prior = torch.ones(1, 1, 8, 8)

    def test_fixed_budget_outside_original_and_cell_cap(self):
        selected, diag = select_wqc_indices(self.scores, self.prior, self.shapes,
                                            num_queries=6, rescue_slots=3,
                                            return_diagnostics=True)
        self.assertEqual(selected.shape, (1, 6))
        self.assertEqual(selected.unique().numel(), 6)
        self.assertTrue(torch.equal(selected[0, :3], torch.tensor([0, 1, 2])))
        rescued = selected[diag["rescue_mask"]].tolist()
        self.assertEqual(len(rescued), 3)
        self.assertTrue(all(6 <= i < 16 for i in rescued))
        cells = [(i // 4 // 2, i % 4 // 2) for i in rescued]
        self.assertEqual(len(set(cells)), len(cells))
        self.assertEqual(diag["num_backfilled"].tolist(), [0])

    def test_constraint_does_not_remove_retained_same_cell(self):
        selected = select_wqc_indices(self.scores, self.prior, self.shapes,
                                      num_queries=6, rescue_slots=2)
        self.assertEqual(selected[0, :4].tolist(), [0, 1, 2, 3])

    def test_no_eligible_restores_original_top_k(self):
        selected, diag = select_wqc_indices(self.scores, self.prior * 0, self.shapes,
                                            num_queries=6, rescue_slots=3,
                                            return_diagnostics=True)
        self.assertEqual(selected.tolist(), [[0, 1, 2, 3, 4, 5]])
        self.assertEqual(diag["num_rescued"].tolist(), [0])
        self.assertEqual(diag["num_backfilled"].tolist(), [3])

    def test_partial_rescue_backfills_in_original_order(self):
        prior = torch.zeros(1, 1, 4, 4)
        prior[0, 0, 3, 3] = 1
        selected, diag = select_wqc_indices(self.scores, prior, self.shapes,
                                            num_queries=6, rescue_slots=3,
                                            return_diagnostics=True)
        self.assertEqual(selected.tolist(), [[0, 1, 2, 15, 3, 4]])
        self.assertEqual(diag["num_rescued"].tolist(), [1])
        self.assertEqual(diag["num_backfilled"].tolist(), [2])

    def test_zero_rescue_equals_stable_top_k(self):
        scores = torch.ones_like(self.scores) * .5
        selected = select_wqc_indices(scores, self.prior, self.shapes,
                                      num_queries=6, rescue_slots=0)
        self.assertEqual(selected.tolist(), [[0, 1, 2, 3, 4, 5]])

    def test_equal_rescue_scores_choose_lowest_indices(self):
        selected = select_wqc_indices(torch.ones_like(self.scores) * .5,
                                      self.prior, self.shapes, num_queries=4,
                                      rescue_slots=2)
        # S0=0,1,2,3. The first two available block winners are 4 and 6.
        self.assertEqual(selected.tolist(), [[0, 1, 4, 6]])

    def test_broadcast_mask_excludes_invalid_even_with_nan_score(self):
        scores = self.scores.repeat(2, 1)
        scores[:, 0] = torch.nan
        mask = torch.ones(21, dtype=torch.bool)
        mask[[0, 14, 15]] = False
        selected = select_wqc_indices(scores, self.prior.repeat(2, 1, 1, 1),
                                      self.shapes, 6, 3, valid_mask=mask)
        self.assertTrue(mask[selected].all())
        self.assertTrue(torch.equal(selected[0], selected[1]))

    def test_fewer_valid_candidates_is_error(self):
        mask = torch.arange(21) < 5
        with self.assertRaisesRegex(ValueError, "at least"):
            select_wqc_indices(self.scores, self.prior, self.shapes, 6, 3,
                               valid_mask=mask)

    def test_odd_grid_and_different_batches_match_greedy_reference(self):
        generator = torch.Generator().manual_seed(42)
        for h, w in ((3, 5), (1, 3), (5, 1), (5, 7)):
            shapes = [(h, w), (2, 2), (1, 1)]
            n = h * w + 5
            for kr in (0, 1, 3):
                # Quantization creates ties so this also verifies stable rules.
                scores = torch.randint(0, 6, (3, n), generator=generator).float() / 5
                prior = torch.randint(0, 3, (3, 1, h * 2, w * 2),
                                      generator=generator).float() / 2
                mask = torch.rand(3, n, generator=generator) > .2
                mask[:, :5] = True
                expected = greedy_reference(scores, prior, shapes, 5, kr, .5, mask)
                actual = select_wqc_indices(scores, prior, shapes, 5, kr, .5, mask)
                self.assertTrue(torch.equal(actual, expected), (h, w, kr, actual, expected))

    def test_all_queries_can_be_reserved_and_partial_blocks_count(self):
        shapes = [(3, 3), (1, 1), (1, 1)]
        scores = torch.arange(11).float().unsqueeze(0) / 11
        prior = torch.ones(1, 1, 6, 6)
        selected = select_wqc_indices(scores, prior, shapes, 4, 4)
        expected = greedy_reference(scores, prior, shapes, 4, 4, .5,
                                    torch.ones_like(scores, dtype=torch.bool))
        self.assertTrue(torch.equal(selected, expected))
        self.assertEqual(selected.unique().numel(), 4)

    def test_outputs_do_not_require_grad(self):
        _, diag = select_wqc_indices(self.scores.requires_grad_(),
                                    self.prior.requires_grad_(), self.shapes,
                                    6, 3, return_diagnostics=True)
        self.assertTrue(all(not value.requires_grad for value in diag.values()))

    def test_validation(self):
        cases = [dict(num_queries=22), dict(num_queries=6, rescue_slots=7),
                 dict(num_queries=6, rescue_slots=2, threshold=1.1),
                 dict(num_queries=6, rescue_slots=2, block_size=0)]
        for args in cases:
            with self.assertRaises(ValueError):
                select_wqc_indices(self.scores, self.prior, self.shapes, **args)
        with self.assertRaisesRegex(ValueError, "candidate count"):
            select_wqc_indices(self.scores, self.prior, [(2, 2)], 6, 2)
        with self.assertRaisesRegex(ValueError, "probabilities"):
            select_wqc_indices(self.scores * 2, self.prior, self.shapes, 6, 2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_cuda_matches_cpu(self):
        expected = select_wqc_indices(self.scores, self.prior, self.shapes, 6, 3)
        actual = select_wqc_indices(self.scores.cuda(), self.prior.cuda(),
                                    self.shapes, 6, 3)
        self.assertTrue(torch.equal(actual.cpu(), expected))


if __name__ == "__main__":
    unittest.main()
