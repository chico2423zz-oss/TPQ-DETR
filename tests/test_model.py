import copy
from pathlib import Path
import tempfile
import unittest

import torch

from tpq.config import load_config
from tpq.model import build_model, load_weights
from tpq.criterion import TPQCriterion
from src.zoo.rtdetr.rtdetr import RTDETR
from src.zoo.rtdetr.rtdetrv2_decoder import RTDETRTransformerv2


SMALL = dict(hidden_dim=32, dim_feedforward=128, num_queries=20,
             num_decoder_layers=1, num_denoising=0, tbs_hidden_dim=16,
             wqc_rescue_slots=4)


def targets(empty=False):
    return [dict(boxes=torch.empty(0, 4) if empty else torch.tensor([[.4, .5, .03, .04]]),
                 labels=torch.empty(0, dtype=torch.long) if empty else torch.zeros(1, dtype=torch.long),
                 orig_size=torch.tensor([256, 384]), input_size=torch.tensor([128, 128]),
                 scale_xy=torch.tensor([128 / 384, .5])) for _ in range(2)]


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_baseline_matches_official_forward(self):
        torch.manual_seed(7)
        model = build_model(dict(SMALL, use_tbs=False, use_wqc=False)).eval()
        backbone = copy.deepcopy(model.backbone)
        backbone.return_idx = [1, 2, 3]
        official_decoder = RTDETRTransformerv2(
            num_classes=1, hidden_dim=32, num_queries=20, feat_channels=[32]*3,
            feat_strides=[8, 16, 32], num_points=[4, 4, 4], num_layers=1,
            dim_feedforward=128, num_denoising=0)
        official_decoder.load_state_dict(model.decoder.state_dict(), strict=True)
        official = RTDETR(backbone, copy.deepcopy(model.encoder), official_decoder).eval()
        images = torch.rand(2, 3, 128, 128)
        with torch.no_grad():
            actual, expected = model(images), official(images)
        for key in ("pred_boxes", "pred_logits"):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def test_full_backward_and_query_invariants(self):
        model = build_model(dict(SMALL, use_tbs=True, use_wqc=True)).train()
        batch = targets()
        output = model(torch.rand(2, 3, 128, 128), batch, return_diagnostics=True)
        self.assertEqual(tuple(output["pred_boxes"].shape), (2, 20, 4))
        self.assertEqual(tuple(output["heatmap_logits"].shape), (2, 1, 32, 32))
        self.assertEqual(model.decoder._prior, None)
        self.assertTrue((output["wqc_diagnostics"]["num_rescued"] <= 4).all())
        losses = TPQCriterion(classification="mal", use_ptc=True)(output, batch, progress=.2)
        sum(losses.values()).backward()
        for parameter in (model.tbs.project_c2.weight, model.tbs.prior_head[-1].weight,
                          model.tbs.eta_logit, model.decoder.dec_score_head[0].weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()), 0.)

    def test_all_negative_batch_with_denoising_enabled(self):
        model = build_model(dict(SMALL, num_denoising=10)).train()
        batch = targets(empty=True)
        output = model(torch.rand(2, 3, 128, 128), batch)
        losses = TPQCriterion(classification="mal", use_ptc=True)(output, batch)
        loss = sum(losses.values())
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_all_paper_configs_construct(self):
        for path in (Path(__file__).resolve().parents[1] / "configs").glob("*.yml"):
            with self.subTest(config=path.name):
                config = load_config(path)
                model_config = dict(config["model"], **SMALL)
                model = build_model(model_config)
                TPQCriterion(**config["criterion"])
                has_prior = any(model_config.get(k, False) for k in ("use_tbs", "use_wqc", "supervision_only"))
                self.assertEqual(model.tbs is not None, has_prior)

    def test_load_coco_classifier_reinitialization_and_strict_reload(self):
        model = build_model(dict(SMALL, use_tbs=False, use_wqc=False))
        state = copy.deepcopy(model.state_dict())
        state["decoder.enc_score_head.weight"] = torch.rand(80, 32)
        state["decoder.enc_score_head.bias"] = torch.rand(80)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pth"
            torch.save({"ema": {"module": state}}, path)
            report = load_weights(model, path)
            self.assertEqual(len(report["skipped_shapes"]), 2)
            with self.assertRaises(ValueError):
                load_weights(model, path, strict=True)
            torch.save({"model": model.state_dict()}, path)
            self.assertFalse(load_weights(model, path, strict=True)["missing_keys"])

    def test_config_cycle_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yml"
            path.write_text("_base_: config.yml", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)

    def test_incomplete_backbone_checkpoint_rejected(self):
        model = build_model(dict(SMALL, use_tbs=False, use_wqc=False))
        state = dict(model.state_dict())
        key = next(name for name in state if name.startswith("backbone.") and name.endswith("running_mean"))
        del state[key]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "incomplete.pth"
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, "missing baseline architecture"):
                load_weights(model, path)


if __name__ == "__main__":
    unittest.main()
