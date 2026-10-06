import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch

from tpq.evaluation import evaluate_coco, precision_recall_f1, predictions_to_coco


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "gt.json"
        self.data = {"images": [{"id": 3, "width": 80, "height": 40},
                                {"id": 9, "width": 40, "height": 80}],
                     "categories": [{"id": 7, "name": "uav"}],
                     "annotations": [{"id": 1, "image_id": 3, "category_id": 7,
                                      "bbox": [8, 4, 16, 8]}]}
        self.write()
        self.perfect = [{"image_id": 3, "category_id": 7, "bbox": [8, 4, 16, 8], "score": 0.9}]

    def write(self):
        self.path.write_text(json.dumps(self.data), encoding="utf-8")

    def quiet(self, function, *args, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return function(*args, **kwargs)

    def test_perfect_ap_and_undefined_size_bin(self):
        before = self.path.read_bytes()
        metrics = self.quiet(evaluate_coco, self.path, self.perfect)
        for key in ("AP", "AP50", "AP75", "APs", "AR100"):
            self.assertAlmostEqual(metrics[key], 100.0, places=5)
        self.assertIsNone(metrics["APm"])
        self.assertIsNone(metrics["APl"])
        self.assertEqual(self.path.read_bytes(), before)

    def test_empty_predictions_and_negative_only_selection(self):
        metrics = self.quiet(evaluate_coco, self.path, [])
        self.assertEqual(metrics["AP"], 0.0)
        metrics = self.quiet(evaluate_coco, self.path, [], image_ids=[9])
        self.assertIsNone(metrics["AP"])

    def test_box_coordinate_restore_clipping_and_topk(self):
        outputs = {"pred_logits": torch.tensor([[[2.0], [1.0], [3.0]]]),
                   "pred_boxes": torch.tensor([[[0.2, 0.2, 0.2, 0.2],
                                                  [0.0, 0.0, 0.2, 0.2],
                                                  [0.4, 0.4, -0.1, 0.1]]])}
        targets = [{"image_id": torch.tensor(3), "orig_size": torch.tensor([40, 80])}]
        results = predictions_to_coco(outputs, targets, category_id=7)
        self.assertEqual(len(results), 2)
        for actual, expected in zip(results[0]["bbox"], [8, 4, 16, 8]):
            self.assertAlmostEqual(actual, expected, places=4)
        for actual, expected in zip(results[1]["bbox"], [0, 0, 8, 4]):
            self.assertAlmostEqual(actual, expected, places=4)
        self.assertEqual(results[0]["category_id"], 7)
        self.assertEqual(len(predictions_to_coco(outputs, targets, max_detections=1)), 1)

    def test_false_alarm_on_negative_frame_and_duplicate(self):
        predictions = self.perfect + [{"image_id": 9, "category_id": 7,
                                       "bbox": [1, 1, 4, 4], "score": 0.95},
                                      {**self.perfect[0], "score": 0.8}]
        metrics = self.quiet(precision_recall_f1, self.path, predictions)
        self.assertEqual((metrics["TP"], metrics["FP"], metrics["FN"]), (1, 2, 0))
        self.assertAlmostEqual(metrics["P"], 100 / 3)
        self.assertEqual(metrics["R"], 100)

    def test_crowd_region_ignores_multiple_overlapping_predictions(self):
        self.data["annotations"].append({"id": 2, "image_id": 9, "category_id": 7,
                                          "bbox": [0, 0, 30, 30], "iscrowd": 1})
        self.write()
        predictions = self.perfect + [{"image_id": 9, "category_id": 7,
                                       "bbox": [1, 1, 4, 4], "score": 0.8},
                                      {"image_id": 9, "category_id": 7,
                                       "bbox": [10, 10, 4, 4], "score": 0.7}]
        metrics = self.quiet(precision_recall_f1, self.path, predictions)
        self.assertEqual((metrics["TP"], metrics["FP"], metrics["FN"]), (1, 0, 0))

    def test_unknown_prediction_category_fails(self):
        with self.assertRaisesRegex(ValueError, "category ID"):
            self.quiet(evaluate_coco, self.path, [{**self.perfect[0], "category_id": 1}])


if __name__ == "__main__":
    unittest.main()
