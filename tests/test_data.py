import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch

from tpq.data import CocoUAVDataset, assert_disjoint_splits, collate_fn


class TestCocoUAVDataset(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        Image.new("RGB", (80, 40), (100, 150, 200)).save(self.root / "object.png")
        Image.new("RGB", (40, 80), (200, 100, 150)).save(self.root / "empty.png")
        self.annotation_path = self.root / "annotations.json"
        self.data = {
            "images": [{"id": 3, "file_name": "object.png", "width": 80, "height": 40},
                       {"id": 9, "file_name": "empty.png", "width": 40, "height": 80}],
            "categories": [{"id": 7, "name": "uav"}],
            "annotations": [{"id": 1, "image_id": 3, "category_id": 7, "bbox": [8, 4, 16, 8]}],
        }
        self.write()

    def write(self):
        self.annotation_path.write_text(json.dumps(self.data), encoding="utf-8")

    def dataset(self, **kwargs):
        return CocoUAVDataset(self.root, self.annotation_path, image_size=(64, 96), **kwargs)

    def test_resize_metadata_single_category_and_negative_frame(self):
        dataset = self.dataset()
        image, target = dataset[0]
        self.assertEqual(image.shape, (3, 64, 96))
        self.assertTrue((image >= 0).all() and (image <= 1).all())
        self.assertEqual(dataset.category_id, 7)
        self.assertEqual(dataset.image_ids, [3, 9])
        self.assertEqual(target["labels"].tolist(), [0])
        torch.testing.assert_close(target["boxes"], torch.tensor([[0.2, 0.2, 0.2, 0.2]]))
        torch.testing.assert_close(target["scale_xy"], torch.tensor([1.2, 1.6]))
        self.assertEqual(target["orig_size"].tolist(), [40, 80])
        images, targets = collate_fn([dataset[0], dataset[1]])
        self.assertEqual(images.shape, (2, 3, 64, 96))
        self.assertEqual(targets[1]["boxes"].shape, (0, 4))
        self.assertEqual(targets[1]["labels"].numel(), 0)

    def test_forced_horizontal_flip_and_deterministic_validation(self):
        _, flipped = self.dataset(training=True, hflip_prob=1.0, color_jitter=0)[0]
        torch.testing.assert_close(flipped["boxes"], torch.tensor([[0.8, 0.2, 0.2, 0.2]]))
        validation = self.dataset(training=False, hflip_prob=1.0, color_jitter=1.0)
        image1, target1 = validation[0]
        image2, target2 = validation[0]
        torch.testing.assert_close(image1, image2, rtol=0, atol=0)
        torch.testing.assert_close(target1["boxes"], target2["boxes"])
        self.assertEqual(flipped["orig_size"].tolist(), [40, 80])
        torch.testing.assert_close(flipped["scale_xy"], torch.tensor([1.2, 1.6]))

    def test_clip_and_filter_invalid_boxes(self):
        for box in ([-8, -4, 16, 8], [2, 2, -1, 3], [90, 50, 8, 8], [1, 1, 0, 0]):
            self.data["annotations"].append({"id": len(self.data["annotations"]) + 1,
                                            "image_id": 3, "category_id": 7, "bbox": box})
        self.write()
        _, target = self.dataset()[0]
        self.assertEqual(len(target["boxes"]), 2)
        torch.testing.assert_close(target["boxes"][1], torch.tensor([0.05, 0.05, 0.1, 0.1]))

    def test_annotation_size_mismatch_fails(self):
        self.data["images"][0]["width"] = 81
        self.write()
        with self.assertRaisesRegex(ValueError, "actual size"):
            self.dataset()[0]

    def test_unknown_category_fails(self):
        self.data["annotations"][0]["category_id"] = 8
        self.write()
        with self.assertRaisesRegex(ValueError, "category_id"):
            self.dataset()

    def test_multiple_categories_fail(self):
        self.data["categories"].append({"id": 8, "name": "bird"})
        self.write()
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.dataset()

    def split_dataset(self, file_name, image_id, width, height, split_name):
        path = self.root / (split_name + ".json")
        data = {"images": [{"id": image_id, "file_name": file_name,
                            "width": width, "height": height}],
                "categories": [{"id": 7, "name": "uav"}], "annotations": []}
        path.write_text(json.dumps(data), encoding="utf-8")
        return CocoUAVDataset(self.root, path, image_size=64)

    def test_disjoint_splits_can_reuse_image_ids(self):
        train = self.split_dataset("object.png", 3, 80, 40, "train")
        validation = self.split_dataset("empty.png", 3, 40, 80, "val")
        self.assertEqual(assert_disjoint_splits(train, validation), 0)

    def test_overlapping_files_fail_even_with_different_image_ids(self):
        train = self.split_dataset("object.png", 3, 80, 40, "train")
        validation = self.split_dataset("object.png", 999, 80, 40, "val")
        with self.assertRaisesRegex(ValueError, "overlap"):
            assert_disjoint_splits(train, validation)

    def test_overlapping_relative_and_absolute_paths_fail(self):
        (self.root / "nested").mkdir()
        train = self.split_dataset(str((self.root / "object.png").resolve()), 3, 80, 40, "train")
        validation = self.split_dataset("nested/../object.png", 999, 80, 40, "val")
        with self.assertRaisesRegex(ValueError, "overlap"):
            assert_disjoint_splits(train, validation)

    def test_smoke_overlap_override_still_checks_file_existence(self):
        train = self.split_dataset("object.png", 3, 80, 40, "train")
        validation = self.split_dataset("object.png", 999, 80, 40, "val")
        self.assertEqual(assert_disjoint_splits(train, validation, allow_overlap=True), 1)
        missing = self.split_dataset("missing.png", 1000, 80, 40, "missing")
        with self.assertRaises(FileNotFoundError):
            assert_disjoint_splits(train, missing, allow_overlap=True)


if __name__ == "__main__":
    unittest.main()
