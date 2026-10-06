"""Single-class COCO UAV data with auditable geometric transforms.

Images are stretched to a fixed HxW (each a multiple of 32). The only random
geometry is an optional horizontal flip. ``scale_xy`` consequently maps
original-image pixel tolerances exactly into the network input. No crop,
mosaic, perspective transform, or hidden letterbox padding is applied.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF


class CocoUAVDataset(Dataset):
    def __init__(self, images, annotations, image_size=640, training=False,
                 hflip_prob=0.5, color_jitter=0.2):
        self.images_root = Path(images)
        self.annotations_path = str(Path(annotations).resolve())
        self.training = bool(training)
        self.image_size = (image_size, image_size) if isinstance(image_size, int) else tuple(image_size)
        if len(self.image_size) != 2 or any(not isinstance(v, int) or v <= 0 or v % 32
                                             for v in self.image_size):
            raise ValueError("image_size must be an integer or (H,W), with positive multiples of 32.")
        if not 0 <= hflip_prob <= 1 or not 0 <= color_jitter <= 1:
            raise ValueError("hflip_prob and color_jitter must be in [0,1].")
        self.hflip_prob = float(hflip_prob)
        self.color_jitter = transforms.ColorJitter(brightness=color_jitter,
                                                 contrast=color_jitter,
                                                 saturation=color_jitter) if color_jitter else None
        with open(self.annotations_path, "r", encoding="utf-8-sig") as handle:
            self._annotations = json.load(handle)
        categories = self._annotations.get("categories", [])
        if len(categories) != 1:
            raise ValueError("TPQ-DETR expects exactly one COCO category; remap the dataset explicitly.")
        self.category_id = int(categories[0]["id"])
        self.cat_id = self.category_id
        self._images = list(self._annotations.get("images", []))
        self.image_ids = [int(image["id"]) for image in self._images]
        if len(set(self.image_ids)) != len(self.image_ids):
            raise ValueError("COCO image IDs must be unique.")
        self._by_image = {image_id: [] for image_id in self.image_ids}
        for annotation in self._annotations.get("annotations", []):
            if int(annotation["category_id"]) != self.category_id:
                raise ValueError("An annotation has an unsupported category_id.")
            image_id = int(annotation["image_id"])
            if image_id not in self._by_image:
                raise ValueError(f"Annotation references missing image ID {image_id}.")
            if annotation.get("iscrowd", 0):
                raise ValueError("Crowd regions are unsupported by this training dataset: "
                                 "do not silently turn crowd regions into background.")
            self._by_image[image_id].append(annotation)

    def __len__(self):
        return len(self._images)

    def __getitem__(self, index):
        metadata = self._images[index]
        image_id = int(metadata["id"])
        path = self.images_root / metadata["file_name"]
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        width, height = image.size
        if width != metadata.get("width") or height != metadata.get("height"):
            raise ValueError(f"Image {image_id} actual size {(width,height)} differs from "
                             f"COCO metadata {(metadata.get('width'),metadata.get('height'))}.")
        boxes = []
        for annotation in self._by_image[image_id]:
            bbox = annotation.get("bbox", [])
            if len(bbox) != 4:
                continue
            x, y, box_width, box_height = (float(value) for value in bbox)
            if not all(math.isfinite(value) for value in (x, y, box_width, box_height)):
                continue
            if box_width <= 0 or box_height <= 0:
                continue
            x0, y0 = max(0.0, min(x, width)), max(0.0, min(y, height))
            x1 = max(0.0, min(x + box_width, width))
            y1 = max(0.0, min(y + box_height, height))
            if x1 > x0 and y1 > y0:
                boxes.append(((x0 + x1) / (2 * width), (y0 + y1) / (2 * height),
                              (x1 - x0) / width, (y1 - y0) / height))
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        if self.training and torch.rand(()).item() < self.hflip_prob:
            image = TF.hflip(image)
            boxes[:, 0] = 1.0 - boxes[:, 0]
        image = TF.resize(image, list(self.image_size), antialias=True)
        if self.training and self.color_jitter is not None:
            image = self.color_jitter(image)
        image_tensor = TF.to_tensor(image)
        input_height, input_width = self.image_size
        target = {
            "boxes": boxes,
            "labels": torch.zeros(len(boxes), dtype=torch.int64),
            "orig_size": torch.tensor((height, width), dtype=torch.int64),
            "input_size": torch.tensor((input_height, input_width), dtype=torch.int64),
            "scale_xy": torch.tensor((input_width / width, input_height / height), dtype=torch.float32),
            "image_id": torch.tensor(image_id, dtype=torch.int64),
        }
        return image_tensor, target


def collate_fn(samples: Sequence):
    if not samples:
        raise ValueError("Cannot collate an empty batch.")
    images, targets = zip(*samples)
    return torch.stack(images, dim=0), list(targets)


def assert_disjoint_splits(train_dataset: CocoUAVDataset, val_dataset: CocoUAVDataset,
                          allow_overlap: bool = False) -> int:
    """Reject exact image-file overlap between independently numbered splits.

    Resolve existing files (including relative paths and symlinks), then apply
    the operating system's case normalization. Image IDs are intentionally
    ignored: independently exported COCO splits can legitimately reuse IDs.
    This checks file overlap only. Copied files and adjacent video frames with
    distinct paths still require a source-sequence split audit by the user.
    Returns the overlap count; ``allow_overlap=True`` is reserved for explicitly
    marked synthetic smoke checks and never bypasses file-existence checks.
    """
    def paths(dataset):
        resolved = set()
        for metadata in dataset._images:
            path = (dataset.images_root / metadata["file_name"]).resolve(strict=True)
            if not path.is_file():
                raise ValueError(f"Dataset image path is not a file: {path}")
            resolved.add(os.path.normcase(str(path)))
        return resolved

    overlap = paths(train_dataset) & paths(val_dataset)
    if overlap and not allow_overlap:
        examples = ", ".join(sorted(overlap)[:3])
        raise ValueError(f"Training and validation splits overlap in {len(overlap)} image file(s): "
                         f"{examples}. Use disjoint source sequences before selecting checkpoints.")
    return len(overlap)
