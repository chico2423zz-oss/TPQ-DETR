"""COCO bbox evaluation on original-image coordinates, without prediction NMS.

Valid AP/AR and P/R/F1 results are percentages. An undefined COCO metric (for
example AP_large when no large object exists) is returned as None, not zero.
The standard AP evaluation retains maxDets=[1,10,100]. Missing GT ``area`` is
filled using bbox width*height in memory only; the source JSON is unchanged.
"""

from __future__ import annotations

from collections import Counter
import copy
import json
import math

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


@torch.no_grad()
def predictions_to_coco(outputs, targets, category_id=1, score_threshold=0.0,
                        max_detections=100):
    """Convert single-class sigmoid RT-DETR outputs to COCO result dictionaries.

    Outputs use pred_logits[B,Q,1] and normalized pred_boxes[B,Q,4] (cxcywh).
    Targets must be unflipped evaluation samples with orig_size[H,W].
    """
    logits, boxes = outputs["pred_logits"], outputs["pred_boxes"]
    if logits.ndim != 3 or logits.shape[-1] != 1:
        raise ValueError("Single-class pred_logits must have shape [B,Q,1].")
    if boxes.shape != (*logits.shape[:2], 4) or len(targets) != logits.shape[0]:
        raise ValueError("Prediction and target batch/query dimensions do not match.")
    if not 0 <= score_threshold <= 1 or max_detections <= 0:
        raise ValueError("Expected score_threshold in [0,1] and max_detections > 0.")
    scores = logits.float().sigmoid().squeeze(-1).cpu()
    boxes = boxes.float().cpu()
    predictions = []
    for image_boxes, image_scores, target in zip(boxes, scores, targets):
        height, width = [int(value) for value in target["orig_size"].tolist()]
        image_id = int(target["image_id"].item())
        corners = torch.cat((image_boxes[:, :2] - 0.5 * image_boxes[:, 2:],
                             image_boxes[:, :2] + 0.5 * image_boxes[:, 2:]), dim=-1)
        corners = corners * torch.tensor((width, height, width, height))
        corners[:, 0::2].clamp_(0, width)
        corners[:, 1::2].clamp_(0, height)
        extents = corners[:, 2:] - corners[:, :2]
        valid = torch.isfinite(image_boxes).all(-1) & torch.isfinite(image_scores)
        valid &= (extents > 0).all(-1) & (image_scores >= score_threshold)
        indices = torch.nonzero(valid).flatten()
        indices = indices[image_scores[indices].argsort(descending=True)[:max_detections]]
        for index in indices.tolist():
            bbox = torch.cat((corners[index, :2], extents[index])).tolist()
            predictions.append({"image_id": image_id, "category_id": int(category_id),
                                "bbox": bbox, "score": float(image_scores[index])})
    return predictions


def _load_ground_truth(annotation_path):
    with open(annotation_path, "r", encoding="utf-8-sig") as handle:
        dataset = json.load(handle)
    dataset.setdefault("info", {})
    dataset.setdefault("annotations", [])
    for annotation in dataset["annotations"]:
        box = annotation["bbox"]
        if len(box) != 4 or not all(math.isfinite(float(value)) for value in box):
            raise ValueError("COCO evaluation requires finite four-component ground-truth boxes.")
        if box[2] <= 0 or box[3] <= 0:
            raise ValueError("Remove non-positive-size GT boxes before COCO evaluation.")
        annotation.setdefault("area", box[2] * box[3])
        annotation.setdefault("iscrowd", 0)
    coco = COCO()
    coco.dataset = dataset
    coco.createIndex()
    return coco


def _prepare_evaluator(annotation_path, predictions, image_ids=None):
    ground_truth = _load_ground_truth(annotation_path)
    ids = sorted(ground_truth.getImgIds() if image_ids is None else {int(value) for value in image_ids})
    if not ids or not set(ids).issubset(ground_truth.imgs):
        raise ValueError("Evaluation requires a nonempty set of known COCO image IDs.")
    selected_ids = set(ids)
    categories = set(ground_truth.getCatIds())
    selected = []
    for prediction in predictions:
        if prediction["image_id"] not in ground_truth.imgs:
            raise ValueError("Prediction refers to an unknown image ID.")
        if prediction["category_id"] not in categories:
            raise ValueError("Prediction refers to an unknown category ID.")
        bbox = prediction["bbox"]
        if len(bbox) != 4 or not all(math.isfinite(float(value)) for value in bbox):
            raise ValueError("Prediction boxes must contain four finite numbers.")
        if bbox[2] <= 0 or bbox[3] <= 0 or not math.isfinite(float(prediction["score"])):
            raise ValueError("Prediction extents must be positive and scores finite.")
        if prediction["image_id"] in selected_ids:
            selected.append(copy.deepcopy(prediction))
    if selected:
        detected = ground_truth.loadRes(selected)
    else:
        # COCO.loadRes([]) indexes anns[0]; construct the empty result API safely.
        detected = COCO()
        detected.dataset = {"images": copy.deepcopy(ground_truth.dataset["images"]),
                            "categories": copy.deepcopy(ground_truth.dataset["categories"]),
                            "annotations": [], "info": {}}
        detected.createIndex()
    evaluator = COCOeval(ground_truth, detected, "bbox")
    evaluator.params.imgIds = ids
    evaluator.params.maxDets = [1, 10, 100]
    return evaluator, selected


def evaluate_coco(annotation_path, predictions, image_ids=None):
    evaluator, _ = _prepare_evaluator(annotation_path, predictions, image_ids)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    names_and_indices = {"AP": 0, "AP50": 1, "AP75": 2, "APs": 3,
                         "APm": 4, "APl": 5, "AR100": 8}
    return {name: (None if evaluator.stats[index] < 0 else float(evaluator.stats[index] * 100))
            for name, index in names_and_indices.items()}


def precision_recall_f1(annotation_path, predictions, confidence=0.25,
                        iou_threshold=0.5, image_ids=None):
    """Micro P/R/F1 at a frozen threshold, using COCO matching/ignore semantics.

    Matching is score-ordered and one-to-one for ordinary GT. Crowd GT may
    ignore multiple detections according to COCO's IoA rule. Negative frames
    remain in evaluation and their unmatched predictions count as false
    positives. All supplied predictions above threshold are considered (no
    extra 100-detection cap imposed here).
    """
    if not 0 <= confidence <= 1 or not 0 < iou_threshold <= 1:
        raise ValueError("Expected confidence in [0,1], IoU threshold in (0,1].")
    filtered = [prediction for prediction in predictions if prediction["score"] >= confidence]
    evaluator, selected = _prepare_evaluator(annotation_path, filtered, image_ids)
    evaluator.params.iouThrs = np.array([iou_threshold])
    evaluator.params.areaRng = [[0, 1e10]]
    evaluator.params.areaRngLbl = ["all"]
    largest_count = max(Counter(item["image_id"] for item in selected).values(), default=0)
    evaluator.params.maxDets = [max(100, largest_count)]
    evaluator.evaluate()
    true_positive = false_positive = false_negative = 0
    for image in evaluator.evalImgs:
        if image is None:
            continue
        valid_detections = ~image["dtIgnore"][0].astype(bool)
        matched_detections = image["dtMatches"][0] > 0
        valid_ground_truth = ~image["gtIgnore"].astype(bool)
        matched_ground_truth = image["gtMatches"][0] > 0
        true_positive += int(np.sum(valid_detections & matched_detections))
        false_positive += int(np.sum(valid_detections & ~matched_detections))
        false_negative += int(np.sum(valid_ground_truth & ~matched_ground_truth))
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"P": 100 * precision, "R": 100 * recall, "F1": 100 * f1,
            "TP": true_positive, "FP": false_positive, "FN": false_negative}
