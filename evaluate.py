"""Evaluate explicitly chosen validation/test data without modifying training."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from tpq.config import load_config
from tpq.data import CocoUAVDataset, collate_fn
from tpq.engine import evaluate_model, write_json
from tpq.model import build_model, load_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--images", help="Explicit image directory, e.g. held-out test images")
    parser.add_argument("--annotations", help="Explicit COCO annotation JSON, e.g. held-out test set")
    parser.add_argument("--output-dir", default="outputs/evaluation")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--raw-model", action="store_true", help="Use raw rather than EMA checkpoint weights")
    args = parser.parse_args()
    if bool(args.images) != bool(args.annotations):
        parser.error("--images and --annotations must be supplied together")
    config = load_config(args.config)
    data = config["data"]
    device = torch.device(args.device)
    dataset = CocoUAVDataset(args.images or data["val_images"],
                             args.annotations or data["val_annotations"],
                             image_size=int(data.get("image_size", 640)), training=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                         shuffle=False, collate_fn=collate_fn, pin_memory=device.type == "cuda")
    model = build_model(config["model"]).to(device)
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "format_version" in checkpoint:
        if checkpoint["config"]["model"] != config["model"]:
            raise ValueError("Evaluation model configuration differs from checkpoint")
        key = "model" if args.raw_model or checkpoint.get("ema") is None else "ema"
        model.load_state_dict(checkpoint[key], strict=True)
        print(f"Loaded TPQ checkpoint {key} weights", flush=True)
    else:
        print(f"Loaded weights: {load_weights(model, args.weights, strict=False)}", flush=True)
    metrics, predictions = evaluate_model(model, loader, dataset, device,
                                           config.get("evaluation"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "predictions.json", predictions)
    write_json(output_dir / "metrics.json", metrics)
    write_json(output_dir / "evaluation_config.json", {
        "config": config, "images": str(args.images or data["val_images"]),
        "annotations": str(dataset.annotations_path), "weights": args.weights,
        "device": str(device), "raw_model": args.raw_model,
        "smoke_test_checkpoint": bool(checkpoint.get("smoke_test", False)) if isinstance(checkpoint, dict) else False,
    })
    print(metrics, flush=True)
    print(f"Saved predictions and metrics to {output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
