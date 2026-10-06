"""Train TPQ-DETR on a single CPU/GPU. See README for the data contract."""

import argparse
import copy
import platform
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from tpq.config import load_config
from tpq.criterion import TPQCriterion
from tpq.data import CocoUAVDataset, collate_fn, assert_disjoint_splits
from tpq.engine import (ModelEMA, append_jsonl, build_optimizer, build_scheduler,
                        capture_rng, evaluate_model, restore_rng, save_checkpoint,
                        seed_everything, seed_worker, train_one_epoch, write_json)
from tpq.model import build_model, load_weights


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--weights", help="Official COCO or TPQ weights; starts a new run")
    initialization.add_argument("--resume", help="Complete training checkpoint; resumes at next epoch")
    for option in ("epochs", "batch-size", "workers", "seed"):
        parser.add_argument("--" + option, type=int)
    parser.add_argument("--output-dir")
    parser.add_argument("--max-steps", type=int,
                        help="SMOKE TEST ONLY: truncate total updates; not research results")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    training = config.setdefault("training", {})
    for key in ("epochs", "batch_size", "workers", "seed"):
        value = getattr(args, key)
        if value is not None:
            training[key] = value
    if args.output_dir is not None:
        config["output_dir"] = args.output_dir
    output_dir = Path(config.get("output_dir", "outputs/full")).resolve()
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("--max-steps must be positive")
    smoke_mode = args.max_steps is not None
    epochs = int(training.get("epochs", 120))
    batch_size = int(training.get("batch_size", 4))
    workers = int(training.get("workers", 0))
    if epochs < 1 or batch_size < 1 or workers < 0:
        raise ValueError("epochs/batch_size must be positive, workers must be nonnegative")
    if not args.resume and (output_dir / "last.pth").exists():
        raise FileExistsError(f"Existing run at {output_dir}; use --resume or another --output-dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.max_steps is not None:
        print("WARNING: --max-steps marks this run as a synthetic/smoke check, not a research result.", flush=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    seed = int(training.get("seed", 0))
    seed_everything(seed)
    data = config["data"]
    train_dataset = CocoUAVDataset(data["train_images"], data["train_annotations"],
                                   image_size=int(data.get("image_size", 640)), training=True,
                                   hflip_prob=float(data.get("hflip_prob", .5)),
                                   color_jitter=float(data.get("color_jitter", .2)))
    val_dataset = CocoUAVDataset(data["val_images"], data["val_annotations"],
                                 image_size=int(data.get("image_size", 640)), training=False)
    overlapping_images = assert_disjoint_splits(train_dataset, val_dataset,
                                                 allow_overlap=args.max_steps is not None)
    if overlapping_images:
        print(f"SMOKE ONLY: {overlapping_images} shared train/validation image paths; "
              "these validation metrics are not experimental evidence.", flush=True)
    loader_generator = torch.Generator().manual_seed(seed)
    options = dict(batch_size=batch_size, num_workers=workers, collate_fn=collate_fn,
                   pin_memory=device.type == "cuda", worker_init_fn=seed_worker)
    train_loader = DataLoader(train_dataset, shuffle=True, generator=loader_generator, **options)
    val_loader = DataLoader(val_dataset, shuffle=False, **options)
    model = build_model(config["model"]).to(device)
    weight_report = load_weights(model, args.weights, strict=False) if args.weights else None
    if weight_report is not None:
        print(f"Initial weights: {weight_report}", flush=True)
    criterion = TPQCriterion(**config.get("criterion", {})).to(device)
    optimizer = build_optimizer(model, training)
    scheduler = build_scheduler(optimizer, epochs, len(train_loader),
                                 float(training.get("warmup_epochs", 1)))
    amp = bool(training.get("amp", True) and device.type == "cuda")
    # A moderate initial scale avoids several skipped startup updates when the
    # foreground head and the single-class classifier are newly initialized.
    scaler = torch.amp.GradScaler(device.type, enabled=amp,
                                 init_scale=float(training.get("amp_init_scale", 1024.)))
    ema_decay = float(training.get("ema_decay", .9999))
    ema = ModelEMA(model, ema_decay) if ema_decay > 0 else None
    start_epoch, global_step, best_ap = 0, 0, -1.
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        smoke_mode = smoke_mode or bool(checkpoint.get("smoke_test", False))
        if not checkpoint.get("epoch_completed", True):
            raise ValueError("Cannot exactly resume a truncated smoke-test epoch; start a new run")
        saved_config = checkpoint["config"]
        for section in ("model", "criterion", "data", "training"):
            if saved_config.get(section) != config.get(section):
                raise ValueError(f"Resume requires the same {section} configuration, including epoch schedule")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        if ema is not None:
            if checkpoint.get("ema") is None:
                raise ValueError("Resume checkpoint is missing the configured EMA state")
            ema.module.load_state_dict(checkpoint["ema"], strict=True)
            ema.updates = int(checkpoint.get("ema_updates", 0))
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint["global_step"])
        best_ap = float(checkpoint["best_ap"])
        loader_generator.set_state(checkpoint["loader_generator_state"].cpu())
        restore_rng(checkpoint["rng"])
    write_json(output_dir / "resolved_config.json", config)
    write_json(output_dir / "run_metadata.json", {
        "torch": str(torch.__version__), "python": platform.python_version(),
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "seed": seed, "smoke_test": smoke_mode,
        "overlapping_train_val_paths": overlapping_images,
        "initial_weights": args.weights, "resume": args.resume,
        "validation_weights": "ema" if ema is not None else "model",
        "reproducibility": "epoch-boundary RNG restoration; bitwise GPU reproducibility is not guaranteed",
    })
    if start_epoch >= epochs:
        print("Checkpoint has already completed the configured training schedule.", flush=True)
        return
    for epoch in range(start_epoch, epochs):
        losses, global_step, epoch_completed = train_one_epoch(
            model, criterion, train_loader, optimizer, scaler, scheduler, device,
            epoch, epochs, global_step, amp, float(training.get("clip_max_norm", .1)),
            ema=ema, max_steps=args.max_steps)
        validation_model = ema.module if ema is not None else model
        metrics, predictions = evaluate_model(validation_model, val_loader, val_dataset,
                                               device, config.get("evaluation"))
        if metrics["AP"] is None:
            raise ValueError("Validation AP is undefined; validation needs at least one annotated object")
        ap = float(metrics["AP"])
        if not torch.isfinite(torch.tensor(ap)):
            raise FloatingPointError("Validation AP is not finite")
        is_best = ap > best_ap
        best_ap = max(best_ap, ap)
        row = {"epoch": epoch, "global_step": global_step, "train": losses,
               "validation": metrics, "best_ap": best_ap,
               "learning_rates": [group["lr"] for group in optimizer.param_groups],
               "smoke_test": smoke_mode, "epoch_completed": epoch_completed}
        append_jsonl(output_dir / "metrics.jsonl", row)
        state = {"format_version": 1, "model": model.state_dict(),
                 "ema": ema.module.state_dict() if ema is not None else None,
                 "ema_updates": ema.updates if ema is not None else 0,
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "scaler": scaler.state_dict(), "epoch": epoch, "global_step": global_step,
                 "config": copy.deepcopy(config), "best_ap": best_ap, "rng": capture_rng(),
                 "loader_generator_state": loader_generator.get_state(),
                 "epoch_completed": epoch_completed, "smoke_test": smoke_mode,
                 "progress": min(1., global_step / max(1, epochs * len(train_loader)))}
        save_checkpoint(output_dir / "last.pth", state)
        if is_best:
            save_checkpoint(output_dir / "best.pth", state)
            write_json(output_dir / "best_val_predictions.json", predictions)
            write_json(output_dir / "best_val_metrics.json", metrics)
        print(f"epoch {epoch + 1}: validation AP={ap:.4f}, best={best_ap:.4f}; saved {output_dir}", flush=True)
        if args.max_steps is not None and global_step >= args.max_steps:
            break


if __name__ == "__main__":
    main()
