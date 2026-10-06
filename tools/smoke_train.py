"""Exercise training, checkpoint loading and evaluation on synthetic COCO data.

The generated images are NOT experimental data. Everything is created under a
temporary directory and removed when the smoke check completes.
"""

import argparse
from datetime import datetime, timezone
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--report", default="outputs/smoke/training_report.json",
                        help="Small persistent verification report; no experimental AP claims")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="tpq_smoke_") as temporary:
        directory = Path(temporary)
        images = directory / "images"
        images.mkdir()
        dataset = {"images": [], "annotations": [],
                   "categories": [{"id": 1, "name": "uav"}], "info": {"synthetic": True}}
        for i in range(4):
            filename = f"synthetic_{i}.png"
            image = Image.new("RGB", (192, 192), color=(180 + i * 5, 200, 215))
            dataset["images"].append({"id": i + 1, "file_name": filename, "width": 192, "height": 192})
            # One genuinely empty frame tests the negative-sample path.
            if i != 0:
                x, y, width, height = 30 + i * 20, 55 + i * 10, 12, 8
                ImageDraw.Draw(image).rectangle((x, y, x + width - 1, y + height - 1), fill=(25, 30, 40))
                dataset["annotations"].append({"id": i, "image_id": i + 1, "category_id": 1,
                                                "bbox": [x, y, width, height], "area": width * height,
                                                "iscrowd": 0})
            image.save(images / filename)
        annotations = directory / "synthetic.json"
        annotations.write_text(json.dumps(dataset), encoding="utf-8")
        run_dir = directory / "run"
        config = {
            "model": {"use_tbs": True, "use_wqc": True, "supervision_only": False,
                      "num_queries": 20, "hidden_dim": 32, "dim_feedforward": 128,
                      "num_decoder_layers": 1, "num_denoising": 10,
                      "tbs_hidden_dim": 16, "wqc_rescue_slots": 4, "wqc_threshold": .5},
            "criterion": {"classification": "mal", "use_ptc": True},
            "data": {"image_size": 192, "train_images": str(images), "val_images": str(images),
                     "train_annotations": str(annotations), "val_annotations": str(annotations),
                     "hflip_prob": .5, "color_jitter": .1},
            "training": {"epochs": 1, "batch_size": 2, "lr": .0001, "backbone_lr": .0001,
                         "weight_decay": .0001, "workers": 0, "amp": True, "clip_max_norm": .1,
                         "warmup_epochs": 0, "seed": 0, "ema_decay": .9999},
            "evaluation": {"max_detections": 100, "confidence_threshold": .25, "iou_threshold": .5},
            "output_dir": str(run_dir),
        }
        config_path = directory / "smoke_config.json"
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        print("SYNTHETIC SMOKE CHECK: these AP numbers have no research meaning.", flush=True)
        subprocess.run([sys.executable, str(root / "train.py"), "--config", str(config_path),
                        "--device", args.device, "--max-steps", "2"], cwd=root, check=True)
        checkpoint = torch.load(run_dir / "last.pth", map_location="cpu", weights_only=True)
        assert checkpoint["global_step"] == 2
        assert checkpoint["ema_updates"] == 2, "AMP skipped an optimizer update"
        assert checkpoint["smoke_test"] is True
        assert (run_dir / "best.pth").is_file()
        # Exercise full optimizer/scaler/scheduler/RNG resume loading. The one-
        # epoch schedule is already complete, so this performs no extra updates.
        subprocess.run([sys.executable, str(root / "train.py"), "--config", str(config_path),
                        "--resume", str(run_dir / "last.pth"), "--device", args.device,
                        "--max-steps", "2"],
                       cwd=root, check=True)
        evaluation_dir = directory / "evaluation"
        subprocess.run([sys.executable, str(root / "evaluate.py"), "--config", str(config_path),
                        "--weights", str(run_dir / "best.pth"), "--device", args.device,
                        "--output-dir", str(evaluation_dir), "--batch-size", "2"], cwd=root, check=True)
        metrics = json.loads((evaluation_dir / "metrics.json").read_text(encoding="utf-8"))
        assert "AP" in metrics and "P" in metrics and "F1" in metrics
        assert (evaluation_dir / "predictions.json").is_file()
        prediction_path = directory / "prediction.json"
        subprocess.run([sys.executable, str(root / "predict.py"), "--config", str(config_path),
                        "--weights", str(run_dir / "best.pth"), "--image", str(images / "synthetic_1.png"),
                        "--output", str(prediction_path), "--device", args.device], cwd=root, check=True)
        prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
        assert "bbox_format" in prediction and isinstance(prediction.get("detections"), list)
        report = {
            "passed": True, "test_type": "synthetic pipeline smoke test",
            "research_accuracy_evidence": False, "training_steps": 2, "optimizer_updates": 2,
            "images": 4, "negative_frames": 1, "input_size": 192,
            "device": args.device, "torch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith("cuda") else None,
            "checks": ["forward", "weighted loss", "backward", "optimizer", "EMA",
                       "weights_only checkpoint reload", "completed-schedule resume load",
                       "COCO AP", "P/R/F1", "prediction export", "single-image inference export"],
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        report_path = Path(args.report)
        if not report_path.is_absolute():
            report_path = root / report_path
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("PASS: two optimizer steps, EMA checkpoint, safe reload, COCO AP and P/R/F1 evaluation.", flush=True)
        print(f"Verification report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
