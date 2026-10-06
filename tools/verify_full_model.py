"""One real-size AMP optimization step; synthetic data, not accuracy evidence."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from tpq.config import load_config
from tpq.criterion import TPQCriterion
from tpq.model import build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/full.yml")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", default="outputs/smoke/full_model_report.json")
    args = parser.parse_args()
    torch.manual_seed(3)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    config = load_config(args.config)
    size = int(config["data"]["image_size"])
    model = build_model(config["model"]).to(device).train()
    criterion = TPQCriterion(**config["criterion"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp,
                                 init_scale=float(config["training"].get("amp_init_scale", 1024)))
    images = torch.rand(2, 3, size, size, device=device)
    targets = [dict(boxes=torch.tensor([[.5, .4, 8/size, 10/size]], device=device),
                    labels=torch.zeros(1, dtype=torch.long, device=device),
                    orig_size=torch.tensor([1080, 1920], device=device),
                    input_size=torch.tensor([size, size], device=device),
                    scale_xy=torch.tensor([size/1920, size/1080], device=device)),
               dict(boxes=torch.empty(0, 4, device=device),
                    labels=torch.empty(0, dtype=torch.long, device=device),
                    orig_size=torch.tensor([1080, 1920], device=device),
                    input_size=torch.tensor([size, size], device=device),
                    scale_xy=torch.tensor([size/1920, size/1080], device=device))]
    started = time.monotonic()
    if amp:
        torch.cuda.reset_peak_memory_stats(device)
    before = model.decoder.dec_score_head[-1].weight.detach().clone()
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        output = model(images, targets, return_diagnostics=True)
        losses = criterion(output, targets, progress=.1)
        total = sum(losses.values())
    assert torch.isfinite(total), losses
    scaler.scale(total).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), .1, error_if_nonfinite=True)
    scaler.step(optimizer)
    scaler.update()
    assert not torch.equal(before, model.decoder.dec_score_head[-1].weight.detach())
    assert output["pred_boxes"].shape == (2, config["model"]["num_queries"], 4)
    report = dict(passed=True, research_accuracy_evidence=False,
                  verification="one synthetic optimization step with the full paper architecture",
                  input_size=size, batch_size=2, num_queries=config["model"]["num_queries"],
                  hidden_dim=config["model"]["hidden_dim"],
                  decoder_layers=config["model"]["num_decoder_layers"],
                  num_denoising=config["model"]["num_denoising"],
                  parameters=sum(p.numel() for p in model.parameters()),
                  device=str(device), amp=amp, torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(device) if amp else None,
                  peak_allocated_MiB=round(torch.cuda.max_memory_allocated(device)/2**20, 1) if amp else None,
                  elapsed_seconds=round(time.monotonic()-started, 3),
                  completed_at_utc=datetime.now(timezone.utc).isoformat())
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
