"""Reproducible major-operator FLOPs (one multiply-add = two FLOPs).

Counts convolution and matrix multiplications, including functional Gaussian
convolution and attention QK/AV products. Excludes bias, normalization,
activations, interpolation/grid sampling, elementwise arithmetic and query
ranking/indexing. These numbers must not be mixed with another counter's
convention. This script measures forward arithmetic, never hardware latency.
"""
from collections import Counter
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from tpq.config import load_config
from tpq.model import build_model


class AuditedCounter(FlopCounterMode):
    def __init__(self):
        super().__init__(display=False)
        self.uncounted = Counter()

    def _count_flops(self, func_packet, out, args, kwargs):
        if func_packet not in self.flop_registry:
            self.uncounted[str(func_packet)] += 1
        return super()._count_flops(func_packet, out, args, kwargs)


def profile(config_path, image_size, device):
    config = load_config(config_path)
    torch.manual_seed(0)
    model = build_model(config["model"]).to(device).eval()
    inputs = torch.rand(1, 3, image_size, image_size, device=device)
    counter = AuditedCounter()
    previous_fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        # CPU FlashAttention is not registered in torch 2.7's FLOP counter.
        # Decompose attention to counted matmuls on every device instead.
        torch.backends.mha.set_fastpath_enabled(False)
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), counter:
            outputs = model(inputs)
    finally:
        torch.backends.mha.set_fastpath_enabled(previous_fastpath)
    missed_attention = [name for name in counter.uncounted
                        if "attention" in name]
    if missed_attention:
        raise RuntimeError(f"Attention arithmetic escaped the counter: {missed_attention}")
    expected_queries = config["model"]["num_queries"]
    if outputs["pred_boxes"].shape != (1, expected_queries, 4):
        raise RuntimeError("Unexpected decoder output shape")
    parameters = sum(parameter.numel() for parameter in model.parameters())
    denoising = sum(parameter.numel() for name, parameter in model.named_parameters()
                    if "denoising_class_embed" in name)
    flops = counter.get_total_flops()
    return dict(config=str(config_path), input_shape=[1, 3, image_size, image_size],
                num_queries=expected_queries, parameters=parameters,
                parameters_M=parameters/1e6, denoising_parameters=denoising,
                parameters_excluding_denoising=parameters-denoising,
                major_operator_flops=flops, GFLOPs=flops/1e9,
                GMACs=flops/2e9,
                counted_ops={str(k): v for k, v in counter.get_flop_counts()["Global"].items()},
                uncounted_operator_calls=dict(sorted(counter.uncounted.items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", nargs="+", default=["configs/baseline.yml", "configs/full.yml"])
    parser.add_argument("--sizes", nargs="+", type=int, default=[640, 960])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="verification/complexity_report.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = dict(
        measured_at_utc=datetime.now(timezone.utc).isoformat(),
        torch=str(torch.__version__), device=args.device,
        mode="FP32 eval; batch=1; no backward, losses or denoising; unfused architecture",
        convention="1 multiply-accumulate = 2 FLOPs; 1 G = 10^9; 1 M = 10^6",
        counter="torch.utils.flop_counter.FlopCounterMode, math SDPA, MHA fastpath disabled",
        counted="convolution (including functional Gaussian), linear and attention matrix multiplication",
        excluded="bias, norm, activation, elementwise arithmetic, bilinear/grid sampling, sorting/indexing and data movement",
        not_a_complete_operator_or_latency_measurement=True,
        results=[])
    for size in args.sizes:
        for config in args.config:
            row = profile(config, size, torch.device(args.device))
            report["results"].append(row)
            print(f"{config} | {size}x{size} | {row['parameters_M']:.6f} M parameters "
                  f"| {row['GFLOPs']:.9f} GFLOPs | {row['GMACs']:.9f} GMACs", flush=True)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved profiling convention and operator audit: {path.resolve()}")


if __name__ == "__main__":
    main()
