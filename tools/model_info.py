"""Report parameters from constructed models, not borrowed COCO table numbers."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tpq.config import load_config
from tpq.model import build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", nargs="+", default=["configs/baseline.yml", "configs/full.yml"])
    args = parser.parse_args()
    for path in args.config:
        config = load_config(path)
        model = build_model(config["model"])
        total = sum(p.numel() for p in model.parameters())
        dn = sum(p.numel() for name, p in model.named_parameters() if "denoising_class_embed" in name)
        print(json.dumps(dict(config=path, num_classes=1, parameters=total,
                              parameters_M=total / 1e6,
                              training_only_denoising_parameters=dn,
                              parameters_excluding_denoising=total - dn,
                              note="Unfused model; no FLOPs or latency inferred from parameter count.")))


if __name__ == "__main__":
    main()
