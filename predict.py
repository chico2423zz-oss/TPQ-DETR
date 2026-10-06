"""Run a trained single-class TPQ-DETR checkpoint on one RGB image; export JSON."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as TF

from tpq.config import load_config
from tpq.evaluation import predictions_to_coco
from tpq.model import build_model, load_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", default="outputs/prediction.json")
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = load_config(args.config)
    model = build_model(config["model"]).to(args.device).eval()
    report = load_weights(model, args.weights, strict=True)
    with Image.open(args.image) as opened:
        image = opened.convert("RGB")
    width, height = image.size
    size = int(config["data"]["image_size"])
    tensor = TF.to_tensor(TF.resize(image, [size, size], antialias=True))[None].to(args.device)
    with torch.inference_mode():
        outputs = model(tensor)
    detections = predictions_to_coco(
        outputs, [dict(orig_size=torch.tensor([height, width]), image_id=torch.tensor(1))],
        category_id=1, score_threshold=args.confidence,
        max_detections=config.get("evaluation", {}).get("max_detections", 100))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(image=str(Path(args.image).resolve()),
                                   image_size=[width, height],
                                   bbox_format="original-image x,y,width,height in pixels",
                                   category="uav", confidence_threshold=args.confidence,
                                   detections=detections, weights=report["path"]),
                               indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(detections)} detections: {path.resolve()}")


if __name__ == "__main__":
    main()
