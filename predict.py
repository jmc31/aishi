"""
Inference Script — Analyze one or more skin images.

Usage:
    # Single image
    python predict.py --image path/to/skin.jpg --classifier weights/classifier.joblib

    # Directory of images
    python predict.py --input_dir path/to/images/ --classifier weights/classifier.joblib --output_json outputs/results.json

    # With GPU
    python predict.py --image skin.jpg --classifier weights/classifier.joblib --device cuda
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import SkinAnalysisPipeline
from src.utils import setup_logging

logger = logging.getLogger(__name__)

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Skin analysis inference")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--image",     type=Path, help="Single image path")
    group.add_argument("--input_dir", type=Path, help="Directory of images")

    p.add_argument("--classifier",   type=Path, required=True,
                   help="Path to trained classifier .joblib bundle")
    p.add_argument("--derm_weights", type=Path, default=None,
                   help="Optional DermFoundation .pth checkpoint")
    p.add_argument("--device",       type=str, default="cpu",
                   choices=["cpu", "cuda", "mps"])
    p.add_argument("--threshold",    type=float, default=0.80,
                   help="Confidence threshold (default 0.80)")
    p.add_argument("--output_json",  type=Path, default=None,
                   help="Save results as JSON to this path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()

    logger.info("Loading pipeline ...")
    pipeline = SkinAnalysisPipeline.build(
        classifier_path=args.classifier,
        derm_weights_path=args.derm_weights,
        device=args.device,
        confidence_threshold=args.threshold,
    )

    if args.image:
        image_paths = [args.image]
    else:
        image_paths = [
            p for p in sorted(args.input_dir.iterdir())
            if p.suffix.lower() in SUPPORTED_EXTS
        ]
        logger.info("Found %d images in %s", len(image_paths), args.input_dir)

    all_results = []
    for path in image_paths:
        logger.info("Analyzing: %s", path.name)
        try:
            result = pipeline.analyze_path(path)
            print(result)
            entry = {"file": str(path), **result.to_dict()}
            all_results.append(entry)
        except Exception as exc:
            logger.error("Failed to process %s: %s", path, exc)

    if args.output_json and all_results:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        logger.info("Results saved to %s", args.output_json)


if __name__ == "__main__":
    main()
