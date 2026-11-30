"""
Trains YOLO to detect guns and knives using the data built by prepare_datasets.py.
"""


import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def pick_device():
    """
    Use the fastest hardware available. "0" means the first NVIDIA GPU (e.g. on
    Colab), "mps" is the GPU in an Apple Silicon Mac, and the CPU is the slow
    fallback.
    """
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLO on the weapon datasets")
    parser.add_argument("--data", default="data/weapons.yaml",
                        help="dataset config from prepare_datasets.py")
    parser.add_argument("--model", default="yolov8s.pt",
                        help="weights to start from")
    parser.add_argument("--epochs", type=int, default=50,
                        help="how many full passes over the training images")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="images are resized to this many pixels across before going into the network")
    parser.add_argument("--batch", type=int, default=16,
                        help="images processed together in one step; lower it if you run out of memory")
    parser.add_argument("--fraction", type=float, default=1.0,
                        help="share of the training images to use, e.g. 0.1 for 10%%")
    parser.add_argument("--name", default="weapons",
                        help="name of the folder in runs/ to save this run in")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=str(ROOT / args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        fraction=args.fraction,
        patience=10,
        device=pick_device(),
        project=str(ROOT / "runs"),
        name=args.name,
    )


if __name__ == "__main__":
    main()
