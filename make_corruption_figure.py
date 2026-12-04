"""
Makes a figure for the report: one test image under each corruption at severities
0 (clean), 1, 3 and 5. Saved to runs/figures/corruptions.png.

Run it with:  python make_corruption_figure.py
Pick a different picture with --image path/to/image.jpg.

Written with help from Claude (see the Acknowledgement of AI in the report).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from uncertainty.corruptions import apply_corruption

ROOT = Path(__file__).resolve().parent
TEST_IMAGES = ROOT / "data" / "weapons" / "kaggle" / "images" / "test"
ROWS = [("low_light", "Low light"), ("blur", "Blur"), ("noise", "Noise"), ("occlusion", "Occlusion")]
SEVERITIES = [0, 1, 3, 5]
TILE_WIDTH = 260


def label_path(image_path: Path) -> Path:
    return image_path.parent.parent.parent / "labels" / image_path.parent.name / (image_path.stem + ".txt")


def boxes_in_pixels(image_path: Path, width: int, height: int):
    """Read a YOLO label file (class, centre x, centre y, width, height, all 0-1) as pixel corners."""
    path = label_path(image_path)
    boxes = []
    if path.exists():
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5:
                cx, cy, bw, bh = (float(v) for v in parts[1:])
                boxes.append(((cx - bw / 2) * width, (cy - bh / 2) * height,
                              (cx + bw / 2) * width, (cy + bh / 2) * height))
    return boxes


def first_image_with_a_weapon() -> Path:
    for path in sorted(TEST_IMAGES.iterdir()):
        lp = label_path(path)
        if lp.exists() and lp.read_text().strip():
            return path
    raise SystemExit(f"No labelled test image found in {TEST_IMAGES}")


def caption(tile: np.ndarray, text: str) -> np.ndarray:
    out = tile.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    parser = argparse.ArgumentParser(description="Figure of the four corruptions at several severities")
    parser.add_argument("--image", type=Path, help="image to use; default is the first labelled test image")
    args = parser.parse_args()

    image_path = args.image or first_image_with_a_weapon()
    image = cv2.imread(str(image_path))
    if image is None:
        raise SystemExit(f"Could not read {image_path}")

    h, w = image.shape[:2]
    boxes = boxes_in_pixels(image_path, w, h)
    tile_height = int(round(h * TILE_WIDTH / w))

    rows = []
    for kind, name in ROWS:
        tiles = []
        for severity in SEVERITIES:
            out = apply_corruption(image, kind, severity, seed=0, boxes=boxes)
            out = cv2.resize(out, (TILE_WIDTH, tile_height), interpolation=cv2.INTER_AREA)
            tiles.append(caption(out, f"{name}, severity {severity}" if severity else "Clean"))
        rows.append(np.hstack(tiles))

    figure = np.vstack(rows)
    save_to = ROOT / "runs" / "figures" / "corruptions.png"
    save_to.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_to), figure)
    print(f"Used {image_path.relative_to(ROOT) if image_path.is_relative_to(ROOT) else image_path}")
    print(f"Saved {save_to.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
