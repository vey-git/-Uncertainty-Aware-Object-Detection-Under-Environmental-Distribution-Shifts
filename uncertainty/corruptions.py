"""
The four corruptions for the benchmark (O5, H1): low light, blur, noise and occlusion,
each at severity 1 to 5, with 0 meaning the clean image. Five severity levels follow
ImageNet-C (Hendrycks and Dietterich, 2019); the noise and blur values are taken from it.

Images are OpenCV-style uint8 arrays (height x width x 3). Every function returns a new
image of the same size and type and never changes the one passed in.

Written with help from Claude (see the Acknowledgement of AI in the report).
"""
from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np

SEVERITIES = (0, 1, 2, 3, 4, 5)

# Low light: (brightness kept, gamma). A gamma above 1 darkens shadows more than highlights,
# as a dim scene does; the brightness factor then scales the whole image down.
LOW_LIGHT = {1: (0.60, 1.2), 2: (0.45, 1.4), 3: (0.32, 1.6), 4: (0.22, 1.8), 5: (0.14, 2.0)}
# Cameras add more noise in the dark, so low light also gets a little sensor noise (0-255 scale).
LOW_LIGHT_NOISE = {1: 2.0, 2: 4.0, 3: 6.0, 4: 8.0, 5: 10.0}

# Gaussian noise standard deviation as a share of full brightness (ImageNet-C gaussian_noise).
NOISE_STD = {1: 0.08, 2: 0.12, 3: 0.18, 4: 0.26, 5: 0.38}

# Gaussian blur sigma in pixels (ImageNet-C gaussian_blur).
BLUR_SIGMA = {1: 1, 2: 2, 3: 3, 4: 4, 5: 6}

# Share of each weapon box (or of the image, if no boxes are given) covered by a black block.
OCCLUSION_AREA = {1: 0.10, 2: 0.20, 3: 0.30, 4: 0.40, 5: 0.50}


def _check(image: np.ndarray, severity: int) -> None:
    if image.dtype != np.uint8 or image.ndim != 3:
        raise ValueError("expected a uint8 image of shape (height, width, channels)")
    if severity not in SEVERITIES:
        raise ValueError(f"severity must be one of {SEVERITIES}")


def low_light(image: np.ndarray, severity: int, seed: int = 0) -> np.ndarray:
    _check(image, severity)
    if severity == 0:
        return image.copy()

    keep, gamma = LOW_LIGHT[severity]
    rng = np.random.default_rng(seed)
    x = (image.astype(np.float32) / 255.0) ** gamma * keep * 255.0
    x += rng.normal(0.0, LOW_LIGHT_NOISE[severity], size=image.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def gaussian_noise(image: np.ndarray, severity: int, seed: int = 0) -> np.ndarray:
    _check(image, severity)
    if severity == 0:
        return image.copy()

    rng = np.random.default_rng(seed)
    x = image.astype(np.float32) / 255.0
    x += rng.normal(0.0, NOISE_STD[severity], size=image.shape)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def blur(image: np.ndarray, severity: int, seed: int = 0) -> np.ndarray:
    _check(image, severity)
    if severity == 0:
        return image.copy()

    # A kernel size of (0, 0) lets OpenCV pick one wide enough for the sigma.
    return cv2.GaussianBlur(image, (0, 0), sigmaX=BLUR_SIGMA[severity])


def occlusion(image: np.ndarray, severity: int, seed: int = 0,
              boxes: Optional[Sequence[Sequence[float]]] = None) -> np.ndarray:
    """
    Cover part of each weapon with a black block, like a hand or a bag in front of it.
    boxes are (x1, y1, x2, y2) in pixels. Without boxes, a block covers part of the image.
    """
    _check(image, severity)
    if severity == 0:
        return image.copy()

    rng = np.random.default_rng(seed)
    out = image.copy()
    h, w = image.shape[:2]
    regions = boxes if boxes is not None and len(boxes) > 0 else [(0, 0, w, h)]

    # A block with the same shape as the region, scaled so it covers the right share of it.
    scale = np.sqrt(OCCLUSION_AREA[severity])
    for x1, y1, x2, y2 in regions:
        x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
        x2, y2 = min(w, int(round(x2))), min(h, int(round(y2)))
        bw, bh = int(round((x2 - x1) * scale)), int(round((y2 - y1) * scale))
        if bw <= 0 or bh <= 0:
            continue
        left = x1 + int(rng.integers(0, x2 - x1 - bw + 1))
        top = y1 + int(rng.integers(0, y2 - y1 - bh + 1))
        out[top:top + bh, left:left + bw] = 0
    return out


CORRUPTIONS = {
    "low_light": low_light,
    "blur": blur,
    "noise": gaussian_noise,
    "occlusion": occlusion,
}


def apply_corruption(image: np.ndarray, kind: str, severity: int, seed: int = 0,
                     boxes: Optional[Sequence[Sequence[float]]] = None) -> np.ndarray:
    """Apply one corruption by name. Fixed seeds make every run repeatable."""
    if kind not in CORRUPTIONS:
        raise ValueError(f"unknown corruption {kind!r}; choose from {sorted(CORRUPTIONS)}")
    if kind == "occlusion":
        return occlusion(image, severity, seed=seed, boxes=boxes)
    return CORRUPTIONS[kind](image, severity, seed=seed)
