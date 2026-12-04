"""Tests for uncertainty/corruptions.py (Table 3.5)."""
import numpy as np
import pytest

from uncertainty.corruptions import CORRUPTIONS, apply_corruption


@pytest.fixture
def image():
    # A fixed, varied test image: 120 x 160 pixels with 3 colour channels.
    rng = np.random.default_rng(1)
    return rng.integers(30, 226, size=(120, 160, 3), dtype=np.uint8)


@pytest.mark.parametrize("kind", sorted(CORRUPTIONS))
def test_severity_zero_returns_the_image_unchanged(image, kind):
    assert np.array_equal(apply_corruption(image, kind, 0), image)


@pytest.mark.parametrize("kind", sorted(CORRUPTIONS))
@pytest.mark.parametrize("severity", [1, 2, 3, 4, 5])
def test_size_and_type_are_unchanged(image, kind, severity):
    out = apply_corruption(image, kind, severity)
    assert out.shape == image.shape and out.dtype == np.uint8


def test_low_light_severity_five_is_darker_than_one(image):
    assert apply_corruption(image, "low_light", 5).mean() < apply_corruption(image, "low_light", 1).mean()


def test_low_light_gets_darker_at_every_step(image):
    means = [apply_corruption(image, "low_light", s).mean() for s in range(6)]
    assert all(a > b for a, b in zip(means, means[1:]))


@pytest.mark.parametrize("kind", sorted(CORRUPTIONS))
def test_input_image_is_never_changed(image, kind):
    before = image.copy()
    apply_corruption(image, kind, 5)
    assert np.array_equal(image, before)


def test_occlusion_covers_the_right_share_of_a_box(image):
    box = (20, 20, 120, 100)  # 100 x 80 pixels
    out = apply_corruption(image, "occlusion", 3, boxes=[box])  # severity 3 covers 30%
    inside = out[20:100, 20:120]
    blacked_out = (inside == 0).all(axis=2).mean()
    assert blacked_out == pytest.approx(0.30, abs=0.02)
    assert np.array_equal(out[:20], image[:20])  # nothing outside the box changes


def test_same_seed_gives_the_same_result(image):
    a = apply_corruption(image, "noise", 4, seed=7)
    b = apply_corruption(image, "noise", 4, seed=7)
    assert np.array_equal(a, b)
