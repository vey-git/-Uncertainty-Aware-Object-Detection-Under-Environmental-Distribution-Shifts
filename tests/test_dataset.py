"""
Tests for the dataset pipeline (Table 3.5). The first two build a tiny fake dataset to check
the checks themselves work. The last two run on the real dataset and are skipped on a
machine that doesn't have it.
"""
import pytest

from check_dataset import DATASET, find_bad_labels, find_cross_split_duplicates


def make_fake_dataset(root, duplicate_across_splits=False, bad_label=False):
    for split, name, data in [("train", "a.jpg", b"image-a"), ("val", "b.jpg", b"image-b"),
                              ("test", "c.jpg", b"image-a" if duplicate_across_splits else b"image-c")]:
        images = root / "kaggle" / "images" / split
        labels = root / "kaggle" / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        (images / name).write_bytes(data)
        cls = "7" if bad_label and split == "val" else "0"
        (labels / name.replace(".jpg", ".txt")).write_text(f"{cls} 0.5 0.5 0.2 0.2\n")


def test_checker_spots_an_image_in_two_splits(tmp_path):
    make_fake_dataset(tmp_path, duplicate_across_splits=True)
    duplicates, n_images = find_cross_split_duplicates(tmp_path)
    assert n_images == 3
    assert list(duplicates.values()) == [["test", "train"]]


def test_checker_spots_a_label_that_is_not_gun_or_knife(tmp_path):
    make_fake_dataset(tmp_path, bad_label=True)
    assert len(find_bad_labels(tmp_path)) == 1


needs_dataset = pytest.mark.skipif(not DATASET.is_dir(), reason="dataset not built on this machine")


@needs_dataset
def test_no_image_is_in_more_than_one_split():
    duplicates, n_images = find_cross_split_duplicates()
    assert n_images > 0
    assert duplicates == {}


@needs_dataset
def test_every_label_is_gun_or_knife():
    assert find_bad_labels() == []
