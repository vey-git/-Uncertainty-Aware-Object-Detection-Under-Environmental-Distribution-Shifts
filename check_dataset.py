"""
Checks the dataset built by prepare_datasets.py (the "Dataset pipeline" test in Table 3.5):

  1. no image appears in more than one split, e.g. the same picture in train and test,
     which would let the model be tested on something it was trained on;
  2. every label line is class 0 (gun) or 1 (knife) with four box values.

Run it with:  python check_dataset.py
It reads every image, so it takes a minute or two on the full dataset.

Written with help from Claude (see the Acknowledgement of AI in the report).
"""
from __future__ import annotations

import hashlib
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "data" / "weapons"
SPLITS = ("train", "val", "test")
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_CLASSES = {"0", "1"}


def file_md5(path: Path) -> str:
    """Fingerprint of a file's bytes: two identical images give the same hash."""
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_files(dataset: Path = DATASET):
    """Every image as (split, path), across all sources: <source>/images/<split>/<file>."""
    for source in sorted(p for p in dataset.iterdir() if p.is_dir()):
        for split in SPLITS:
            folder = source / "images" / split
            if folder.is_dir():
                for path in sorted(folder.iterdir()):
                    if path.suffix.lower() in IMAGE_TYPES:
                        yield split, path


def label_files(dataset: Path = DATASET):
    for source in sorted(p for p in dataset.iterdir() if p.is_dir()):
        for split in SPLITS:
            folder = source / "labels" / split
            if folder.is_dir():
                yield from sorted(folder.glob("*.txt"))


def cross_split_groups(dataset: Path = DATASET):
    """
    Returns (groups, n_images). groups maps each hash found in more than one split to
    every (split, path) that has it, so you can see exactly which files are repeated.
    """
    files_by_hash = defaultdict(list)
    n_images = 0
    for split, path in image_files(dataset):
        files_by_hash[file_md5(path)].append((split, path))
        n_images += 1

    groups = {h: files for h, files in files_by_hash.items()
              if len({split for split, _ in files}) > 1}
    return groups, n_images


def find_cross_split_duplicates(dataset: Path = DATASET):
    """
    Returns (duplicates, n_images). duplicates maps each repeated hash to the splits it
    appears in, so an empty dict means no image is in more than one split.
    """
    groups, n_images = cross_split_groups(dataset)
    duplicates = {h: sorted({split for split, _ in files}) for h, files in groups.items()}
    return duplicates, n_images


def find_bad_labels(dataset: Path = DATASET):
    """Every label line that is not 'class x y w h' with class 0 or 1, as (file, line number, text)."""
    bad = []
    for path in label_files(dataset):
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            parts = line.split()
            if not parts:
                continue
            if parts[0] not in ALLOWED_CLASSES or len(parts) != 5:
                bad.append((str(path), number, line))
    return bad


def main() -> int:
    if not DATASET.is_dir():
        print(f"No dataset at {DATASET}. Run prepare_datasets.py first.")
        return 1

    print("Hashing every image (this takes a minute or two)...")
    groups, n_images = cross_split_groups()
    bad = find_bad_labels()

    print(f"Images checked: {n_images:,}")
    print(f"Images found in more than one split: {len(groups):,}")
    for files in groups.values():
        print("  Same image in:")
        for split, path in files:
            print(f"    {split:<5} {path.relative_to(ROOT)}")

    print(f"Label lines that are not gun (0) or knife (1): {len(bad):,}")
    for path, number, line in bad[:10]:
        print(f"  {path}:{number}: {line}")

    return 0 if not groups and not bad else 1


if __name__ == "__main__":
    sys.exit(main())
