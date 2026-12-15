"""Validate, anonymize, resize, and split the raw image domains."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from PIL import Image, UnidentifiedImageError

# Allow direct execution as ``python scripts/prepare_data.py``.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.transforms import preprocess_image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def inspect_domain(directory: Path) -> tuple[list[Path], list[dict[str, str]]]:
    """Return unique valid files and a report of corrupt or duplicate files."""
    unique: list[Path] = []
    issues: list[dict[str, str]] = []
    hashes: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with Image.open(path) as image:
                image.verify()
            if digest in hashes:
                issues.append({"file": str(path), "issue": "exact duplicate", "duplicate_of": str(hashes[digest])})
            else:
                hashes[digest] = path
                unique.append(path)
        except (OSError, UnidentifiedImageError, ValueError) as error:
            issues.append({"file": str(path), "issue": f"corrupt or unreadable: {error}"})
    return unique, issues


def prepare_domain(
    paths: list[Path], output_train: Path, output_test: Path,
    image_size: int, test_fraction: float, seed: int,
) -> tuple[int, int]:
    shuffled = paths.copy()
    random.Random(seed).shuffle(shuffled)
    test_count = max(1, round(len(shuffled) * test_fraction)) if len(shuffled) > 1 else 0
    test_paths, train_paths = shuffled[:test_count], shuffled[test_count:]
    for folder, split in ((output_train, train_paths), (output_test, test_paths)):
        folder.mkdir(parents=True, exist_ok=True)
        for index, source in enumerate(split):
            with Image.open(source) as image:
                clean_image = preprocess_image(image, image_size)
                # Saving a fresh RGB PNG strips source metadata and uses neutral names.
                clean_image.save(folder / f"{index:04d}.png", format="PNG", optimize=True)
    return len(train_paths), len(test_paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.image_size < 1:
        parser.error("--image-size must be positive")
    if not 0 < args.test_fraction < 1:
        parser.error("--test-fraction must be between 0 and 1")

    domains = (("russian_blue", "A"), ("grumpy_cat", "B"))
    all_issues: list[dict[str, str]] = []
    summary: dict[str, dict[str, int]] = {}
    for offset, (domain, label) in enumerate(domains):
        source = args.raw_dir / domain
        if not source.is_dir():
            parser.error(f"Raw domain directory not found: {source}")
        valid_paths, issues = inspect_domain(source)
        if not valid_paths:
            parser.error(f"No valid images found in {source}")
        all_issues.extend({"domain": domain, **issue} for issue in issues)
        train_count, test_count = prepare_domain(
            valid_paths,
            args.output_dir / f"train{label}",
            args.output_dir / f"test{label}",
            args.image_size,
            args.test_fraction,
            args.seed + offset,
        )
        summary[domain] = {"valid_unique": len(valid_paths), "train": train_count, "test": test_count}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "inspection.json").write_text(
        json.dumps({"domains": summary, "issues_requiring_review": all_issues}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"domains": summary, "issues_requiring_review": len(all_issues)}, indent=2))
    if all_issues:
        print(f"Review {args.output_dir / 'inspection.json'} before training; unsuitable content requires manual review.")


if __name__ == "__main__":
    main()
