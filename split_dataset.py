#!/usr/bin/env python3
"""Split segmentation dataset into train/val/test folders.

Expected naming:
- Images: <tile_name>_Img.tif
- Masks:  <tile_name>_Mask.tif

Output structure:
<output_root>/
  train/images/*.tif
  train/masks/*.tif
  val/images/*.tif
  val/masks/*.tif
  test/images/*.tif
  test/masks/*.tif
"""

from __future__ import annotations

import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split image/mask pairs into train/val/test.")
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("dataset/S2_ML_Dataset_Large"),
        help="Directory containing *_Img.tif files.",
    )
    parser.add_argument(
        "--masks-dir",
        type=Path,
        default=Path("dataset/S2_ML_Dataset_Large_Masks"),
        help="Directory containing *_Mask.tif files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dataset/splits"),
        help="Output directory for train/val/test folders.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Train ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation ratio.")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy files instead of moving/hard-linking.",
    )
    parser.add_argument(
        "--stratify-by-city",
        action="store_true",
        help="Enable per-city stratified split by city prefix before _pt.",
    )
    parser.add_argument(
        "--split-by-city",
        action="store_true",
        help="Assign whole cities to exactly one split (train/val/test).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show split summary without writing files.",
    )
    return parser.parse_args()


def validate_ratios(train: float, val: float, test: float) -> None:
    total = train + val + test
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"Ratios must sum to 1.0, got {total:.6f}")
    if min(train, val, test) <= 0:
        raise ValueError("All ratios must be > 0")


def tile_id_from_image_name(image_name: str) -> str:
    if not image_name.endswith("_Img.tif"):
        raise ValueError(f"Unexpected image name: {image_name}")
    return image_name[: -len("_Img.tif")]


def city_from_tile_id(tile_id: str) -> str:
    # Ex: Cairo_pt14 -> Cairo, Burullus_Lake_pt3 -> Burullus_Lake
    marker = "_pt"
    idx = tile_id.rfind(marker)
    if idx == -1:
        return tile_id
    return tile_id[:idx]


def collect_pairs(images_dir: Path, masks_dir: Path) -> List[Tuple[Path, Path, str, str]]:
    image_files = sorted(images_dir.glob("*_Img.tif"))
    if not image_files:
        raise FileNotFoundError(f"No image files found in {images_dir}")

    pairs: List[Tuple[Path, Path, str, str]] = []
    missing_masks: List[str] = []

    for img_path in image_files:
        tile_id = tile_id_from_image_name(img_path.name)
        mask_name = f"{tile_id}_Mask.tif"
        mask_path = masks_dir / mask_name
        if not mask_path.exists():
            missing_masks.append(mask_name)
            continue
        city = city_from_tile_id(tile_id)
        pairs.append((img_path, mask_path, tile_id, city))

    if missing_masks:
        preview = ", ".join(missing_masks[:10])
        raise FileNotFoundError(
            f"Missing {len(missing_masks)} mask files. First missing: {preview}"
        )

    return pairs


def split_count(n: int, train_ratio: float, val_ratio: float) -> Tuple[int, int, int]:
    train_n = int(round(n * train_ratio))
    val_n = int(round(n * val_ratio))
    test_n = n - train_n - val_n

    # Keep every split non-empty whenever possible for small groups.
    if n >= 3:
        if train_n == 0:
            train_n = 1
        if val_n == 0:
            val_n = 1
        if test_n == 0:
            test_n = 1

        total = train_n + val_n + test_n
        while total > n:
            if train_n >= val_n and train_n >= test_n and train_n > 1:
                train_n -= 1
            elif val_n >= test_n and val_n > 1:
                val_n -= 1
            elif test_n > 1:
                test_n -= 1
            total = train_n + val_n + test_n

    return train_n, val_n, test_n


def stratified_split(
    pairs: Sequence[Tuple[Path, Path, str, str]],
    train_ratio: float,
    val_ratio: float,
    seed: int,
    stratify_by_city: bool,
) -> Dict[str, List[Tuple[Path, Path, str, str]]]:
    rng = random.Random(seed)

    if not stratify_by_city:
        items = list(pairs)
        rng.shuffle(items)
        tr, va, te = split_count(len(items), train_ratio, val_ratio)
        return {
            "train": items[:tr],
            "val": items[tr : tr + va],
            "test": items[tr + va :],
        }

    grouped: Dict[str, List[Tuple[Path, Path, str, str]]] = defaultdict(list)
    for p in pairs:
        grouped[p[3]].append(p)

    split: Dict[str, List[Tuple[Path, Path, str, str]]] = {"train": [], "val": [], "test": []}
    for city, items in grouped.items():
        city_items = list(items)
        rng.shuffle(city_items)
        tr, va, te = split_count(len(city_items), train_ratio, val_ratio)
        split["train"].extend(city_items[:tr])
        split["val"].extend(city_items[tr : tr + va])
        split["test"].extend(city_items[tr + va : tr + va + te])

    for key in split:
        rng.shuffle(split[key])
    return split


def citywise_group_split(
    pairs: Sequence[Tuple[Path, Path, str, str]],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Dict[str, List[Tuple[Path, Path, str, str]]]:
    rng = random.Random(seed)

    grouped: Dict[str, List[Tuple[Path, Path, str, str]]] = defaultdict(list)
    for p in pairs:
        grouped[p[3]].append(p)

    cities = sorted(grouped.keys())
    if len(cities) < 3:
        raise ValueError("Need at least 3 cities for citywise train/val/test split.")

    rng.shuffle(cities)
    train_n, val_n, test_n = split_count(len(cities), train_ratio, val_ratio)
    train_cities = set(cities[:train_n])
    val_cities = set(cities[train_n : train_n + val_n])
    test_cities = set(cities[train_n + val_n : train_n + val_n + test_n])

    split: Dict[str, List[Tuple[Path, Path, str, str]]] = {"train": [], "val": [], "test": []}
    for city, items in grouped.items():
        if city in train_cities:
            split["train"].extend(items)
        elif city in val_cities:
            split["val"].extend(items)
        elif city in test_cities:
            split["test"].extend(items)

    for key in split:
        rng.shuffle(split[key])
    return split


def ensure_output_dirs(output_root: Path) -> None:
    for subset in ("train", "val", "test"):
        (output_root / subset / "images").mkdir(parents=True, exist_ok=True)
        (output_root / subset / "masks").mkdir(parents=True, exist_ok=True)


def copy_pair(img_src: Path, mask_src: Path, output_root: Path, subset: str) -> None:
    img_dst = output_root / subset / "images" / img_src.name
    mask_dst = output_root / subset / "masks" / mask_src.name
    shutil.copy2(img_src, img_dst)
    shutil.copy2(mask_src, mask_dst)


def summarize(split: Dict[str, List[Tuple[Path, Path, str, str]]]) -> None:
    total = sum(len(v) for v in split.values())
    print(f"Total pairs: {total}")
    for subset in ("train", "val", "test"):
        count = len(split[subset])
        pct = (count / total) * 100 if total else 0
        print(f"{subset:5s}: {count:4d} ({pct:5.2f}%)")

    city_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0, "test": 0})
    for subset in ("train", "val", "test"):
        for _, _, _, city in split[subset]:
            city_counts[city][subset] += 1

    print("\nPer-city distribution:")
    for city in sorted(city_counts):
        c = city_counts[city]
        print(f"- {city:20s} -> train={c['train']:2d}, val={c['val']:2d}, test={c['test']:2d}")

    print("\nCities per split:")
    for subset in ("train", "val", "test"):
        subset_cities = sorted({city for _, _, _, city in split[subset]})
        joined = ", ".join(subset_cities)
        print(f"- {subset:5s}: {joined}")


def main() -> None:
    args = parse_args()
    validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)

    images_dir = args.images_dir.resolve()
    masks_dir = args.masks_dir.resolve()
    output_dir = args.output_dir.resolve()

    pairs = collect_pairs(images_dir, masks_dir)
    if args.split_by_city and args.stratify_by_city:
        raise ValueError("Use either --split-by-city or --stratify-by-city, not both.")

    if args.split_by_city:
        split = citywise_group_split(
            pairs,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
    else:
        split = stratified_split(
            pairs,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed,
            stratify_by_city=args.stratify_by_city,
        )
    summarize(split)

    if args.dry_run:
        print("\nDry run enabled. No files were written.")
        return

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory {output_dir} is not empty. Remove it or choose another path."
        )

    ensure_output_dirs(output_dir)
    for subset in ("train", "val", "test"):
        for img_path, mask_path, _, _ in split[subset]:
            copy_pair(img_path, mask_path, output_dir, subset)

    print(f"\nDone. Split dataset written to: {output_dir}")


if __name__ == "__main__":
    main()