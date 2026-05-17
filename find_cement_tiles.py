#!/usr/bin/env python3
"""Rank segmentation tiles by Cement coverage.

This helps you find more class-4 examples to add to the training split.
Assumes masks use:
0 = Unknown, 1 = Greenery, 2 = Sand, 3 = Water, 4 = Cement.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank tiles by Cement pixel ratio.")
    parser.add_argument(
        "--masks-dir",
        type=Path,
        default=Path("dataset/S2_ML_Dataset_Large_Masks"),
        help="Directory containing *_Mask.tif files.",
    )
    parser.add_argument(
        "--min-cement-ratio",
        type=float,
        default=0.01,
        help="Only show tiles with Cement ratio above this threshold.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Maximum number of tiles to print.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    masks_dir = args.masks_dir.resolve()

    rows = []
    for mask_path in sorted(masks_dir.glob("*_Mask.tif")):
        with rasterio.open(mask_path) as src:
            mask = src.read(1)

        total_pixels = mask.size
        cement_pixels = int(np.sum(mask == 4))
        ratio = cement_pixels / total_pixels if total_pixels else 0.0

        if ratio >= args.min_cement_ratio:
            rows.append((ratio, cement_pixels, total_pixels, mask_path.name))

    rows.sort(reverse=True)

    if not rows:
        print(f"No Cement-heavy tiles found in {masks_dir} with ratio >= {args.min_cement_ratio:.4f}")
        return

    print(f"Top Cement-heavy tiles in {masks_dir}:")
    for ratio, cement_pixels, total_pixels, name in rows[: args.top_k]:
        print(f"{name:40s} cement={cement_pixels:8d} / {total_pixels:8d}  ratio={ratio*100:6.2f}%")


if __name__ == "__main__":
    main()