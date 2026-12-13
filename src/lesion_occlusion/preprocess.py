"""Build a resized, left-oriented cache of CBIS-DDSM mass images and masks."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .cbis import assign_splits, build_image_table, find_mask_file
from .imaging import IMAGE_SIZE, breast_mask, prepare


def _process(row: dict, jpeg_dir: Path, out_dir: Path, size: tuple[int, int]) -> dict | None:
    image = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None

    lesion = np.zeros(image.shape, dtype=bool)
    for series in row["mask_series"].split(";"):
        path = find_mask_file(jpeg_dir, series, image.shape)
        if path is None:
            return None
        lesion |= cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 127

    image, lesion, tissue = prepare(image, lesion, row["side"], size)
    if not lesion.any():
        return None

    name = f"{row['image_key']}.png"
    cv2.imwrite(str(out_dir / "images" / name), image)
    cv2.imwrite(str(out_dir / "lesions" / name), lesion.astype(np.uint8) * 255)
    cv2.imwrite(str(out_dir / "tissue" / name), tissue.astype(np.uint8) * 255)
    return {**row, "file": name, "lesion_fraction": float(lesion.sum() / tissue.sum())}


def build_cache(root: Path, out_dir: Path, size: tuple[int, int] = IMAGE_SIZE, workers: int = 4, seed: int = 0):
    root, out_dir = Path(root), Path(out_dir)
    for sub in ("images", "lesions", "tissue"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    table = assign_splits(build_image_table(root), seed=seed)
    table = table[table["split"] != "excluded"]
    rows = table.to_dict("records")

    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(_process, row, root / "jpeg", out_dir, size) for row in rows]
        results = [f.result() for f in tqdm(futures, desc="preprocessing")]

    kept = pd.DataFrame([r for r in results if r is not None])
    kept = kept.drop(columns=["image_path", "mask_series"])
    kept.to_csv(out_dir / "metadata.csv", index=False)
    return kept


def refresh_tissue(cache_dir: Path) -> pd.DataFrame:
    """Rewrite the breast masks of an existing cache from its images, leaving the images unchanged."""
    cache_dir = Path(cache_dir)
    meta = pd.read_csv(cache_dir / "metadata.csv")
    fractions = []
    for name in tqdm(meta["file"], desc="breast masks"):
        image = cv2.imread(str(cache_dir / "images" / name), cv2.IMREAD_GRAYSCALE)
        lesion = cv2.imread(str(cache_dir / "lesions" / name), cv2.IMREAD_GRAYSCALE) > 127
        tissue = breast_mask(image) | lesion
        cv2.imwrite(str(cache_dir / "tissue" / name), tissue.astype(np.uint8) * 255)
        fractions.append(float(lesion.sum() / tissue.sum()))
    meta["lesion_fraction"] = fractions
    meta.to_csv(cache_dir / "metadata.csv", index=False)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="CBIS-DDSM folder holding csv/ and jpeg/")
    parser.add_argument("--tissue-only", action="store_true", help="only rewrite the breast masks of an existing cache")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=int, default=IMAGE_SIZE[0])
    parser.add_argument("--width", type=int, default=IMAGE_SIZE[1])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.tissue_only:
        meta = refresh_tissue(args.out)
        print(f"rewrote {len(meta)} breast masks; median lesion fraction {meta['lesion_fraction'].median():.4f}")
        return
    if args.root is None:
        parser.error("--root is required unless --tissue-only is given")
    kept = build_cache(args.root, args.out, (args.height, args.width), args.workers, args.seed)
    print(kept.groupby("split")["malignant"].agg(["count", "sum"]).rename(columns={"sum": "malignant"}))


if __name__ == "__main__":
    main()
