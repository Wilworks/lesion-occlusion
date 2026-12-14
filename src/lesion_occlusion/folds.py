"""Patient-level cross-validation folds over a cache.

Each fold is a small folder beside the cache holding its own metadata.csv
(splits train, val, test and excluded) and links to the cache's image folders,
so lo-train, lo-evaluate and lo-occlude can use a fold folder as their --cache.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

IMAGE_FOLDERS = ("images", "lesions", "tissue")


def assign_folds(table: pd.DataFrame, k: int = 5, seed: int = 0) -> pd.Series:
    """Give each patient a fold, stratified by whether the patient has a malignant image."""
    patients = table.groupby("patient_id")["malignant"].max()
    rng = np.random.default_rng(seed)
    fold_of = {}
    for label in (0, 1):
        ids = patients[patients == label].index.to_numpy()
        rng.shuffle(ids)
        for i, patient in enumerate(ids):
            fold_of[patient] = i % k
    return table["patient_id"].map(fold_of)


def make_folds(cache_dir: Path, k: int = 5, seed: int = 0, val_fraction: float = 0.15) -> list[Path]:
    cache_dir = Path(cache_dir).resolve()
    meta = pd.read_csv(cache_dir / "metadata.csv")
    usable = meta["split"] != "excluded"
    meta.loc[usable, "fold"] = assign_folds(meta[usable], k, seed)

    folders = []
    for fold in range(k):
        table = meta.copy()
        table["split"] = np.where(usable, "train", "excluded")
        table.loc[usable & (meta["fold"] == fold), "split"] = "test"

        pool = table[table["split"] == "train"]
        patients = pool.groupby("patient_id")["malignant"].max()
        rng = np.random.default_rng(seed + 1000 + fold)
        val_patients = set()
        for label in (0, 1):
            ids = patients[patients == label].index.to_numpy()
            rng.shuffle(ids)
            val_patients.update(ids[: max(1, int(round(len(ids) * val_fraction)))])
        table.loc[(table["split"] == "train") & table["patient_id"].isin(val_patients), "split"] = "val"

        folder = cache_dir / "folds" / f"fold{fold}"
        folder.mkdir(parents=True, exist_ok=True)
        table.drop(columns=["fold"]).to_csv(folder / "metadata.csv", index=False)
        for name in IMAGE_FOLDERS:
            link = folder / name
            if not link.is_symlink():
                os.symlink(Path("..") / ".." / name, link, target_is_directory=True)
        folders.append(folder)
    return folders


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for folder in make_folds(args.cache, args.k, args.seed):
        counts = pd.read_csv(folder / "metadata.csv").groupby("split")["malignant"].agg(["count", "sum"])
        print(folder.name, counts.to_dict("index"))


if __name__ == "__main__":
    main()
