"""Run every occlusion condition on the held-out test set for trained checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .data import MammogramDataset, to_tensor
from .gradcam import GradCAM, mass_in_region
from .metrics import summarise
from .models import default_device, load_checkpoint, target_layer
from .occlusion import dilate, standard_conditions


def run_checkpoint(checkpoint: Path, cache_dir: Path, split: str = "test", draws: int = 5, seed: int = 0) -> pd.DataFrame:
    device = default_device()
    model, meta = load_checkpoint(checkpoint, device)
    cam = GradCAM(model, target_layer(model, meta["architecture"]))
    dataset = MammogramDataset(cache_dir, split)
    conditions = standard_conditions()
    rng = np.random.default_rng(seed)

    records = []
    for index in tqdm(range(len(dataset)), desc=checkpoint.stem):
        image, lesion, tissue = dataset.load(index)
        info = dataset.table.iloc[index]
        surround = dilate(lesion, 25) & ~lesion

        variants, owners = [], []
        for condition in conditions:
            repeats = draws if condition.stochastic else 1
            for _ in range(repeats):
                altered = condition.apply(image, lesion, tissue, rng)
                if condition.stochastic and np.array_equal(altered, image):
                    continue
                variants.append(to_tensor(altered))
                owners.append(condition.name)
        if not variants:
            continue

        scores, maps = cam(torch.stack(variants).to(device))
        for name, score, heatmap in zip(owners, scores, maps):
            records.append(
                {
                    "image_key": info["image_key"],
                    "patient_id": info["patient_id"],
                    "malignant": int(info["malignant"]),
                    "breast_density": info.get("breast_density"),
                    "condition": name,
                    "score": float(score),
                    "cam_on_lesion": mass_in_region(heatmap, lesion),
                    "cam_on_surround": mass_in_region(heatmap, surround),
                    "lesion_fraction": float(lesion.sum() / tissue.sum()),
                }
            )

    predictions = pd.DataFrame(records)
    predictions = (
        predictions.groupby(["image_key", "patient_id", "malignant", "breast_density", "condition"], dropna=False)
        .mean(numeric_only=True)
        .reset_index()
    )
    predictions["architecture"] = meta["architecture"]
    predictions["seed"] = meta["seed"]
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for checkpoint in args.checkpoints:
        predictions = run_checkpoint(checkpoint, args.cache, args.split, args.draws)
        predictions.to_csv(args.out / f"{checkpoint.stem}_predictions.csv", index=False)

        summary = summarise(predictions, n_boot=args.n_boot)
        cams = predictions.groupby("condition")[["cam_on_lesion", "cam_on_surround"]].mean()
        summary = summary.merge(cams, left_on="condition", right_index=True)
        summary.to_csv(args.out / f"{checkpoint.stem}_summary.csv", index=False)
        print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
