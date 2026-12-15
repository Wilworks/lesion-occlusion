"""Run every occlusion condition on the held-out test set for trained checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .data import MammogramDataset, to_tensor
from .gradcam import GradCAM, cam_ratio, cam_share, hotspot, peak_in
from .metrics import paired_comparisons, summarise
from .models import default_device, load_checkpoint, target_layer
from .occlusion import FILLS, dilate, hotspot_bases, random_region, revision_conditions, standard_conditions

KEYS = ["image_key", "patient_id", "malignant", "view", "breast_density", "condition"]


def _score(cam: GradCAM, images: list[np.ndarray], device: torch.device, batch_size: int):
    scores, maps = [], []
    for start in range(0, len(images), batch_size):
        batch = torch.stack([to_tensor(image) for image in images[start : start + batch_size]]).to(device)
        s, m = cam(batch)
        scores.append(s)
        maps.append(m)
    return np.concatenate(scores), np.concatenate(maps)


def _image_records(cam, image, lesion, tissue, conditions, rng, device, batch_size, draws, hotspots=True):
    """Score every condition for one image, then the hotspot deletions that build on them."""
    ring = dilate(lesion, 25) & ~lesion

    variants, names = [], []
    for condition in conditions:
        for _ in range(draws if condition.stochastic else 1):
            altered = condition.apply(image, lesion, tissue, rng)
            if condition.stochastic and np.array_equal(altered, image):
                continue
            variants.append(altered)
            names.append(condition.name)
    scores, maps = _score(cam, variants, device, batch_size)
    maps_by_name = {name: heatmap for name, heatmap in zip(names, maps)}
    images_by_name = {name: altered for name, altered in zip(names, variants)}

    stage_two, stage_two_names = [], []
    for base, fill_name, margin in hotspot_bases() if hotspots else []:
        if base not in maps_by_name:
            continue
        fill = FILLS[fill_name]
        removed = dilate(lesion, margin)
        hot = hotspot(maps_by_name[base], tissue, removed, int(removed.sum()))
        if not hot.any():
            continue
        stage_two.append(fill(images_by_name[base], hot))
        stage_two_names.append(f"{base}+hotspot")
        for _ in range(draws):
            control = random_region(hot, tissue, rng, avoid=removed)
            if control.any():
                stage_two.append(fill(images_by_name[base], control))
                stage_two_names.append(f"{base}+random")
    if stage_two:
        more_scores, more_maps = _score(cam, stage_two, device, batch_size)
        names += stage_two_names
        scores = np.concatenate([scores, more_scores])
        maps = np.concatenate([maps, more_maps])

    return [
        {
            "condition": name,
            "score": float(score),
            "cam_lesion_share": cam_share(heatmap, lesion, tissue),
            "cam_lesion_ratio": cam_ratio(heatmap, lesion, tissue),
            "cam_ring_ratio": cam_ratio(heatmap, ring, tissue),
            "cam_peak_on_lesion": peak_in(heatmap, lesion, tissue),
        }
        for name, score, heatmap in zip(names, scores, maps)
    ]


def run_checkpoint(
    checkpoint: Path,
    cache_dir: Path,
    split: str = "test",
    draws: int = 5,
    batch_size: int = 8,
    seed: int = 0,
    revision: bool = False,
) -> pd.DataFrame:
    device = default_device()
    model, meta = load_checkpoint(checkpoint, device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    layer = target_layer(model, meta["architecture"])
    for parameter in layer.parameters():
        parameter.requires_grad_(True)
    cam = GradCAM(model, layer)
    dataset = MammogramDataset(cache_dir, split)
    conditions = revision_conditions() if revision else standard_conditions()
    rng = np.random.default_rng(seed)

    records = []
    for index in tqdm(range(len(dataset)), desc=checkpoint.stem):
        image, lesion, tissue = dataset.load(index)
        info = dataset.table.iloc[index]
        records_for_image = _image_records(
            cam, image, lesion, tissue, conditions, rng, device, batch_size, draws, hotspots=not revision
        )
        for record in records_for_image:
            records.append({key: info[key] for key in KEYS[:-1]} | record)

    predictions = pd.DataFrame(records)
    predictions = predictions.groupby(KEYS, dropna=False).mean(numeric_only=True).reset_index()
    predictions["architecture"] = meta["architecture"]
    predictions["seed"] = meta["seed"]
    return predictions


def cam_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    """Per condition: mean lesion share, median lesion and ring ratios, and the pointing-game hit rate."""
    grouped = predictions.groupby("condition")
    return pd.DataFrame(
        {
            "cam_lesion_share": grouped["cam_lesion_share"].mean(),
            "cam_lesion_ratio_median": grouped["cam_lesion_ratio"].median(),
            "cam_ring_ratio_median": grouped["cam_ring_ratio"].median(),
            "cam_peak_on_lesion": grouped["cam_peak_on_lesion"].mean(),
        }
    ).reset_index()


def analyse(predictions: pd.DataFrame, n_boot: int = 2000) -> dict[str, pd.DataFrame]:
    """Summaries for all test images, for the Grad-CAM-confirmed subset, and for the hotspot deletions."""
    summary = summarise(predictions, n_boot=n_boot).merge(cam_summary(predictions), on="condition")

    full = predictions[predictions["condition"] == "full"]
    confirmed = set(full.loc[full["cam_peak_on_lesion"] == 1, "image_key"])
    subset = predictions[predictions["image_key"].isin(confirmed)]
    subset_summary = summarise(subset, n_boot=n_boot) if subset["malignant"].nunique() == 2 else pd.DataFrame()
    if not subset_summary.empty:
        subset_summary.insert(1, "subset_images", len(confirmed))
        subset_summary.insert(2, "subset_malignant", int(full.loc[full["image_key"].isin(confirmed), "malignant"].sum()))

    pairs = []
    for base, _, _ in hotspot_bases():
        pairs += [(f"{base}+hotspot", f"{base}+random"), (f"{base}+hotspot", base), (f"{base}+random", base)]
    hotspot_summary = paired_comparisons(predictions, pairs, n_boot=n_boot)
    return {"summary": summary, "confirmed_summary": subset_summary, "hotspot_summary": hotspot_summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--revision", action="store_true", help="run only the conditions added in revision")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for checkpoint in args.checkpoints:
        stem = f"{checkpoint.stem}_revision" if args.revision else checkpoint.stem
        path = args.out / f"{stem}_predictions.csv"
        if path.exists():
            predictions = pd.read_csv(path)
        else:
            predictions = run_checkpoint(
                checkpoint, args.cache, args.split, args.draws, args.batch_size, revision=args.revision
            )
            predictions.to_csv(path, index=False)

        for name, table in analyse(predictions, args.n_boot).items():
            table.to_csv(args.out / f"{stem}_{name}.csv", index=False)
            if name == "summary":
                columns = ["condition", "auroc", "delta_difference", "delta_ci_low", "delta_ci_high", "cam_lesion_ratio_median"]
                print(stem)
                print(table[columns].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
