"""Score trained checkpoints on the held-out test set and report AUROC with patient-level CIs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import MammogramDataset
from .metrics import auroc_ci
from .models import default_device, load_checkpoint


@torch.no_grad()
def test_scores(checkpoint: Path, cache_dir: Path, split: str = "test", batch_size: int = 12, workers: int = 2):
    """Return one row per image with the model's malignancy logit, and the checkpoint's metadata."""
    device = default_device()
    model, meta = load_checkpoint(checkpoint, device)
    dataset = MammogramDataset(cache_dir, split)
    loader = DataLoader(dataset, batch_size, num_workers=workers)

    logits = []
    for images, _ in loader:
        logits.append(model(images.to(device)).squeeze(1).float().cpu().numpy())

    columns = ["image_key", "patient_id", "malignant", "view", "breast_density"]
    scores = dataset.table[columns].copy()
    scores["score"] = np.concatenate(logits)
    return scores, meta


def summarise_scores(scores: pd.DataFrame, n_boot: int = 2000) -> dict:
    row = {}
    for name, part in [("all", scores), *scores.groupby("view")]:
        result = auroc_ci(part["malignant"], part["score"], part["patient_id"], n_boot)
        prefix = "" if name == "all" else f"{name.lower()}_"
        row.update({f"{prefix}{key}": value for key, value in result.items()})
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for checkpoint in args.checkpoints:
        scores, meta = test_scores(checkpoint, args.cache, args.split, args.batch_size, args.workers)
        scores.to_csv(args.out / f"{checkpoint.stem}_{args.split}_scores.csv", index=False)
        rows.append(
            {
                "run": checkpoint.stem,
                "architecture": meta["architecture"],
                "seed": meta["seed"],
                "best_epoch": meta["epoch"],
                "val_auroc": meta["val_auroc"],
                **summarise_scores(scores, args.n_boot),
            }
        )
        print(f"{checkpoint.stem}: {args.split} AUROC {rows[-1]['auroc']:.3f}")

    summary = pd.DataFrame(rows)
    summary.to_csv(args.out / f"{args.split}_auroc.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
