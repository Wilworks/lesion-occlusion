"""Fine-tune an ImageNet-pretrained classifier on full CBIS-DDSM mammograms."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import MammogramDataset, TrainAugment
from .models import ARCHITECTURES, build_model, default_device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    scores, labels = [], []
    for images, targets in loader:
        logits = model(images.to(device, non_blocking=True)).squeeze(1)
        scores.append(torch.sigmoid(logits).float().cpu().numpy())
        labels.append(targets.numpy())
    return np.concatenate(labels), np.concatenate(scores)


def train(
    cache_dir: Path,
    out_dir: Path,
    architecture: str = "resnet50",
    seed: int = 0,
    epochs: int = 20,
    batch_size: int = 12,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    workers: int = 4,
    patience: int = 5,
    pretrained: bool = True,
    init_checkpoint: Path | None = None,
    tag: str = "",
) -> Path:
    seed_everything(seed)
    device = default_device()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_set = MammogramDataset(cache_dir, "train", TrainAugment(seed))
    val_set = MammogramDataset(cache_dir, "val")
    train_loader = DataLoader(train_set, batch_size, shuffle=True, num_workers=workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size, num_workers=workers, pin_memory=True)

    model = build_model(architecture, pretrained and init_checkpoint is None)
    if init_checkpoint is not None:
        start = torch.load(init_checkpoint, map_location="cpu", weights_only=False)
        if start["architecture"] != architecture:
            raise ValueError(f"{init_checkpoint} is a {start['architecture']}, not a {architecture}")
        model.load_state_dict(start["state_dict"])
    model = model.to(device)
    positives = train_set.table["malignant"].mean()
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - positives) / positives, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(train_loader))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    run_name = f"{architecture}_seed{seed}{tag}"
    checkpoint_path = out_dir / f"{run_name}.pt"
    history, best_auc, stale = [], -1.0, 0

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for images, targets in tqdm(train_loader, desc=f"{run_name} epoch {epoch}", leave=False):
            images, targets = images.to(device, non_blocking=True), targets.to(device)
            with torch.autocast(device.type, enabled=use_amp):
                loss = criterion(model(images).squeeze(1), targets)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item() * len(images)

        labels, scores = predict(model, val_loader, device)
        val_auc = roc_auc_score(labels, scores)
        history.append({"epoch": epoch, "train_loss": running / len(train_set), "val_auroc": val_auc})
        print(f"{run_name} epoch {epoch}: loss {history[-1]['train_loss']:.4f}, val AUROC {val_auc:.4f}")

        if val_auc > best_auc:
            best_auc, stale = val_auc, 0
            torch.save(
                {
                    "architecture": architecture,
                    "seed": seed,
                    "epoch": epoch,
                    "val_auroc": val_auc,
                    "state_dict": model.state_dict(),
                },
                checkpoint_path,
            )
        else:
            stale += 1
            if stale >= patience:
                break

    (out_dir / f"{run_name}_history.json").write_text(json.dumps(history, indent=2))
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="resnet50")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--from-scratch", action="store_true", help="skip ImageNet weights")
    parser.add_argument("--init", type=Path, help="start from this checkpoint instead of ImageNet weights")
    parser.add_argument("--tag", default="", help="suffix for the run name, such as _cdd_fold0")
    args = parser.parse_args()
    train(
        args.cache,
        args.out,
        args.architecture,
        args.seed,
        args.epochs,
        args.batch_size,
        args.lr,
        workers=args.workers,
        pretrained=not args.from_scratch,
        init_checkpoint=args.init,
        tag=args.tag,
    )


if __name__ == "__main__":
    main()
