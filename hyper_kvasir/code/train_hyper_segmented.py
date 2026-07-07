from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
for candidate in (
    PACKAGE_ROOT / "kvasir_seg" / "code",
    PACKAGE_ROOT / "kvasir_seg_experiment",
):
    if candidate.exists():
        sys.path.append(str(candidate))
        break

from train_kvasir_seg import (  # noqa: E402
    KvasirSegDataset,
    UNet,
    evaluate,
    find_pairs,
    loss_fn,
    split_pairs,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_history(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def save_predictions(model, loader, device, output_dir: Path, max_items: int | None) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    saved = 0
    for images, _, names in loader:
        images = images.to(device)
        preds = (torch.sigmoid(model(images)) >= 0.5).float().cpu().numpy()
        for pred, name in zip(preds, names):
            mask = (pred[0] * 255).astype(np.uint8)
            Image.fromarray(mask).save(output_dir / f"{Path(name).stem}_pred.png")
            saved += 1
            if max_items is not None and saved >= max_items:
                return saved
    return saved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train U-Net on HyperKvasir segmented images.")
    parser.add_argument("--data-root", default="segmented-images")
    parser.add_argument("--output-dir", default="hyper_kvasir_outputs/segmented")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--save-predictions", type=int, default=24)
    parser.add_argument("--save-all-predictions", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    start_time = time.time()
    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    model_dir = output_dir / "saved_models"
    result_dir = output_dir / "results"
    prediction_dir = output_dir / "all_predictions"
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    pairs = find_pairs(data_root)
    splits = split_pairs(pairs, args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"device={device}, pairs={len(pairs)}, train={len(splits['train'])}, "
        f"val={len(splits['val'])}, test={len(splits['test'])}"
    )
    loaders = {
        name: DataLoader(
            KvasirSegDataset(split, args.image_size, train=(name == "train")),
            batch_size=args.batch_size,
            shuffle=(name == "train"),
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        for name, split in splits.items()
    }
    all_loader = DataLoader(
        KvasirSegDataset(pairs, args.image_size, train=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = UNet(base=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    history = []
    best_dice = -1.0
    epochs = max(1, args.epochs)
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for images, masks, _ in loaders["train"]:
            images = images.to(device)
            masks = masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                logits = model(images)
                loss = loss_fn(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.item()))
        val_metrics = evaluate(model, loaders["val"], device)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val_metrics.loss,
            "val_dice": val_metrics.dice,
            "val_iou": val_metrics.iou,
            "val_pixel_accuracy": val_metrics.pixel_accuracy,
        }
        history.append(row)
        print(json.dumps(row))
        torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch}, model_dir / "last_unet.pt")
        if val_metrics.dice > best_dice:
            best_dice = val_metrics.dice
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch}, model_dir / "best_unet.pt")

    best = torch.load(model_dir / "best_unet.pt", map_location=device)
    model.load_state_dict(best["model"])
    val_metrics = evaluate(model, loaders["val"], device)
    test_metrics = evaluate(model, loaders["test"], device)
    all_metrics = evaluate(model, all_loader, device)
    max_predictions = None if args.save_all_predictions else args.save_predictions
    saved_predictions = save_predictions(model, all_loader, device, prediction_dir, max_predictions)
    write_history(result_dir / "history.csv", history)
    summary = {
        "paper_role": "HyperKvasir segmented images as optional segmentation robustness/fallback data.",
        "dataset": str(data_root.resolve()),
        "num_pairs": len(pairs),
        "splits": {name: len(split) for name, split in splits.items()},
        "model": "U-Net",
        "best_epoch": int(best["epoch"]),
        "epochs": epochs,
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "device": str(device),
        "validation": asdict(val_metrics),
        "test": asdict(test_metrics),
        "all_data": asdict(all_metrics),
        "saved_predictions": saved_predictions,
        "elapsed_seconds": time.time() - start_time,
    }
    with (result_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
