from __future__ import annotations

import argparse
import csv
import json
import random
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset


KVASIR_SEG_URL = "https://datasets.simula.no/downloads/kvasir-seg.zip"
IMAGE_EXTS = (".jpg", ".jpeg", ".png")
EPS = 1e-7


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def download_kvasir_seg(download_dir: Path) -> Path:
    download_dir.mkdir(parents=True, exist_ok=True)
    zip_path = download_dir / "kvasir-seg.zip"
    extract_dir = download_dir / "kvasir-seg"
    if not zip_path.exists():
        print(f"downloading {KVASIR_SEG_URL}")
        urlretrieve(KVASIR_SEG_URL, zip_path)
    if not (extract_dir / "Kvasir-SEG").exists():
        print(f"extracting {zip_path}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    return extract_dir / "Kvasir-SEG"


def find_pairs(data_root: Path) -> list[tuple[Path, Path]]:
    image_dir = data_root / "images"
    mask_dir = data_root / "masks"
    if not image_dir.exists() or not mask_dir.exists():
        raise FileNotFoundError(f"Expected images/ and masks/ under {data_root}")
    masks = {p.stem: p for p in mask_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}
    pairs = []
    for image in sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
        mask = masks.get(image.stem)
        if mask is not None:
            pairs.append((image, mask))
    if not pairs:
        raise FileNotFoundError(f"No image/mask pairs found in {data_root}")
    return pairs


def split_pairs(
    pairs: list[tuple[Path, Path]],
    seed: int,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> dict[str, list[tuple[Path, Path]]]:
    rng = random.Random(seed)
    pairs = pairs[:]
    rng.shuffle(pairs)
    n = len(pairs)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return {
        "train": pairs[:n_train],
        "val": pairs[n_train : n_train + n_val],
        "test": pairs[n_train + n_val :],
    }


class KvasirSegDataset(Dataset):
    def __init__(self, pairs: list[tuple[Path, Path]], image_size: int, train: bool = False):
        self.pairs = pairs
        self.image_size = image_size
        self.train = train

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        image_path, mask_path = self.pairs[idx]
        image = Image.open(image_path).convert("RGB").resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR
        )
        mask = Image.open(mask_path).convert("L").resize(
            (self.image_size, self.image_size), Image.Resampling.NEAREST
        )
        if self.train and random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.train and random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        image_arr = np.asarray(image, dtype=np.float32) / 255.0
        mask_arr = (np.asarray(mask, dtype=np.float32) > 127).astype(np.float32)
        image_tensor = torch.from_numpy(image_arr.transpose(2, 0, 1))
        image_tensor = (image_tensor - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor(
            [0.229, 0.224, 0.225]
        )[:, None, None]
        mask_tensor = torch.from_numpy(mask_arr[None, ...])
        return image_tensor, mask_tensor, image_path.name


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_channels: int = 3, base: int = 32):
        super().__init__()
        self.down1 = DoubleConv(in_channels, base)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = DoubleConv(base, base * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.down3 = DoubleConv(base * 2, base * 4)
        self.pool3 = nn.MaxPool2d(2)
        self.down4 = DoubleConv(base * 4, base * 8)
        self.pool4 = nn.MaxPool2d(2)
        self.mid = DoubleConv(base * 8, base * 16)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.conv4 = DoubleConv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.conv3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.conv2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.conv1 = DoubleConv(base * 2, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(self.pool1(d1))
        d3 = self.down3(self.pool2(d2))
        d4 = self.down4(self.pool3(d3))
        x = self.mid(self.pool4(d4))
        x = self.up4(x)
        x = self.conv4(torch.cat([x, d4], dim=1))
        x = self.up3(x)
        x = self.conv3(torch.cat([x, d3], dim=1))
        x = self.up2(x)
        x = self.conv2(torch.cat([x, d2], dim=1))
        x = self.up1(x)
        x = self.conv1(torch.cat([x, d1], dim=1))
        return self.out(x)


def dice_loss(logits, targets):
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    intersection = (probs * targets).sum(dims)
    denom = probs.sum(dims) + targets.sum(dims)
    dice = (2 * intersection + EPS) / (denom + EPS)
    return 1.0 - dice.mean()


def loss_fn(logits, targets):
    return nn.functional.binary_cross_entropy_with_logits(logits, targets) + dice_loss(logits, targets)


@dataclass
class Metrics:
    loss: float
    dice: float
    iou: float
    pixel_accuracy: float


@torch.no_grad()
def evaluate(model, loader, device) -> Metrics:
    model.eval()
    losses = []
    dices = []
    ious = []
    accs = []
    for images, masks, _ in loader:
        images = images.to(device)
        masks = masks.to(device)
        logits = model(images)
        losses.append(float(loss_fn(logits, masks).item()))
        preds = (torch.sigmoid(logits) >= 0.5).float()
        intersection = (preds * masks).sum(dim=(1, 2, 3))
        union = ((preds + masks) >= 1).float().sum(dim=(1, 2, 3))
        pred_sum = preds.sum(dim=(1, 2, 3))
        mask_sum = masks.sum(dim=(1, 2, 3))
        dices.extend(((2 * intersection + EPS) / (pred_sum + mask_sum + EPS)).cpu().tolist())
        ious.extend(((intersection + EPS) / (union + EPS)).cpu().tolist())
        accs.extend((preds == masks).float().mean(dim=(1, 2, 3)).cpu().tolist())
    return Metrics(
        loss=float(np.mean(losses)),
        dice=float(np.mean(dices)),
        iou=float(np.mean(ious)),
        pixel_accuracy=float(np.mean(accs)),
    )


def save_predictions(model, loader, device, output_dir: Path, max_items: int = 24) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    saved = 0
    with torch.no_grad():
        for images, _, names in loader:
            images = images.to(device)
            preds = (torch.sigmoid(model(images)) >= 0.5).float().cpu().numpy()
            for pred, name in zip(preds, names):
                mask = (pred[0] * 255).astype(np.uint8)
                Image.fromarray(mask).save(output_dir / f"{Path(name).stem}_pred.png")
                saved += 1
                if saved >= max_items:
                    return


def write_history(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(description="Train U-Net on Kvasir-SEG.")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--download-dir", default="Kvasir-SEG Dataset")
    parser.add_argument("--output-dir", default="kvasir_seg_outputs")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--save-predictions", type=int, default=24)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    data_root = Path(args.data_root) if args.data_root else download_kvasir_seg(Path(args.download_dir))
    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    result_dir = output_dir / "results"
    prediction_dir = output_dir / "predictions"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    pairs = find_pairs(data_root)
    splits = split_pairs(pairs, args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}, pairs={len(pairs)}, train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")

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

    model = UNet(base=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    history = []
    best_dice = -1.0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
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
        torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch}, checkpoint_dir / "last_model.pt")
        if val_metrics.dice > best_dice:
            best_dice = val_metrics.dice
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch}, checkpoint_dir / "best_model.pt")

    best = torch.load(checkpoint_dir / "best_model.pt", map_location=device)
    model.load_state_dict(best["model"])
    val_metrics = evaluate(model, loaders["val"], device)
    test_metrics = evaluate(model, loaders["test"], device)
    save_predictions(model, loaders["test"], device, prediction_dir, args.save_predictions)
    write_history(result_dir / "history.csv", history)
    summary = {
        "dataset": str(data_root),
        "num_pairs": len(pairs),
        "splits": {name: len(split) for name, split in splits.items()},
        "best_epoch": int(best["epoch"]),
        "epochs": args.epochs,
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "device": str(device),
        "validation": asdict(val_metrics),
        "test": asdict(test_metrics),
        "elapsed_seconds": time.time() - start_time,
    }
    with (result_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

