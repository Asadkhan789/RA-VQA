from __future__ import annotations

import argparse
import csv
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class LabeledItem:
    image_path: str
    image_id: str
    organ: str
    finding: str
    classification: str
    label: str


def load_items(data_root: Path, label_column: str) -> list[LabeledItem]:
    csv_path = data_root / "image-labels.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}")
    frame = pd.read_csv(csv_path)
    stem_to_path = {
        p.stem: p
        for p in data_root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }
    items: list[LabeledItem] = []
    for row in frame.to_dict("records"):
        image_id = str(row["Video file"])
        image_path = stem_to_path.get(image_id)
        if image_path is None:
            continue
        organ = str(row["Organ"])
        finding = str(row["Finding"])
        classification = str(row["Classification"])
        labels = {
            "finding": finding,
            "classification": classification,
            "organ": organ,
            "path": "/".join(image_path.relative_to(data_root).parts[:-1]),
        }
        items.append(
            LabeledItem(
                image_path=str(image_path),
                image_id=image_id,
                organ=organ,
                finding=finding,
                classification=classification,
                label=labels[label_column],
            )
        )
    if not items:
        raise FileNotFoundError(f"No labeled HyperKvasir images found under {data_root}")
    return items


def split_items(items: list[LabeledItem], seed: int) -> dict[str, list[int]]:
    labels = np.array([item.label for item in items])
    indices = np.arange(len(items))
    counts = pd.Series(labels).value_counts()
    stratify = labels if counts.min() >= 2 else None
    train_idx, tmp_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=seed,
        stratify=stratify,
    )
    tmp_labels = labels[tmp_idx]
    tmp_counts = pd.Series(tmp_labels).value_counts()
    tmp_stratify = tmp_labels if tmp_counts.min() >= 2 else None
    val_idx, test_idx = train_test_split(
        tmp_idx,
        test_size=0.5,
        random_state=seed,
        stratify=tmp_stratify,
    )
    return {
        "train": train_idx.tolist(),
        "val": val_idx.tolist(),
        "test": test_idx.tolist(),
        "all": indices.tolist(),
    }


def resize_pad(image: Image.Image, size: int = 224) -> Image.Image:
    image = image.convert("RGB")
    w, h = image.size
    scale = min(size / w, size / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = image.resize((nw, nh), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size))
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return canvas


class ImagePathDataset(Dataset):
    def __init__(self, items: list[LabeledItem], transform):
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        item = self.items[idx]
        image = resize_pad(Image.open(item.image_path), 224)
        return self.transform(image), idx


class FrozenImageEncoder:
    def __init__(self, backend: str, device: torch.device):
        self.requested_backend = backend
        self.device = device
        self.backend = backend
        if backend in {"auto", "biomedclip"}:
            try:
                import open_clip

                model_name = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
                model, _, preprocess = open_clip.create_model_and_transforms(model_name)
                self.model = model.to(device).eval()
                self.transform = preprocess
                self.backend = "biomedclip"
                for param in self.model.parameters():
                    param.requires_grad_(False)
                return
            except Exception as exc:
                if backend == "biomedclip":
                    raise RuntimeError("BiomedCLIP was requested but could not be loaded") from exc
                print(f"BiomedCLIP unavailable, falling back to ResNet-18: {exc}")
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
        self.model = nn.Sequential(*list(model.children())[:-1]).to(device).eval()
        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.backend = "resnet18"
        for param in self.model.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def encode_batch(self, images: torch.Tensor) -> torch.Tensor:
        images = images.to(self.device)
        if self.backend == "biomedclip":
            feats = self.model.encode_image(images).float()
        else:
            feats = self.model(images).flatten(1).float()
        return nn.functional.normalize(feats, dim=1).cpu()


def encode_all(
    items: list[LabeledItem],
    encoder: FrozenImageEncoder,
    batch_size: int,
    workers: int,
    cache_path: Path,
) -> np.ndarray:
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        if int(cached["count"]) == len(items) and str(cached["backend"]) == encoder.backend:
            print(f"loading cached embeddings from {cache_path}")
            return cached["embeddings"].astype(np.float32)
    loader = DataLoader(
        ImagePathDataset(items, encoder.transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=(encoder.device.type == "cuda"),
    )
    embeddings: list[np.ndarray] = []
    seen = 0
    for images, _ in loader:
        batch = encoder.encode_batch(images).numpy().astype(np.float32)
        embeddings.append(batch)
        seen += len(batch)
        if seen % 512 == 0 or seen == len(items):
            print(f"encoded {seen}/{len(items)} images")
    matrix = np.concatenate(embeddings, axis=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, embeddings=matrix, backend=encoder.backend, count=len(items))
    return matrix


class EmbeddingDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, indices: list[int]):
        self.x = torch.from_numpy(x[indices]).float()
        self.y = torch.from_numpy(y[indices]).long()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    losses: list[float] = []
    criterion = nn.CrossEntropyLoss()
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        losses.append(float(criterion(logits, y).item()))
        y_true.extend(y.cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "accuracy": float(accuracy_score(y_true, y_pred)) if y_true else 0.0,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)) if y_true else 0.0,
    }


def write_items(path: Path, items: list[LabeledItem], split_for_index: dict[int, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(asdict(items[0]).keys()) + ["split"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, item in enumerate(items):
            row = asdict(item)
            row["split"] = split_for_index[idx]
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train HyperKvasir labeled-image auxiliary classifier.")
    parser.add_argument("--data-root", default="labeled-images")
    parser.add_argument("--output-dir", default="hyper_kvasir_outputs/labeled")
    parser.add_argument("--encoder-backend", choices=["auto", "biomedclip", "resnet18"], default="biomedclip")
    parser.add_argument("--label-column", choices=["finding", "classification", "organ", "path"], default="finding")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    start_time = time.time()
    output_dir = Path(args.output_dir)
    model_dir = output_dir / "saved_models"
    result_dir = output_dir / "results"
    bank_dir = output_dir / "distractor_bank"
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    bank_dir.mkdir(parents=True, exist_ok=True)

    items = load_items(Path(args.data_root), args.label_column)
    labels = sorted({item.label for item in items})
    label_to_id = {label: idx for idx, label in enumerate(labels)}
    y = np.array([label_to_id[item.label] for item in items], dtype=np.int64)
    splits = split_items(items, args.seed)
    split_for_index = {idx: name for name, values in splits.items() if name != "all" for idx in values}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = FrozenImageEncoder(args.encoder_backend, device)
    print(
        f"device={device}, encoder={encoder.backend}, images={len(items)}, "
        f"classes={len(labels)}, label_column={args.label_column}"
    )
    embeddings = encode_all(
        items,
        encoder,
        batch_size=args.batch_size,
        workers=args.num_workers,
        cache_path=bank_dir / f"hyperkvasir_{encoder.backend}_{args.label_column}_embeddings.npz",
    )

    loaders = {
        name: DataLoader(
            EmbeddingDataset(embeddings, y, split),
            batch_size=args.batch_size,
            shuffle=(name == "train"),
        )
        for name, split in splits.items()
        if name != "all"
    }
    model = nn.Linear(embeddings.shape[1], len(labels)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    history = []
    best_val = -1.0
    epochs = max(1, args.epochs)
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for x, target in loaders["train"]:
            x = x.to(device)
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), target)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))
        val_metrics = evaluate(model, loaders["val"], device)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        history.append(row)
        print(json.dumps(row))
        torch.save({"model": model.state_dict(), "labels": labels, "args": vars(args)}, model_dir / "last_classifier.pt")
        if val_metrics["accuracy"] > best_val:
            best_val = val_metrics["accuracy"]
            torch.save({"model": model.state_dict(), "labels": labels, "args": vars(args)}, model_dir / "best_classifier.pt")

    checkpoint = torch.load(model_dir / "best_classifier.pt", map_location=device)
    model.load_state_dict(checkpoint["model"])
    metrics = {name: evaluate(model, loader, device) for name, loader in loaders.items()}
    with torch.no_grad():
        logits = model(torch.from_numpy(embeddings).float().to(device)).cpu()
        pred_ids = logits.argmax(dim=1).numpy()
        probs = torch.softmax(logits, dim=1).max(dim=1).values.numpy()
    with (result_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_id", "image_path", "split", "label", "prediction", "confidence"],
        )
        writer.writeheader()
        for idx, item in enumerate(items):
            writer.writerow(
                {
                    "image_id": item.image_id,
                    "image_path": item.image_path,
                    "split": split_for_index[idx],
                    "label": item.label,
                    "prediction": labels[int(pred_ids[idx])],
                    "confidence": float(probs[idx]),
                }
            )
    write_items(bank_dir / "metadata.csv", items, split_for_index)
    np.savez_compressed(
        bank_dir / "hyperkvasir_distractor_bank.npz",
        embeddings=embeddings.astype(np.float32),
        labels=np.array([item.label for item in items]),
        image_ids=np.array([item.image_id for item in items]),
        image_paths=np.array([item.image_path for item in items]),
        encoder=encoder.backend,
    )
    with (result_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    summary = {
        "paper_role": "HyperKvasir auxiliary robustness: distractor retrieval and visually similar negatives.",
        "dataset": str(Path(args.data_root).resolve()),
        "num_images": len(items),
        "label_column": args.label_column,
        "num_classes": len(labels),
        "splits": {name: len(split) for name, split in splits.items() if name != "all"},
        "encoder_backend": encoder.backend,
        "classifier": "linear head on frozen embeddings",
        "epochs": epochs,
        "metrics": metrics,
        "elapsed_seconds": time.time() - start_time,
    }
    with (result_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with (model_dir / "labels.json").open("w", encoding="utf-8") as f:
        json.dump({"labels": labels, "label_to_id": label_to_id}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
