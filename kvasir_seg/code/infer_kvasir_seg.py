from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from train_kvasir_seg import (
    KvasirSegDataset,
    UNet,
    download_kvasir_seg,
    evaluate,
    find_pairs,
    save_predictions,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run Kvasir-SEG inference on all image/mask pairs.")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--download-dir", default="data/kvasir-seg-official")
    parser.add_argument("--checkpoint", default="kvasir_seg_outputs_full/checkpoints/best_model.pt")
    parser.add_argument("--output-dir", default="kvasir_seg_outputs_full/all_predictions")
    parser.add_argument("--metrics-out", default="kvasir_seg_outputs_full/results/all_metrics.json")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root) if args.data_root else download_kvasir_seg(Path(args.download_dir))
    pairs = find_pairs(data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(
        KvasirSegDataset(pairs, args.image_size, train=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = UNet(base=args.base_channels).to(device)
    model.load_state_dict(checkpoint["model"])
    metrics = evaluate(model, loader, device)
    save_predictions(model, loader, device, Path(args.output_dir), max_items=len(pairs))
    summary = {
        "dataset": str(data_root),
        "checkpoint": args.checkpoint,
        "num_pairs": len(pairs),
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "device": str(device),
        "all_data": asdict(metrics),
    }
    metrics_out = Path(args.metrics_out)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    with metrics_out.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

