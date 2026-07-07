from __future__ import annotations

import argparse
from pathlib import Path

from .features import VisualEncoder
from .model import RAVQARetriever
from .pipeline import build_features, prepare_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train lightweight RA-VQA components.")
    parser.add_argument("--data-root", required=True, help="Kvasir-VQA folder containing metadata.csv and images/")
    parser.add_argument("--output", default="runs/ravqa_model.pkl")
    parser.add_argument("--epochs", type=int, default=2, help="Paper has training; keep this at 1 or 2 for smoke runs.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-cal", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--pretrained", action="store_true", help="Use torchvision pretrained ResNet18 weights.")
    parser.add_argument("--encoder-backend", choices=["resnet18", "biomedclip"], default="resnet18")
    parser.add_argument("--use-faiss", action="store_true", help="Use FAISS HNSW retrieval when faiss-cpu is installed.")
    parser.add_argument("--tau", type=float, default=0.15)
    parser.add_argument("--tau-retr", type=float, default=0.98)
    parser.add_argument("--tau-v", type=float, default=0.20)
    parser.add_argument("--epsilon", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    epochs = max(1, min(args.epochs, 2))
    splits = prepare_splits(
        args.data_root,
        seed=args.seed,
        max_train=args.max_train,
        max_cal=args.max_cal,
        max_val=args.max_val,
    )
    encoder = VisualEncoder(pretrained=args.pretrained, backend=args.encoder_backend)
    print(f"records: train={len(splits['train'])}, cal={len(splits['cal'])}, val={len(splits['val'])}")
    train_features = build_features(splits["train"], encoder)
    cal_features = build_features(splits["cal"], encoder)

    retriever = RAVQARetriever(
        train_features,
        epsilon=args.epsilon,
        tau=args.tau,
        tau_retr=args.tau_retr,
        tau_v=args.tau_v,
        use_faiss=args.use_faiss,
    )
    for epoch in range(1, epochs + 1):
        retriever.fit_similarity_calibration(cal_features)
        retriever.fit_confidence_calibrator(cal_features)
        print(
            f"epoch {epoch}/{epochs}: qhat={retriever.qhat:.4f}, "
            f"confidence_calibrator={'yes' if retriever.calibrator else 'no'}"
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    retriever.save(output)
    print(f"saved {output}")


if __name__ == "__main__":
    main()
