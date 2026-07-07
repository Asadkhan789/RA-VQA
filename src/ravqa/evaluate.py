from __future__ import annotations

import argparse
import json
from pathlib import Path

from .features import VisualEncoder
from .model import RAVQARetriever
from .pipeline import build_features, evaluate_predictions, prepare_splits, write_predictions
from .reasoning import ClaimVerifier, EvidenceGroundedGenerator, apply_reasoning


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RA-VQA on Kvasir-VQA.")
    parser.add_argument("--data-root", required=True, help="Kvasir-VQA folder containing metadata.csv and images/")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", choices=["val", "test", "train", "cal"], default="val")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-cal", type=int, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--encoder-backend", choices=["resnet18", "biomedclip"], default="resnet18")
    parser.add_argument("--use-faiss", action="store_true", help="Use FAISS HNSW retrieval for zero-shot runs.")
    parser.add_argument("--tau", type=float, default=0.15)
    parser.add_argument("--tau-retr", type=float, default=0.98)
    parser.add_argument("--tau-v", type=float, default=0.20)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--generator-backend", choices=["structured", "flan-t5-small"], default="structured")
    parser.add_argument("--verifier-backend", choices=["deterministic", "cross-encoder"], default="deterministic")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--reasoning-limit", type=int, default=0, help="Apply LLM/verifier only to the first N predictions; 0 means all.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    splits = prepare_splits(
        args.data_root,
        seed=args.seed,
        max_train=args.max_train,
        max_cal=args.max_cal,
    )
    target_records = splits[args.split][: args.limit if args.limit and args.limit > 0 else None]
    encoder = VisualEncoder(pretrained=args.pretrained, backend=args.encoder_backend)

    if args.checkpoint:
        retriever = RAVQARetriever.load(args.checkpoint)
    else:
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
        retriever.fit_similarity_calibration(cal_features)
        retriever.fit_confidence_calibrator(cal_features)

    query_features = build_features(target_records, encoder)
    predictions = [retriever.predict(f, ground_truth=f.record.answer) for f in query_features]
    if args.generator_backend != "structured" or args.verifier_backend != "deterministic":
        reasoning_n = len(predictions) if args.reasoning_limit <= 0 else min(args.reasoning_limit, len(predictions))
        generator = EvidenceGroundedGenerator(
            backend=args.generator_backend,
            max_new_tokens=args.max_new_tokens,
        )
        verifier = ClaimVerifier(backend=args.verifier_backend)
        reasoned = apply_reasoning(predictions[:reasoning_n], generator, verifier, tau_v=args.tau_v)
        predictions = reasoned + predictions[reasoning_n:]
    metrics = evaluate_predictions(predictions)
    print(json.dumps(metrics, indent=2))
    for pred in predictions[: min(5, len(predictions))]:
        print(
            json.dumps(
                {
                    "image_id": pred.image_id,
                    "question": pred.question,
                    "answer": pred.answer,
                    "truth": pred.ground_truth,
                    "confidence": round(pred.confidence, 4),
                    "reason": pred.reason,
                    "evidence_ids": [e.evidence_id for e in pred.supporting[:3]],
                },
                ensure_ascii=False,
            )
        )
    if args.output:
        write_predictions(Path(args.output), predictions, metrics)
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
