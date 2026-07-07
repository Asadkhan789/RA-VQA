from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from .data import VQARecord, limit_records, load_records, split_by_image_id
from .features import FeatureRecord, VisualEncoder, extract_feature
from .model import Prediction, RAVQARetriever, expected_calibration_error


def build_features(records: Iterable[VQARecord], encoder: VisualEncoder) -> list[FeatureRecord]:
    features: list[FeatureRecord] = []
    image_cache: dict[str, FeatureRecord] = {}
    for idx, record in enumerate(records, start=1):
        cached = image_cache.get(record.image_id)
        if cached is None:
            cached = extract_feature(record, encoder)
            image_cache[record.image_id] = cached
            features.append(cached)
        else:
            features.append(
                FeatureRecord(
                    record=record,
                    embedding=cached.embedding,
                    views=cached.views,
                    u_seg=cached.u_seg,
                    cues=cached.cues,
                )
            )
        if idx % 25 == 0:
            print(f"prepared {idx} QA features ({len(image_cache)} unique images)")
    return features


def prepare_splits(
    data_root: str | Path,
    seed: int,
    max_train: int | None = None,
    max_cal: int | None = None,
    max_val: int | None = None,
    max_test: int | None = None,
) -> dict[str, list[VQARecord]]:
    records = load_records(data_root)
    splits = split_by_image_id(records, seed=seed)
    return {
        "train": limit_records(splits["train"], max_train),
        "cal": limit_records(splits["cal"], max_cal),
        "val": limit_records(splits["val"], max_val),
        "test": limit_records(splits["test"], max_test),
    }


def prediction_to_json(prediction: Prediction) -> dict:
    data = asdict(prediction)
    data["supporting"] = [asdict(e) for e in prediction.supporting[:5]]
    data["competing"] = [asdict(e) for e in prediction.competing[:5]]
    return _json_safe(data)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_json_safe(v) for v in value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def evaluate_predictions(predictions: list[Prediction]) -> dict[str, float]:
    answered = [p for p in predictions if not p.abstained]
    y_true = [p.ground_truth for p in answered if p.ground_truth is not None]
    y_pred = [p.answer for p in answered if p.ground_truth is not None]
    all_true = [p.ground_truth for p in predictions if p.ground_truth is not None]
    all_pred = [p.answer for p in predictions if p.ground_truth is not None]
    confidences = [p.confidence for p in answered if p.ground_truth is not None]
    correct = [p.answer == p.ground_truth for p in answered if p.ground_truth is not None]
    metrics = {
        "n": float(len(predictions)),
        "answered": float(len(answered)),
        "coverage": float(len(answered) / max(1, len(predictions))),
        "accuracy_answered": float(accuracy_score(y_true, y_pred)) if y_true else 0.0,
        "accuracy_with_abstain_wrong": float(accuracy_score(all_true, all_pred)) if all_true else 0.0,
        "macro_f1_answered": float(f1_score(y_true, y_pred, average="macro")) if len(set(y_true)) > 1 else 0.0,
        "ece_answered": expected_calibration_error(confidences, correct),
        "mean_confidence": float(np.mean(confidences)) if confidences else 0.0,
    }
    return metrics


def write_predictions(path: str | Path, predictions: list[Prediction], metrics: dict[str, float]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"metrics": metrics}, ensure_ascii=False) + "\n")
        for pred in predictions:
            f.write(json.dumps(prediction_to_json(pred), ensure_ascii=False) + "\n")
