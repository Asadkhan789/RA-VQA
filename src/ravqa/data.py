from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass(frozen=True)
class VQARecord:
    image_id: str
    image_path: Path
    question: str
    answer: str
    source: str = ""
    mask_path: Path | None = None
    question_type: str = "default"


def normalize_answer(answer: object) -> str:
    text = str(answer).strip().lower()
    text = " ".join(text.replace("_", " ").split())
    return text


def infer_question_type(question: str) -> str:
    q = question.lower()
    if "check all" in q or "select all" in q or "which of" in q:
        return "multi_choice"
    if q.startswith(("is ", "are ", "does ", "do ", "can ", "has ", "have ")):
        return "yes_no"
    if any(x in q for x in ("how many", "number", "count")):
        return "count"
    if any(x in q for x in ("color", "red", "yellow", "white", "green", "black")):
        return "color"
    if any(x in q for x in ("shape", "round", "flat", "size", "large", "small", "area")):
        return "shape"
    if any(x in q for x in ("where", "location", "located", "position")):
        return "location"
    return "default"


def _find_metadata(data_root: Path) -> Path:
    for name in ("metadata.csv", "annotations.csv", "raw_annotations.csv"):
        path = data_root / name
        if path.exists():
            return path
    csvs = sorted(data_root.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(
            f"No metadata CSV found under {data_root}. Expected metadata.csv with img_id, question, answer."
        )
    return csvs[0]


def _image_index(data_root: Path) -> dict[str, Path]:
    images: dict[str, Path] = {}
    for path in data_root.rglob("*"):
        if path.suffix.lower() in IMAGE_EXTS and "mask" not in path.stem.lower():
            images.setdefault(path.stem, path)
            images.setdefault(path.name, path)
    return images


def _mask_index(data_root: Path) -> dict[str, Path]:
    masks: dict[str, Path] = {}
    for path in data_root.rglob("*"):
        lower = str(path).lower()
        if path.suffix.lower() in IMAGE_EXTS and ("mask" in lower or "seg" in lower):
            key = path.stem.replace("_mask", "").replace("-mask", "")
            masks.setdefault(key, path)
    return masks


def load_records(data_root: str | Path) -> list[VQARecord]:
    root = Path(data_root)
    meta = pd.read_csv(_find_metadata(root))
    columns = {c.lower(): c for c in meta.columns}
    image_col = columns.get("img_id") or columns.get("image_id") or columns.get("image") or columns.get("filename")
    question_col = columns.get("question")
    answer_col = columns.get("answer")
    source_col = columns.get("source")
    if not image_col or not question_col or not answer_col:
        raise ValueError(
            f"Metadata must contain image id, question, and answer columns. Found: {list(meta.columns)}"
        )

    images = _image_index(root)
    masks = _mask_index(root)
    records: list[VQARecord] = []
    missing_images = 0
    for row in meta.itertuples(index=False):
        raw_image = str(getattr(row, image_col)).strip()
        image_id = Path(raw_image).stem
        image_path = images.get(raw_image) or images.get(image_id)
        if image_path is None:
            missing_images += 1
            continue
        question = str(getattr(row, question_col)).strip()
        answer = normalize_answer(getattr(row, answer_col))
        source = str(getattr(row, source_col)).strip() if source_col else ""
        records.append(
            VQARecord(
                image_id=image_id,
                image_path=image_path,
                question=question,
                answer=answer,
                source=source,
                mask_path=masks.get(image_id),
                question_type=infer_question_type(question),
            )
        )
    if not records:
        raise FileNotFoundError(f"No usable records found. Missing image matches for {missing_images} rows.")
    return records


def split_by_image_id(
    records: Iterable[VQARecord],
    seed: int = 42,
    train_size: float = 0.8,
    val_size: float = 0.1,
    test_size: float = 0.1,
    cal_fraction_of_train: float = 0.1,
) -> dict[str, list[VQARecord]]:
    records = list(records)
    ids = sorted({r.image_id for r in records})
    train_ids, tmp_ids = train_test_split(ids, train_size=train_size, random_state=seed)
    relative_test = test_size / (val_size + test_size)
    val_ids, test_ids = train_test_split(tmp_ids, test_size=relative_test, random_state=seed)
    train_ids, cal_ids = train_test_split(
        train_ids, test_size=cal_fraction_of_train, random_state=seed
    )
    buckets = {
        "train": set(train_ids),
        "cal": set(cal_ids),
        "val": set(val_ids),
        "test": set(test_ids),
    }
    return {name: [r for r in records if r.image_id in ids_] for name, ids_ in buckets.items()}


def limit_records(records: list[VQARecord], limit: int | None) -> list[VQARecord]:
    if limit is None or limit <= 0:
        return records
    return records[:limit]


def load_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")
