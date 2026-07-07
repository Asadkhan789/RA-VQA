

This repository contains the implementation of a RA-VQA: Uncertainty-Aware Retrieval-Augmented Visual Question Answering for
Colonoscopy Images.

The repository includes implementations for:

- Kvasir-VQA
- Kvasir-SEG
- Hyper-Kvasir (Labeled Images)
- Hyper-Kvasir (Segmented Images)

---

# Repository Structure

```
.
├── README.md
├── pyproject.toml
├── src/
│   └── ravqa/                 # RA-VQA source code
│
├── scripts/                   # Training, evaluation and utility scripts
│
├── runs/                      # Checkpoints and predictions
│
├── kvasir_seg/
│   ├── code/
│   ├── dataset/
│   ├── outputs/
│   └── logs/
│
├── hyper_kvasir/
│   ├── code/
│   ├── dataset/
│   ├── outputs/
│   └── logs/
│
└── paper_notes/
```

---

# Installation

Create the environment

```bash
conda activate env
pip install -e .
```

Verify installation

```bash
PYTHONPATH=src python scripts/check_backends.py --biomedclip
python scripts/check_llm_verifier.py
```

---

# Dataset Organization

## 1. Kvasir-VQA

Download the dataset

```bash
python scripts/download_kvasir_vqa.py --out data/kvasir-vqa
```



```
data/
└── kvasir-vqa/
    ├── metadata.csv
    └── images/
```

---

## 2. Kvasir-SEG

Place the dataset as

```
kvasir_seg/
└── dataset/
    └── kvasir-seg/
        └── Kvasir-SEG/
            ├── images/
            └── masks/
```

---

## 3. Hyper-Kvasir

```
hyper_kvasir/
└── dataset/
    ├── labeled-images/
    └── segmented-images/
```

---

# Training

## Kvasir-VQA

Train the retrieval-augmented VQA model

```bash
PYTHONPATH=src python -m ravqa.train \
    --data-root data/kvasir-vqa
```

Evaluate

```bash
PYTHONPATH=src python -m ravqa.evaluate \
    --data-root data/kvasir-vqa \
    --checkpoint runs/kvasir_biomedclip_faiss_model.pkl \
    --split test
```

---

## Kvasir-SEG

Train

```bash
python kvasir_seg/code/train_kvasir_seg.py \
    --data-root kvasir_seg/dataset/kvasir-seg/Kvasir-SEG
```

Inference

```bash
python kvasir_seg/code/infer_kvasir_seg.py \
    --data-root kvasir_seg/dataset/kvasir-seg/Kvasir-SEG \
    --checkpoint kvasir_seg/outputs/checkpoints/best_model.pt
```

---

## Hyper-Kvasir (Labeled)

Train

```bash
python hyper_kvasir/code/train_hyper_labeled.py \
    --data-root hyper_kvasir/dataset/labeled-images
```

Test

```bash
python hyper_kvasir/code/evaluate_hyper_labeled.py \
    --checkpoint hyper_kvasir/outputs/labeled/saved_models/best_classifier.pt
```

---

## Hyper-Kvasir (Segmented)

Train

```bash
python hyper_kvasir/code/train_hyper_segmented.py \
    --data-root hyper_kvasir/dataset/segmented-images
```

Inference

```bash
python hyper_kvasir/code/infer_hyper_segmented.py \
    --checkpoint hyper_kvasir/outputs/segmented/saved_models/best_unet.pt
```

---

# Output Files

After training, the generated outputs are stored in:

```
runs/
kvasir_seg/outputs/
hyper_kvasir/outputs/
```

These folders contain:

- trained models
- predictions
- evaluation metrics
- training logs

---



---

# License

This project is intended for academic and research purposes.