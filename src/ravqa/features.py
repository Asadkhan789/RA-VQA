from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

from .data import VQARecord, load_image


EPS = 1e-8


@dataclass
class FeatureRecord:
    record: VQARecord
    embedding: np.ndarray
    views: dict[str, np.ndarray]
    u_seg: float
    cues: dict[str, float | str]


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    return x / (np.linalg.norm(x) + EPS)


def resize_pad(image: Image.Image, size: int = 224) -> Image.Image:
    image = image.convert("RGB")
    w, h = image.size
    scale = min(size / w, size / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = image.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size))
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def _load_mask(mask_path: Path | None, size: int) -> np.ndarray | None:
    if mask_path is None or not mask_path.exists():
        return None
    mask = Image.open(mask_path).convert("L").resize((size, size), Image.BILINEAR)
    arr = np.asarray(mask, dtype=np.float32) / 255.0
    return cv2.GaussianBlur(arr, (5, 5), 0)


def saliency_mask(image: Image.Image, mask_path: Path | None = None, size: int = 224) -> np.ndarray:
    provided = _load_mask(mask_path, size)
    if provided is not None:
        return np.clip(provided, 0.0, 1.0)
    arr = np.asarray(resize_pad(image, size), dtype=np.uint8)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    value = hsv[:, :, 2].astype(np.float32) / 255.0
    edges = cv2.Laplacian(gray, cv2.CV_32F)
    edges = np.abs(edges)
    edges = edges / (edges.max() + EPS)
    raw = 0.45 * sat + 0.35 * (1.0 - np.abs(value - 0.55)) + 0.20 * edges
    raw = cv2.GaussianBlur(raw.astype(np.float32), (9, 9), 0)
    raw = (raw - raw.min()) / (raw.max() - raw.min() + EPS)
    _, binary = cv2.threshold((raw * 255).astype(np.uint8), 0, 255, cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    soft = cv2.GaussianBlur(binary.astype(np.float32) / 255.0, (11, 11), 0)
    if soft.max() <= EPS:
        soft = raw
    return np.clip(soft, 0.0, 1.0)


def segmentation_uncertainty(mask: np.ndarray) -> float:
    h = -(mask * np.log(mask + EPS) + (1.0 - mask) * np.log(1.0 - mask + EPS))
    return float(np.clip(h.mean() / np.log(2.0), 0.0, 1.0))


def crop_from_mask(image: Image.Image, mask: np.ndarray, size: int = 224) -> Image.Image:
    arr = np.asarray(resize_pad(image, size))
    support = mask >= 0.35
    if not np.any(support):
        return Image.fromarray(arr)
    ys, xs = np.where(support)
    pad = 8
    y0, y1 = max(0, ys.min() - pad), min(arr.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(arr.shape[1], xs.max() + pad + 1)
    return resize_pad(Image.fromarray(arr[y0:y1, x0:x1]), size)


class VisualEncoder:
    def __init__(self, device: str = "auto", pretrained: bool = False, backend: str = "resnet18"):
        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
        )
        self.backend = backend
        if backend == "biomedclip":
            import open_clip

            model_name = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
            model, _, preprocess = open_clip.create_model_and_transforms(model_name)
            self.model = model.to(self.device).eval()
            self.transform = preprocess
            for param in self.model.parameters():
                param.requires_grad_(False)
            return
        if backend != "resnet18":
            raise ValueError(f"Unknown encoder backend: {backend}")
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        self.model = torch.nn.Sequential(*list(model.children())[:-1]).to(self.device).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    @torch.no_grad()
    def __call__(self, image: Image.Image) -> np.ndarray:
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        if self.backend == "biomedclip":
            feat = self.model.encode_image(tensor).float().flatten(1).cpu().numpy()[0]
        else:
            feat = self.model(tensor).flatten(1).cpu().numpy()[0]
        return l2_normalize(feat)


def mask_embedding(mask: np.ndarray) -> np.ndarray:
    small = cv2.resize(mask.astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA)
    moments = cv2.moments((mask >= 0.35).astype(np.uint8))
    if moments["m00"] > 0:
        cx = moments["m10"] / moments["m00"] / mask.shape[1]
        cy = moments["m01"] / moments["m00"] / mask.shape[0]
    else:
        cx, cy = 0.5, 0.5
    return l2_normalize(np.concatenate([small.reshape(-1), np.array([cx, cy], dtype=np.float32)]))


def shape_descriptor(mask: np.ndarray) -> np.ndarray:
    binary = (mask >= 0.35).astype(np.uint8)
    area = float(binary.mean())
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours) / (mask.shape[0] + mask.shape[1] + EPS)
    circularity = 4.0 * np.pi * float(binary.sum()) / ((sum(cv2.arcLength(c, True) for c in contours) ** 2) + EPS)
    return l2_normalize(np.array([area, perimeter, circularity], dtype=np.float32))


def color_texture_descriptor(image: Image.Image, mask: np.ndarray, bins: int = 8) -> np.ndarray:
    arr = np.asarray(resize_pad(image, 224), dtype=np.uint8)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV).astype(np.float32)
    support = mask >= 0.35
    if not np.any(support):
        support = np.ones(mask.shape, dtype=bool)
    pixels = hsv[support]
    hist_parts = []
    for channel, max_val in enumerate([180.0, 255.0, 255.0]):
        hist, _ = np.histogram(pixels[:, channel], bins=bins, range=(0, max_val), density=True)
        hist_parts.append(hist.astype(np.float32))
    means = pixels.mean(axis=0) / np.array([180.0, 255.0, 255.0], dtype=np.float32)
    stds = pixels.std(axis=0) / np.array([180.0, 255.0, 255.0], dtype=np.float32)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    gray_q = (gray // 16).astype(np.int32)
    pairs = gray_q[:, :-1] * 16 + gray_q[:, 1:]
    glcm = np.bincount(pairs.reshape(-1), minlength=256).reshape(16, 16).astype(np.float32)
    glcm = glcm / (glcm.sum() + EPS)
    asm = float((glcm**2).sum())
    i, j = np.indices(glcm.shape)
    contrast = float(((i - j) ** 2 * glcm).sum() / (16**2))
    entropy = float(-(glcm * np.log(glcm + EPS)).sum() / np.log(256))
    return l2_normalize(np.concatenate(hist_parts + [means, stds, np.array([asm, contrast, entropy], dtype=np.float32)]))


def lesion_image(image: Image.Image, mask: np.ndarray) -> Image.Image:
    arr = np.asarray(resize_pad(image, 224), dtype=np.float32)
    out = arr * mask[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def extract_feature(record: VQARecord, encoder: VisualEncoder) -> FeatureRecord:
    image = load_image(record.image_path)
    padded = resize_pad(image, 224)
    mask = saliency_mask(image, record.mask_path, 224)
    u_seg = segmentation_uncertainty(mask)
    views = {
        "global": encoder(padded),
        "crop": encoder(crop_from_mask(image, mask, 224)),
        "lesion": encoder(lesion_image(image, mask)),
        "mask": mask_embedding(mask),
        "shape": shape_descriptor(mask),
        "color": color_texture_descriptor(image, mask),
    }
    embedding = l2_normalize(np.concatenate([l2_normalize(v) for v in views.values()]))
    cues = {
        "area": float((mask >= 0.35).mean()),
        "u_seg": u_seg,
        "mask_source": "provided" if record.mask_path else "fallback",
    }
    return FeatureRecord(record=record, embedding=embedding, views=views, u_seg=u_seg, cues=cues)
