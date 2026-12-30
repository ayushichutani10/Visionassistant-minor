"""Multi-backbone robustness training for 7-class Indian currency recognition (Apple Silicon M4 MPS).

Trains strictly on the frozen Phase C3 `train.csv` and selects the best epoch strictly on
`validation.csv` (zero leakage into calibration, test_v2, or camera_holdout).

Addresses Phase C5 real-camera failure modes (cropped/partial notes, 90/180/270 rotations,
folded/occluded notes, lighting shifts, and blur) while preserving fast edge inference.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import resource
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import torchvision
from torchvision import transforms
from torchvision.models import (
    EfficientNet_B0_Weights,
    MobileNet_V3_Large_Weights,
    MobileNet_V3_Small_Weights,
    efficientnet_b0,
    mobilenet_v3_large,
    mobilenet_v3_small,
)
from torchvision.transforms import functional as TF

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from backend.app.services.currency_model import (
    ACTIVE_CLASSES,
    ACTIVE_CLASS_TO_INDEX,
    INPUT_POLICY,
    MEAN,
    PADDING,
    SIZE,
    STD,
    decode_fitted,
    pad,
)

SUPPORTED_BACKBONES: dict[str, tuple[str, Any, Any]] = {
    "mobilenet_v3_small": (
        "torchvision.mobilenet_v3_small",
        mobilenet_v3_small,
        MobileNet_V3_Small_Weights.IMAGENET1K_V1,
    ),
    "mobilenet_v3_large": (
        "torchvision.mobilenet_v3_large",
        mobilenet_v3_large,
        MobileNet_V3_Large_Weights.IMAGENET1K_V2,
    ),
    "efficientnet_b0": (
        "torchvision.efficientnet_b0",
        efficientnet_b0,
        EfficientNet_B0_Weights.IMAGENET1K_V1,
    ),
}


def build_model(backbone: str, num_classes: int, *, pretrained: bool = True) -> tuple[nn.Module, str]:
    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(f"Unsupported backbone: {backbone}")
    arch_name, ctor, weights = SUPPORTED_BACKBONES[backbone]
    model = ctor(weights=weights if pretrained else None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model, arch_name


class _RandomQuarterTurn:
    """Rotate 0/90/180/270 degrees with p=0.50 to handle vertical & upside-down phone holds."""

    def __init__(self, p: float = 0.50):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        angle = random.choice((90, 180, 270))
        return img.rotate(angle, expand=False, fillcolor=PADDING)


class _RandomLowLight:
    def __init__(self, p: float = 0.35):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        gamma = random.uniform(1.15, 1.75)
        img = TF.adjust_gamma(img, gamma)
        img = TF.adjust_brightness(img, random.uniform(0.72, 0.98))
        img = TF.adjust_contrast(img, random.uniform(0.85, 1.15))
        return img


def build_train_transform() -> transforms.Compose:
    return transforms.Compose([
        _RandomQuarterTurn(p=0.50),
        transforms.RandomApply(
            [transforms.RandomResizedCrop(SIZE, scale=(0.45, 0.95), ratio=(0.65, 1.5), antialias=True)],
            p=0.45,
        ),
        transforms.RandomAffine(
            degrees=22,
            translate=(0.08, 0.08),
            scale=(0.80, 1.12),
            fill=PADDING,
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.RandomPerspective(distortion_scale=0.18, p=0.30, fill=PADDING),
        _RandomLowLight(p=0.35),
        transforms.ColorJitter(brightness=0.26, contrast=0.24, saturation=0.14, hue=0.02),
        transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.25, 1.15))], p=0.18),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.16), ratio=(0.3, 3.3), value=0.0),
    ])


def build_eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


class CurrencyManifestDataset(Dataset):
    def __init__(self, roots: dict[str, str], manifest_path: Path, expected_split: str, *, training: bool):
        self.roots = {k: Path(v) for k, v in roots.items()}
        self.training = training
        self.transform = build_train_transform() if training else build_eval_transform()
        self.rows: list[dict[str, Any]] = []
        with manifest_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"] != expected_split:
                    raise ValueError(f"Expected split={expected_split}, got {row['split']}")
                if row["label"] not in ACTIVE_CLASS_TO_INDEX:
                    raise ValueError(f"Unexpected label {row['label']} in {manifest_path}")
                rel = Path(row["path"])
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError(f"Unsafe relative path: {row['path']}")
                self.rows.append({
                    "full_path": self.roots[row["root_id"]] / rel,
                    "label_idx": ACTIVE_CLASS_TO_INDEX[row["label"]],
                    "label": row["label"],
                    "source": row.get("source", ""),
                })
        # Pre-decode fitted 224x224 images in memory (~2034 * 150 KB ~= 300 MB) for fast MPS training.
        self._images: list[Image.Image] = [pad(decode_fitted(r["full_path"])) for r in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img = self._images[idx]
        if self.training:
            img = img.copy()
        return self.transform(img), self.rows[idx]["label_idx"]


def compute_sample_weights(rows: list[dict[str, Any]], *, camera_boost: float = 4.0, a14_boost: float = 1.5) -> list[float]:
    counts = Counter(r["label_idx"] for r in rows)
    total = len(rows)
    weights: list[float] = []
    for r in rows:
        w = total / (len(counts) * counts[r["label_idx"]])
        src = r["source"].lower()
        if "self-captured" in src or "camera" in src:
            w *= camera_boost
        elif "a1.4" in src or "meshram" in src or "commons" in src:
            w *= a14_boost
        weights.append(w)
    return weights


def evaluate_val(model: nn.Module, loader: DataLoader, device: str) -> dict[str, Any]:
    model.eval()
    num_classes = len(ACTIVE_CLASSES)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    bg_idx = ACTIVE_CLASS_TO_INDEX["background"]
    bg_false_accepts = 0
    total_loss = 0.0
    total_n = 0
    criterion = nn.CrossEntropyLoss()
    with torch.inference_mode():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * len(yb)
            total_n += len(yb)
            probs = logits.softmax(dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)
            truth = yb.cpu().numpy()
            for t, p, row_p in zip(truth, preds, probs):
                cm[t, p] += 1
                if t == bg_idx and p != bg_idx and float(row_p[p]) >= 0.85:
                    bg_false_accepts += 1

    top1 = float(np.trace(cm) / max(1, cm.sum()))
    f1s = []
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return {
        "val_loss": round(total_loss / max(1, total_n), 4),
        "val_top1": round(top1, 4),
        "val_macro_f1": round(float(np.mean(f1s)), 4),
        "val_bg_false_accepts_085": int(bg_false_accepts),
    }


def train_backbone(
    backbone: str,
    dataset_dir: Path,
    out_checkpoint: Path,
    out_report_dir: Path,
    *,
    head_epochs: int = 4,
    finetune_epochs: int = 14,
    batch_size: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    roots = json.loads((dataset_dir / "roots.json").read_text(encoding="utf-8"))
    manifests = dataset_dir / "manifests"

    t_load = time.perf_counter()
    train_ds = CurrencyManifestDataset(roots, manifests / "train.csv", "train", training=True)
    val_ds = CurrencyManifestDataset(roots, manifests / "validation.csv", "validation", training=False)
    load_s = round(time.perf_counter() - t_load, 2)

    weights = compute_sample_weights(train_ds.rows)
    sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model, arch_name = build_model(backbone, len(ACTIVE_CLASSES), pretrained=True)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, Any] = {}
    best_epoch = 0
    no_improve = 0
    t_start = time.perf_counter()

    # Stage 1: Head-only warm-up
    for p in model.features.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(model.classifier.parameters(), lr=1.5e-3, weight_decay=1e-4)

    total_epochs = head_epochs + finetune_epochs
    scheduler = None

    for epoch in range(1, total_epochs + 1):
        if epoch == head_epochs + 1:
            # Stage 2: Full backbone fine-tuning with differential LR + cosine schedule
            for p in model.parameters():
                p.requires_grad = True
            opt = torch.optim.AdamW(
                [
                    {"params": model.features.parameters(), "lr": 1.5e-4},
                    {"params": model.classifier.parameters(), "lr": 4e-4},
                ],
                weight_decay=1e-4,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=finetune_epochs, eta_min=1e-5)

        model.train()
        train_loss = 0.0
        train_n = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            train_loss += float(loss.item()) * len(yb)
            train_n += len(yb)
        if scheduler is not None:
            scheduler.step()

        val_m = evaluate_val(model, val_loader, device)
        row = {
            "epoch": epoch,
            "stage": "head" if epoch <= head_epochs else "finetune",
            "train_loss": round(train_loss / max(1, train_n), 4),
            **val_m,
        }
        history.append(row)
        print(
            f"[{backbone}] ep {epoch:02d}/{total_epochs} ({row['stage']:8s}) "
            f"train_loss={row['train_loss']:.4f} val_loss={row['val_loss']:.4f} "
            f"val_top1={row['val_top1']:.4f} val_f1={row['val_macro_f1']:.4f} bg_fa={row['val_bg_false_accepts_085']}",
            flush=True,
        )

        # Selection strictly on validation macro F1 (tie-break by val_top1 and lower val_loss)
        score = val_m["val_macro_f1"] + 0.01 * val_m["val_top1"] - 0.005 * val_m["val_bg_false_accepts_085"]
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = dict(row)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        elif epoch > head_epochs:
            no_improve += 1
            if no_improve >= 6:
                print(f"[{backbone}] Early stopping at epoch {epoch} (best={best_epoch})", flush=True)
                break

    elapsed_s = round(time.perf_counter() - t_start, 2)
    assert best_state is not None

    out_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "architecture": arch_name,
        "backbone": backbone,
        "class_to_index": dict(ACTIVE_CLASS_TO_INDEX),
        "input_size": [SIZE, SIZE],
        "normalization": {"mean": list(MEAN), "std": list(STD)},
        "input_policy": INPUT_POLICY,
        "temperature": 1.0,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_metrics": best_metrics,
        "model": best_state,
    }
    torch.save(payload, out_checkpoint)
    ckpt_sha = hashlib.sha256(out_checkpoint.read_bytes()).hexdigest()

    out_report_dir.mkdir(parents=True, exist_ok=True)
    ckpt_resolved = out_checkpoint.resolve()
    rel_ckpt = str(ckpt_resolved.relative_to(PROJECT)) if ckpt_resolved.is_relative_to(PROJECT) else str(ckpt_resolved)
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "backbone": backbone,
        "architecture": arch_name,
        "device": device,
        "seed": seed,
        "dataset_load_seconds": load_s,
        "training_seconds": elapsed_s,
        "checkpoint_path": rel_ckpt,
        "checkpoint_bytes": out_checkpoint.stat().st_size,
        "checkpoint_sha256": ckpt_sha,
        "best_epoch": best_epoch,
        "best_val_metrics": best_metrics,
        "history": history,
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1),
    }
    (out_report_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Train robust 7-class currency recognition models on Apple Silicon MPS.")
    parser.add_argument("--backbone", choices=sorted(SUPPORTED_BACKBONES), required=True)
    parser.add_argument("--dataset-dir", type=Path, default=PROJECT / "ml/datasets/currency_c3_7class")
    parser.add_argument("--out-checkpoint", type=Path, required=True)
    parser.add_argument("--out-report-dir", type=Path, required=True)
    parser.add_argument("--head-epochs", type=int, default=4)
    parser.add_argument("--finetune-epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_backbone(
        args.backbone,
        args.dataset_dir,
        args.out_checkpoint,
        args.out_report_dir,
        head_epochs=args.head_epochs,
        finetune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
