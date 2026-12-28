"""Phase C4: Train and fine-tune lightweight 7-class MobileNetV3-Small currency models.

Trains strictly on frozen Phase C3 train/validation manifests (7 classes, INR 2000 excluded),
supports Apple Silicon MPS with CPU fallback, saves checkpoints with full reproducibility
metadata, and never touches calibration or independent test manifests.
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
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import torchvision
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from torchvision.transforms import functional as TF

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from backend.app.services.currency_model import (
    ARCHITECTURE,
    INPUT_POLICY,
    MEAN,
    PADDING,
    SIZE,
    STD,
    decode_fitted,
    pad,
)

ACTIVE_CLASSES_7 = ("10", "20", "50", "100", "200", "500", "background")
CLASS_TO_INDEX_7 = {lbl: idx for idx, lbl in enumerate(ACTIVE_CLASSES_7)}

WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1
HEAD_LR = 1e-3
FINETUNE_HEAD_LR = 3e-4
FEATURE_LR = 1e-4
UNFREEZE_FROM = 8
WEIGHT_DECAY = 1e-4
STOP_PATIENCE = 5
LOW_LIGHT = {
    "probability": 0.35,
    "gamma": [1.15, 1.65],
    "brightness": [0.78, 0.98],
    "contrast": [0.88, 1.12],
}


def build_transform(*, training: bool, random_erasing: bool = False):
    ops: list[Any] = []
    if training:
        ops.extend([
            transforms.RandomAffine(
                degrees=12,
                scale=(0.85, 1.05),
                fill=PADDING,
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.RandomPerspective(distortion_scale=0.14, p=0.25, fill=PADDING),
            transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.08),
            transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.2, 0.9))], p=0.15),
        ])
    ops.extend([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    if training and random_erasing:
        ops.append(transforms.RandomErasing(p=0.20, scale=(0.02, 0.12), ratio=(0.3, 3.3), value=0.0))
    return transforms.Compose(ops)


class ConsolidatedCurrencyDataset(Dataset):
    def __init__(
        self,
        roots: dict[str, str],
        manifest_path: Path,
        expected_split: str,
        *,
        training: bool = False,
        low_light: bool = False,
        random_erasing: bool = False,
    ):
        self.roots = {k: Path(v) for k, v in roots.items()}
        self.rows: list[dict[str, Any]] = []
        self.training = training
        self.low_light = low_light and training
        self.transform = build_transform(training=training, random_erasing=random_erasing)

        with manifest_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row["split"] != expected_split:
                    raise ValueError(f"Expected split={expected_split}, found {row['split']} in {manifest_path}")
                if row["label"] not in CLASS_TO_INDEX_7:
                    raise ValueError(f"Unsupported label {row['label']} in 7-class manifest {manifest_path}")
                rel = Path(row["path"])
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError(f"Invalid relative path: {row['path']}")
                full = self.roots[row["root_id"]] / rel
                self.rows.append({
                    "full_path": full,
                    "label_idx": CLASS_TO_INDEX_7[row["label"]],
                    "label": row["label"],
                    "root_id": row["root_id"],
                    "source": row.get("source", ""),
                })
        if not self.rows:
            raise ValueError(f"Empty manifest: {manifest_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        fitted = decode_fitted(row["full_path"])
        if self.low_light and random.random() < LOW_LIGHT["probability"]:
            fitted = TF.adjust_gamma(fitted, random.uniform(*LOW_LIGHT["gamma"]))
            fitted = TF.adjust_brightness(fitted, random.uniform(*LOW_LIGHT["brightness"]))
            fitted = TF.adjust_contrast(fitted, random.uniform(*LOW_LIGHT["contrast"]))
        return self.transform(pad(fitted)), row["label_idx"]


def make_train_loader(
    dataset: ConsolidatedCurrencyDataset,
    *,
    seed: int,
    batch_size: int,
    workers: int,
    balance_classes: bool = True,
    camera_boost: float = 1.0,
    a14_boost: float = 1.0,
) -> DataLoader:
    gen = torch.Generator().manual_seed(seed)
    labels = torch.tensor([r["label_idx"] for r in dataset.rows], dtype=torch.long)
    weights = torch.ones(len(labels), dtype=torch.double)
    if balance_classes:
        counts = labels.bincount(minlength=len(ACTIVE_CLASSES_7)).clamp_min(1)
        weights = weights * counts[labels].to(torch.double).rsqrt()
    if camera_boost != 1.0 or a14_boost != 1.0:
        for i, r in enumerate(dataset.rows):
            if r["root_id"] == "self_captured_derived":
                weights[i] *= camera_boost
            elif r["root_id"] == "indian_currency_a1_raw":
                weights[i] *= a14_boost
    sampler = WeightedRandomSampler(weights, len(labels), replacement=True, generator=gen)
    return DataLoader(dataset, batch_size=batch_size, num_workers=workers, sampler=sampler, generator=gen)


def select_device(requested: str) -> torch.device:
    if requested != "cpu" and torch.backends.mps.is_available():
        try:
            t = torch.ones(2, device="mps", requires_grad=True)
            t.square().sum().backward()
            torch.mps.synchronize()
            return torch.device("mps")
        except RuntimeError as exc:
            print(f"MPS probe failed, falling back to CPU: {exc}", flush=True)
    return torch.device("cpu")


def build_model(pretrained: Path | None) -> nn.Module:
    model = mobilenet_v3_small(weights=None)
    if pretrained is not None:
        sha = hashlib.sha256(pretrained.read_bytes()).hexdigest()
        if not sha.startswith("047dcff4"):
            raise ValueError("Official ImageNet MobileNetV3-Small checkpoint failed SHA-256 prefix check")
        model.load_state_dict(torch.load(pretrained, map_location="cpu", weights_only=True))
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(ACTIVE_CLASSES_7))
    return model


def evaluate_logits(labels: torch.Tensor, logits: torch.Tensor) -> dict[str, Any]:
    n = len(ACTIVE_CLASSES_7)
    preds = logits.argmax(1)
    matrix = torch.bincount(labels * n + preds, minlength=n * n).reshape(n, n)
    correct = matrix.diag()
    denom = (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    f1s = 2 * correct / denom
    per_class_recall = {
        ACTIVE_CLASSES_7[i]: round((correct[i] / matrix[i].sum().clamp_min(1)).item(), 4)
        for i in range(n)
    }
    bg_idx = CLASS_TO_INDEX_7["background"]
    bg_mask = labels == bg_idx
    bg_false_accepts = int(((preds != bg_idx) & bg_mask).sum().item())
    return {
        "accuracy": round((correct.sum() / matrix.sum().clamp_min(1)).item(), 4),
        "macro_f1": round(f1s.mean().item(), 4),
        "per_class_recall": per_class_recall,
        "bg_false_accepts": bg_false_accepts,
        "bg_total": int(bg_mask.sum().item()),
    }


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    label_smoothing: float = 0.05,
) -> dict[str, Any]:
    training = optimizer is not None
    model.train(training)
    if training:
        for block in model.features:
            if not any(p.requires_grad for p in block.parameters()):
                block.eval()

    losses, all_logits, all_targets = [], [], []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = nn.functional.cross_entropy(
                logits,
                labels,
                label_smoothing=label_smoothing if training else 0.0,
            )
            if training:
                loss.backward()
                optimizer.step()
            losses.append(loss.detach().cpu() * len(labels))
            all_logits.append(logits.detach().cpu())
            all_targets.append(labels.detach().cpu())

    cat_targets = torch.cat(all_targets)
    cat_logits = torch.cat(all_logits)
    metrics = evaluate_logits(cat_targets, cat_logits)
    metrics["loss"] = round((torch.stack(losses).sum() / len(cat_targets)).item(), 5)
    if not math.isfinite(metrics["loss"]):
        raise RuntimeError("Non-finite loss encountered during training")
    return metrics


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def atomic_save(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.pth")
    torch.save(data, tmp)
    tmp.replace(path)


def atomic_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_curves(history: list[dict[str, Any]], path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 3.5), layout="constrained")
    FigureCanvasAgg(fig)
    epochs = [row["epoch"] for row in history]
    ft = next((row["epoch"] for row in history if row["stage"] == "finetune"), None)
    for ax, field, title in zip(
        fig.subplots(1, 3), ("loss", "accuracy", "macro_f1"), ("Cross-entropy", "Accuracy", "Macro F1"), strict=True
    ):
        for sp in ("train", "validation"):
            ax.plot(epochs, [row[sp][field] for row in history], label=sp)
        if ft is not None and ft > 1:
            ax.axvline(ft - 0.5, color="grey", linestyle=":", label="Fine-tuning")
        ax.set(xlabel="Epoch", title=title)
    fig.axes[-1].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=140)


def train_model(
    *,
    dataset_dir: Path,
    pretrained_path: Path,
    checkpoint_out: Path,
    report_dir: Path,
    device_name: str = "auto",
    epochs: int = 18,
    head_epochs: int = 5,
    batch_size: int = 32,
    workers: int = 0,
    seed: int = 42,
    label_smoothing: float = 0.05,
    low_light: bool = True,
    random_erasing: bool = False,
    camera_boost: float = 1.0,
    a14_boost: float = 1.0,
) -> dict[str, Any]:
    roots = json.loads((dataset_dir / "roots.json").read_text(encoding="utf-8"))
    train_csv = dataset_dir / "manifests/train.csv"
    val_csv = dataset_dir / "manifests/validation.csv"

    device = select_device(device_name)
    torch.set_num_threads(4)

    train_ds = ConsolidatedCurrencyDataset(
        roots, train_csv, "train", training=True, low_light=low_light, random_erasing=random_erasing
    )
    val_ds = ConsolidatedCurrencyDataset(roots, val_csv, "validation", training=False)

    seed_all(seed)
    model = build_model(pretrained_path).to(device)

    config = {
        "generated_utc": datetime.now(tz=timezone.utc).isoformat(),
        "architecture": ARCHITECTURE,
        "pretrained": str(WEIGHTS),
        "pretrained_sha256_prefix": hashlib.sha256(pretrained_path.read_bytes()).hexdigest()[:16],
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "device": device.type,
        "classes": list(ACTIVE_CLASSES_7),
        "class_to_index": CLASS_TO_INDEX_7,
        "input_size": [SIZE, SIZE],
        "input_policy": INPUT_POLICY,
        "normalization": {"mean": list(MEAN), "std": list(STD)},
        "epochs": epochs,
        "head_epochs": head_epochs,
        "batch_size": batch_size,
        "workers": workers,
        "seed": seed,
        "label_smoothing": label_smoothing,
        "low_light": low_light,
        "random_erasing": random_erasing,
        "camera_boost": camera_boost,
        "a14_boost": a14_boost,
        "manifest_sha256": {
            "train.csv": hashlib.sha256(train_csv.read_bytes()).hexdigest(),
            "validation.csv": hashlib.sha256(val_csv.read_bytes()).hexdigest(),
        },
        "examples": {"train": len(train_ds), "validation": len(val_ds)},
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(config, report_dir / "config.json")

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    history: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    stage: str | None = None
    optimizer = None
    scheduler = None
    stale = 0
    stop_reason = "epoch_limit"
    started = time.perf_counter()

    print(
        f"[C4] Training {checkpoint_out.name} on {device} | train={len(train_ds)} val={len(val_ds)} "
        f"| low_light={low_light} erasing={random_erasing} cam_boost={camera_boost}",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        ep_start = time.perf_counter()
        phase = "head" if epoch <= head_epochs else "finetune"
        if phase != stage:
            stage = phase
            model.features.requires_grad_(False)
            params = [{"params": model.classifier.parameters(), "lr": HEAD_LR}]
            if stage == "finetune":
                if best is not None:
                    model.load_state_dict(best["model"])
                tail = model.features[UNFREEZE_FROM:]
                tail.requires_grad_(True)
                params[0]["lr"] = FINETUNE_HEAD_LR
                params.append({"params": tail.parameters(), "lr": FEATURE_LR})
            optimizer = torch.optim.AdamW(params, weight_decay=WEIGHT_DECAY)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6
            )
            stale = 0

        seed_all(seed + epoch)
        train_loader = make_train_loader(
            train_ds,
            seed=seed + epoch,
            batch_size=batch_size,
            workers=workers,
            balance_classes=True,
            camera_boost=camera_boost,
            a14_boost=a14_boost,
        )
        tr_m = run_epoch(model, train_loader, device, optimizer=optimizer, label_smoothing=label_smoothing)
        va_m = run_epoch(model, val_loader, device, optimizer=None, label_smoothing=0.0)
        assert scheduler is not None
        scheduler.step(va_m["macro_f1"])

        row = {
            "epoch": epoch,
            "stage": stage,
            "learning_rates": [g["lr"] for g in optimizer.param_groups],
            "train": tr_m,
            "validation": va_m,
            "seconds": round(time.perf_counter() - ep_start, 2),
        }
        history.append(row)

        improved = best is None or va_m["macro_f1"] > best["metrics"]["validation"]["macro_f1"]
        if improved:
            best = {
                "model": {k: v.detach().to(device="cpu", copy=True) for k, v in model.state_dict().items()},
                "metrics": row,
            }
            stale = 0
        else:
            stale += 1

        print(
            f"  ep {epoch:02d}/{epochs} [{stage:8s}] tr_acc={tr_m['accuracy']:.4f} tr_f1={tr_m['macro_f1']:.4f} | "
            f"val_acc={va_m['accuracy']:.4f} val_f1={va_m['macro_f1']:.4f} bg_fa={va_m['bg_false_accepts']}/{va_m['bg_total']} "
            f"| {row['seconds']:.1f}s{' *BEST*' if improved else ''}",
            flush=True,
        )

        if stage == "finetune" and stale >= STOP_PATIENCE:
            stop_reason = "early_stopping"
            break

    elapsed = round(time.perf_counter() - started, 2)
    assert best is not None
    payload = {
        "architecture": ARCHITECTURE,
        "class_to_index": CLASS_TO_INDEX_7,
        "input_size": [SIZE, SIZE],
        "normalization": {"mean": list(MEAN), "std": list(STD)},
        "input_policy": INPUT_POLICY,
        "temperature": 1.0,
        "model": best["model"],
        "metrics": best["metrics"],
    }
    atomic_save(payload, checkpoint_out)
    ckpt_sha = hashlib.sha256(checkpoint_out.read_bytes()).hexdigest()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mib = round(rss / ((1024 ** 2) if sys.platform == "darwin" else 1024), 1)
    summary = {
        "checkpoint": str(checkpoint_out),
        "checkpoint_bytes": checkpoint_out.stat().st_size,
        "checkpoint_sha256": ckpt_sha,
        "stop_reason": stop_reason,
        "elapsed_seconds": elapsed,
        "peak_rss_mib": peak_rss_mib,
        "disk_free_gib": round(shutil.disk_usage(PROJECT).free / (1024 ** 3), 2),
        "best": best["metrics"],
        "history": history,
    }
    atomic_json(summary, report_dir / "metrics.json")
    write_curves(history, report_dir / "learning_curves.png")
    print(
        f"[C4] Done ({stop_reason}) | best ep={best['metrics']['epoch']} val_acc={best['metrics']['validation']['accuracy']:.4f} "
        f"val_f1={best['metrics']['validation']['macro_f1']:.4f} | {elapsed:.1f}s | {checkpoint_out}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--checkpoint-out", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--no-low-light", action="store_true")
    parser.add_argument("--random-erasing", action="store_true")
    parser.add_argument("--camera-boost", type=float, default=1.0)
    parser.add_argument("--a14-boost", type=float, default=1.0)
    args = parser.parse_args()

    train_model(
        dataset_dir=args.dataset_dir,
        pretrained_path=args.pretrained,
        checkpoint_out=args.checkpoint_out,
        report_dir=args.report_dir,
        device_name=args.device,
        epochs=args.epochs,
        head_epochs=args.head_epochs,
        batch_size=args.batch_size,
        workers=args.workers,
        seed=args.seed,
        label_smoothing=args.label_smoothing,
        low_light=not args.no_low_light,
        random_erasing=args.random_erasing,
        camera_boost=args.camera_boost,
        a14_boost=args.a14_boost,
    )


if __name__ == "__main__":
    main()
