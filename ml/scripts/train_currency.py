"""Train the Indian currency classifier using the prepared train and validation manifests."""

import argparse
import csv
import hashlib
import json
import math
import random
import resource
import shutil
import sys
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.transforms import functional as TF
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from ml.scripts.prepare_currency import DATA

from backend.app.services.currency_model import (
    ARCHITECTURE, CLASSES, CLASS_TO_INDEX, INPUT_POLICY, MEAN, PADDING, SIZE, STD, decode_fitted, pad,
)

WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1
HEAD_LR = 1e-3
FINETUNE_HEAD_LR = 3e-4
FEATURE_LR = 1e-4
UNFREEZE_FROM = 8
WEIGHT_DECAY = 1e-4
STOP_PATIENCE = 5
LOW_LIGHT = {"probability": 0.35, "gamma": [1.15, 1.65],
             "brightness": [0.78, 0.98], "contrast": [0.88, 1.12]}


def image_transform(training):
    operators = []
    if training:
        operators.extend([
            transforms.RandomAffine(degrees=9, scale=(0.88, 1.03), fill=PADDING,
                                    interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.RandomPerspective(distortion_scale=0.14, p=0.25, fill=PADDING),
            transforms.ColorJitter(brightness=0.18, contrast=0.18),
            transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.2, 0.9))], p=0.15),
        ])
    return transforms.Compose([
        *operators, transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])


class ManifestImages(Dataset):
    def __init__(self, root, manifest, split, low_light=False):
        self.root = root
        self.rows = []
        self.low_light = low_light and split == "train"
        self.transform = image_transform(training=split == "train")
        with manifest.open(newline="") as stream:
            for row in csv.DictReader(stream):
                path = Path(row["path"])
                if row["split"] != split or path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Invalid {split} manifest row: {row['path']}")
                self.rows.append((path, CLASS_TO_INDEX[row["label"]]))
        if not self.rows:
            raise ValueError(f"Empty manifest: {manifest}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, label = self.rows[index]
        fitted = decode_fitted(self.root / path)
        if self.low_light and random.random() < LOW_LIGHT["probability"]:
            fitted = TF.adjust_gamma(fitted, random.uniform(*LOW_LIGHT["gamma"]))
            fitted = TF.adjust_brightness(fitted, random.uniform(*LOW_LIGHT["brightness"]))
            fitted = TF.adjust_contrast(fitted, random.uniform(*LOW_LIGHT["contrast"]))
        return self.transform(pad(fitted)), label


def training_loader(dataset, *, seed, batch_size, workers, balance_classes=False):
    generator = torch.Generator().manual_seed(seed)
    sampler = None
    if balance_classes:
        labels = torch.tensor([label for _, label in dataset.rows])
        counts = labels.bincount()
        # Temper inverse-frequency weights so a few minority images do not dominate.
        weights = counts[labels].to(torch.double).rsqrt()
        sampler = WeightedRandomSampler(weights, len(labels), replacement=True, generator=generator)
    return DataLoader(dataset, batch_size=batch_size, num_workers=workers,
                      shuffle=sampler is None, sampler=sampler, generator=generator)


def select_device(requested):
    if requested != "cpu" and torch.backends.mps.is_available():
        try:
            tensor = torch.ones(2, device="mps", requires_grad=True)
            tensor.square().sum().backward()
            torch.mps.synchronize()
            return torch.device("mps")
        except RuntimeError as exc:
            print(f"MPS probe failed, using CPU: {exc}", flush=True)
    elif requested != "cpu":
        print("MPS unavailable, using CPU.", flush=True)
    return torch.device("cpu")


def build_model(pretrained):
    model = mobilenet_v3_small(weights=None)
    if pretrained:
        sha = hashlib.sha256(pretrained.read_bytes()).hexdigest()
        if not sha.startswith("047dcff4"):
            raise ValueError("Official ImageNet checkpoint failed its SHA-256 prefix check")
        model.load_state_dict(torch.load(pretrained, map_location="cpu", weights_only=True))
    output = model.classifier[-1]
    model.classifier[-1] = nn.Linear(output.in_features, len(CLASSES))
    return model


def configure_stage(model, stage):
    model.features.requires_grad_(False)
    parameters = [{"params": model.classifier.parameters(), "lr": HEAD_LR}]
    if stage == "finetune":
        tail = model.features[UNFREEZE_FROM:]
        tail.requires_grad_(True)
        parameters[0]["lr"] = FINETUNE_HEAD_LR
        parameters.append({"params": tail.parameters(), "lr": FEATURE_LR})
    optimizer = torch.optim.AdamW(parameters, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6
    )
    return optimizer, scheduler


def evaluate_metrics(labels, predictions):
    n = len(CLASSES)
    matrix = torch.bincount(labels * n + predictions, minlength=n * n).reshape(n, n)
    correct = matrix.diag()
    denominators = (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    return {
        "accuracy": (correct.sum() / matrix.sum()).item(),
        "macro_f1": (2 * correct / denominators).mean().item(),
    }


def run_batches(model, loader, device, optimizer=None, limit=None, progress=0, freeze_bn=False):
    training = optimizer is not None
    model.train(training)
    if training:
        # Keep frozen batch-normalization running statistics fixed.
        for block in model.features:
            if not any(parameter.requires_grad for parameter in block.parameters()):
                block.eval()
        if freeze_bn:
            for layer in model.features.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eval()

    losses, predictions, targets = [], [], []
    with torch.set_grad_enabled(training):
        for step, (images, labels) in enumerate(islice(loader, limit), 1):
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            losses.append(loss.detach() * len(labels))
            predictions.append(logits.detach().argmax(1))
            targets.append(labels)
            if progress and step % progress == 0:
                print(f"  batch {step}/{min(len(loader), limit or len(loader))}", flush=True)
    labels = torch.cat(targets).cpu()
    result = evaluate_metrics(labels, torch.cat(predictions).cpu())
    result["loss"] = (torch.stack(losses).sum().cpu() / len(labels)).item()
    if not math.isfinite(result["loss"]):
        raise RuntimeError("Non-finite loss during training")
    return result


def cpu_state(model):
    return {key: value.detach().to(device="cpu", copy=True) for key, value in model.state_dict().items()}


def atomic_save(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.pth")
    torch.save(data, temporary)
    temporary.replace(path)


def atomic_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def resources(device, path):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mib = 1024 ** 2
    return {
        "process_peak_rss_mib": round(rss / (mib if sys.platform == "darwin" else 1024), 1),
        "mps_driver_mib": round(torch.mps.driver_allocated_memory() / mib, 1) if device.type == "mps" else None,
        "disk_free_gib": round(shutil.disk_usage(path).free / 1024 ** 3, 2),
    }


def write_curves(history, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(11, 3.6), layout="constrained")
    FigureCanvasAgg(figure)
    epochs = [row["epoch"] for row in history]
    finetune = next((row["epoch"] for row in history if row["stage"] == "finetune"), None)
    for axis, field, title in zip(figure.subplots(1, 3), ("loss", "accuracy", "macro_f1"),
                                  ("Cross-entropy", "Accuracy", "Macro F1"), strict=True):
        for split in ("train", "validation"):
            axis.plot(epochs, [row[split][field] for row in history], label=split)
        if finetune is not None and finetune > 1:
            axis.axvline(finetune - 0.5, color="grey", linestyle=":", label="Fine-tuning begins")
        axis.set(xlabel="Epoch", title=title)
    figure.axes[-1].legend(frameon=False, fontsize=8)
    figure.savefig(path, dpi=145)


def seed_epoch(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DATA / "raw/Indian currency dataset v1")
    parser.add_argument("--manifests", type=Path, default=DATA / "processed")
    parser.add_argument("--pretrained", type=Path, default=Path("ml/models") / Path(WEIGHTS.url).name)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--balance-classes", action="store_true",
                        help="Sample training images with inverse-square-root class frequency")
    parser.add_argument("--smoke", action="store_true", help="Run three batches per split for one epoch per stage")
    parser.add_argument("--resume", action="store_true", help="Resume from the last complete epoch")
    parser.add_argument("--pause-after", type=int, metavar="EPOCH", help="Stop after saving this epoch")
    parser.add_argument("--reports", type=Path, help="Output directory for training artifacts")
    parser.add_argument("--run-name", help="Write checkpoints to a unique name under ml/models")
    parser.add_argument("--low-light", action="store_true", help="Apply additional training-only darkening")
    parser.add_argument("--freeze-bn", action="store_true", help="Freeze feature BN running statistics in fine-tuning")
    args = parser.parse_args()
    if args.smoke:
        args.epochs, args.head_epochs = 2, 1
    if not 1 <= args.head_epochs < args.epochs or args.batch_size < 2 or args.workers < 0:
        parser.error("Require 1 <= head epochs < epochs, batch size >= 2, and workers >= 0")
    if args.pause_after is not None and not 1 <= args.pause_after <= args.epochs:
        parser.error("Pause epoch must be between 1 and the epoch limit")

    suffix = "_smoke" if args.smoke else ""
    if args.run_name:
        if not all(char.isascii() and (char.isalnum() or char in "_-") for char in args.run_name):
            parser.error("Run name accepts only ASCII letters, digits, underscore and hyphen")
        suffix += f"_{args.run_name}"
    report_dir = args.reports or Path("ml/reports") / f"currency_training{suffix}"
    best_path = Path("ml/models") / f"currency_mobilenetv3_small{suffix}.pth"
    last_path = Path("ml/models") / f"currency_training{suffix}_last.pth"
    if last_path.exists() != args.resume:
        parser.error(f"{'Missing checkpoint' if args.resume else 'Use --resume with existing run'}: {last_path}")
    device = select_device(args.device)
    torch.set_num_threads(4)
    train_path = args.manifests / "train.csv"
    val_path = args.manifests / "validation.csv"
    train = ManifestImages(args.raw, train_path, "train", low_light=args.low_light)
    validation = ManifestImages(args.raw, val_path, "validation")
    preprocess = WEIGHTS.transforms()
    config = {
        "architecture": ARCHITECTURE,
        "pretrained": str(WEIGHTS),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "input_size": [SIZE, SIZE],
        "input_policy": INPUT_POLICY,
        "normalization": {"mean": preprocess.mean, "std": preprocess.std},
        "augmentation": {"rotation_degrees": 9, "scale": [0.88, 1.03], "perspective_scale": 0.14,
                         "perspective_probability": 0.25, "brightness": 0.18, "contrast": 0.18,
                         "blur_kernel": 3, "blur_sigma": [0.2, 0.9], "blur_probability": 0.15},
        "class_to_index": CLASS_TO_INDEX,
        "epochs": args.epochs,
        "head_epochs": args.head_epochs,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "seed": args.seed,
        "optimizer": "AdamW",
        "loss": "cross_entropy",
        "weight_decay": WEIGHT_DECAY,
        "learning_rates": {"head": HEAD_LR, "finetune_head": FINETUNE_HEAD_LR, "finetune_features": FEATURE_LR},
        "unfreeze_feature_index": UNFREEZE_FROM,
        "scheduler": {"name": "ReduceLROnPlateau", "factor": 0.5, "patience": 2, "min_lr": 1e-6},
        "early_stopping_patience": STOP_PATIENCE,
        "limit_batches": 3 if args.smoke else None,
        "manifest_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                            for path in (train_path, val_path)},
        "examples": {"train": len(train), "validation": len(validation)},
    }
    if args.balance_classes:
        config["training_sampler"] = "inverse_sqrt_frequency"
    if args.low_light:
        config["augmentation"]["low_light"] = LOW_LIGHT
    if args.freeze_bn:
        config["freeze_feature_bn_statistics"] = True
    state = torch.load(last_path, map_location="cpu", weights_only=True) if args.resume else None
    if state and state["config"] != config:
        parser.error("Resume configuration or manifests differ from the checkpoint")
    seed_epoch(args.seed)
    model = build_model(None if state else args.pretrained).to(device)
    history = state["history"] if state else []
    best = state["best"] if state else None
    elapsed = state["elapsed_seconds"] if state else 0.0
    starting = time.perf_counter()
    if state:
        model.load_state_dict(state["model"])
    stage, stale = None, 0
    stop_reason = state["stop_reason"] if state else None
    atomic_json(config, report_dir / "config.json")
    atomic_json(CLASS_TO_INDEX, report_dir / "class_to_index.json")
    print(f"Device {device} | {len(train)} train | {len(validation)} validation | "
          f"batch {args.batch_size} | workers {args.workers} | {resources(device, PROJECT)}", flush=True)

    def export_results(reason, checkpoint_elapsed):
        atomic_save({
            "architecture": config["architecture"], "class_to_index": CLASS_TO_INDEX,
            "input_size": config["input_size"], "normalization": config["normalization"],
            "input_policy": config["input_policy"], "model": best["model"], "metrics": best["metrics"],
        }, best_path)
        atomic_json({
            "history": history, "best": best["metrics"],
            "elapsed_seconds": checkpoint_elapsed, "stop_reason": reason,
            "checkpoint_bytes": best_path.stat().st_size,
        }, report_dir / "metrics.json")

    for epoch in range(len(history) + 1, args.epochs + 1):
        if stop_reason:
            break
        epoch_start = time.perf_counter()
        phase = "head" if epoch <= args.head_epochs else "finetune"
        if phase != stage:
            stage = phase
            optimizer, scheduler = configure_stage(model, stage)
            stale = 0
            if state and state["stage"] == stage:
                optimizer.load_state_dict(state["optimizer"])
                scheduler.load_state_dict(state["scheduler"])
                stale = state["stale"]
            elif stage == "finetune":
                model.load_state_dict(best["model"])
            state = None

        seed_epoch(args.seed + epoch)
        loader_options = {"batch_size": args.batch_size, "num_workers": args.workers}
        train_loader = training_loader(train, seed=args.seed + epoch, batch_size=args.batch_size,
                                       workers=args.workers, balance_classes=args.balance_classes)
        val_loader = DataLoader(validation, shuffle=False, **loader_options)
        limit = config["limit_batches"]
        rates = [group["lr"] for group in optimizer.param_groups]
        print(f"Epoch {epoch}/{args.epochs} | {stage} | learning rates {rates}", flush=True)
        train_metrics = run_batches(model, train_loader, device, optimizer, limit, progress=24,
                                    freeze_bn=args.freeze_bn)
        val_metrics = run_batches(model, val_loader, device, limit=limit)
        scheduler.step(val_metrics["macro_f1"])
        row = {
            "epoch": epoch, "stage": stage, "device": device.type, "learning_rates": rates,
            "train": train_metrics, "validation": val_metrics,
            "seconds": round(time.perf_counter() - epoch_start, 2),
            "resources": resources(device, PROJECT),
        }
        history.append(row)
        improved = best is None or val_metrics["macro_f1"] > best["metrics"]["validation"]["macro_f1"]
        if improved:
            best = {"model": cpu_state(model), "metrics": row}
        stale = 0 if improved else stale + 1
        if epoch == args.epochs:
            stop_reason = "epoch_limit"
        elif stage == "finetune" and stale >= STOP_PATIENCE:
            stop_reason = "early_stopping"
        checkpoint_elapsed = elapsed + time.perf_counter() - starting
        atomic_save({
            "config": config, "history": history, "stage": stage, "model": cpu_state(model),
            "best": best, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "stale": stale, "elapsed_seconds": checkpoint_elapsed, "stop_reason": stop_reason,
        }, last_path)
        export_results(stop_reason or "in_progress", checkpoint_elapsed)
        print(f"  train loss {train_metrics['loss']:.4f} accuracy {train_metrics['accuracy']:.4f} "
              f"F1 {train_metrics['macro_f1']:.4f} | validation loss {val_metrics['loss']:.4f} "
              f"accuracy {val_metrics['accuracy']:.4f} F1 {val_metrics['macro_f1']:.4f} | "
              f"{row['seconds']:.1f}s | elapsed {checkpoint_elapsed:.1f}s | {row['resources']}"
              f"{' | best' if improved else ''}", flush=True)
        if args.pause_after == epoch:
            break

    export_results(stop_reason or "paused", state["elapsed_seconds"] if state else checkpoint_elapsed)
    write_curves(history, report_dir / "learning_curves.png")
    print(f"{stop_reason or 'paused'} | best epoch {best['metrics']['epoch']} | {best_path}", flush=True)


if __name__ == "__main__":
    main()
