"""Run a bounded CPU training-only smoke test and write an experimental artifact."""

import argparse
import hashlib
from itertools import islice
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from ml.scripts.train_currency import (
    ARCHITECTURE, CLASS_TO_INDEX, INPUT_POLICY, MEAN, PROJECT, SIZE, STD,
    ManifestImages, atomic_json, atomic_save, build_model, configure_stage, cpu_state,
    decode_fitted, image_transform, pad, resources, run_batches, seed_epoch,
)

BASE = PROJECT / "ml/datasets/indian_currency_a1"
EXPERIMENT = "currency-training-only-smoke-v1"
DEFAULT_WEIGHTS = PROJECT / "ml/models/mobilenet_v3_small-047dcff4.pth"


def checkpoint_path(root, run_name):
    if not run_name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in run_name):
        raise ValueError("Run name must contain only ASCII letters, digits, underscores or hyphens")
    target = root / run_name / "experimental-only.pth"
    if target.resolve() != target.absolute() or target.parent.exists():
        raise ValueError("Use a fresh run name in the experimental artifact directory")
    return target


def load_experimental(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    expected = {
        "kind": EXPERIMENT, "architecture": ARCHITECTURE, "class_to_index": CLASS_TO_INDEX,
        "size": SIZE, "mean": list(MEAN), "std": list(STD), "input_policy": INPUT_POLICY,
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        raise ValueError("Experimental checkpoint metadata does not match the currency classifier")
    model = build_model(None)
    model.load_state_dict(payload["experimental_state_dict"], strict=True)
    return model.eval()


def run(raw, manifest, weights, target, steps, batch_size, seed=42):
    if not 1 <= steps <= 8 or not 2 <= batch_size <= 8:
        raise ValueError("Smoke test bounds are 1–8 steps and batch size 2–8")
    if not weights.is_file():
        raise ValueError("Local ImageNet pretrained weights are required")
    torch.set_num_threads(2)
    seed_epoch(seed)
    start = perf_counter()
    device = torch.device("cpu")
    dataset = ManifestImages(raw, manifest, "train")
    if {label for _, label in dataset.rows} != set(CLASS_TO_INDEX.values()):
        raise ValueError("The smoke input must cover all eight classes")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(seed), drop_last=True)
    if len(loader) < steps:
        raise ValueError("Training manifest does not have enough full batches")
    model = build_model(weights)
    optimizer, _ = configure_stage(model, "head")
    before = model.classifier[-1].weight.detach().clone()
    losses = [run_batches(model, [batch], device, optimizer)["loss"] for batch in islice(loader, steps)]
    delta = (model.classifier[-1].weight.detach() - before).abs().max().item()
    if delta <= 0:
        raise RuntimeError("The optimizer did not update the output weights")
    target.parent.mkdir(parents=True)
    atomic_save({
        "kind": EXPERIMENT, "architecture": ARCHITECTURE, "class_to_index": CLASS_TO_INDEX,
        "size": SIZE, "input_policy": INPUT_POLICY, "mean": list(MEAN), "std": list(STD),
        "experimental_state_dict": cpu_state(model),
    }, target)
    restored = load_experimental(target)
    sample = image_transform(training=False)(pad(decode_fitted(raw / dataset.rows[0][0]))).unsqueeze(0)
    with torch.inference_mode():
        tick = perf_counter()
        probabilities = restored(sample).softmax(dim=1)
        inference_ms = (perf_counter() - tick) * 1000
        expected = model.eval()(sample).softmax(dim=1)
    if (probabilities.shape != (1, len(CLASS_TO_INDEX)) or not probabilities.isfinite().all()
            or not torch.all((probabilities >= 0) & (probabilities <= 1))
            or not torch.allclose(probabilities.sum(dim=1), torch.ones(1))
            or not torch.allclose(probabilities, expected)):
        raise RuntimeError("Experimental checkpoint failed the probability round-trip")
    result = {
        "kind": EXPERIMENT, "device": str(device), "threads": torch.get_num_threads(), "workers": 0,
        "input_rows": len(dataset), "steps": steps, "batch_size": batch_size, "seed": seed,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "observed_batch_losses": losses, "max_head_weight_delta": delta,
        "elapsed_seconds": perf_counter() - start, "checkpoint_bytes": target.stat().st_size,
        "single_forward_inference_ms": inference_ms, "probability_roundtrip_verified": True,
        "class_to_index": CLASS_TO_INDEX, **resources(device, target.parent),
    }
    atomic_json(result, target.parent / "metrics.json")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experimental-training-only", action="store_true", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    try:
        target = checkpoint_path(BASE / "experimental-smoke", args.run_name)
        print(run(BASE / "raw", BASE / "a14-local/manifests/train.csv",
                  DEFAULT_WEIGHTS, target, args.steps, args.batch_size))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
