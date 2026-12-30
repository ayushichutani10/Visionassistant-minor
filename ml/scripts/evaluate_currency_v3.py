"""Comprehensive currency model selection, calibration, independent evaluation, and robustness suite.

Strictly separates:
- Model selection on `validation.csv` (446 samples)
- Temperature calibration on `calibration.csv` (175 samples)
- Independent test evaluation on `test_v2.csv` (432), `camera_holdout.csv` (153), and `test_combined.csv` (585)
- Unsupported/OOD stress evaluation on `stress_unsupported_2000.csv` (63 withdrawn INR 2000 notes)
- Multi-note stress evaluation (`stress_multinote.csv` + camera holdout multiple_notes slice)
- Controlled synthetic robustness stress suite (rotation 90/180/270, dark, glare, blur, occlusion, crop)
- Apple Silicon M4 MPS & CPU inference latency and memory benchmarking
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import sys
import subprocess
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
import torch
from torch import nn
from torchvision.models import efficientnet_b0, mobilenet_v3_large, mobilenet_v3_small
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
from ml.scripts.evaluate_currency_independent import (
    DEFAULT_THRESHOLDS,
    evaluate_predictions,
    expected_calibration_error,
    fit_temperature,
    write_evaluation_artifacts,
)

ARCH_BUILDERS = {
    "torchvision.mobilenet_v3_small": mobilenet_v3_small,
    "torchvision.mobilenet_v3_large": mobilenet_v3_large,
    "torchvision.efficientnet_b0": efficientnet_b0,
}


def load_currency_checkpoint(path: Path, device: str = "cpu") -> tuple[nn.Module, list[str], float, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    arch = payload.get("architecture", "torchvision.mobilenet_v3_small")
    if arch not in ARCH_BUILDERS:
        raise ValueError(f"Unsupported checkpoint architecture: {arch}")
    c2i = payload["class_to_index"]
    classes = [lbl for lbl, _ in sorted(c2i.items(), key=lambda kv: kv[1])]
    model = ARCH_BUILDERS[arch](weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(classes))
    model.load_state_dict(payload["model"], strict=True)
    model.eval().to(device)
    temperature = float(payload.get("temperature", 1.0))
    return model, classes, temperature, payload


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    return TF.normalize(TF.to_tensor(pad(img)), MEAN, STD)


def infer_images_logits(
    model: nn.Module,
    ckpt_classes: list[str],
    images: list[Image.Image],
    *,
    device: str = "cpu",
    batch_size: int = 32,
    tta_rotations: bool = False,
) -> np.ndarray:
    keep_idx = [ckpt_classes.index(c) for c in ACTIVE_CLASSES]
    angles = (0, 90, 180, 270) if tta_rotations else (0,)
    accum = np.zeros((len(images), len(ACTIVE_CLASSES)), dtype=np.float64)

    with torch.inference_mode():
        for angle in angles:
            tensors = []
            for img in images:
                view = img if angle == 0 else img.rotate(angle, expand=False, fillcolor=PADDING)
                tensors.append(_pil_to_tensor(view))
            out_batches = []
            for start in range(0, len(tensors), batch_size):
                batch = torch.stack(tensors[start : start + batch_size]).to(device)
                raw = model(batch).detach().cpu().numpy()
                out_batches.append(raw[:, keep_idx])
            accum += np.concatenate(out_batches, axis=0)
    return (accum / len(angles)).astype(np.float32)


def load_manifest_images(roots: dict[str, str], manifest_path: Path) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    root_paths = {k: Path(v) for k, v in roots.items()}
    with manifest_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    images = [decode_fitted(root_paths[r["root_id"]] / r["path"]) for r in rows]
    return rows, images


def probs_from_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    return torch.softmax(torch.as_tensor(logits / float(temperature), dtype=torch.float32), dim=1).numpy()


def evaluate_subset(rows: list[dict[str, Any]], probs: np.ndarray, mask: np.ndarray, *, threshold: float = 0.85, margin: float = 0.10) -> dict[str, Any]:
    n = int(mask.sum())
    if n == 0:
        return {"count": 0}
    sub_rows = [r for r, m in zip(rows, mask) if m]
    sub_probs = probs[mask]
    truth = np.asarray([ACTIVE_CLASS_TO_INDEX[r["label"]] for r in sub_rows], dtype=int)
    preds = sub_probs.argmax(axis=1)
    top1 = float((preds == truth).mean())
    sorted_p = np.sort(sub_probs, axis=1)
    top1_p = sorted_p[:, -1]
    top2_p = sorted_p[:, -2]
    accepted = (top1_p >= threshold) & ((top1_p - top2_p) >= margin)
    acc_n = int(accepted.sum())
    acc_correct = int((preds[accepted] == truth[accepted]).sum()) if acc_n else 0
    return {
        "count": n,
        "top1_accuracy": round(top1, 4),
        "coverage_at_thr": round(acc_n / n, 4),
        "accepted_count": acc_n,
        "accepted_accuracy": round(acc_correct / acc_n, 4) if acc_n else None,
        "abstained_count": n - acc_n,
    }


def eval_unsupported_2000(probs: np.ndarray, *, margin: float = 0.10, max_norm_entropy: float = 0.55) -> dict[str, Any]:
    bg_idx = ACTIVE_CLASS_TO_INDEX["background"]
    sorted_p = np.sort(probs, axis=1)
    top1_p = sorted_p[:, -1]
    top2_p = sorted_p[:, -2]
    preds = probs.argmax(axis=1)
    p_clamped = np.clip(probs, 1e-12, 1.0)
    norm_ent = -(p_clamped * np.log(p_clamped)).sum(axis=1) / np.log(probs.shape[1])
    sweep = {}
    for thr in DEFAULT_THRESHOLDS:
        # Matches backend/app/services/currency.py rejection_reason()
        abstained = (preds == bg_idx) | (top1_p < thr) | ((top1_p - top2_p) < margin) | (norm_ent > max_norm_entropy)
        false_accept_labels = Counter(ACTIVE_CLASSES[p] for p, a in zip(preds, abstained) if not a)
        sweep[f"{thr:.2f}"] = {
            "total": int(len(probs)),
            "safe_abstained": int(abstained.sum()),
            "safe_abstention_rate": round(float(abstained.mean()), 4),
            "false_accepted": int((~abstained).sum()),
            "false_accept_labels": dict(sorted(false_accept_labels.items())),
        }
    return sweep


def eval_runtime_policy(
    truth: np.ndarray,
    probs: np.ndarray,
    *,
    thresholds: tuple[float, ...] = (0.80, 0.85, 0.90, 0.95),
    margin: float = 0.10,
    max_norm_entropy: float = 0.55,
) -> dict[str, Any]:
    """Evaluate exact backend/app/services/currency.py rejection policy including entropy guard."""
    bg_idx = ACTIVE_CLASS_TO_INDEX["background"]
    sorted_p = np.sort(probs, axis=1)
    top1_p = sorted_p[:, -1]
    top2_p = sorted_p[:, -2]
    preds = probs.argmax(axis=1)
    p_clamped = np.clip(probs, 1e-12, 1.0)
    norm_ent = -(p_clamped * np.log(p_clamped)).sum(axis=1) / np.log(probs.shape[1])
    note_mask = truth != bg_idx
    bg_mask = truth == bg_idx
    out = {}
    for thr in thresholds:
        rejected = (top1_p < thr) | ((top1_p - top2_p) < margin) | (norm_ent > max_norm_entropy) | (preds == bg_idx)
        accepted = ~rejected
        note_acc_mask = note_mask & accepted
        bg_fa = int((bg_mask & accepted).sum())
        n_notes = int(note_mask.sum())
        n_acc = int(note_acc_mask.sum())
        n_correct = int((preds[note_acc_mask] == truth[note_acc_mask]).sum()) if n_acc else 0
        out[f"{thr:.2f}"] = {
            "banknote_total": n_notes,
            "banknote_accepted": n_acc,
            "banknote_coverage": round(n_acc / n_notes, 4) if n_notes else None,
            "accepted_accuracy": round(n_correct / n_acc, 4) if n_acc else None,
            "background_total": int(bg_mask.sum()),
            "background_false_accepts": bg_fa,
            "entropy_extra_rejections": int(
                ((norm_ent > max_norm_entropy) & (top1_p >= thr) & ((top1_p - top2_p) >= margin) & (preds != bg_idx)).sum()
            ),
        }
    return out


def apply_stress_transform(img: Image.Image, kind: str) -> Image.Image:
    base = pad(img)
    if kind == "rot_90":
        return base.rotate(90, expand=False, fillcolor=PADDING)
    if kind == "rot_180":
        return base.rotate(180, expand=False, fillcolor=PADDING)
    if kind == "rot_270":
        return base.rotate(270, expand=False, fillcolor=PADDING)
    if kind == "dark_045":
        return ImageEnhance.Brightness(base).enhance(0.45)
    if kind == "bright_165":
        return ImageEnhance.Brightness(base).enhance(1.65)
    if kind == "blur_25":
        return base.filter(ImageFilter.GaussianBlur(radius=2.5))
    if kind == "occluded_30":
        out = base.copy()
        draw = ImageDraw.Draw(out)
        # Cover a 30% block simulating fingers/fold
        draw.rectangle([20, 60, 145, 190], fill=(35, 35, 35))
        return out
    if kind == "cropped_60":
        w, h = base.size
        cw, ch = int(w * 0.62), int(h * 0.62)
        crop = base.crop((int(w * 0.15), int(h * 0.15), int(w * 0.15) + cw, int(h * 0.15) + ch))
        return crop.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    raise ValueError(kind)


def benchmark_latency(ckpt_path: Path, sample_paths: list[Path]) -> dict[str, Any]:
    """Measure standalone single-model latency & peak RSS in isolated subprocesses."""
    out = {}
    devices = ["mps", "cpu"] if torch.backends.mps.is_available() else ["cpu"]
    probe = (
        "import json, resource, sys, time\n"
        "from pathlib import Path\n"
        "import numpy as np, torch\n"
        "sys.path.insert(0, str(Path.cwd()))\n"
        "from backend.app.services.currency_model import decode_fitted, pad, MEAN, STD\n"
        "from ml.scripts.evaluate_currency_v3 import load_currency_checkpoint\n"
        "from torchvision.transforms import functional as TF\n"
        "ckpt, dev, paths_json = Path(sys.argv[1]), sys.argv[2], sys.argv[3]\n"
        "paths = [Path(p) for p in json.loads(paths_json)]\n"
        "t_load0 = time.perf_counter()\n"
        "model, _, temp, _ = load_currency_checkpoint(ckpt, dev)\n"
        "load_ms = (time.perf_counter() - t_load0) * 1000.0\n"
        "e2e_ms, fwd_ms = [], []\n"
        "with torch.inference_mode():\n"
        "    w = TF.normalize(TF.to_tensor(pad(decode_fitted(paths[0]))), MEAN, STD).unsqueeze(0).to(dev)\n"
        "    for _ in range(5): _ = model(w)\n"
        "    if dev == 'mps': torch.mps.synchronize()\n"
        "    for p in paths:\n"
        "        t0 = time.perf_counter()\n"
        "        t = TF.normalize(TF.to_tensor(pad(decode_fitted(p))), MEAN, STD).unsqueeze(0).to(dev)\n"
        "        tf = time.perf_counter()\n"
        "        logits = model(t)\n"
        "        _ = (logits / temp).softmax(dim=1).topk(2, dim=1)\n"
        "        if dev == 'mps': torch.mps.synchronize()\n"
        "        t1 = time.perf_counter()\n"
        "        e2e_ms.append((t1 - t0) * 1000.0)\n"
        "        fwd_ms.append((t1 - tf) * 1000.0)\n"
        "print(json.dumps({\n"
        "    'n_images': len(paths),\n"
        "    'model_load_ms': round(load_ms, 2),\n"
        "    'e2e_median_ms': round(float(np.median(e2e_ms)), 2),\n"
        "    'e2e_p95_ms': round(float(np.percentile(e2e_ms, 95)), 2),\n"
        "    'forward_median_ms': round(float(np.median(fwd_ms)), 2),\n"
        "    'checkpoint_mib': round(ckpt.stat().st_size / (1024 * 1024), 2),\n"
        "    'standalone_peak_rss_mib': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1),\n"
        "}))\n"
    )
    paths_json = json.dumps([str(p) for p in sample_paths])
    for dev in devices:
        proc = subprocess.run(
            [sys.executable, "-c", probe, str(ckpt_path.resolve()), dev, paths_json],
            cwd=str(PROJECT),
            check=True,
            capture_output=True,
            text=True,
        )
        out[dev] = json.loads(proc.stdout.strip().splitlines()[-1])
    return out


def _thr_row(eval_dict: dict[str, Any], thr: float = 0.85) -> dict[str, Any]:
    for row in eval_dict["threshold_sweep"]:
        if abs(float(row["threshold"]) - thr) < 1e-6:
            return row
    raise KeyError(f"Threshold {thr} not found")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate currency model candidates and calibrate winner.")
    parser.add_argument("--dataset-dir", type=Path, default=PROJECT / "ml/datasets/currency_c3_7class")
    parser.add_argument("--out-dir", type=Path, default=PROJECT / "ml/reports/currency_v3_eval")
    parser.add_argument("--export-checkpoint", type=Path, default=PROJECT / "ml/models/currency_selected_v3_calibrated.pth")
    parser.add_argument("--candidates", nargs="+", required=True, help="name=path pairs")
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    roots = json.loads((args.dataset_dir / "roots.json").read_text(encoding="utf-8"))
    manifests = args.dataset_dir / "manifests"

    val_rows, val_imgs = load_manifest_images(roots, manifests / "validation.csv")
    cal_rows, cal_imgs = load_manifest_images(roots, manifests / "calibration.csv")
    test_v2_rows, test_v2_imgs = load_manifest_images(roots, manifests / "test_v2.csv")
    cam_rows, cam_imgs = load_manifest_images(roots, manifests / "camera_holdout.csv")
    comb_rows, comb_imgs = load_manifest_images(roots, manifests / "test_combined.csv")
    ood2000_rows, ood2000_imgs = load_manifest_images(roots, manifests / "stress_unsupported_2000.csv")
    multi_rows, multi_imgs = load_manifest_images(roots, manifests / "stress_multinote.csv")

    val_truth = np.asarray([ACTIVE_CLASS_TO_INDEX[r["label"]] for r in val_rows], dtype=int)
    cal_truth = np.asarray([ACTIVE_CLASS_TO_INDEX[r["label"]] for r in cal_rows], dtype=int)
    v2_truth = np.asarray([ACTIVE_CLASS_TO_INDEX[r["label"]] for r in test_v2_rows], dtype=int)
    cam_truth = np.asarray([ACTIVE_CLASS_TO_INDEX[r["label"]] for r in cam_rows], dtype=int)
    comb_truth = np.asarray([ACTIVE_CLASS_TO_INDEX[r["label"]] for r in comb_rows], dtype=int)

    parsed_candidates: list[tuple[str, Path]] = []
    for item in args.candidates:
        name, raw_path = item.split("=", 1)
        parsed_candidates.append((name, Path(raw_path)))

    # 1. STRICT VALIDATION-ONLY MODEL SELECTION (never touch test sets during selection)
    val_selection: dict[str, Any] = {}
    best_name = None
    best_path = None
    best_val_score = -1.0
    loaded_meta: dict[str, dict[str, Any]] = {}

    for name, ckpt_path in parsed_candidates:
        model, ckpt_classes, temp, payload = load_currency_checkpoint(ckpt_path, device)
        val_logits = infer_images_logits(model, ckpt_classes, val_imgs, device=device)
        val_probs = probs_from_logits(val_logits, temp)
        val_eval = evaluate_predictions(val_truth, val_probs, classes=ACTIVE_CLASSES, thresholds=DEFAULT_THRESHOLDS, ambiguity_margin=0.10)
        bg_fa = _thr_row(val_eval, 0.85)["background_false_accepts"]
        resolved_ckpt = ckpt_path.resolve()
        entry = {
            "checkpoint": (
                str(resolved_ckpt.relative_to(PROJECT))
                if resolved_ckpt.is_relative_to(PROJECT)
                else f"external/{resolved_ckpt.name}"
            ),
            "architecture": payload.get("architecture", "torchvision.mobilenet_v3_small"),
            "size_mib": round(ckpt_path.stat().st_size / (1024 * 1024), 2),
            "val_top1": val_eval["top1_accuracy"],
            "val_top2": val_eval["top2_accuracy"],
            "val_macro_f1": val_eval["macro_f1"],
            "val_ece": val_eval["ece_10_equal_width"],
            "val_bg_false_accepts_085": bg_fa,
        }
        val_selection[name] = entry
        loaded_meta[name] = {"path": ckpt_path, "architecture": entry["architecture"]}
        # Check optional 4-orientation TTA strictly on validation as well
        tta_logits = infer_images_logits(model, ckpt_classes, val_imgs, device=device, tta_rotations=True)
        tta_probs = probs_from_logits(tta_logits, temp)
        tta_eval = evaluate_predictions(val_truth, tta_probs, classes=ACTIVE_CLASSES, thresholds=DEFAULT_THRESHOLDS, ambiguity_margin=0.10)
        entry["val_tta4_top1"] = tta_eval["top1_accuracy"]
        entry["val_tta4_macro_f1"] = tta_eval["macro_f1"]

        score = entry["val_macro_f1"] - 0.01 * bg_fa
        if score > best_val_score:
            best_val_score = score
            best_name = name
            best_path = ckpt_path

    assert best_name is not None and best_path is not None
    print(f"Selected winner strictly on validation.csv: {best_name} ({val_selection[best_name]})", flush=True)

    # 2. TEMPERATURE CALIBRATION STRICTLY ON calibration.csv (175 samples)
    win_model, win_classes, _, win_payload = load_currency_checkpoint(best_path, device)
    cal_logits = infer_images_logits(win_model, win_classes, cal_imgs, device=device)
    cal_fit = fit_temperature(cal_logits, cal_truth)
    fitted_t = float(cal_fit["temperature"])
    post_cal_probs = probs_from_logits(cal_logits, fitted_t)
    cal_eval = evaluate_predictions(cal_truth, post_cal_probs, classes=ACTIVE_CLASSES, thresholds=DEFAULT_THRESHOLDS, ambiguity_margin=0.10)

    # Export calibrated winner checkpoint
    args.export_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    export_payload = dict(win_payload)
    export_payload["temperature"] = float(fitted_t)
    export_payload["calibrated_utc"] = datetime.now(timezone.utc).isoformat()
    export_payload["calibration_split_size"] = len(cal_rows)
    torch.save(export_payload, args.export_checkpoint)
    export_sha = hashlib.sha256(args.export_checkpoint.read_bytes()).hexdigest()

    # 3. INDEPENDENT EVALUATION FOR ALL CANDIDATES (Winner uses fitted_t; prior baselines keep their own temperature)
    eval_table: dict[str, Any] = {}
    winner_test_probs: dict[str, np.ndarray] = {}

    for name, ckpt_path in parsed_candidates:
        is_winner = name == best_name
        use_path = args.export_checkpoint if is_winner else ckpt_path
        model, ckpt_classes, temp, payload = load_currency_checkpoint(use_path, device)

        v2_probs = probs_from_logits(infer_images_logits(model, ckpt_classes, test_v2_imgs, device=device), temp)
        cam_probs = probs_from_logits(infer_images_logits(model, ckpt_classes, cam_imgs, device=device), temp)
        comb_probs = probs_from_logits(infer_images_logits(model, ckpt_classes, comb_imgs, device=device), temp)
        ood_probs = probs_from_logits(infer_images_logits(model, ckpt_classes, ood2000_imgs, device=device), temp)

        v2_ev = evaluate_predictions(v2_truth, v2_probs, classes=ACTIVE_CLASSES, thresholds=DEFAULT_THRESHOLDS, ambiguity_margin=0.10)
        cam_ev = evaluate_predictions(cam_truth, cam_probs, classes=ACTIVE_CLASSES, thresholds=DEFAULT_THRESHOLDS, ambiguity_margin=0.10)
        comb_ev = evaluate_predictions(comb_truth, comb_probs, classes=ACTIVE_CLASSES, thresholds=DEFAULT_THRESHOLDS, ambiguity_margin=0.10)
        ood_ev = eval_unsupported_2000(ood_probs)

        eval_table[name] = {
            "architecture": payload.get("architecture", "torchvision.mobilenet_v3_small"),
            "temperature": round(temp, 4),
            "size_mib": round(use_path.stat().st_size / (1024 * 1024), 2),
            "test_v2": v2_ev,
            "camera_holdout": cam_ev,
            "test_combined": comb_ev,
            "stress_unsupported_2000": ood_ev,
        }

        if is_winner:
            winner_test_probs = {
                "test_v2": v2_probs,
                "camera_holdout": cam_probs,
                "test_combined": comb_probs,
                "ood2000": ood_probs,
            }
            # Write detailed CSV artifacts (confusion matrix, per-class, thresholds) for winner
            for split_label, ev_report in [
                ("test_v2", v2_ev),
                ("camera_holdout", cam_ev),
                ("test_combined", comb_ev),
            ]:
                write_evaluation_artifacts(ev_report, args.out_dir / split_label / f"selected_{name}")

    # 4. DETAILED QUALITY, SIDE (FRONT/BACK), AND SERIES (OLD/MODERN) SLICES ON camera_holdout
    cam_probs_win = winner_test_probs["camera_holdout"]
    def _has_flag(row: dict[str, Any], flag: str) -> bool:
        return flag in str(row.get("quality_flags", "")).split("|") or str(row.get(flag, "")).lower() == "true"

    slices: dict[str, Any] = {}
    slice_masks = {
        "clean": np.array([r.get("quality_tier") in {"clean", "tier_clean"} for r in cam_rows]),
        "useful_variation": np.array([r.get("quality_tier") in {"useful_variation", "tier_useful_variation"} for r in cam_rows]),
        "challenging": np.array([r.get("quality_tier") in {"challenging", "tier_challenging"} for r in cam_rows]),
        "folded": np.array([_has_flag(r, "folded") for r in cam_rows]),
        "cropped": np.array([_has_flag(r, "cropped") for r in cam_rows]),
        "heavy_occlusion": np.array([_has_flag(r, "heavy_occlusion") or _has_flag(r, "occluded") for r in cam_rows]),
        "blur": np.array([_has_flag(r, "blur") or _has_flag(r, "blurry") for r in cam_rows]),
        "poor_lighting": np.array([_has_flag(r, "poor_lighting") or _has_flag(r, "low_light") for r in cam_rows]),
        "multiple_notes": np.array([_has_flag(r, "multiple_notes") for r in cam_rows]),
        "side_front": np.array([r.get("side") == "front" for r in cam_rows]),
        "side_back": np.array([r.get("side") == "back" for r in cam_rows]),
        "series_modern": np.array([r.get("series") == "modern" for r in cam_rows]),
        "series_old": np.array([r.get("series") == "old" for r in cam_rows]),
    }
    for sname, mask in slice_masks.items():
        slices[sname] = evaluate_subset(cam_rows, cam_probs_win, mask, threshold=0.85)

    runtime_policy_sweep = {
        "test_v2": eval_runtime_policy(v2_truth, winner_test_probs["test_v2"]),
        "camera_holdout": eval_runtime_policy(cam_truth, winner_test_probs["camera_holdout"]),
        "test_combined": eval_runtime_policy(comb_truth, winner_test_probs["test_combined"]),
    }

    # Multi-note Session 1 stress split
    win_model_cal, win_classes_cal, win_temp_cal, _ = load_currency_checkpoint(args.export_checkpoint, device)
    multi_probs = probs_from_logits(infer_images_logits(win_model_cal, win_classes_cal, multi_imgs, device=device), win_temp_cal)
    multi_sorted = np.sort(multi_probs, axis=1)
    multi_abstained = (multi_sorted[:, -1] < 0.85) | ((multi_sorted[:, -1] - multi_sorted[:, -2]) < 0.10)
    stress_multinote = {
        "session1_count": len(multi_rows),
        "abstained_at_085": int(multi_abstained.sum()),
        "camera_holdout_multinote": slices["multiple_notes"],
    }

    # 5. CONTROLLED SYNTHETIC ROBUSTNESS STRESS SUITE ON test_v2 (432 independent images)
    stress_kinds = ("rot_90", "rot_180", "rot_270", "dark_045", "bright_165", "blur_25", "occluded_30", "cropped_60")
    robustness_suite: dict[str, Any] = {}
    for kind in stress_kinds:
        stressed_imgs = [apply_stress_transform(im, kind) for im in test_v2_imgs]
        s_probs = probs_from_logits(infer_images_logits(win_model_cal, win_classes_cal, stressed_imgs, device=device), win_temp_cal)
        s_ev = evaluate_predictions(v2_truth, s_probs, classes=ACTIVE_CLASSES, thresholds=DEFAULT_THRESHOLDS, ambiguity_margin=0.10)
        s85 = _thr_row(s_ev, 0.85)
        robustness_suite[kind] = {
            "top1_accuracy": s_ev["top1_accuracy"],
            "macro_f1": s_ev["macro_f1"],
            "coverage_at_085": s85["banknote_coverage"],
            "accepted_acc_at_085": s85["accepted_accuracy"],
            "bg_false_accepts_at_085": s85["background_false_accepts"],
        }

    # 6. APPLE SILICON M4 LATENCY & MEMORY BENCHMARK (50 real camera holdout images)
    root_paths = {k: Path(v) for k, v in roots.items()}
    bench_paths = [root_paths[r["root_id"]] / r["path"] for r in cam_rows[:50]]
    latency = benchmark_latency(args.export_checkpoint, bench_paths)

    resolved_export = args.export_checkpoint.resolve()
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "selected_candidate": best_name,
        "exported_checkpoint": str(resolved_export.relative_to(PROJECT)) if resolved_export.is_relative_to(PROJECT) else str(resolved_export),
        "exported_checkpoint_sha256": export_sha,
        "exported_checkpoint_bytes": args.export_checkpoint.stat().st_size,
        "validation_model_selection": val_selection,
        "calibration_split": {
            "count": len(cal_rows),
            "fitted_temperature": round(fitted_t, 4),
            "nll_before": cal_fit["nll_before"],
            "nll_after": cal_fit["nll_after"],
            "pre_ece": cal_fit["ece_before"],
            "post_ece": cal_fit["ece_after"],
            "top1_accuracy": cal_eval["top1_accuracy"],
            "macro_f1": cal_eval["macro_f1"],
        },
        "independent_comparison": eval_table,
        "camera_holdout_slices": slices,
        "runtime_policy_sweep": runtime_policy_sweep,
        "stress_multinote": stress_multinote,
        "controlled_robustness_suite_test_v2": robustness_suite,
        "latency_and_memory": latency,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "v3_full_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "selected": best_name,
        "val_selection": val_selection,
        "calibration": report["calibration_split"],
        "summary": {
            n: {
                "test_v2_top1": d["test_v2"]["top1_accuracy"],
                "test_v2_f1": d["test_v2"]["macro_f1"],
                "test_v2_bg_fa_085": _thr_row(d["test_v2"], 0.85)["background_false_accepts"],
                "test_v2_acc_at_085": _thr_row(d["test_v2"], 0.85)["accepted_accuracy"],
                "cam_top1": d["camera_holdout"]["top1_accuracy"],
                "cam_f1": d["camera_holdout"]["macro_f1"],
                "cam_acc_at_085": _thr_row(d["camera_holdout"], 0.85)["accepted_accuracy"],
                "comb_top1": d["test_combined"]["top1_accuracy"],
                "comb_f1": d["test_combined"]["macro_f1"],
                "ood2000_abstain_085": d["stress_unsupported_2000"]["0.85"]["safe_abstention_rate"],
                "ood2000_abstain_090": d["stress_unsupported_2000"]["0.90"]["safe_abstention_rate"],
            }
            for n, d in eval_table.items()
        },
        "slices": slices,
        "runtime_policy_sweep": runtime_policy_sweep,
        "robustness": robustness_suite,
        "latency": latency,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
