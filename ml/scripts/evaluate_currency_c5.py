"""Phase C5: Independent evaluation, calibration, slice analysis, stress testing, and latency benchmarking.

Evaluates 7-class Phase C4 models and compares fairly against legacy 8-class baselines on:
- validation.csv (for model selection only)
- calibration.csv (strictly for post-hoc temperature scaling)
- test_v2.csv (432 frozen independent test images across all 7 classes)
- camera_holdout.csv (153 frozen self-captured camera images + clean/folded/cropped/occluded/low-light/blurry slices)
- test_combined.csv (585 combined independent test images)
- stress_unsupported_2000.csv (63 excluded INR 2000 notes for safe abstention evaluation)
- stress_multinote + background safety checks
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
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small
from torchvision.transforms import functional as TF

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from backend.app.services.currency_model import MEAN, STD, decode_fitted, pad
from ml.scripts.evaluate_currency_independent import (
    ACTIVE_CLASSES_7,
    DEFAULT_THRESHOLDS,
    evaluate_predictions,
    expected_calibration_error,
    fit_temperature,
    write_evaluation_artifacts,
)

CLASS_TO_INDEX_7 = {c: i for i, c in enumerate(ACTIVE_CLASSES_7)}


def load_any_currency_checkpoint(path: Path, device: str = "cpu") -> tuple[nn.Module, list[str], float, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    c2i = payload["class_to_index"]
    classes = [lbl for lbl, _ in sorted(c2i.items(), key=lambda kv: kv[1])]
    model = mobilenet_v3_small(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(classes))
    model.load_state_dict(payload["model"], strict=True)
    model.eval().to(device)
    temperature = float(payload.get("temperature", 1.0))
    return model, classes, temperature, payload


def infer_manifest_logits(
    model: nn.Module,
    ckpt_classes: list[str],
    roots: dict[str, str],
    manifest_path: Path,
    *,
    device: str = "cpu",
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Run deterministic inference on a manifest and return rows, 7-class logits, and mean luminance."""
    root_paths = {k: Path(v) for k, v in roots.items()}
    keep_idx = [ckpt_classes.index(c) for c in ACTIVE_CLASSES_7]

    with manifest_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Empty manifest: {manifest_path}")

    logits_list: list[np.ndarray] = []
    luminances: list[float] = []
    with torch.inference_mode():
        for row in rows:
            img_path = root_paths[row["root_id"]] / row["path"]
            fitted = decode_fitted(img_path)
            luminances.append(float(np.asarray(fitted.convert("L"), dtype=np.float32).mean()))
            tensor = TF.normalize(TF.to_tensor(pad(fitted)), MEAN, STD).unsqueeze(0).to(device)
            raw = model(tensor).squeeze(0).detach().cpu().numpy()
            logits_list.append(raw[keep_idx])

    return rows, np.stack(logits_list, axis=0), np.asarray(luminances, dtype=np.float32)


def probs_from_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = torch.as_tensor(logits / float(temperature), dtype=torch.float32)
    return torch.softmax(t, dim=1).numpy()


def evaluate_rows_probs(
    rows: list[dict[str, Any]],
    probs: np.ndarray,
    *,
    ambiguity_margin: float = 0.10,
) -> dict[str, Any]:
    truth = np.asarray([CLASS_TO_INDEX_7[r["label"]] for r in rows], dtype=int)
    return evaluate_predictions(
        truth, probs, classes=ACTIVE_CLASSES_7, thresholds=DEFAULT_THRESHOLDS, ambiguity_margin=ambiguity_margin
    )


def evaluate_slice_subset(
    rows: list[dict[str, Any]],
    probs: np.ndarray,
    mask: np.ndarray,
    *,
    threshold: float,
    ambiguity_margin: float = 0.10,
) -> dict[str, Any]:
    n = int(mask.sum())
    if n == 0:
        return {"samples": 0}
    sub_rows = [r for r, m in zip(rows, mask.tolist()) if m]
    sub_probs = probs[mask]
    truth = np.asarray([CLASS_TO_INDEX_7[r["label"]] for r in sub_rows], dtype=int)
    order = np.argsort(-sub_probs, axis=1)
    preds = order[:, 0]
    top1 = sub_probs[np.arange(n), preds]
    runner = sub_probs[np.arange(n), order[:, 1]]
    margins = top1 - runner
    correct = preds == truth
    bg_idx = CLASS_TO_INDEX_7["background"]

    recognized = (top1 >= threshold) & (margins >= ambiguity_margin) & (preds != bg_idx)
    acc_total = int(recognized.sum())
    acc_correct = int((recognized & correct).sum())
    return {
        "samples": n,
        "top1_accuracy": round(float(correct.mean()), 4),
        "coverage_at_thr": round(float(recognized.mean()), 4),
        "accepted_count": acc_total,
        "accepted_accuracy": round(acc_correct / acc_total, 4) if acc_total else None,
        "abstained_count": n - acc_total,
        "mean_confidence": round(float(top1.mean()), 4),
    }


def evaluate_rejection_stress(
    rows: list[dict[str, Any]],
    probs: np.ndarray,
    *,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    ambiguity_margin: float = 0.10,
) -> dict[str, Any]:
    """Evaluate safe abstention on unsupported (INR 2000) or multi-note stress inputs."""
    n = len(rows)
    bg_idx = CLASS_TO_INDEX_7["background"]
    order = np.argsort(-probs, axis=1)
    preds = order[:, 0]
    top1 = probs[np.arange(n), preds]
    runner = probs[np.arange(n), order[:, 1]]
    margins = top1 - runner
    pred_counts = Counter(ACTIVE_CLASSES_7[p] for p in preds.tolist())

    sweep = []
    for thr in thresholds:
        low_conf = top1 < thr
        ambig = (~low_conf) & (margins < ambiguity_margin)
        pred_bg = preds == bg_idx
        abstained = low_conf | ambig | pred_bg
        false_accepts = int((~abstained).sum())
        sweep.append({
            "threshold": float(thr),
            "total": n,
            "safely_abstained": int(abstained.sum()),
            "safe_abstention_rate": round(float(abstained.mean()), 4),
            "false_accepts": false_accepts,
            "false_acceptance_rate": round(false_accepts / n, 4),
            "low_confidence": int(low_conf.sum()),
            "ambiguous": int(ambig.sum()),
            "predicted_background": int(pred_bg.sum()),
        })
    return {
        "samples": n,
        "mean_top1_confidence": round(float(top1.mean()), 4),
        "predicted_class_distribution": dict(sorted(pred_counts.items())),
        "threshold_sweep": sweep,
    }


def benchmark_latency(
    checkpoint_path: Path,
    roots: dict[str, str],
    sample_rows: list[dict[str, Any]],
    *,
    device: str = "cpu",
    n_runs: int = 50,
) -> dict[str, Any]:
    if device == "mps" and not torch.backends.mps.is_available():
        return {"device": "mps", "available": False}

    root_paths = {k: Path(v) for k, v in roots.items()}
    model, _, temperature, _ = load_any_currency_checkpoint(checkpoint_path, device=device)
    chosen = sample_rows[: min(n_runs, len(sample_rows))]

    # Warmup (3 images)
    with torch.inference_mode():
        for row in chosen[:3]:
            fitted = decode_fitted(root_paths[row["root_id"]] / row["path"])
            tensor = TF.normalize(TF.to_tensor(pad(fitted)), MEAN, STD).unsqueeze(0).to(device)
            _ = model(tensor)
            if device == "mps":
                torch.mps.synchronize()

    end_to_end_ms: list[float] = []
    forward_only_ms: list[float] = []
    with torch.inference_mode():
        for row in chosen:
            t0 = time.perf_counter()
            fitted = decode_fitted(root_paths[row["root_id"]] / row["path"])
            tensor = TF.normalize(TF.to_tensor(pad(fitted)), MEAN, STD).unsqueeze(0).to(device)
            t1 = time.perf_counter()
            logits = model(tensor)
            _ = torch.softmax(logits / temperature, dim=1).topk(2, dim=1)
            if device == "mps":
                torch.mps.synchronize()
            t2 = time.perf_counter()
            end_to_end_ms.append((t2 - t0) * 1000.0)
            forward_only_ms.append((t2 - t1) * 1000.0)

    e2e = np.asarray(end_to_end_ms)
    fwd = np.asarray(forward_only_ms)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mib = round(rss / ((1024 ** 2) if sys.platform == "darwin" else 1024), 1)
    return {
        "device": device,
        "samples": len(chosen),
        "end_to_end_ms": {
            "mean": round(float(e2e.mean()), 2),
            "median": round(float(np.median(e2e)), 2),
            "p95": round(float(np.percentile(e2e, 95)), 2),
        },
        "forward_only_ms": {
            "mean": round(float(fwd.mean()), 2),
            "median": round(float(np.median(fwd)), 2),
            "p95": round(float(np.percentile(fwd, 95)), 2),
        },
        "process_peak_rss_mib": peak_rss_mib,
    }


def export_calibrated_checkpoint(
    src_checkpoint: Path,
    dst_checkpoint: Path,
    *,
    temperature: float,
    calibration_report: dict[str, Any],
    recommended_threshold: float,
) -> dict[str, Any]:
    payload = torch.load(src_checkpoint, map_location="cpu", weights_only=True)
    payload["temperature"] = float(temperature)
    payload["calibration"] = {
        **calibration_report,
        "recommended_confidence_threshold": float(recommended_threshold),
        "calibrated_utc": datetime.now(tz=timezone.utc).isoformat(),
    }
    dst_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_checkpoint.with_suffix(".tmp.pth")
    torch.save(payload, tmp)
    tmp.replace(dst_checkpoint)
    return {
        "path": str(dst_checkpoint),
        "bytes": dst_checkpoint.stat().st_size,
        "mib": round(dst_checkpoint.stat().st_size / (1024 ** 2), 2),
        "sha256": hashlib.sha256(dst_checkpoint.read_bytes()).hexdigest(),
        "temperature": float(temperature),
    }


def run_full_c5_evaluation(
    *,
    dataset_dir: Path,
    candidate_checkpoints: dict[str, Path],
    baseline_checkpoint: Path,
    selected_out_checkpoint: Path,
    output_dir: Path,
    operating_threshold: float = 0.85,
    ambiguity_margin: float = 0.10,
) -> dict[str, Any]:
    roots = json.loads((dataset_dir / "roots.json").read_text(encoding="utf-8"))
    manifests_dir = dataset_dir / "manifests"
    output_dir.mkdir(parents=True, exist_ok=True)

    # STEP 1: Model selection strictly on validation.csv (NEVER touches test or calibration!)
    val_comparison: dict[str, Any] = {}
    all_models = {"baseline_v2_a_full": baseline_checkpoint, **candidate_checkpoints}
    for name, ckpt in all_models.items():
        model, ckpt_classes, temp, _ = load_any_currency_checkpoint(ckpt, device="cpu")
        rows, logits, lum = infer_manifest_logits(model, ckpt_classes, roots, manifests_dir / "validation.csv")
        probs = probs_from_logits(logits, temp)
        rep = evaluate_rows_probs(rows, probs, ambiguity_margin=ambiguity_margin)
        dark_thr = float(np.percentile(lum, 25))
        dark_slice = evaluate_slice_subset(rows, probs, lum <= dark_thr, threshold=operating_threshold)
        thr_row = next(r for r in rep["threshold_sweep"] if abs(r["threshold"] - operating_threshold) < 1e-6)
        val_comparison[name] = {
            "checkpoint": str(ckpt),
            "checkpoint_bytes": ckpt.stat().st_size,
            "top1_accuracy": rep["top1_accuracy"],
            "top2_accuracy": rep["top2_accuracy"],
            "macro_f1": rep["macro_f1"],
            "weighted_f1": rep["weighted_f1"],
            "ece": rep["ece_10_equal_width"],
            "darkest_quarter_accuracy": dark_slice["top1_accuracy"],
            "bg_false_accepts_at_thr": thr_row["background_false_accepts"],
            "accepted_accuracy_at_thr": thr_row["accepted_accuracy"],
            "banknote_coverage_at_thr": thr_row["banknote_coverage"],
            "per_class_recall": {c["class"]: c["recall"] for c in rep["per_class"]},
        }

    # Select best C4 candidate strictly by validation macro_f1 (breaking ties by lower bg_false_accepts & lower ECE)
    best_name = max(
        candidate_checkpoints.keys(),
        key=lambda n: (
            val_comparison[n]["macro_f1"],
            -val_comparison[n]["bg_false_accepts_at_thr"],
            -val_comparison[n]["ece"],
        ),
    )
    best_ckpt = candidate_checkpoints[best_name]

    # STEP 2: Fit post-hoc temperature scaling strictly on calibration.csv (175 balanced images)
    sel_model, sel_classes, _, _ = load_any_currency_checkpoint(best_ckpt, device="cpu")
    cal_rows, cal_logits, _ = infer_manifest_logits(sel_model, sel_classes, roots, manifests_dir / "calibration.csv")
    cal_truth = np.asarray([CLASS_TO_INDEX_7[r["label"]] for r in cal_rows], dtype=int)
    cal_fit = fit_temperature(cal_logits, cal_truth)
    best_temp = cal_fit["temperature"]

    # Pick recommended operating threshold strictly on calibration.csv (0% bg false accept, max accepted accuracy)
    cal_probs = probs_from_logits(cal_logits, best_temp)
    cal_eval = evaluate_rows_probs(cal_rows, cal_probs, ambiguity_margin=ambiguity_margin)
    safe_thrs = [
        r for r in cal_eval["threshold_sweep"]
        if (r["background_false_acceptance_rate"] or 0.0) <= 0.02 and (r["accepted_accuracy"] or 0.0) >= 0.90
    ]
    recommended_thr = safe_thrs[0]["threshold"] if safe_thrs else 0.90

    exported_ckpt_info = export_calibrated_checkpoint(
        best_ckpt,
        selected_out_checkpoint,
        temperature=best_temp,
        calibration_report=cal_fit,
        recommended_threshold=recommended_thr,
    )

    # STEP 3: Independent evaluation on frozen test manifests (selected calibrated model vs baseline)
    base_model, base_classes, base_temp, _ = load_any_currency_checkpoint(baseline_checkpoint, device="cpu")
    sel_cal_model, sel_cal_classes, sel_cal_temp, _ = load_any_currency_checkpoint(selected_out_checkpoint, device="cpu")

    def _eval_both(manifest_name: str, out_subdir: str) -> dict[str, Any]:
        m_path = manifests_dir / manifest_name
        rows_b, logits_b, lum_b = infer_manifest_logits(base_model, base_classes, roots, m_path)
        rows_s, logits_s, lum_s = infer_manifest_logits(sel_cal_model, sel_cal_classes, roots, m_path)
        probs_b = probs_from_logits(logits_b, base_temp)
        probs_s_uncal = probs_from_logits(logits_s, 1.0)
        probs_s = probs_from_logits(logits_s, sel_cal_temp)

        rep_b = evaluate_rows_probs(rows_b, probs_b, ambiguity_margin=ambiguity_margin)
        rep_s_uncal = evaluate_rows_probs(rows_s, probs_s_uncal, ambiguity_margin=ambiguity_margin)
        rep_s = evaluate_rows_probs(rows_s, probs_s, ambiguity_margin=ambiguity_margin)

        write_evaluation_artifacts(rep_b, output_dir / out_subdir / "baseline_v2_a_full")
        write_evaluation_artifacts(rep_s, output_dir / out_subdir / f"selected_{best_name}_calibrated")

        dark_thr = float(np.percentile(lum_s, 25))
        return {
            "baseline_v2_a_full": rep_b,
            "selected_uncalibrated_ece": rep_s_uncal["ece_10_equal_width"],
            "selected_calibrated": rep_s,
            "darkest_quarter_baseline": evaluate_slice_subset(rows_b, probs_b, lum_b <= dark_thr, threshold=recommended_thr),
            "darkest_quarter_selected": evaluate_slice_subset(rows_s, probs_s, lum_s <= dark_thr, threshold=recommended_thr),
            "rows": rows_s,
            "probs_baseline": probs_b,
            "probs_selected": probs_s,
            "luminance": lum_s,
        }

    eval_test_v2 = _eval_both("test_v2.csv", "test_v2")
    eval_holdout = _eval_both("camera_holdout.csv", "camera_holdout")
    eval_combined = _eval_both("test_combined.csv", "test_combined")

    # STEP 4: Detailed camera_holdout quality slice evaluation
    h_rows = eval_holdout["rows"]
    h_probs_b = eval_holdout["probs_baseline"]
    h_probs_s = eval_holdout["probs_selected"]
    h_lum = eval_holdout["luminance"]
    h_dark_thr = float(np.percentile(h_lum, 25))

    slice_defs = {
        "all_camera_holdout": np.ones(len(h_rows), dtype=bool),
        "clean": np.asarray([r["quality_tier"] == "clean" for r in h_rows]),
        "useful_variation": np.asarray([r["quality_tier"] == "useful_variation" for r in h_rows]),
        "challenging": np.asarray([r["quality_tier"] == "challenging" for r in h_rows]),
        "folded": np.asarray(["folded" in r["quality_flags"] for r in h_rows]),
        "cropped": np.asarray(["cropped" in r["quality_flags"] for r in h_rows]),
        "heavy_occlusion": np.asarray(
            [r["image_quality"] == "heavy_occlusion" or "heavy_occlusion" in r["quality_flags"] for r in h_rows]
        ),
        "blurry": np.asarray(
            [r["image_quality"] == "excessive_blur" or "blur" in r["quality_flags"] for r in h_rows]
        ),
        "poor_lighting_flagged": np.asarray(
            [r["image_quality"] == "poor_lighting" or "poor_lighting" in r["quality_flags"] for r in h_rows]
        ),
        "darkest_quarter": h_lum <= h_dark_thr,
        "multiple_notes_flagged": np.asarray(
            [r["image_quality"] == "multiple_notes" or "multiple_notes" in r["quality_flags"] for r in h_rows]
        ),
        "single_note_clean_or_useful": np.asarray(
            [r["quality_tier"] in {"clean", "useful_variation"} and "multiple_notes" not in r["quality_flags"] for r in h_rows]
        ),
    }
    holdout_slices = {
        sname: {
            "baseline_v2_a_full": evaluate_slice_subset(h_rows, h_probs_b, mask, threshold=recommended_thr),
            "selected_calibrated": evaluate_slice_subset(h_rows, h_probs_s, mask, threshold=recommended_thr),
        }
        for sname, mask in slice_defs.items()
    }

    # STEP 5: Stress tests — Unsupported INR 2000 (63 images) & Multi-note (Session 1 + holdout multi-note)
    r2000_b, l2000_b, _ = infer_manifest_logits(base_model, base_classes, roots, manifests_dir / "stress_unsupported_2000.csv")
    r2000_s, l2000_s, _ = infer_manifest_logits(sel_cal_model, sel_cal_classes, roots, manifests_dir / "stress_unsupported_2000.csv")
    stress_2000 = {
        "baseline_v2_a_full_7class_proj": evaluate_rejection_stress(r2000_b, probs_from_logits(l2000_b, base_temp)),
        "selected_calibrated": evaluate_rejection_stress(r2000_s, probs_from_logits(l2000_s, sel_cal_temp)),
    }

    rmn_s, lmn_s, _ = infer_manifest_logits(sel_cal_model, sel_cal_classes, roots, manifests_dir / "stress_multinote.csv")
    stress_multinote = evaluate_rejection_stress(rmn_s, probs_from_logits(lmn_s, sel_cal_temp))

    # STEP 6: Latency & memory benchmarks (CPU + MPS on real holdout images)
    latency = {
        "cpu": benchmark_latency(selected_out_checkpoint, roots, h_rows, device="cpu", n_runs=50),
        "mps": benchmark_latency(selected_out_checkpoint, roots, h_rows, device="mps", n_runs=50),
    }

    def _strip_large(res: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in res.items() if k not in {"rows", "probs_baseline", "probs_selected", "luminance"}}

    full_report = {
        "generated_utc": datetime.now(tz=timezone.utc).isoformat(),
        "selected_candidate": best_name,
        "exported_checkpoint": exported_ckpt_info,
        "recommended_confidence_threshold": recommended_thr,
        "ambiguity_margin": ambiguity_margin,
        "validation_model_selection": val_comparison,
        "calibration_split": {
            "fit": cal_fit,
            "evaluation_calibrated": cal_eval,
        },
        "test_v2": _strip_large(eval_test_v2),
        "camera_holdout": _strip_large(eval_holdout),
        "camera_holdout_slices": holdout_slices,
        "test_combined": _strip_large(eval_combined),
        "stress_unsupported_2000": stress_2000,
        "stress_multinote_session1": stress_multinote,
        "latency_and_memory": latency,
    }
    (output_dir / "c5_full_evaluation.json").write_text(
        json.dumps(full_report, indent=2) + "\n", encoding="utf-8"
    )
    return full_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", action="append", required=True, help="name=path pairs")
    parser.add_argument("--selected-out", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    candidates: dict[str, Path] = {}
    for spec in args.candidate:
        name, path_str = spec.split("=", 1)
        candidates[name] = Path(path_str)

    report = run_full_c5_evaluation(
        dataset_dir=args.dataset_dir,
        candidate_checkpoints=candidates,
        baseline_checkpoint=args.baseline,
        selected_out_checkpoint=args.selected_out,
        output_dir=args.output_dir,
    )
    compact = {
        "selected_candidate": report["selected_candidate"],
        "exported_checkpoint": report["exported_checkpoint"],
        "recommended_confidence_threshold": report["recommended_confidence_threshold"],
        "validation_model_selection": report["validation_model_selection"],
        "calibration_fit": report["calibration_split"]["fit"],
        "test_v2_selected": {
            k: report["test_v2"]["selected_calibrated"][k]
            for k in ("samples", "top1_accuracy", "top2_accuracy", "macro_f1", "ece_10_equal_width")
        },
        "test_v2_baseline": {
            k: report["test_v2"]["baseline_v2_a_full"][k]
            for k in ("samples", "top1_accuracy", "top2_accuracy", "macro_f1", "ece_10_equal_width")
        },
        "camera_holdout_selected": {
            k: report["camera_holdout"]["selected_calibrated"][k]
            for k in ("samples", "top1_accuracy", "top2_accuracy", "macro_f1", "ece_10_equal_width")
        },
        "camera_holdout_baseline": {
            k: report["camera_holdout"]["baseline_v2_a_full"][k]
            for k in ("samples", "top1_accuracy", "top2_accuracy", "macro_f1", "ece_10_equal_width")
        },
        "latency_and_memory": report["latency_and_memory"],
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
