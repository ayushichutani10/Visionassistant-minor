"""Independent camera evaluation, metrics reporting, and post-hoc temperature scaling.

Supports both the proposed 7-class active scope (10, 20, 50, 100, 200, 500, background —
excluding withdrawn INR 2000) and legacy 8-class checkpoints without mutating runtime contracts.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from backend.app.services.currency_model import CurrencyClassifier, decode_fitted, pad

DEFAULT_THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95)
ACTIVE_CLASSES_7 = ("10", "20", "50", "100", "200", "500", "background")


def _safe_ratio(num: float, den: float) -> float | None:
    return float(num / den) if den else None


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, *, bins: int = 10) -> float:
    if len(confidence) == 0:
        return 0.0
    ece = 0.0
    indices = np.minimum((confidence * bins).astype(int), bins - 1)
    n = float(len(confidence))
    for b in range(bins):
        mask = indices == b
        if mask.any():
            ece += (mask.sum() / n) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    return float(ece)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Fit scalar post-hoc temperature T > 0 strictly on a calibration split via NLL minimization."""
    logits_t = torch.as_tensor(logits, dtype=torch.float32)
    labels_t = torch.as_tensor(labels, dtype=torch.long)
    if logits_t.ndim != 2 or len(logits_t) == 0:
        raise ValueError("Calibration logits must be a non-empty 2D array")

    # Deterministic log-space grid search + fine golden refinement (stable on small CPU datasets)
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        probs_before = torch.softmax(logits_t, dim=1).numpy()
        conf_before = probs_before.max(axis=1)
        preds_before = probs_before.argmax(axis=1)
        nll_before = float(criterion(logits_t, labels_t).item())
        ece_before = expected_calibration_error(conf_before, preds_before == labels)

        grid = np.geomspace(0.25, 5.0, num=96)
        best_t = 1.0
        best_nll = nll_before
        for t in grid:
            loss = float(criterion(logits_t / float(t), labels_t).item())
            if loss < best_nll:
                best_nll = loss
                best_t = float(t)

        # Fine local search around best_t
        fine = np.linspace(max(0.1, best_t * 0.8), min(8.0, best_t * 1.25), num=81)
        for t in fine:
            loss = float(criterion(logits_t / float(t), labels_t).item())
            if loss < best_nll:
                best_nll = loss
                best_t = float(t)

        probs_after = torch.softmax(logits_t / best_t, dim=1).numpy()
        conf_after = probs_after.max(axis=1)
        preds_after = probs_after.argmax(axis=1)
        ece_after = expected_calibration_error(conf_after, preds_after == labels)

    return {
        "temperature": round(best_t, 4),
        "nll_before": round(nll_before, 5),
        "nll_after": round(best_nll, 5),
        "ece_before": round(ece_before, 5),
        "ece_after": round(ece_after, 5),
        "calibration_samples": int(len(labels)),
    }


def evaluate_predictions(
    truth: np.ndarray,
    probs: np.ndarray,
    classes: Sequence[str] = ACTIVE_CLASSES_7,
    *,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    ambiguity_margin: float = 0.10,
) -> dict[str, Any]:
    """Compute per-denomination precision/recall/F1, macro F1, confusion matrix, and rejection sweeps."""
    n_classes = len(classes)
    if probs.shape != (len(truth), n_classes):
        raise ValueError(f"Expected probs shape {(len(truth), n_classes)}, got {probs.shape}")
    if len(truth) == 0:
        raise ValueError("Evaluation set is empty")

    bg_idx = classes.index("background") if "background" in classes else None
    order = np.argsort(-probs, axis=1)
    preds = order[:, 0]
    top2 = order[:, : min(2, n_classes)]
    top1_conf = probs[np.arange(len(truth)), preds]
    runner_up_conf = probs[np.arange(len(truth)), order[:, 1]] if n_classes >= 2 else np.zeros_like(top1_conf)
    margins = top1_conf - runner_up_conf
    correct = truth == preds

    matrix = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(truth.tolist(), preds.tolist()):
        matrix[t, p] += 1

    per_class: list[dict[str, Any]] = []
    f1s_present: list[float] = []
    weighted_f1_num = 0.0
    for idx, name in enumerate(classes):
        tp = int(matrix[idx, idx])
        support = int(matrix[idx].sum())
        predicted = int(matrix[:, idx].sum())
        prec = _safe_ratio(tp, predicted)
        rec = _safe_ratio(tp, support)
        f1 = _safe_ratio(2 * tp, support + predicted)
        if support > 0:
            f1s_present.append(f1 or 0.0)
            weighted_f1_num += (f1 or 0.0) * support
        per_class.append({
            "class": name,
            "support": support,
            "predicted": predicted,
            "true_positives": tp,
            "precision": round(prec, 4) if prec is not None else None,
            "recall": round(rec, 4) if rec is not None else None,
            "accuracy": round(rec, 4) if rec is not None else None,
            "f1": round(f1, 4) if f1 is not None else None,
        })

    macro_f1 = float(np.mean(f1s_present)) if f1s_present else 0.0
    weighted_f1 = float(weighted_f1_num / len(truth))

    # Selective prediction + background rejection sweep (matching production rejection semantics!)
    is_bg = (truth == bg_idx) if bg_idx is not None else np.zeros(len(truth), dtype=bool)
    is_note = ~is_bg
    threshold_rows: list[dict[str, Any]] = []
    for thr in thresholds:
        low_conf = top1_conf < thr
        ambiguous = (~low_conf) & (margins < ambiguity_margin)
        pred_bg = (preds == bg_idx) if bg_idx is not None else np.zeros(len(truth), dtype=bool)
        # Banknote recognition acceptance requires: >= threshold AND margin >= ambiguity_margin AND non-background
        recognized_note = (~low_conf) & (~ambiguous) & (~pred_bg)
        rejected_total = low_conf | ambiguous | pred_bg
        bg_false_accepts = int((recognized_note & is_bg).sum())
        note_false_rejects = int((rejected_total & is_note).sum())
        accepted_correct = int((recognized_note & correct).sum())
        accepted_total = int(recognized_note.sum())

        threshold_rows.append({
            "threshold": float(thr),
            "ambiguity_margin": float(ambiguity_margin),
            "accepted_banknote_predictions": accepted_total,
            "accepted_accuracy": round(_safe_ratio(accepted_correct, accepted_total), 4) if accepted_total else None,
            "banknote_coverage": round(_safe_ratio(int((recognized_note & is_note).sum()), int(is_note.sum())), 4) if is_note.any() else None,
            "overall_rejection_rate": round(float(rejected_total.mean()), 4),
            "low_confidence_rejections": int(low_conf.sum()),
            "ambiguous_rejections": int(ambiguous.sum()),
            "background_predictions": int(pred_bg.sum()),
            "background_false_accepts": bg_false_accepts,
            "background_false_acceptance_rate": round(_safe_ratio(bg_false_accepts, int(is_bg.sum())), 4) if is_bg.any() else None,
            "banknote_false_rejections": note_false_rejects,
            "banknote_false_rejection_rate": round(_safe_ratio(note_false_rejects, int(is_note.sum())), 4) if is_note.any() else None,
        })

    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.where(row_sums > 0, (matrix / np.maximum(row_sums, 1)) * 100.0, 0.0)

    return {
        "samples": int(len(truth)),
        "classes": list(classes),
        "top1_accuracy": round(float(correct.mean()), 4),
        "top2_accuracy": round(float((top2 == truth[:, None]).any(axis=1).mean()), 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "ece_10_equal_width": round(expected_calibration_error(top1_conf, correct), 4),
        "per_class": per_class,
        "confusion_matrix_counts": matrix.tolist(),
        "confusion_matrix_row_percent": np.round(normalized, 2).tolist(),
        "threshold_sweep": threshold_rows,
    }


def write_evaluation_artifacts(report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    with (output_dir / "per_class.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = list(report["per_class"][0].keys())
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(report["per_class"])

    with (output_dir / "thresholds.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = list(report["threshold_sweep"][0].keys())
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(report["threshold_sweep"])

    classes = report["classes"]
    with (output_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["actual\\predicted", *classes])
        for label, row in zip(classes, report["confusion_matrix_counts"]):
            writer.writerow([label, *row])


def evaluate_manifest(
    *,
    dataset_dir: Path,
    manifest_path: Path,
    checkpoint_path: Path,
    output_dir: Path,
    classes: Sequence[str] = ACTIVE_CLASSES_7,
    temperature: float = 1.0,
    ambiguity_margin: float = 0.10,
) -> dict[str, Any]:
    """Run offline CPU inference on an independent camera manifest and write reports."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    classifier = CurrencyClassifier(checkpoint_path, device="cpu")
    class_to_idx = {c: i for i, c in enumerate(classes)}

    truth_list: list[int] = []
    logits_list: list[np.ndarray] = []
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Empty evaluation manifest: {manifest_path}")

    # Support mapping from 8-class legacy checkpoint to 7-class active scope cleanly
    ckpt_classes = list(getattr(classifier, "classes", ("10", "20", "50", "100", "200", "500", "2000", "background")))
    keep_indices = [ckpt_classes.index(c) for c in classes]

    with torch.no_grad():
        for row in rows:
            lbl = row["label"]
            if lbl not in class_to_idx:
                continue
            img_path = (dataset_dir / row["path"]).resolve()
            fitted = decode_fitted(img_path)
            tensor = classifier._transform(pad(fitted)).unsqueeze(0)
            raw_logits = classifier._model(tensor).squeeze(0).cpu().numpy()
            logits_list.append(raw_logits[keep_indices])
            truth_list.append(class_to_idx[lbl])

    if not truth_list:
        raise ValueError("No manifest rows matched active evaluation classes")

    logits_arr = np.stack(logits_list, axis=0)
    truth_arr = np.asarray(truth_list, dtype=int)
    scaled = torch.softmax(torch.as_tensor(logits_arr / temperature, dtype=torch.float32), dim=1).numpy()
    report = evaluate_predictions(truth_arr, scaled, classes=classes, ambiguity_margin=ambiguity_margin)
    report["temperature"] = temperature
    report["checkpoint"] = str(checkpoint_path)
    report["manifest"] = str(manifest_path)
    write_evaluation_artifacts(report, output_dir)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--ambiguity-margin", type=float, default=0.10)
    parser.add_argument("--include-2000", action="store_true")
    args = parser.parse_args()

    classes = (*ACTIVE_CLASSES_7[:-1], "2000", "background") if args.include_2000 else ACTIVE_CLASSES_7
    report = evaluate_manifest(
        dataset_dir=args.dataset_dir,
        manifest_path=args.manifest,
        checkpoint_path=args.checkpoint,
        output_dir=args.output,
        classes=classes,
        temperature=args.temperature,
        ambiguity_margin=args.ambiguity_margin,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "confusion_matrix_row_percent"}, indent=2))


if __name__ == "__main__":
    main()
