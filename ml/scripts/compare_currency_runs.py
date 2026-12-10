"""Compare runs evaluated on the same corrected currency validation manifest."""

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("ml/reports/currency_optimization"))
    parser.add_argument("runs", nargs="+", help="Run directories containing evaluation/ and training/")
    args = parser.parse_args()
    if "baseline_v2" in args.runs and args.runs[0] != "baseline_v2":
        parser.error("List baseline_v2 first when including the reference run")
    rows = []
    reference = None
    baseline_predictions = None
    for run in args.runs:
        directory = args.root / run
        baseline = run == "baseline_v2"
        evaluation = directory if baseline else directory / "evaluation"
        training = args.root.parent / "currency_training" if baseline else directory / "training"
        metrics = json.loads((training / "metrics.json").read_text())
        summary = json.loads((evaluation / "summary.json").read_text())
        if reference is None:
            reference = summary["validation_manifest_sha256"]
        if reference != summary["validation_manifest_sha256"]:
            parser.error(f"{run} evaluates a different validation manifest")
        with (evaluation / "per_class.csv").open() as stream:
            classes = {row["class"]: row for row in csv.DictReader(stream)}
        with (evaluation / "thresholds.csv").open() as stream:
            diagnostic = next(row for row in csv.DictReader(stream) if float(row["threshold"]) == 0.90)
        with (evaluation / "local/predictions.csv").open() as stream:
            observed = [(row["id"], row["actual"], row["actual"] == row["prediction"])
                        for row in csv.DictReader(stream)]
        if baseline:
            baseline_predictions = observed
        paired = {}
        if baseline_predictions is not None:
            pairs = list(zip(baseline_predictions, observed, strict=True))
            if any(before[:2] != after[:2] for before, after in pairs):
                parser.error(f"{run} prediction rows do not match the baseline labels")
            paired = {"fixed_baseline_errors": sum(not before[2] and after[2] for before, after in pairs),
                      "introduced_errors": sum(before[2] and not after[2] for before, after in pairs)}
        dark = summary["darkest_quarter"]
        best = metrics["best"]
        rows.append({
            "run": run, "best_epoch": best["epoch"], "epochs_completed": len(metrics["history"]),
            "train_accuracy": best["train"]["accuracy"], "validation_accuracy": summary["top1_accuracy"],
            "macro_f1": summary["macro_f1"], "top2_accuracy": summary["top2_accuracy"],
            "recall_20": float(classes["20"]["recall"]), "precision_50": float(classes["50"]["precision"]),
            "dark_accuracy": dark["accuracy"], "dark_correct": dark["correct"], "dark_support": dark["support"],
            "background_false_accepts": summary["background_false_accepts"],
            "background_support": summary["background_support"],
            "banknote_false_rejections": summary["banknote_false_rejections"],
            "banknote_support": summary["banknote_support"],
            "train_validation_gap": best["train"]["accuracy"] - summary["top1_accuracy"],
            "ece": summary["ece_10_equal_width"],
            "coverage_at_0_90": float(diagnostic["coverage"]),
            "accuracy_at_0_90": float(diagnostic["accepted_accuracy"]),
            "wrong_accepted_at_0_90": int(diagnostic["incorrect_accepted"]),
            "checkpoint_bytes": metrics["checkpoint_bytes"], "elapsed_seconds": metrics["elapsed_seconds"],
            **paired,
        })
    target = args.root / "comparison.csv"
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {target} ({len(rows)} runs).")


if __name__ == "__main__":
    main()
