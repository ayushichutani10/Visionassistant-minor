"""Evaluate the baseline currency classifier on its validation split only."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from train_currency import CLASS_TO_INDEX, CLASSES, DATA, WEIGHTS, ManifestImages, build_model

THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95)
BACKGROUND = CLASS_TO_INDEX["background"]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def diagnostics(truth, preds, confidence, top2, matrix):
    correct = truth == preds
    banknotes = truth != BACKGROUND
    background = ~banknotes
    thresholds = []
    for threshold in THRESHOLDS:
        accepted = confidence >= threshold
        incorrect = int((accepted & ~correct).sum())
        false_accepts = int((accepted & background & (preds != BACKGROUND)).sum())
        thresholds.append({
            "threshold": threshold,
            "accepted": int(accepted.sum()),
            "accepted_accuracy": ratio((accepted & correct).sum(), accepted.sum()),
            "coverage": float(accepted.mean()),
            "rejection_rate": float((~accepted).mean()),
            "incorrect_accepted": incorrect,
            "background_false_accepts": false_accepts,
            "background_false_acceptance": ratio(false_accepts, background.sum()),
        })

    calibration = []
    bin_indices = np.minimum((confidence * 10).astype(int), 9)
    for index in range(10):
        mask = bin_indices == index
        calibration.append({
            "lower": index / 10,
            "upper": (index + 1) / 10,
            "count": int(mask.sum()),
            "mean_confidence": float(confidence[mask].mean()) if mask.any() else None,
            "accuracy": float(correct[mask].mean()) if mask.any() else None,
        })
    pairs = [{"actual": CLASSES[i], "prediction": CLASSES[j], "count": int(matrix[i, j])}
             for i in range(BACKGROUND) for j in range(BACKGROUND) if i != j and matrix[i, j]]
    pairs.sort(key=lambda row: -row["count"])
    classes = []
    for i, name in enumerate(CLASSES):
        tp, support, predicted = matrix[i, i], matrix[i].sum(), matrix[:, i].sum()
        classes.append({
            "class": name, "support": int(support), "precision": ratio(tp, predicted) or 0.0,
            "recall": ratio(tp, support), "class_accuracy": ratio(tp, support),
            "f1": ratio(2 * tp, support + predicted),
            "one_vs_rest_accuracy": float((len(truth) - predicted - support + 2 * tp) / len(truth)),
        })
    summary = {
        "validation_images": len(truth),
        "correct": int(correct.sum()),
        "incorrect": int((~correct).sum()),
        "top1_accuracy": float(correct.mean()),
        "top2_accuracy": float((top2 == truth[:, None]).any(axis=1).mean()),
        "macro_f1": float(np.mean([row["f1"] for row in classes])),
        "background_false_accepts": int((background & (preds != BACKGROUND)).sum()),
        "background_support": int(background.sum()),
        "background_false_acceptance": float((preds[background] != BACKGROUND).mean()),
        "banknote_false_rejections": int((banknotes & (preds == BACKGROUND)).sum()),
        "banknote_support": int(banknotes.sum()),
        "banknote_false_rejection": float((preds[banknotes] == BACKGROUND).mean()),
        "mean_confidence_correct": float(confidence[correct].mean()),
        "mean_confidence_incorrect": float(confidence[~correct].mean()) if (~correct).any() else None,
        "median_confidence_correct": float(np.median(confidence[correct])),
        "median_confidence_incorrect": float(np.median(confidence[~correct])) if (~correct).any() else None,
        "ece_10_equal_width": sum(row["count"] / len(truth) * abs(row["accuracy"] - row["mean_confidence"])
                                  for row in calibration if row["count"]),
        "denomination_confusions": pairs,
    }
    return summary, classes, thresholds, calibration


def quality_proxies(tensor, aspect, normalization):
    mean = np.asarray(normalization["mean"])[:, None, None]
    std = np.asarray(normalization["std"])[:, None, None]
    pixels = np.clip(np.rint((tensor.numpy() * std + mean) * 255), 0, 255).astype(np.uint8)
    canvas = Image.fromarray(pixels.transpose(1, 2, 0))
    edge = canvas.width
    width = max(1, round(edge * min(1, aspect)))
    height = max(1, round(edge * min(1, 1 / aspect)))
    left, top = (edge - width) // 2, (edge - height) // 2
    gray = np.asarray(canvas.crop((left, top, left + width, top + height)).convert("L"))
    return canvas, float(gray.mean()), float(cv2.Laplacian(gray, cv2.CV_32F).var())


def save_grid(examples, output):
    for start in range(0, len(examples), 24):
        page = examples[start:start + 24]
        sheet = Image.new("RGB", (1020, 202 * ((len(page) + 5) // 6)), "white")
        draw = ImageDraw.Draw(sheet)
        for index, (canvas, row) in enumerate(page):
            x, y = index % 6 * 170, index // 6 * 202
            sheet.paste(canvas.resize((160, 160)), (x, y))
            draw.text((x + 2, y + 161), f'{row["id"]}  {row["actual"]} -> {row["prediction"]}  {row["confidence"]:.2f}',
                      fill="black")
            draw.text((x + 2, y + 178), Path(row["path"]).name, fill="black")
        sheet.save(output / f"errors_{1 + start // 24:02d}.jpg", quality=88)


def plot_confusion(matrix, normalized, output):
    fig = Figure(figsize=(11, 4.8), layout="constrained")
    FigureCanvasAgg(fig)
    for ax, values, title in zip(fig.subplots(1, 2), (matrix, normalized),
                                 ("Raw counts", "Percent within actual class"), strict=True):
        ax.imshow(values, cmap="Blues", vmin=0)
        for i, j in np.ndindex(values.shape):
            count = values[i, j]
            ax.text(j, i, f"{count:.1f}" if values is normalized else str(count),
                    ha="center", va="center", color="white" if count > values.max() / 2 else "black", fontsize=8)
        ax.set(title=title, xlabel="Predicted class", ylabel="Actual class", xticks=range(len(CLASSES)),
               yticks=range(len(CLASSES)), xticklabels=CLASSES, yticklabels=CLASSES)
        ax.tick_params(axis="x", labelrotation=35)
    fig.savefig(output / "confusion_matrix.png", dpi=150)


def plot_confidence(confidence, correct, calibration, thresholds, output):
    fig = Figure(figsize=(12, 4), layout="constrained")
    FigureCanvasAgg(fig)
    hist, reliability, selective = fig.subplots(1, 3)
    bins = np.linspace(0, 1, 11)
    for flag, label in ((True, "Correct"), (False, "Incorrect")):
        subset = confidence[correct == flag]
        if len(subset):
            hist.hist(subset, bins=bins, weights=np.full(len(subset), 100 / len(subset)),
                      histtype="step", linewidth=2, label=label)
    hist.set(title="Confidence by outcome", xlabel="Top-1 confidence", ylabel="% within outcome", xlim=(0, 1))
    hist.legend()
    reliability.plot([0, 1], [0, 1], linestyle=":", color="grey")
    bins = [row for row in calibration if row["count"]]
    reliability.scatter([row["mean_confidence"] for row in bins], [row["accuracy"] for row in bins],
                        s=[15 + row["count"] for row in bins], alpha=0.65)
    reliability.set(title="Reliability · marker size is bin count", xlabel="Mean confidence", ylabel="Accuracy",
                    xlim=(0, 1), ylim=(0, 1))
    for key, label in (("accepted_accuracy", "Accepted accuracy"), ("coverage", "Coverage"),
                       ("background_false_acceptance", "Background false acceptance")):
        selective.plot(THRESHOLDS, [row[key] for row in thresholds], marker="o", label=label)
    selective.set(title="Validation threshold trade-off", xlabel="Confidence threshold", ylabel="Rate", ylim=(0, 1.03))
    selective.legend(fontsize=8)
    fig.savefig(output / "confidence_calibration.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DATA / "raw/Indian currency dataset v1")
    parser.add_argument("--manifest", type=Path, default=DATA / "processed/validation.csv")
    parser.add_argument("--checkpoint", type=Path, default=Path("ml/models/currency_mobilenetv3_small.pth"))
    parser.add_argument("--training-config", type=Path, default=Path("ml/reports/currency_training/config.json"))
    parser.add_argument("--output", type=Path, default=Path("ml/reports/currency_validation"))
    args = parser.parse_args()
    config = json.loads(args.training_config.read_text())
    digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if digest != config["manifest_sha256"]["validation.csv"]:
        parser.error("Manifest hash differs from training's validation manifest")
    dataset = ManifestImages(args.raw, args.manifest, "validation")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    normalization = WEIGHTS.transforms()
    if (checkpoint["class_to_index"] != CLASS_TO_INDEX
            or checkpoint["normalization"] != {"mean": normalization.mean, "std": normalization.std}):
        parser.error("Checkpoint mapping or normalization differs from the training pipeline")
    torch.set_num_threads(4)
    model = build_model(None)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    with args.manifest.open(newline="", encoding="utf-8") as stream:
        metadata = list(csv.DictReader(stream))
    rows, errors, truths, top_pairs, scores = [], [], [], [], []
    with torch.inference_mode():
        for images, labels in DataLoader(dataset, batch_size=32, shuffle=False):
            confidences, top_indices = model(images).softmax(1).topk(2, dim=1)
            for image, true, indices, confidence in zip(images, labels, top_indices, confidences[:, 0], strict=True):
                meta = metadata[len(rows)]
                aspect = int(meta["width"]) / int(meta["height"])
                canvas, brightness, sharpness = quality_proxies(image, aspect, checkpoint["normalization"])
                row = {
                    "id": f"V{len(rows) + 1:03d}", "path": meta["path"], "actual": CLASSES[int(true)],
                    "prediction": CLASSES[int(indices[0])], "runner_up": CLASSES[int(indices[1])],
                    "confidence": float(confidence), "brightness_proxy": brightness,
                    "sharpness_proxy": sharpness, "aspect_ratio": aspect,
                    "group": meta["group"], "source_split": meta["source_split"],
                }
                rows.append(row)
                truths.append(int(true))
                top_pairs.append(indices.tolist())
                scores.append(float(confidence))
                if true != indices[0]:
                    errors.append((canvas, row))
    truth, top2, confidence = map(np.asarray, (truths, top_pairs, scores))
    preds = top2[:, 0]
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(matrix, (truth, preds), 1)
    normalized = 100 * matrix / matrix.sum(axis=1, keepdims=True)
    summary, classes, thresholds, calibration = diagnostics(truth, preds, confidence, top2, matrix)
    # Rank the same deterministic, unaugmented validation inputs for every candidate.
    dark = np.argsort([row["brightness_proxy"] for row in rows], kind="stable")[:(len(rows) + 3) // 4]
    dark_correct = int((truth[dark] == preds[dark]).sum())
    summary["darkest_quarter"] = {
        "support": len(dark), "correct": dark_correct, "accuracy": dark_correct / len(dark),
        "remaining_accuracy": (summary["correct"] - dark_correct) / (len(rows) - len(dark)),
        "maximum_luminance_proxy": rows[dark[-1]]["brightness_proxy"],
    }
    summary["checkpoint_sha256"] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    summary["validation_manifest_sha256"] = digest
    local = args.output / "local"
    local.mkdir(parents=True, exist_ok=True)
    for name, data in (("counts", matrix), ("row_percent", normalized)):
        write_csv(args.output / f"confusion_{name}.csv", [
            {"actual": label, **dict(zip(CLASSES, values, strict=True))}
            for label, values in zip(CLASSES, data, strict=True)
        ])
    for name, data in (("per_class", classes), ("thresholds", thresholds), ("calibration", calibration)):
        write_csv(args.output / f"{name}.csv", data)
    write_csv(local / "predictions.csv", rows)
    errors.sort(key=lambda item: (-item[1]["confidence"], item[1]["id"]))
    save_grid(errors, local)
    plot_confusion(matrix, normalized, args.output)
    plot_confidence(confidence, truth == preds, calibration, thresholds, args.output)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
