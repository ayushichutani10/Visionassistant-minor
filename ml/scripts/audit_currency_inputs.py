"""Build local contact sheets for the correction and crop audits."""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from prepare_currency import DATA


def candidate_crop(image):
    """Try a strong, central, banknote-shaped contour, otherwise retain the frame."""
    sample = ImageOps.contain(image, (384, 384), Image.Resampling.LANCZOS)
    gray = cv2.cvtColor(np.asarray(sample), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 35, 110)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    height, width = gray.shape
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        quad = cv2.approxPolyDP(contour, 0.03 * cv2.arcLength(contour, True), True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        area = cv2.contourArea(quad)
        _, (side_a, side_b), _ = cv2.minAreaRect(quad)
        if not min(side_a, side_b) or not 1.55 <= max(side_a, side_b) / min(side_a, side_b) <= 3.0:
            continue
        x, y, w, h = cv2.boundingRect(quad)
        if not 0.12 <= area / (width * height) <= 0.80:
            continue
        if not (0.22 <= (x + w / 2) / width <= 0.78 and 0.22 <= (y + h / 2) / height <= 0.78):
            continue
        box = (max(0, x - w * 0.07), max(0, y - h * 0.07),
               min(width, x + w * 1.07), min(height, y + h * 1.07))
        return image.crop(tuple(round(value * scale) for value, scale in zip(
            box, (image.width / width, image.height / height) * 2, strict=True))), True
    return image, False


def read_preview(path):
    with Image.open(path) as source:
        source.thumbnail((900, 900))
        return ImageOps.exif_transpose(source).convert("RGB")


def grid(rows, raw, output, crop=False):
    decisions = defaultdict(lambda: {"frames": 0, "crop": 0})
    for start in range(0, len(rows), 24):
        page = rows[start:start + 24]
        count = 3 if crop else 6
        cell = 340 if crop else 170
        sheet = Image.new("RGB", (1020, ((len(page) + count - 1) // count) * 151), "white")
        draw = ImageDraw.Draw(sheet)
        for j, row in enumerate(page):
            x, y = j % count * cell, j // count * 151
            image = read_preview(raw / row["path"])
            sheet.paste(ImageOps.contain(image, (160, 125)), (x, y))
            note = ""
            if crop:
                candidate, detected = candidate_crop(image)
                decisions[row["label"]]["frames"] += 1
                decisions[row["label"]]["crop"] += int(detected)
                sheet.paste(ImageOps.contain(candidate, (160, 125)), (x + 170, y))
                note = " | crop" if detected else " | fallback"
            draw.text((x + 1, y + 126), f'{row["label"]} {Path(row["path"]).name}{note}', fill="black")
        sheet.save(output / f"{'crop' if crop else 'labels'}_{start // 24 + 1:02d}.jpg", quality=92)
    return decisions


def compare_crop_predictions(sample, raw, predictions, checkpoint):
    import torch
    from train_currency import CLASSES, PADDING, SIZE, build_model, image_transform

    with predictions.open(newline="", encoding="utf-8") as stream:
        baseline = {row["path"]: row for row in csv.DictReader(stream)}
    changed = []
    for row in sample:
        image, cropped = candidate_crop(read_preview(raw / row["path"]))
        if cropped:
            fitted = ImageOps.contain(image, (SIZE, SIZE), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (SIZE, SIZE), PADDING)
            canvas.paste(fitted, ((SIZE - fitted.width) // 2, (SIZE - fitted.height) // 2))
            changed.append((row["path"], image_transform(False)(canvas)))
    model = build_model(None)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    model.eval()
    pairs = {}
    if changed:
        torch.set_num_threads(4)
        with torch.inference_mode():
            outputs = model(torch.stack([tensor for _, tensor in changed])).argmax(1).tolist()
        pairs = {path: CLASSES[index] for (path, _), index in zip(changed, outputs, strict=True)}
    correct_full = correct_crop = crop_fixed = crop_broke = 0
    for row in sample:
        reference = baseline[row["path"]]
        full_ok = reference["prediction"] == reference["actual"]
        crop_ok = pairs.get(row["path"], reference["prediction"]) == reference["actual"]
        correct_full += full_ok
        correct_crop += crop_ok
        crop_fixed += crop_ok and not full_ok
        crop_broke += full_ok and not crop_ok
    return {"full_frame_correct": correct_full, "crop_or_fallback_correct": correct_crop,
            "crop_fixed": crop_fixed, "crop_broke": crop_broke}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DATA / "raw/Indian currency dataset v1")
    parser.add_argument("--manifests", type=Path, default=DATA / "processed")
    parser.add_argument("--output", type=Path, default=Path("ml/reports/currency_optimization/local"))
    parser.add_argument("--compare-predictions", type=Path, help="Corrected baseline validation predictions CSV")
    parser.add_argument("--checkpoint", type=Path, default=Path("ml/models/currency_mobilenetv3_small.pth"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split in ("train", "validation"):
        with (args.manifests / f"{split}.csv").open() as stream:
            splits[split] = list(csv.DictReader(stream))
    groups = {"01cb12ce09eb2ef8", "1268f06db0f1c591", "2de414992006560b", "364221bdde7882ea", "79af71a9dca17ad1",
              "e0b801a6f3ea812f"}
    rows = [row for row in splits["validation"] if row["group"] in groups]
    by_label = defaultdict(list)
    for row in splits["train"]:
        by_label[row["label"]].append(row)
    for candidates in by_label.values():
        # Wide images are more likely to be scans or layouts rather than camera captures.
        rows.extend(sorted(candidates, key=lambda row: -int(row["width"]) / int(row["height"]))[:8])
    grid(rows, args.raw, args.output)

    by_label.clear()
    for row in splits["validation"]:
        by_label[row["label"]].append(row)
    rng = random.Random(42)
    sample = [row for items in by_label.values() for row in rng.sample(items, 5)]
    decisions = grid(sample, args.raw, args.output, crop=True)
    report = {
        "sample_seed": 42, "per_folder_label": decisions,
        "frames": sum(row["frames"] for row in decisions.values()),
        "crop_triggers": sum(row["crop"] for row in decisions.values()),
    }
    if args.compare_predictions:
        report["paired_baseline_probe"] = compare_crop_predictions(
            sample, args.raw, args.compare_predictions, args.checkpoint
        )
    (args.output.parent / "crop_probe.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
