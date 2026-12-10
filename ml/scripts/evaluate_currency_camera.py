"""Compare baseline and Experiment A on independently labeled camera captures."""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from backend.app.config import CurrencySettings, load_settings
from backend.app.services import currency
from backend.app.services.currency_model import CLASSES, CurrencyClassifier
from backend.app.services.image_validation import validate_image
from backend.app.services.preprocessing import preprocess_image

DEFAULT_ROOT = PROJECT / "ml/datasets/currency_camera"


def samples(root, metadata):
    with metadata.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"path", "label", "session_id"}.issubset(reader.fieldnames or ()):
            raise ValueError("Metadata needs path, label and session_id columns")
        seen = set()
        for number, row in enumerate(reader, 2):
            path = Path(row["path"])
            label = row["label"]
            session = row["session_id"].strip()
            candidate = (root / path).resolve()
            if (path.is_absolute() or not candidate.is_relative_to(root) or label not in CLASSES or not session):
                raise ValueError(f"Invalid metadata at line {number}")
            data = candidate.read_bytes()
            digest = hashlib.sha256(data).digest()
            if digest in seen:
                raise ValueError(f"Duplicate image content at line {number}")
            seen.add(digest)
            yield path.as_posix(), label, session, data


def synthetic_bytes():
    image = Image.new("RGB", (768, 512), "navy")
    draw = ImageDraw.Draw(image)
    draw.ellipse((210, 85, 580, 425), fill="gold")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--metadata", type=Path, help="CSV of independently reviewed camera labels")
    parser.add_argument("--baseline", type=Path, default=CurrencySettings().model_path)
    parser.add_argument("--experiment-a", type=Path,
                        default=PROJECT / "ml/models/currency_mobilenetv3_small_v2_a_full.pth")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--threshold", type=float, default=0.90, help="Uncalibrated comparison point")
    parser.add_argument("--synthetic", action="store_true", help="Exercise both models without scoring accuracy")
    parser.add_argument("--output", type=Path, help="Optional aggregate-only JSON output")
    args = parser.parse_args()
    if args.synthetic == bool(args.metadata) or not 0 <= args.threshold <= 1:
        parser.error("Provide one of --metadata or --synthetic, and a threshold between 0 and 1")
    checkpoints = {"baseline": args.baseline, "experiment_a": args.experiment_a}
    models = {name: CurrencyClassifier(path, args.device) for name, path in checkpoints.items()}
    rows = [("generated", None, "synthetic", synthetic_bytes())] if args.synthetic else samples(
        args.root.resolve(), args.metadata
    )
    settings = load_settings()
    collected = {name: Counter() for name in models}
    class_counts = {name: {} for name in models}
    sessions = set()
    fixture = {}
    for _, label, session, data in rows:
        source = BytesIO(data)
        validate_image(source, settings.max_upload_bytes)
        processed = preprocess_image(source, settings.preprocessing)
        sessions.add(session)
        for name, model in models.items():
            prediction = model.predict(processed.original, source=source)
            if args.synthetic:
                fixture[name] = {"forward_pass": "ok", "confidence": prediction.confidence,
                                 "inference_duration_ms": prediction.duration_ms}
                continue
            accepted = currency.rejection_reason(prediction, args.threshold) is None
            actual_note = label != "background"
            correct = actual_note and accepted and prediction.label == label
            counts = collected[name]
            counts.update({
                "samples": 1, "top1_correct": prediction.label == label, "accepted": accepted,
                "accepted_correct": correct, "wrong_accepted": accepted and not correct,
                "background": not actual_note, "background_false_accepts": not actual_note and accepted,
                "banknotes": actual_note, "banknote_rejections": actual_note and not accepted,
            })
            stats = class_counts[name].setdefault(label, Counter())
            stats.update({"support": 1, "top1_correct": prediction.label == label,
                          "accepted": accepted, "accepted_correct": correct})

    if args.synthetic:
        result = {"source": "synthetic mechanics only", "models": fixture}
    else:
        if not sessions:
            parser.error("Metadata has no captures; no independent evaluation was performed")
        result = {"source": "supplied camera metadata", "sessions": len(sessions),
                  "uncalibrated_threshold": args.threshold, "models": {}}
        for name, counts in collected.items():
            result["models"][name] = {
                **counts, "top1_accuracy": counts["top1_correct"] / counts["samples"],
                "coverage": counts["accepted"] / counts["samples"],
                "accepted_accuracy": counts["accepted_correct"] / counts["accepted"] if counts["accepted"] else None,
                "per_class": class_counts[name],
            }
    payload = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
