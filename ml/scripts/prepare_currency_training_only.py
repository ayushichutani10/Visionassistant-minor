"""Build a training-only dataset from a reviewed currency inventory."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from .prepare_currency import CLASSES, write_csv
from .prepare_currency_manifest import normalize_label

REVIEW_FIELDS = ("path", "label", "decision", "source", "category", "sha256", "physical_id", "session_id")
OPTIONAL_DATASET_FIELDS = ("series", "legal_tender", "circulation", "side", "series_hint")
OUTPUT_FIELDS = ("path", "label", "split", "sha256", "source", "category", "physical_id", "session_id")


def prepare(raw, review, output):
    """Keep known groups in train and leave unknown identifiers empty."""
    raw = raw.resolve(strict=True)
    included = []
    decisions = Counter()
    seen_paths = set()
    seen_hashes = {}
    note_labels = {}
    with review.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not set(REVIEW_FIELDS) <= set(reader.fieldnames or ()):
            raise ValueError("Review inventory is missing required columns")
        metadata_fields = tuple(field for field in OPTIONAL_DATASET_FIELDS if field in reader.fieldnames)
        for row in sorted(reader, key=lambda item: item["path"] or ""):
            if any(row[field] is None for field in REVIEW_FIELDS):
                raise ValueError("Incomplete review row")
            decisions[row["decision"]] += 1
            if row["decision"] != "include":
                continue
            relative = Path(row["path"])
            path = (raw / relative).resolve()
            if (relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(raw)
                    or not path.is_file() or path in seen_paths):
                raise ValueError(f"Expected a unique local image path: {row['path']}")
            seen_paths.add(path)
            label = normalize_label(row["label"])
            if not row["source"] or not row["category"]:
                raise ValueError(f"Source and category are required: {row['path']}")
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest != row["sha256"]:
                    raise ValueError(f"Image hash does not match reviewed inventory: {row['path']}")
            with Image.open(path) as image:
                if image.format not in {"JPEG", "PNG", "WEBP"} or getattr(image, "n_frames", 1) != 1:
                    raise ValueError(f"Unsupported image: {row['path']}")
                image.load()
            if note := row["physical_id"]:
                if note_labels.setdefault(note, label) != label:
                    raise ValueError(f"Conflicting denomination for reviewed note: {note}")
            if digest in seen_hashes:
                if seen_hashes[digest] != label:
                    raise ValueError(f"Conflicting labels for an exact duplicate: {row['path']}")
                decisions["redundant_exact_copy"] += 1
                continue
            seen_hashes[digest] = label
            included.append({**row, "path": path.relative_to(raw).as_posix(), "label": label, "split": "train"})

    if missing := set(CLASSES) - {row["label"] for row in included}:
        raise ValueError(f"Training inventory is missing classes: {', '.join(sorted(missing))}")

    output.mkdir(parents=True)
    manifest = output / "train.csv"
    fields = (*OUTPUT_FIELDS, *metadata_fields)
    write_csv(manifest, fields, ([row[key] for key in fields] for row in included))
    summary = {
        "training_only": True,
        "validation": None,
        "test": None,
        "class_to_index": {label: index for index, label in enumerate(CLASSES)},
        "counts": dict(Counter(row["label"] for row in included)),
        "sources": dict(Counter(row["source"] for row in included)),
        "background_categories": dict(Counter(row["category"] for row in included if row["label"] == "background")),
        "review_decisions": dict(decisions),
        "known_physical_groups": len({row["physical_id"] for row in included if row["physical_id"]}),
        "unknown_session_images": sum(not row["session_id"] for row in included),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }
    (output / "dataset.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory for train.csv and dataset.json")
    args = parser.parse_args()
    try:
        result = prepare(args.raw, args.review, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
