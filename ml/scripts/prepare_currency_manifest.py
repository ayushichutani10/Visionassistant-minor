"""Prepare reviewed currency sources without copying images or modifying legacy splits."""

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

from .prepare_currency import CLASSES, SPLITS, Record, balance_groups, duplicate_groups, fingerprints, write_csv

FIELDS = ("path", "label", "physical_id", "source")
NEGATIVES = {"negative", "background", "unknown", "non currency", "foreign currency"}


def normalize_label(raw):
    label = " ".join(unicodedata.normalize("NFKC", raw).casefold().replace("-", " ").split())
    if label in NEGATIVES:
        return "background"
    match = re.fullmatch(r"(?:(?:₹|inr|rs\.?)\s*)?(\d+)(?:\s+(?:old|new))?", label)
    if match:
        denomination = "".join(str(unicodedata.decimal(char)) for char in match[1])
        if denomination in CLASSES:
            return denomination
    raise ValueError("Unsupported label; review it or explicitly mark a negative")


def inventory(root, metadata):
    with metadata.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not set(FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError(f"Required columns: {', '.join(FIELDS)}")
        entries = {}
        for line, raw in enumerate(reader, 2):
            fields = (*FIELDS, "session_id")
            if None in raw or any(raw.get(field) is None for field in FIELDS):
                raise ValueError(f"Invalid CSV at line {line}")
            row = {field: (raw.get(field) or "").strip() for field in fields}
            name = row["path"]
            relative = Path(name)
            path = (root / relative).resolve()
            if (not name or relative.is_absolute() or ".." in relative.parts
                    or not path.is_relative_to(root) or not path.is_file() or path in entries):
                raise ValueError(f"Expected a unique existing file inside the image root at line {line}")
            if not row["physical_id"] or not row["source"]:
                raise ValueError(f"Missing reviewed physical/capture ID or source at line {line}")
            row["label"] = normalize_label(row["label"])
            row["path"] = path.relative_to(root).as_posix()
            entries[path] = row
    if not entries:
        raise ValueError("Metadata is empty")

    records = []
    signatures = {}
    for path, row in sorted(entries.items()):
        record = Record(row["path"], "", row["label"], "", disposition="eligible")
        records.append(record)
        try:
            with path.open("rb") as stream:
                record.sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
                stream.seek(0)
                with Image.open(stream) as image:
                    if image.format not in {"JPEG", "PNG", "WEBP"} or image.n_frames != 1:
                        record.disposition = record.error = "unsupported_image"
                        continue
                    record.format = image.format
                    image.verify()
                stream.seek(0)
                with Image.open(stream) as image:
                    image.load()
                    oriented = ImageOps.exif_transpose(image)
                    record.width, record.height = oriented.size
                    if record.sha256 not in signatures:
                        signatures[record.sha256] = fingerprints(oriented)
        except (OSError, SyntaxError, ValueError, EOFError, Image.DecompressionBombError):
            record.disposition = record.error = "unreadable_image"
    return records, {row["path"]: row for row in entries.values()}, signatures


def group_records(records, metadata, signatures):
    exact, visual, edges = duplicate_groups(records, signatures)
    parent = {row.path: row.path for row in records}
    seen = {}
    physical_labels = defaultdict(set)

    def find(path):
        while path != parent[path]:
            parent[path] = parent[parent[path]]
            path = parent[path]
        return path

    # Even rejected rows can connect reviewed group IDs across captures.
    for row in records:
        entry = metadata[row.path]
        physical_labels[entry["physical_id"]].add(row.label)
        for field, value in (("note", entry["physical_id"]), ("session", entry["session_id"]),
                             ("visual", row.duplicate_group)):
            if value:
                previous = seen.setdefault((field, value), row.path)
                parent[find(row.path)] = find(previous)

    conflicting = {row.duplicate_group for group in visual.values()
                   if len({row.label for row in group}) > 1 for row in group}
    for row in records:
        if not row.error and (row.duplicate_group in conflicting
                              or len(physical_labels[metadata[row.path]["physical_id"]]) > 1):
            row.disposition = "label_conflict"
    for members in exact.values():
        retained = [row for row in members if row.disposition == "eligible"]
        for row in retained[1:]:
            row.disposition = "exact_duplicate"

    all_groups = defaultdict(list)
    for row in records:
        all_groups[find(row.path)].append(row)
    eligible = []
    for members in all_groups.values():
        group_id = hashlib.sha256(min(row.path for row in members).encode()).hexdigest()[:16]
        for row in members:
            row.group = group_id
        if usable := [row for row in members if row.disposition == "eligible"]:
            eligible.append(usable)
    return eligible, sum(len(rows) - 1 for rows in exact.values()), len(edges)


def prepare(root, metadata_file, output, seed=42, *, audit_only=False):
    records, metadata, signatures = inventory(root.resolve(strict=True), metadata_file)
    groups, duplicates, near_pairs = group_records(records, metadata, signatures)
    if not audit_only:
        for group, index in zip(groups, balance_groups(groups, seed), strict=True):
            for row in group:
                row.split = SPLITS[index]

    output.mkdir(parents=True)
    columns = ("path", "label", "split", "group", "sha256", "physical_id", "session_id", "source", "disposition",
               "duplicate_group")

    def values(row):
        entry = metadata[row.path]
        return (row.path, row.label, row.split, row.group, row.sha256, entry["physical_id"],
                entry["session_id"], entry["source"], row.disposition, row.duplicate_group)

    write_csv(output / "inventory.csv", (*columns, "width", "height", "format"), (
        (*values(row), row.width, row.height, row.format) for row in records
    ))
    if not audit_only:
        for split in SPLITS:
            write_csv(output / f"{split}.csv", columns, (values(row) for row in records if row.split == split))
    report = {
        "seed": seed, "audit_only": audit_only, "images": len(records),
        "exact_duplicate_files": duplicates, "near_duplicate_pairs": near_pairs,
        "dispositions": dict(Counter(row.disposition for row in records)),
        "sources": dict(Counter(entry["source"] for entry in metadata.values())),
        "classes": {
            label: {
                "input": sum(row.label == label for row in records),
                "eligible": sum(row.label == label and row.disposition == "eligible" for row in records),
                **{split: sum(row.label == label and row.split == split for row in records) for split in SPLITS},
            } for label in CLASSES
        },
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New local output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    try:
        report = prepare(args.raw, args.metadata, args.output, args.seed, audit_only=args.audit_only)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
