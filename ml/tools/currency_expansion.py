"""Validate a small licensed intake and reconcile reviewed training-only inputs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageOps

from ml.scripts.prepare_currency import DHASH_DISTANCE, PHASH_DISTANCE, fingerprints
from ml.scripts.prepare_currency_training_only import REVIEW_FIELDS, prepare
from ml.tools.currency_design import FIELDS, annotate, coverage, valid_positive
from ml.tools.currency_review import BASE, image_path, local_review


def validate_source(row):
    parts = urlsplit(row.get("source_url", ""))
    if (parts.scheme != "https" or not parts.hostname or parts.username or parts.password
            or not row.get("license") or not row.get("source") or not row.get("author")):
        raise ValueError("Acquired images require a public HTTPS source, license and attribution")


def inspect_image(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with Image.open(path) as image:
        if image.format not in {"JPEG", "PNG", "WEBP"} or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Unsupported intake image")
        image.verify()
    with Image.open(path) as image:
        image.load()
        oriented = ImageOps.exif_transpose(image)
        return digest, oriented.size, fingerprints(oriented)


def visual_hit(left, right):
    # Compare both directions, as the closest transform may differ after resizing.
    for original, variants in ((left[0], right), (right[0], left)):
        if any((original[0] ^ pair[0]).bit_count() <= PHASH_DISTANCE
               and (original[1] ^ pair[1]).bit_count() <= DHASH_DISTANCE for pair in variants):
            return True
    return False


def audit_intake(raw, catalog, reference):
    raw = raw.resolve(strict=True)
    audited = []
    profiles = {}
    for row in catalog:
        validate_source(row)
        name = row["path"]
        if name in profiles or not Path(name).is_relative_to("modern-expansion"):
            raise ValueError("Intake paths must be unique and under modern-expansion")
        path = image_path(raw, name)
        if not path.is_relative_to((raw / "modern-expansion").resolve()):
            raise ValueError("Intake image escapes its dedicated directory")
        digest, size, signature = inspect_image(path)
        if row["sha256"] != digest:
            raise ValueError(f"Acquired file differs from its checked hash: {name}")
        profiles[name] = (digest, signature)
        flags = [flag for flag in row.get("flags", []) if flag not in {
            "exact_match_review", "perceptual_match_review",
        }]
        audited.append({**row, "width": size[0], "height": size[1], "exact_matches": [],
                        "near_matches": [], "flags": flags})

    by_path = {row["path"]: row for row in audited}
    for other in (*reference, *profiles):
        digest, signature = profiles[other] if other in profiles else inspect_image(image_path(raw, other))[::2]
        for name, (new_hash, new_signature) in profiles.items():
            if other == name:
                continue
            if new_hash == digest:
                by_path[name]["exact_matches"].append(other)
            elif visual_hit(new_signature, signature):
                by_path[name]["near_matches"].append(other)
    for row in audited:
        if row["exact_matches"]:
            row["flags"].append("exact_match_review")
        if row["near_matches"]:
            row["flags"].append("perceptual_match_review")
    return audited


def reconcile(review, output):
    decisions = review.snapshot(include_items=False)["decisions"]
    rows = list(review.coverage_rows(decisions))
    report = coverage(rows)
    intake_rows = {item["path"]: item for item in review.items}
    entries = []
    for row in rows:
        item = intake_rows.get(row["path"])
        if item:
            if row["coverage_status"] != "accepted" or not valid_positive(row["label"], row):
                continue
            if row["source"] != "Meshram INR v1" and (
                review.supplement[row["path"]]["exact_matches"]
                or review.supplement[row["path"]]["near_matches"]
            ):
                continue
            row["decision"] = "include"
        elif row.get("decision") != "include":
            continue
        if (row["label"] == "500" and row["series"] == "older") or row["legal_tender"] == "demonetised":
            continue
        entries.append(row)

    output.mkdir(parents=True)
    ledger = output / "review.csv"
    with ledger.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=(*REVIEW_FIELDS, *FIELDS, "series_hint"), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(entries)
    results = prepare(review.raw, ledger, output / "manifests")
    report["training_manifest"] = results
    (output / "coverage.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--version", help="Create a fresh training-only export")
    action.add_argument("--audit-catalog", type=Path, help="Append locally acquired images listed in a JSON catalog")
    args = parser.parse_args()
    local = BASE / "modern-expansion-local"
    if args.audit_catalog:
        path = local / "intake.json"
        previous = json.loads(path.read_text()) if path.exists() else []
        new = json.loads(args.audit_catalog.read_text())
        with (BASE / "a14-local/review.csv").open(newline="", encoding="utf-8") as stream:
            reference = [row["path"] for row in csv.DictReader(stream)]
        audited = audit_intake(BASE / "raw", previous + new, reference)
        local.mkdir(exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(audited, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
        print(f"Audited {len(audited)} intake images. New images await review.")
        return
    if not args.version or not all(c.isascii() and (c.isalnum() or c in "_-") for c in args.version):
        parser.error("Use a simple version name")
    report = reconcile(local_review(), local / args.version)
    print(json.dumps(report["training_manifest"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
