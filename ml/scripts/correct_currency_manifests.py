"""Apply visually reviewed corrections to separate train and validation manifests."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from prepare_currency import CLASSES, DATA

REPORTS = Path("ml/reports/currency_optimization")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA / "processed")
    parser.add_argument("--output", type=Path, default=DATA / "processed/v2")
    parser.add_argument("--review", type=Path, default=REPORTS / "label_review_v2.csv")
    parser.add_argument("--baseline-config", type=Path, default=Path("ml/reports/currency_training/config.json"))
    parser.add_argument("--reference-config", type=Path, default=REPORTS / "baseline_v2_config.json")
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if source == output:
        parser.error("The output directory must differ from the original manifests")
    if args.reference_config.resolve() == args.baseline_config.resolve():
        parser.error("The reference configuration cannot overwrite the baseline configuration")
    baseline = json.loads(args.baseline_config.read_text())
    with args.review.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    review = {(row["split"], row["path"]): row for row in records}
    if len(review) != len(records):
        parser.error("Correction records contain duplicate rows")
    updated = {}
    matched = set()
    for split in ("train", "validation"):
        filename = f"{split}.csv"
        if (output / filename).resolve() == (source / filename).resolve():
            parser.error("An output manifest resolves to its original input file")
        if hashlib.sha256((source / filename).read_bytes()).hexdigest() != baseline["manifest_sha256"][filename]:
            parser.error(f"Original {filename} differs from the baseline manifest")
        with (source / filename).open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            rows = list(reader)
        for row in rows:
            key = split, row["path"]
            if key not in review:
                continue
            decision = review[key]
            if row["label"] != decision["original_label"] or not decision["evidence"]:
                parser.error(f"Correction lacks matching original label or evidence: {key}")
            if decision["decision"] == "corrected" and decision["new_label"] in CLASSES:
                row["label"] = decision["new_label"]
            elif decision["decision"] != "uncertain" or decision["new_label"]:
                parser.error(f"Invalid review decision: {key}")
            matched.add(key)
        updated[filename] = fields, rows
    if matched != review.keys():
        parser.error("Review records must reference existing train or validation rows")
    output.mkdir(parents=True, exist_ok=True)
    for filename, (fields, rows) in updated.items():
        with (output / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    baseline["original_manifest_sha256"] = baseline["manifest_sha256"]
    baseline["manifest_sha256"] = {
        name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in updated
    }
    baseline["validation_label_revision"] = "v2"
    args.reference_config.parent.mkdir(parents=True, exist_ok=True)
    args.reference_config.write_text(json.dumps(baseline, indent=2) + "\n")
    print(f"Created v2 with {sum(row['decision']=='corrected' for row in records)} corrections "
          f"and {sum(row['decision']=='uncertain' for row in records)} unresolved label.")


if __name__ == "__main__":
    main()
