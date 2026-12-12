"""Audit the local Roboflow v1 export, preserving publisher partitions as metadata."""
import argparse
import ast
import csv
import hashlib
import json
import math
import re
import shutil
import stat
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from ml.scripts.prepare_currency import DHASH_DISTANCE, PHASH_DISTANCE
from ml.tools.currency_expansion import inspect_image
from ml.tools.currency_review import BASE

SPLITS = {"train": 1740, "valid": 280, "test": 143}
ARCHIVE_SIZE = 46_985_943
ARCHIVE_SHA256 = "5a23f716b6f940b315ac687bf1142296fe063a70fc98aa7245845223a375c94a"
SOURCE_URL = "https://universe.roboflow.com/yagniks-workspace/indian-currency-notes-q41gc"
LABELS = ("10", "100", "20", "200", "2000", "5", "50", "500", "None")


def extract(archive, target):
    with ZipFile(archive) as bundle:
        names = {}
        counts = Counter()
        for item in bundle.infolist():
            name = item.filename
            match = re.fullmatch(r"(train|valid|test)/(images|labels)/[A-Za-z0-9_.-]+\.(jpg|txt)", name)
            kind = stat.S_IFMT(item.external_attr >> 16)
            if kind not in {0, stat.S_IFREG} or not (
                name in {"data.yaml", "README.roboflow.txt"} or
                match and (match[2], match[3]) in {("images", "jpg"), ("labels", "txt")}
            ):
                raise ValueError(f"Unexpected ZIP member: {name}")
            if name.casefold() in names:
                if name != "data.yaml" or bundle.read(item) != bundle.read(names[name]):
                    raise ValueError(f"Conflicting ZIP member: {name}")
                continue
            names[name.casefold()] = item
            if match and match[2] == "images":
                counts[match[1]] += 1
        if counts != SPLITS or bundle.testzip() is not None:
            raise ValueError("ZIP CRC or image counts did not match")
        yaml = bundle.read(names["data.yaml"]).decode()
        if tuple(ast.literal_eval(re.search(r"^names:\s*(.+)$", yaml, re.M)[1])) != LABELS:
            raise ValueError("Unexpected annotation class mapping")
        if "license: CC BY 4.0" not in yaml or not re.search(r"^\s+version: 1$", yaml, re.M):
            raise ValueError("Unexpected export version or license")
        target.mkdir(parents=True)
        for item in names.values():
            path = target / item.filename
            path.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(item) as source, path.open("xb") as dest:
                shutil.copyfileobj(source, dest)


def parse_annotations(value):
    labels, flags = [], set()
    for line in value.splitlines():
        if not line.strip():
            continue
        try:
            token, *coords = line.split()
            idx = int(token)
            values = list(map(float, coords))
            if not 0 <= idx < len(LABELS) or not (len(values) == 4 or len(values) >= 6 and not len(values) % 2):
                raise ValueError
            if not all(map(math.isfinite, values)):
                raise ValueError
            labels.append(LABELS[idx])
            flags.add("box" if len(values) == 4 else "polygon")
            if min(values) < 0 or max(values) > 1:
                flags.add("coordinates_out_of_range")
        except ValueError:
            flags.add("malformed_annotation")
    if not labels:
        flags.add("no_supported_annotation")
    if len(labels) > 1:
        flags.add("multiple_annotations")
    return labels, sorted(flags)


def compare(candidates, references):
    """Find exact and rotation/mirror-aware hash candidates without comparing old sources to one another."""
    references = list(references)
    if not references:
        return {name: ([], []) for name, _, _ in candidates}
    transforms = np.asarray([entry[2] for entry in references], dtype=np.uint64)
    hashes = defaultdict(list)
    for i, (name, digest, _) in enumerate(references):
        hashes[digest].append(i)
    result = {}
    for name, digest, fingerprint in candidates:
        variant = np.asarray(fingerprint, dtype=np.uint64)
        p = np.bitwise_count(transforms[:, :, 0] ^ variant[0, 0])
        d = np.bitwise_count(transforms[:, :, 1] ^ variant[0, 1])
        reverse_p = np.bitwise_count(transforms[:, :1, 0] ^ variant[:, 0])
        reverse_d = np.bitwise_count(transforms[:, :1, 1] ^ variant[:, 1])
        hits = ((p <= PHASH_DISTANCE) & (d <= DHASH_DISTANCE) |
                (reverse_p <= PHASH_DISTANCE) & (reverse_d <= DHASH_DISTANCE)).any(axis=1)
        exact_ids = set(hashes[digest])
        exact = [references[i][0] for i in sorted(exact_ids) if references[i][0] != name]
        near = [references[i][0] for i in np.flatnonzero(hits) if i not in exact_ids and references[i][0] != name]
        result[name] = exact, near
    return result


def scan(target, out):
    raw = BASE / "raw"
    rows, profiles, skipped = [], [], []
    for image in sorted(target.glob("*/images/*.jpg")):
        path = image.relative_to(raw).as_posix()
        source_split = image.parent.parent.name
        annotation = image.parent.parent / "labels" / (image.stem + ".txt")
        labels, flags = parse_annotations(annotation.read_text() if annotation.is_file() else "")
        if not annotation.is_file():
            flags.append("missing_annotation")
        row = {"path": path, "split": source_split, "labels": labels, "flags": flags}
        try:
            digest, size, signature = inspect_image(image)
            row.update(sha256=digest, size=size)
            profiles.append((path,digest,signature))
        except (OSError, ValueError):
            flags.append("unreadable_image")
        rows.append(row)

    references = []
    with (BASE / "a14-local/review.csv").open() as stream:
        references += [(r["path"], raw / r["path"]) for r in csv.DictReader(stream)]
    local = BASE / "modern-expansion-local"
    references += [(r["path"], raw / r["path"]) for r in json.loads((local / "intake.json").read_text())]
    old = BASE.parent / "indian_currency"
    old_root = old / "raw/Indian currency dataset v1"
    with (old / "processed/inventory.csv").open() as stream:
        references += [("Kaggle inventory/" + r["path"], old_root / r["path"]) for r in csv.DictReader(stream)]
    new_paths = {row["path"] for row in rows}
    ref_profiles = []
    for name, path in references:
        if name in new_paths:
            continue
        try:
            digest, _, signature = inspect_image(path)
            ref_profiles.append((name,digest,signature))
        except (OSError, ValueError):
            skipped.append(name)
    matches = compare(profiles, profiles + ref_profiles)
    by_name = {row["path"]: row for row in rows}
    exact_reps = {}
    for row in rows:
        name = row["path"]
        exact, near = matches.get(name, ([], []))
        row.update(exact=exact, near=near)
        if row.get("sha256"):
            first = exact_reps.setdefault(row["sha256"],name)
            if first != name:
                row["flags"].append("redundant_exact_copy")
        if any(path not in by_name for path in exact):
            row["flags"].append("prior_exact_match")
    stats = {"source": SOURCE_URL, "export_license": "CC BY 4.0", "version": 1,
             "archive_sha256": ARCHIVE_SHA256, "archive_bytes": ARCHIVE_SIZE, "images": len(rows), "prior_reference_scanned": len(ref_profiles), "prior_reference_skipped": skipped,
             "class_counts": Counter(label for row in rows for label in set(row["labels"])),
             "flags": Counter(flag for row in rows for flag in row["flags"]),
             "resolutions": Counter(str(row.get("size")) for row in rows),
             "near_within_pairs": sum(sum(other in by_name for other in row["near"]) for row in rows)//2,
             "near_prior_pairs": sum(sum(other not in by_name for other in row["near"]) for row in rows),
             "near_cross_split_pairs": sum(sum(other in by_name and by_name[other]["split"] != row["split"] for other in row["near"]) for row in rows)//2,
             "exact_cross_split_groups": sum(len({r["split"],*(by_name[n]["split"] for n in r["exact"] if n in by_name)})>1
                 for r in rows if r.get("sha256") and exact_reps[r["sha256"]]==r["path"])}
    out.mkdir(parents=True)
    (out/"inventory.json").write_text(json.dumps(rows))
    (out/"summary.json").write_text(json.dumps(stats, indent=2))
    import random
    rng = random.Random(42)
    sample = {}
    used = set()
    for label in ("20","200","500","10","50","100","2000"):
        options = [r for r in rows if set(r["labels"]) == {label} and not
                   {"unreadable_image","redundant_exact_copy","prior_exact_match","malformed_annotation",
                    "multiple_annotations"} & set(r["flags"])]
        rng.shuffle(options)
        selected = []
        for row in options:
            original = Path(row["path"]).name.split(".rf.")[0]
            if original in used or set(row["near"]) & {x["path"] for x in selected}:
                continue
            used.add(original)
            selected.append(row)
            if len(selected) == 24:
                break
        sample[label] = [r["path"] for r in selected]
        page = Image.new("RGB",(1080,((len(selected)+5)//6 or 1)*130),"white")
        draw = ImageDraw.Draw(page)
        for i,row in enumerate(selected):
            x,y=i%6*180,i//6*130
            with Image.open(raw / row["path"]) as image:
                page.paste(ImageOps.contain(image,(175,110)),(x,y))
            draw.text((x,y+111),str(i+1),fill="black")
        page.save(out/f"review-{label}.jpg")
    (out/"sample.json").write_text(json.dumps(sample))
    print(json.dumps(stats, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--audit-output", default="roboflow-audit-local",
                        help="fresh directory name under the ignored dataset root")
    parser.add_argument("--reuse-extracted", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.audit_output):
        parser.error("--audit-output must be a simple directory name")
    with args.archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if args.archive.stat().st_size != ARCHIVE_SIZE or digest != ARCHIVE_SHA256:
        parser.error("archive does not match the locally verified v1 ZIP fingerprint")
    target = BASE / "raw/modern-expansion/roboflow-v1"
    output = BASE / args.audit_output
    if output.exists():
        parser.error("choose a fresh audit output directory")
    if not args.reuse_extracted:
        extract(args.archive, target)
    elif any(len(list((target / split / "images").glob("*.jpg"))) != count for split, count in SPLITS.items()):
        parser.error("existing extraction does not have the expected image counts")
    scan(target, output)


if __name__ == "__main__":
    main()
