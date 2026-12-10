"""Audit currency images and build deterministic group-aware CSV splits."""

import argparse
import csv
import hashlib
import io
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

CLASSES = ("10", "20", "50", "100", "200", "500", "2000", "background")
SOURCE_SPLITS = ("training", "validation", "test")
SPLITS = ("train", "validation", "test")
RATIOS = (0.70, 0.15, 0.15)
PHASH_DISTANCE = 8
DHASH_DISTANCE = 10
SESSION_GAP_SECONDS = 30
DATA = Path("ml/datasets/indian_currency")


@dataclass
class Record:
    path: str
    source_split: str
    label: str
    sha256: str
    width: int = 0
    height: int = 0
    format: str = ""
    error: str = ""
    capture: tuple[str, str, datetime] | None = None
    duplicate_group: str = ""
    group: str = ""
    disposition: str = ""
    split: str = ""


def as_hash(bits):
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def fingerprints(image):
    gray = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS))

    def pair(view):
        low = cv2.dct(np.asarray(view, dtype=np.float32))[:8, :8].ravel()
        phash = as_hash(low > np.median(low[1:])) & ((1 << 63) - 1)
        small = cv2.resize(view, (9, 8), interpolation=cv2.INTER_AREA)
        return phash, as_hash(small[:, 1:] > small[:, :-1])

    return tuple(pair(np.rot90(view, turns)) for view in (gray, np.fliplr(gray)) for turns in range(4))


def capture_metadata(image):
    exif = image.getexif()
    make, model = (str(exif.get(tag, "")).strip().casefold() for tag in (271, 272))
    timestamp = exif.get_ifd(34665).get(36867)
    if make and model and isinstance(timestamp, str):
        try:
            return make, model, datetime.strptime(timestamp.strip(), "%Y:%m:%d %H:%M:%S")
        except ValueError:
            return None
    return None


def inventory(root):
    records = []
    signatures = {}
    decoded = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == ".DS_Store":
            continue
        relative = path.relative_to(root)
        parts = relative.parts
        source = parts[0] if parts[0] in SOURCE_SPLITS else "unknown"
        label = parts[1].lower() if source in {"training", "validation"} and len(parts) == 3 else ""
        record = Record(relative.as_posix(), source, label if label in CLASSES else "", "")
        records.append(record)
        try:
            data = path.read_bytes()
            record.sha256 = hashlib.sha256(data).hexdigest()
            if previous := decoded.get(record.sha256):
                record.width, record.height = previous.width, previous.height
                record.format, record.capture, record.error = previous.format, previous.capture, previous.error
                continue
            decoded[record.sha256] = record
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                record.format = image.format
                record.capture = capture_metadata(image)
                oriented = ImageOps.exif_transpose(image)
                record.width, record.height = oriented.size
                signatures[record.sha256] = fingerprints(oriented)
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
            record.error = f"{type(exc).__name__}: {exc}"
    return records, signatures


def duplicate_groups(records, signatures):
    by_hash = defaultdict(list)
    for record in records:
        if not record.error:
            by_hash[record.sha256].append(record)
    parent = {key: key for key in by_hash}

    def find(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    near_edges = []
    keys = list(by_hash)
    variants = np.asarray([signatures[key] for key in keys], dtype=np.uint64)
    for i, left in enumerate(keys):
        p_distance = np.bitwise_count(variants[i + 1:, :, 0] ^ variants[i, 0, 0])
        d_distance = np.bitwise_count(variants[i + 1:, :, 1] ^ variants[i, 0, 1])
        matches = (p_distance <= PHASH_DISTANCE) & (d_distance <= DHASH_DISTANCE)
        for offset in np.flatnonzero(matches.any(axis=1)):
            rotation = int(matches[offset].argmax())
            right = keys[i + 1 + offset]
            near_edges.append((left, right, int(p_distance[offset, rotation]), int(d_distance[offset, rotation]), rotation))
            parent[find(right)] = find(left)

    groups = defaultdict(list)
    for key, members in by_hash.items():
        groups[find(key)].extend(members)
    for members in groups.values():
        group = hashlib.sha256(min(row.path for row in members).encode()).hexdigest()[:16]
        for row in members:
            row.group = group
            row.duplicate_group = group
    return by_hash, groups, near_edges


def read_review(path, records):
    if not path.exists():
        return {}
    known = {row.path for row in records}
    with path.open(newline="") as stream:
        review = {row["path"]: row["reason"] for row in csv.DictReader(stream)}
    if unknown := review.keys() - known:
        raise ValueError(f"Review entries do not exist in this dataset: {sorted(unknown)}")
    return review


def assign_splits(records, groups, review, seed):
    usable = defaultdict(list)
    conflict_groups = set()
    for members in groups.values():
        labels = {row.label for row in members if row.label}
        if len(labels) > 1:
            conflict_groups.add(members[0].group)
        reviewed_group = any(row.path in review for row in members)
        kept_hashes = set()
        # Prefer a labeled original-training copy over its original-validation copy.
        ranked = sorted(members, key=lambda row: (row.source_split != "training", row.path))
        for row in ranked:
            if not row.label:
                row.disposition = "unlabeled_original_test" if row.source_split == "test" else "missing_label"
            elif row.path in review:
                row.disposition = "manual_label_exclusion"
            elif row.group in conflict_groups:
                row.disposition = "conflicting_label_group"
            elif reviewed_group:
                row.disposition = "related_to_manual_exclusion"
            elif row.sha256 in kept_hashes:
                row.disposition = "exact_duplicate"
            else:
                row.disposition = "kept"
                kept_hashes.add(row.sha256)
                usable[row.group].append(row)

    for row in records:
        if row.error:
            row.disposition = "unreadable"

    # Time-linked groups can contain several denominations. Only visual duplicate
    # components are used to detect conflicting labels.
    parent = {group: group for group in usable}

    def find(group):
        while group != parent[group]:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    cameras = defaultdict(list)
    # Include metadata from exact copies of kept images as possible session links.
    kept_hashes = {row.sha256 for members in usable.values() for row in members}
    for row in records:
        if row.capture and row.sha256 in kept_hashes and row.group in usable:
            make, model, timestamp = row.capture
            cameras[make, model].append((timestamp, row.group))

    session_links = 0
    for captures in cameras.values():
        previous = None
        for timestamp, group in sorted(captures):
            if previous and (timestamp - previous[0]).total_seconds() <= SESSION_GAP_SECONDS:
                first, second = find(previous[1]), find(group)
                if first != second:
                    parent[second] = first
                    session_links += 1
            previous = timestamp, group

    related = defaultdict(list)
    for group, members in usable.items():
        related[find(group)].extend(members)
    assignments = balance_groups(list(related.values()), seed)
    for members, index in zip(related.values(), assignments, strict=True):
        group = min(row.group for row in members)
        for row in members:
            row.group = group
            row.split = SPLITS[index]
    return conflict_groups, session_links


def balance_groups(groups, seed):
    """Minimize squared per-class ratio error while keeping entire groups together."""
    profiles = [Counter(row.label for row in members) for members in groups]
    totals = Counter(row.label for members in groups for row in members)
    if any(sum(label in profile for profile in profiles) < len(SPLITS) for label in CLASSES):
        raise ValueError("A class has too few independent groups for all three splits")

    def cost(index, label, count):
        return (count / totals[label] - RATIOS[index]) ** 2 + (count == 0)

    def change(index, profile, direction):
        return sum(
            cost(index, label, counts[index][label] + direction * size)
            - cost(index, label, counts[index][label])
            for label, size in profile.items()
        )

    rng = random.Random(seed)
    best_score = float("inf")
    for _ in range(8):
        counts = [Counter() for _ in SPLITS]
        order = list(range(len(groups)))
        rng.shuffle(order)
        order.sort(key=lambda i: -sum(size / totals[label] for label, size in profiles[i].items()))
        assignment = [0] * len(groups)
        for i in order:
            profile = profiles[i]
            index = min(range(len(SPLITS)), key=lambda j: change(j, profile, 1))
            assignment[i] = index
            counts[index].update(profile)
        for _ in range(4):
            rng.shuffle(order)
            for i in order:
                profile = profiles[i]
                old = assignment[i]
                candidates = [j for j in range(len(SPLITS)) if j != old]
                new = min(candidates, key=lambda j: change(j, profile, 1))
                if change(old, profile, -1) + change(new, profile, 1) < -1e-12:
                    counts[old].subtract(profile)
                    counts[new].update(profile)
                    assignment[i] = new
        score = sum(cost(j, label, count[label]) for j, count in enumerate(counts) for label in CLASSES)
        if score < best_score:
            best_score = score
            best = assignment
    for index in range(len(SPLITS)):
        labels = {label for profile, split in zip(profiles, best, strict=True) if split == index for label in profile}
        if labels != set(CLASSES):
            raise ValueError(f"Could not allocate all classes to {SPLITS[index]} without splitting a related group")
    return best


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def cross_split(members):
    return len({row.source_split for row in members}) > 1


def summarize(records, by_hash, groups, near_edges, conflicts, session_links, seed):
    exact = [members for members in by_hash.values() if len(members) > 1]
    near = [members for members in groups.values() if len({row.sha256 for row in members}) > 1]
    test = [row for row in records if row.source_split == "test"]
    known_names = {Path(row.path).name for row in records if row.label}
    readable = [row for row in records if not row.error]
    splits_by_group = defaultdict(set)
    for row in records:
        if row.split:
            splits_by_group[row.group].add(row.split)
    assert all(len(splits) == 1 for splits in splits_by_group.values())
    final = [row for row in records if row.split]
    assert len({row.sha256 for row in final}) == len(final)
    dimensions = Counter((row.width, row.height) for row in readable)

    exact_cross = [members for members in exact if cross_split(members)]
    test_exact = sum(any(ref.label for ref in by_hash.get(row.sha256, [])) for row in test)
    related_test_paths = {row.path for members in groups.values() if any(ref.label for ref in members)
                          for row in members if row.source_split == "test"}
    test_related = len(related_test_paths)
    return {
        "seed": seed,
        "files": len(records),
        "source_counts": dict(Counter(row.source_split for row in records)),
        "source_class_counts": {
            label: {split: sum(row.label == label and row.source_split == split for row in records)
                    for split in SOURCE_SPLITS}
            for label in CLASSES
        },
        "formats": dict(Counter(row.format for row in readable)),
        "width_min_median_max": [min(row.width for row in readable), statistics.median(row.width for row in readable),
                                 max(row.width for row in readable)],
        "height_min_median_max": [min(row.height for row in readable), statistics.median(row.height for row in readable),
                                  max(row.height for row in readable)],
        "common_dimensions": [[w, h, count] for (w, h), count in dimensions.most_common(8)],
        "dispositions": dict(Counter(row.disposition for row in records)),
        "exact_groups": len(exact),
        "exact_duplicate_files_beyond_first": sum(len(members) - 1 for members in exact),
        "exact_cross_source_groups": len(exact_cross),
        "exact_conflicting_label_groups": sum(len({row.label for row in members if row.label}) > 1 for members in exact),
        "near_candidate_edges": len(near_edges),
        "near_components": len(near),
        "near_cross_source_components": sum(cross_split(members) for members in near),
        "near_cross_source_edges": sum(
            len({row.source_split for row in by_hash[left] + by_hash[right]}) > 1
            and any(a.source_split != b.source_split for a in by_hash[left] for b in by_hash[right])
            for left, right, *_ in near_edges
        ),
        "conflicting_components": len(conflicts),
        "largest_component": max(map(len, groups.values())),
        "largest_retained_group": max(Counter(row.group for row in final).values()),
        "with_camera_capture_time": sum(row.capture is not None for row in readable),
        "session_component_merges": session_links,
        "source_test_same_basename": sum(Path(row.path).name in known_names for row in test),
        "source_test_exact_labeled_match": test_exact,
        "source_test_labeled_component": test_related,
        "final_split_counts": {split: sum(row.split == split for row in final) for split in SPLITS},
        "final_class_counts": {
            label: {split: sum(row.label == label and row.split == split for row in final) for split in SPLITS}
            for label in CLASSES
        },
    }


def save_outputs(output, records, by_hash, groups, edges, summary, review):
    output.mkdir(parents=True, exist_ok=True)
    columns = ("path", "label", "split", "group", "sha256", "source_split", "width", "height", "format")
    for split in SPLITS:
        write_csv(output / f"{split}.csv", columns, (
            [getattr(row, field) for field in columns] for row in records if row.split == split
        ))
    write_csv(output / "inventory.csv", (*columns, "duplicate_group", "disposition", "error", "review_reason"), (
        (*[getattr(row, field) for field in columns], row.duplicate_group, row.disposition, row.error,
         review.get(row.path, ""))
        for row in records
    ))
    write_csv(output / "near_duplicates.csv", (
        "sha256_a", "sha256_b", "example_a", "example_b", "phash_distance", "dhash_distance", "transform_b",
    ), ((left, right, by_hash[left][0].path, by_hash[right][0].path, p, d,
         f"{'mirror+' if transform >= 4 else ''}{90 * (transform % 4)}deg_ccw")
        for left, right, p, d, transform in edges))
    by_group = {members[0].duplicate_group: members for members in groups.values()}
    known_names = {Path(row.path).name for row in records if row.label}
    write_csv(output / "original_test_audit.csv", (
        "path", "same_basename_present", "exact_labeled_paths", "visual_component_labels",
    ), (
        (row.path, Path(row.path).name in known_names,
         "|".join(ref.path for ref in by_hash.get(row.sha256, []) if ref.label),
         "|".join(sorted({ref.label for ref in by_group.get(row.duplicate_group, []) if ref.label})))
        for row in records if row.source_split == "test"
    ))
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


def draw_grid(root, rows, target):
    cell_width, cell_height = 200, 140
    canvas = Image.new("RGB", (5 * cell_width, len(rows) * cell_height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, row in enumerate(rows):
        for column, record in enumerate(row):
            x, y = column * cell_width, index * cell_height
            with Image.open(root / record.path) as image:
                thumb = ImageOps.contain(ImageOps.exif_transpose(image).convert("RGB"), (190, 112))
            canvas.paste(thumb, (x + (cell_width - thumb.width) // 2, y))
            caption = f"{record.label or 'unlabeled'} · {Path(record.path).name}"
            draw.text((x + 6, y + 115), caption, fill="black")
    canvas.save(target, quality=85)


def draw_charts(summary, reports):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 4.1), layout="constrained")
    FigureCanvasAgg(figure)
    for axis, field, splits, title in zip(
        figure.subplots(1, 2, sharey=True),
        ("source_class_counts", "final_class_counts"),
        (SOURCE_SPLITS[:2], SPLITS),
        ("Original labeled images", "Prepared manifest rows"),
    ):
        bottom = np.zeros(len(CLASSES), dtype=int)
        for split, color in zip(splits, ("#315c8a", "#d58936", "#238374")):
            values = [summary[field][label][split] for label in CLASSES]
            axis.bar(CLASSES, values, bottom=bottom, label=split, color=color)
            bottom += values
        axis.set_title(title)
        axis.set_ylabel("Images")
        axis.tick_params(axis="x", rotation=30)
        axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(splits), frameon=False)
    figure.savefig(reports / "currency_class_distribution.png", dpi=140)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DATA / "raw/Indian currency dataset v1")
    parser.add_argument("--output", type=Path, default=DATA / "processed")
    parser.add_argument("--reports", type=Path, default=Path("ml/reports"))
    parser.add_argument("--review", type=Path, default=Path(__file__).with_name("currency_label_review.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.raw.is_dir():
        parser.error(f"raw dataset directory does not exist: {args.raw}")
    records, signatures = inventory(args.raw)
    print(f"Inventoried {len(records)} files", file=sys.stderr)
    by_hash, groups, edges = duplicate_groups(records, signatures)
    print(f"Found {len(edges)} perceptual candidate pairs", file=sys.stderr)
    review = read_review(args.review, records)
    conflicts, session_links = assign_splits(records, groups, review, args.seed)
    summary = summarize(records, by_hash, groups, edges, conflicts, session_links, args.seed)
    save_outputs(args.output, records, by_hash, groups, edges, summary, review)
    args.reports.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    rows = []
    for label in CLASSES:
        examples = {}
        for row in records:
            if row.label == label and row.split:
                examples.setdefault(row.group, row)
        rows.append(rng.sample(list(examples.values()), min(5, len(examples))))
    draw_grid(args.raw, rows, args.reports / "currency_class_grid.jpg")
    test = [row for row in records if row.source_split == "test" and not row.error]
    if test:
        sample = rng.sample(test, min(15, len(test)))
        draw_grid(args.raw, [sample[i:i + 5] for i in range(0, len(sample), 5)],
                  args.reports / "currency_original_test_grid.jpg")
    draw_charts(summary, args.reports)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
