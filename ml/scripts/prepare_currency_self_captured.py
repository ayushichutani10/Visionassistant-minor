"""Non-destructive, human-approval-gated dataset preparation for self-captured INR photographs.

Reads the audited catalog (`self-captured-proposals.json`) and explicit human review ledger
(`self-captured-decisions.json`), converts readable HEIC/MPO/JPEG/PNG/WebP photographs
non-destructively into EXIF-oriented, API-compatible RGB JPEGs under a fresh output directory,
tracks source -> derived SHA-256 provenance, enforces physical-note and capture-session
leakage prevention, and emits coverage + imbalance diagnostics.

Never modifies original source photographs or existing approved manifests.
Never auto-approves provisional classifications.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

try:
    import pi_heif

    pi_heif.register_heif_opener()
except ImportError:
    pass

from ml.tools.currency_self_captured import (
    API_SUPPORTED_FORMATS,
    MAX_API_DIMENSION,
    _compute_dhash,
    _hamming,
    safe_source_path,
    write_json_atomic,
)

ACTIVE_CLASSES_7 = ("10", "20", "50", "100", "200", "500", "background")
LEGACY_CLASSES_8 = ("10", "20", "50", "100", "200", "500", "2000", "background")
VALID_SPLITS = ("train", "validation", "calibration", "camera_holdout")

MANIFEST_FIELDS = (
    "path",
    "label",
    "split",
    "sha256",
    "source_sha256",
    "source_path",
    "source",
    "category",
    "physical_id",
    "session_id",
    "series",
    "legal_tender",
    "circulation",
    "side",
    "image_quality",
    "width",
    "height",
)

PROVENANCE_FIELDS = (
    "derived_path",
    "derived_sha256",
    "source_path",
    "source_sha256",
    "source_format",
    "source_width",
    "source_height",
    "derived_width",
    "derived_height",
    "label",
    "split",
    "physical_id",
    "session_id",
    "rights",
    "attribution",
    "license",
)


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def convert_to_api_jpeg(
    source_path: Path,
    target_path: Path,
    *,
    max_dimension: int = 2048,
    jpeg_quality: int = 92,
) -> dict[str, Any]:
    """Non-destructively convert a readable photograph to EXIF-oriented, API-compatible RGB JPEG."""
    if not 64 <= max_dimension <= MAX_API_DIMENSION:
        raise ValueError(f"max_dimension must be between 64 and {MAX_API_DIMENSION}")
    if not 70 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be between 70 and 100")

    with Image.open(source_path) as raw:
        raw.load()
        source_format = raw.format or "UNKNOWN"
        oriented = ImageOps.exif_transpose(raw).convert("RGB")
        src_w, src_h = oriented.size
        derived = oriented
        if max(src_w, src_h) > max_dimension:
            derived = oriented.copy()
            derived.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
        der_w, der_h = derived.size
        dhash = _compute_dhash(derived)

        target_path.parent.mkdir(parents=True, exist_ok=True)
        derived.save(target_path, format="JPEG", quality=jpeg_quality, subsampling=0, optimize=True)
        if derived is not oriented:
            derived.close()
        oriented.close()

    with target_path.open("rb") as stream:
        derived_sha = hashlib.file_digest(stream, "sha256").hexdigest()

    return {
        "source_format": source_format,
        "source_width": src_w,
        "source_height": src_h,
        "derived_width": der_w,
        "derived_height": der_h,
        "derived_sha256": derived_sha,
        "dhash": dhash,
    }


def detect_leakage(
    rows: list[dict[str, Any]],
    *,
    dhashes: dict[str, int] | None = None,
    near_dup_threshold: int = 14,
) -> dict[str, Any]:
    """Detect exact-hash, physical-note, capture-session, label, and perceptual cross-split leakage."""
    issues: list[dict[str, Any]] = []

    splits_by_src_sha: dict[str, set[str]] = defaultdict(set)
    splits_by_der_sha: dict[str, set[str]] = defaultdict(set)
    splits_by_note: dict[str, set[str]] = defaultdict(set)
    splits_by_session: dict[str, set[str]] = defaultdict(set)
    labels_by_note: dict[str, set[str]] = defaultdict(set)
    labels_by_sha: dict[str, set[str]] = defaultdict(set)

    for row in rows:
        split = row["split"]
        label = row["label"]
        src_sha = row.get("source_sha256", "")
        der_sha = row.get("sha256", "")
        note = row.get("physical_id", "")
        sess = row.get("session_id", "")

        if src_sha:
            splits_by_src_sha[src_sha].add(split)
            labels_by_sha[src_sha].add(label)
        if der_sha:
            splits_by_der_sha[der_sha].add(split)
        if note:
            splits_by_note[note].add(split)
            labels_by_note[note].add(label)
        if sess:
            splits_by_session[sess].add(split)

    for sha, splits in sorted(splits_by_src_sha.items()):
        if len(splits) > 1:
            issues.append({"kind": "source_sha256_cross_split", "id": sha[:16], "splits": sorted(splits)})
    for sha, splits in sorted(splits_by_der_sha.items()):
        if len(splits) > 1:
            issues.append({"kind": "derived_sha256_cross_split", "id": sha[:16], "splits": sorted(splits)})
    for sha, labels in sorted(labels_by_sha.items()):
        if len(labels) > 1:
            issues.append({"kind": "conflicting_labels_for_sha256", "id": sha[:16], "labels": sorted(labels)})
    for note, splits in sorted(splits_by_note.items()):
        if len(splits) > 1:
            issues.append({"kind": "physical_note_cross_split", "id": note, "splits": sorted(splits)})
    for note, labels in sorted(labels_by_note.items()):
        if len(labels) > 1:
            issues.append({"kind": "conflicting_labels_for_physical_note", "id": note, "labels": sorted(labels)})
    for sess, splits in sorted(splits_by_session.items()):
        if len(splits) > 1:
            issues.append({"kind": "capture_session_cross_split", "id": sess, "splits": sorted(splits)})

    near_matches: list[dict[str, Any]] = []
    if dhashes:
        items = [(row["path"], row["split"], dhashes[row["path"]]) for row in rows if row["path"] in dhashes]
        for i in range(len(items)):
            pa, sa, ha = items[i]
            for j in range(i + 1, len(items)):
                pb, sb, hb = items[j]
                if sa == sb:
                    continue
                dist = _hamming(ha, hb)
                if dist <= near_dup_threshold:
                    near_matches.append({"path_a": pa, "split_a": sa, "path_b": pb, "split_b": sb, "dhash_distance": dist})
                    issues.append({
                        "kind": "perceptual_near_duplicate_cross_split",
                        "path_a": pa,
                        "path_b": pb,
                        "splits": sorted([sa, sb]),
                        "dhash_distance": dist,
                    })

    return {
        "leakage_free": len(issues) == 0,
        "issue_count": len(issues),
        "issues": issues,
        "cross_split_near_duplicates": near_matches,
    }


def build_coverage_report(
    rows: list[dict[str, Any]],
    *,
    active_classes: tuple[str, ...] = ACTIVE_CLASSES_7,
) -> dict[str, Any]:
    """Compute per-split denomination coverage, session/note diversity, and imbalance warnings."""
    overall = Counter(row["label"] for row in rows)
    by_split: dict[str, dict[str, int]] = {}
    notes_by_class: dict[str, set[str]] = defaultdict(set)
    sessions_by_class: dict[str, set[str]] = defaultdict(set)
    sides_by_class: dict[str, Counter[str]] = defaultdict(Counter)
    series_by_class: dict[str, Counter[str]] = defaultdict(Counter)

    for split in VALID_SPLITS:
        subset = [r for r in rows if r["split"] == split]
        if subset:
            by_split[split] = dict(Counter(r["label"] for r in subset))

    for row in rows:
        lbl = row["label"]
        if row.get("physical_id"):
            notes_by_class[lbl].add(row["physical_id"])
        if row.get("session_id"):
            sessions_by_class[lbl].add(row["session_id"])
        sides_by_class[lbl][row.get("side") or "unknown"] += 1
        series_by_class[lbl][row.get("series") or "unknown"] += 1

    warnings: list[str] = []
    missing_classes = [c for c in active_classes if overall.get(c, 0) == 0]
    if missing_classes:
        warnings.append(f"Missing active classes with 0 approved images: {', '.join(missing_classes)}")

    present_counts = [overall[c] for c in active_classes if overall.get(c, 0) > 0]
    imbalance_ratio = round(max(present_counts) / min(present_counts), 2) if len(present_counts) >= 2 else None
    if imbalance_ratio is not None and imbalance_ratio > 4.0:
        warnings.append(f"High class imbalance ratio ({imbalance_ratio}:1 between largest and smallest present class)")

    for c in active_classes:
        cnt = overall.get(c, 0)
        if 0 < cnt < 15:
            warnings.append(f"Low sample count for class '{c}': {cnt} (< 15 minimum recommended)")
        if cnt > 0 and len(sessions_by_class[c]) < 2:
            warnings.append(
                f"Class '{c}' has only {len(sessions_by_class[c])} recorded capture session(s); "
                "at least 2 independent sessions are required for leakage-free evaluation"
            )

    if "validation" not in by_split:
        warnings.append("No validation split rows present")
    if "camera_holdout" not in by_split:
        warnings.append("No independent camera_holdout split rows present")

    return {
        "active_classes": list(active_classes),
        "total_approved_rows": len(rows),
        "overall_counts": {c: overall.get(c, 0) for c in active_classes},
        "counts_by_split": by_split,
        "unique_physical_notes_by_class": {c: len(notes_by_class[c]) for c in active_classes},
        "unique_sessions_by_class": {c: len(sessions_by_class[c]) for c in active_classes},
        "sides_by_class": {c: dict(sides_by_class[c]) for c in active_classes},
        "series_by_class": {c: dict(series_by_class[c]) for c in active_classes},
        "imbalance_ratio": imbalance_ratio,
        "warnings": warnings,
    }


def prepare_approved_dataset(
    *,
    source_root: Path,
    review_dir: Path,
    output_dir: Path,
    max_dimension: int = 2048,
    jpeg_quality: int = 92,
    exclude_2000: bool = True,
    strict_leakage: bool = True,
) -> dict[str, Any]:
    """Build non-destructive derived JPEG copies and validated manifests ONLY from human-confirmed rows."""
    source_root = source_root.resolve(strict=True)
    proposals_path = review_dir / "self-captured-proposals.json"
    decisions_path = review_dir / "self-captured-decisions.json"
    if not proposals_path.is_file():
        raise FileNotFoundError(f"Catalog missing: {proposals_path}")
    if not decisions_path.is_file():
        raise FileNotFoundError(
            f"Human review ledger not found at {decisions_path}. "
            "Complete human verification in the assisted review UI before preparing a dataset."
        )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory must be empty/fresh to prevent overwriting: {output_dir}")

    items = json.loads(proposals_path.read_text(encoding="utf-8"))
    state = json.loads(decisions_path.read_text(encoding="utf-8"))
    decisions: dict[str, dict[str, Any]] = state.get("decisions", {})
    active_classes = ACTIVE_CLASSES_7 if exclude_2000 else LEGACY_CLASSES_8

    skipped = Counter()
    manifest_rows: list[dict[str, Any]] = []
    provenance_rows: list[dict[str, Any]] = []
    dhashes: dict[str, int] = {}
    seen_source_sha: dict[str, str] = {}

    for item in items:
        key = f"{item['sha256']}:{item['path']}"
        review = decisions.get(key)
        if not review:
            skipped["unreviewed"] += 1
            continue
        if review.get("action") != "confirm":
            skipped[f"action_{review.get('action', 'unknown')}"] += 1
            continue
        label = review.get("denomination", "uncertain")
        if label == "uncertain":
            skipped["uncertain_denomination"] += 1
            continue
        if exclude_2000 and label == "2000":
            skipped["excluded_2000_scope"] += 1
            continue
        if label not in active_classes:
            skipped["invalid_label"] += 1
            continue
        if review.get("legal_tender") == "demonetised":
            skipped["demonetised_excluded"] += 1
            continue
        if review.get("image_quality") in {"excessive_blur", "multiple_notes", "heavy_occlusion"}:
            skipped[f"quality_{review['image_quality']}"] += 1
            continue
        split = review.get("partition", "unassigned")
        if split not in VALID_SPLITS:
            skipped[f"partition_{split}"] += 1
            continue

        # Verify original source file hash before reading/converting
        src_path = safe_source_path(source_root, item["path"])
        with src_path.open("rb") as stream:
            actual_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual_sha != item["sha256"]:
            raise ValueError(f"Original photograph hash changed since audit: {item['path']}")

        if actual_sha in seen_source_sha:
            if seen_source_sha[actual_sha] != label:
                raise ValueError(f"Conflicting approved labels for exact duplicate SHA-256: {item['path']}")
            skipped["exact_duplicate_deduped"] += 1
            continue
        seen_source_sha[actual_sha] = label

        rel_derived = Path("images") / split / label / f"{actual_sha[:16]}.jpg"
        derived_file = output_dir / rel_derived
        conv = convert_to_api_jpeg(
            src_path,
            derived_file,
            max_dimension=max_dimension,
            jpeg_quality=jpeg_quality,
        )
        dhashes[rel_derived.as_posix()] = conv["dhash"]

        manifest_rows.append({
            "path": rel_derived.as_posix(),
            "label": label,
            "split": split,
            "sha256": conv["derived_sha256"],
            "source_sha256": actual_sha,
            "source_path": item["path"],
            "source": "Self-captured (Desktop/Currency-Self-Captured)",
            "category": f"self_captured_{label}",
            "physical_id": review.get("physical_id", ""),
            "session_id": review.get("session_id", ""),
            "series": review.get("series", "unknown"),
            "legal_tender": review.get("legal_tender", "unknown"),
            "circulation": review.get("circulation", "unknown"),
            "side": review.get("side", "unknown"),
            "image_quality": review.get("image_quality", "unknown"),
            "width": conv["derived_width"],
            "height": conv["derived_height"],
        })
        provenance_rows.append({
            "derived_path": rel_derived.as_posix(),
            "derived_sha256": conv["derived_sha256"],
            "source_path": item["path"],
            "source_sha256": actual_sha,
            "source_format": conv["source_format"],
            "source_width": conv["source_width"],
            "source_height": conv["source_height"],
            "derived_width": conv["derived_width"],
            "derived_height": conv["derived_height"],
            "label": label,
            "split": split,
            "physical_id": review.get("physical_id", ""),
            "session_id": review.get("session_id", ""),
            "rights": "self_captured_human_confirmed",
            "attribution": item.get("attribution", "Ayushi (self-captured)"),
            "license": "Project self-captured photograph (author permission)",
        })

    if not manifest_rows:
        raise ValueError(
            "No human-confirmed photographs assigned to train/validation/calibration/camera_holdout were found. "
            f"Skipped counts: {dict(skipped)}"
        )

    leakage = detect_leakage(manifest_rows, dhashes=dhashes)
    if strict_leakage and not leakage["leakage_free"]:
        raise ValueError(f"Cross-split leakage detected ({leakage['issue_count']} issues): {leakage['issues'][:5]}")

    coverage = build_coverage_report(manifest_rows, active_classes=active_classes)

    manifests_dir = output_dir / "manifests"
    manifest_hashes: dict[str, str] = {}
    for split in VALID_SPLITS:
        split_rows = [r for r in manifest_rows if r["split"] == split]
        if split_rows:
            m_path = manifests_dir / f"{split}.csv"
            _write_csv(m_path, MANIFEST_FIELDS, split_rows)
            manifest_hashes[f"{split}.csv"] = hashlib.sha256(m_path.read_bytes()).hexdigest()

    prov_path = output_dir / "provenance.csv"
    _write_csv(prov_path, PROVENANCE_FIELDS, provenance_rows)

    dataset_meta = {
        "generated_utc": datetime.now(tz=timezone.utc).isoformat(),
        "source_root": str(source_root),
        "exclude_2000": exclude_2000,
        "class_to_index": {lbl: idx for idx, lbl in enumerate(active_classes)},
        "max_dimension": max_dimension,
        "jpeg_quality": jpeg_quality,
        "manifest_sha256": manifest_hashes,
        "provenance_sha256": hashlib.sha256(prov_path.read_bytes()).hexdigest(),
        "skipped": dict(skipped),
        "leakage": leakage,
        "coverage": coverage,
    }
    write_json_atomic(output_dir / "dataset.json", dataset_meta)
    write_json_atomic(output_dir / "coverage_report.json", coverage)
    return dataset_meta


def validate_prepared_dataset(dataset_dir: Path) -> dict[str, Any]:
    """Verify derived image hashes, API format/dimension compatibility, and zero cross-split leakage."""
    meta = json.loads((dataset_dir / "dataset.json").read_text(encoding="utf-8"))
    all_rows: list[dict[str, Any]] = []
    dhashes: dict[str, int] = {}
    integrity_errors: list[str] = []

    for split_file, expected_sha in meta["manifest_sha256"].items():
        m_path = dataset_dir / "manifests" / split_file
        if not m_path.is_file():
            integrity_errors.append(f"Missing manifest: {split_file}")
            continue
        actual_sha = hashlib.sha256(m_path.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            integrity_errors.append(f"Manifest hash mismatch: {split_file}")
        with m_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                all_rows.append(row)
                img_path = (dataset_dir / row["path"]).resolve()
                if not img_path.is_relative_to(dataset_dir.resolve()) or not img_path.is_file():
                    integrity_errors.append(f"Missing derived image: {row['path']}")
                    continue
                with img_path.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != row["sha256"]:
                        integrity_errors.append(f"Derived image hash mismatch: {row['path']}")
                with Image.open(img_path) as im:
                    im.load()
                    if im.format not in API_SUPPORTED_FORMATS or max(im.size) > MAX_API_DIMENSION:
                        integrity_errors.append(f"Derived image not API-compatible: {row['path']}")
                    dhashes[row["path"]] = _compute_dhash(im.convert("RGB"))

    leakage = detect_leakage(all_rows, dhashes=dhashes)
    return {
        "valid": len(integrity_errors) == 0 and leakage["leakage_free"],
        "rows_checked": len(all_rows),
        "integrity_errors": integrity_errors,
        "leakage": leakage,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Prepare derived JPEGs and manifests from human-confirmed decisions")
    p_prep.add_argument("--source", type=Path, required=True)
    p_prep.add_argument("--review-dir", type=Path, required=True)
    p_prep.add_argument("--output", type=Path, required=True)
    p_prep.add_argument("--max-dimension", type=int, default=2048)
    p_prep.add_argument("--jpeg-quality", type=int, default=92)
    p_prep.add_argument("--include-2000", action="store_true", help="Include withdrawn 2000 class (excluded by default)")

    p_val = sub.add_parser("validate", help="Validate prepared manifests, SHA-256 hashes, and leakage isolation")
    p_val.add_argument("--dataset-dir", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare_approved_dataset(
            source_root=args.source,
            review_dir=args.review_dir,
            output_dir=args.output,
            max_dimension=args.max_dimension,
            jpeg_quality=args.jpeg_quality,
            exclude_2000=not args.include_2000,
        )
    else:
        result = validate_prepared_dataset(args.dataset_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
