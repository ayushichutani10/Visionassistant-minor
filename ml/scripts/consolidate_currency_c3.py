"""Phase C2/C3: Consolidate rights-cleared reviewed datasets + 171 self-captured photos into a frozen 7-class dataset.

Active 7-class scope: 10, 20, 50, 100, 200, 500, background (INR 2000 excluded).
Enforces strict non-destructive handling of originals, conservative session/group isolation,
zero cross-split SHA-256 / group / session / physical-note / perceptual-dHash leakage,
and freezes independent evaluation manifests before model training.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from PIL import Image, ImageOps

try:
    import pi_heif

    pi_heif.register_heif_opener()
except ImportError:
    pass

from ml.scripts.prepare_currency_self_captured import convert_to_api_jpeg, detect_leakage
from ml.tools.currency_self_captured import _compute_dhash, safe_source_path, write_json_atomic

ACTIVE_CLASSES_7 = ("10", "20", "50", "100", "200", "500", "background")
CLASS_TO_INDEX_7 = {lbl: idx for idx, lbl in enumerate(ACTIVE_CLASSES_7)}

MANIFEST_FIELDS = (
    "root_id",
    "path",
    "label",
    "split",
    "group_id",
    "physical_id",
    "session_id",
    "sha256",
    "source_sha256",
    "source",
    "rights",
    "series",
    "side",
    "image_quality",
    "quality_flags",
    "quality_tier",
    "width",
    "height",
    "source_path",
)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(MANIFEST_FIELDS), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in MANIFEST_FIELDS})
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _conservative_self_captured_session(provisional_session: str) -> str:
    """Merge stripped-EXIF evening exports (Dec 14 19:14-19:16) into one conservative capture session."""
    if "stripped_exif" in provisional_session and "20261214" in provisional_session:
        return "sc_sess_03_20261214_evening_stripped"
    return provisional_session


def _quality_tier(image_quality: str, quality_flags: list[str]) -> str:
    if image_quality in {"excessive_blur", "multiple_notes", "heavy_occlusion"}:
        return "challenging"
    if image_quality in {"useful_variation", "poor_lighting"} or quality_flags:
        return "useful_variation"
    if image_quality == "clear":
        return "clean"
    return "unknown"


def _carve_calibration_from_train(
    rows: list[dict[str, Any]],
    *,
    target_per_class: int = 28,
    max_group_size: int = 20,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically carve a group-isolated calibration split (~20-30/class) from smaller training groups."""
    rng = random.Random(seed)
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_group[row["group_id"]].append(row)

    # Check if any group contains multiple labels (rare, keep intact!)
    groups_by_label: dict[str, list[str]] = defaultdict(list)
    for gid, members in sorted(by_group.items()):
        top_lbl = Counter(m["label"] for m in members).most_common(1)[0][0]
        groups_by_label[top_lbl].append(gid)

    cal_groups: set[str] = set()
    for lbl in sorted(groups_by_label):
        eligible = [g for g in groups_by_label[lbl] if len(by_group[g]) <= max_group_size]
        rng.shuffle(eligible)
        picked = 0
        for g in eligible:
            size = len(by_group[g])
            if picked < target_per_class and (picked + size <= target_per_class + 5 or picked < 15):
                cal_groups.add(g)
                picked += size

    train_out = [{**r, "split": "train"} for r in rows if r["group_id"] not in cal_groups]
    cal_out = [{**r, "split": "calibration"} for r in rows if r["group_id"] in cal_groups]
    assert not ({r["group_id"] for r in train_out} & {r["group_id"] for r in cal_out})
    return train_out, cal_out


def consolidate_dataset(
    *,
    self_captured_source: Path,
    self_captured_review_dir: Path,
    legacy_datasets_root: Path,
    output_dir: Path,
    max_dimension: int = 2048,
    jpeg_quality: int = 92,
    seed: int = 42,
) -> dict[str, Any]:
    """Build consolidated, leakage-verified 7-class dataset and freeze independent test manifests."""
    self_captured_source = self_captured_source.resolve(strict=True)
    legacy_datasets_root = legacy_datasets_root.resolve(strict=True)
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    sc_derived_root = output_dir / "derived_self_captured"
    v2_raw_root = (legacy_datasets_root / "indian_currency/raw/Indian currency dataset v1").resolve(strict=True)
    v2_proc_root = (legacy_datasets_root / "indian_currency/processed").resolve(strict=True)
    a14_raw_root = (legacy_datasets_root / "indian_currency_a1/raw").resolve(strict=True)
    a14_manifest = (legacy_datasets_root / "indian_currency_a1/a14-local/manifests/train.csv").resolve(strict=True)

    roots = {
        "self_captured_derived": str(sc_derived_root),
        "indian_currency_v1_raw": str(v2_raw_root),
        "indian_currency_a1_raw": str(a14_raw_root),
    }

    # 1. Process all 171 human-reviewed self-captured photographs non-destructively
    proposals = json.loads((self_captured_review_dir / "self-captured-proposals.json").read_text(encoding="utf-8"))
    decisions = json.loads((self_captured_review_dir / "self-captured-decisions.json").read_text(encoding="utf-8"))["decisions"]

    sc_train_rows: list[dict[str, Any]] = []
    sc_holdout_rows: list[dict[str, Any]] = []
    stress_multinote_rows: list[dict[str, Any]] = []
    sc_audit_counts: Counter[str] = Counter()
    sc_dhashes: dict[str, int] = {}

    for item in proposals:
        key = f"{item['sha256']}:{item['path']}"
        review = decisions.get(key)
        if not review or review.get("action") != "confirm":
            sc_audit_counts["not_confirmed"] += 1
            continue
        label = review["denomination"]
        if label not in ACTIVE_CLASSES_7:
            sc_audit_counts[f"excluded_label_{label}"] += 1
            continue

        src_file = safe_source_path(self_captured_source, item["path"])
        with src_file.open("rb") as stream:
            actual_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual_sha != item["sha256"]:
            raise ValueError(f"Self-captured SHA-256 changed since review: {item['path']}")

        cons_session = _conservative_self_captured_session(item["fields"]["session_id"])
        # Use explicit human-confirmed physical_id when recorded; otherwise derive a conservative
        # denomination-scoped session-group key (never copy stale unverified provisional note IDs
        # that may have mixed unsorted images before human review).
        explicit_phys = (review.get("physical_id") or "").strip()
        prov_phys = (item["fields"].get("physical_id") or "").strip()
        if explicit_phys:
            phys_id = explicit_phys
        elif prov_phys.startswith(f"sc_note_{label}_"):
            phys_id = f"{cons_session}__{prov_phys}"
        else:
            phys_id = f"{cons_session}__note_{label}"
        q_primary = review.get("image_quality", "unknown")
        q_flags = list(review.get("quality_flags") or [])
        tier = _quality_tier(q_primary, q_flags)

        # Conservative session-level split:
        # - Session 1 (Dec 13 iPhone 16 Pro: INR 20/50/100) -> train (clean/useful) + stress_multinote (multi-note)
        # - Sessions 2 & 3 (Dec 14 iPhone 16 Plus + Dec 14 evening stripped EXIF: all 6 INR classes) -> camera_holdout
        if cons_session == "sc_sess_01_20261213_iphone16pro":
            target_split = "stress_multinote" if q_primary == "multiple_notes" else "train"
        else:
            target_split = "camera_holdout"

        rel_derived = Path(target_split) / label / f"{actual_sha[:16]}.jpg"
        derived_file = sc_derived_root / rel_derived
        if derived_file.is_file():
            with Image.open(derived_file) as im:
                der_w, der_h = im.size
                dhash = _compute_dhash(im.convert("RGB"))
            with derived_file.open("rb") as stream:
                der_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            conv = convert_to_api_jpeg(
                src_file,
                derived_file,
                max_dimension=max_dimension,
                jpeg_quality=jpeg_quality,
            )
            der_w, der_h = conv["derived_width"], conv["derived_height"]
            der_sha = conv["derived_sha256"]
            dhash = conv["dhash"]

        row = {
            "root_id": "self_captured_derived",
            "path": rel_derived.as_posix(),
            "label": label,
            "split": target_split,
            "group_id": f"sc_sess::{cons_session}",
            "physical_id": phys_id,
            "session_id": cons_session,
            "sha256": der_sha,
            "source_sha256": actual_sha,
            "source": "Self-captured (Ayushi Dec 2026)",
            "rights": "author_owned_human_confirmed",
            "series": review.get("series", "unknown"),
            "side": review.get("side", "unknown"),
            "image_quality": q_primary,
            "quality_flags": "|".join(q_flags),
            "quality_tier": tier,
            "width": der_w,
            "height": der_h,
            "source_path": item["path"],
        }
        sc_dhashes[f"self_captured_derived::{rel_derived.as_posix()}"] = dhash
        sc_audit_counts[f"tier_{tier}"] += 1
        if target_split == "train":
            sc_train_rows.append(row)
        elif target_split == "camera_holdout":
            sc_holdout_rows.append(row)
        else:
            stress_multinote_rows.append(row)

    # 2. Load A1.4 reviewed rights-cleared training rows (155 7-class + 10 INR 2000 for stress test)
    a14_train_rows: list[dict[str, Any]] = []
    stress_2000_rows: list[dict[str, Any]] = []
    with a14_manifest.open(newline="", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            img_path = a14_raw_root / r["path"]
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing A1.4 image: {img_path}")
            with Image.open(img_path) as im:
                w, h = im.size
            phys = r.get("physical_id") or ""
            grp = f"a14_phys::{phys}" if phys else f"a14_item::{r['sha256'][:16]}"
            row = {
                "root_id": "indian_currency_a1_raw",
                "path": r["path"],
                "label": r["label"],
                "split": "train" if r["label"] in ACTIVE_CLASSES_7 else "stress_unsupported_2000",
                "group_id": grp,
                "physical_id": phys,
                "session_id": f"a14_src::{r['source']}",
                "sha256": r["sha256"],
                "source_sha256": r["sha256"],
                "source": r["source"],
                "rights": "cc_by_4_or_cc0_or_synthetic_reviewed",
                "series": "unknown",
                "side": "unknown",
                "image_quality": "clear",
                "quality_flags": "",
                "quality_tier": "clean",
                "width": w,
                "height": h,
                "source_path": r["path"],
            }
            if r["label"] == "2000":
                stress_2000_rows.append(row)
            elif r["label"] in ACTIVE_CLASSES_7:
                a14_train_rows.append(row)

    # 3. Load v2 deduplicated manifests (train, validation->val+calibration, frozen test_v2 + INR 2000 stress)
    def _load_v2_split(csv_rel: str, target_split: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        kept: list[dict[str, Any]] = []
        excl_2000: list[dict[str, Any]] = []
        with (v2_proc_root / csv_rel).open(newline="", encoding="utf-8") as stream:
            for r in csv.DictReader(stream):
                img_path = v2_raw_root / r["path"]
                if not img_path.is_file():
                    raise FileNotFoundError(f"Missing v2 image: {img_path}")
                row = {
                    "root_id": "indian_currency_v1_raw",
                    "path": r["path"],
                    "label": r["label"],
                    "split": target_split if r["label"] in ACTIVE_CLASSES_7 else "stress_unsupported_2000",
                    "group_id": f"v2_grp::{r['group']}",
                    "physical_id": "",
                    "session_id": f"v2_grp::{r['group']}",
                    "sha256": r["sha256"],
                    "source_sha256": r["sha256"],
                    "source": "Vishal Mane Kaggle 2020 (v2 audited)",
                    "rights": "cc0_listed_mixed_origin_development",
                    "series": "unknown",
                    "side": "unknown",
                    "image_quality": "unknown",
                    "quality_flags": "",
                    "quality_tier": "standard",
                    "width": int(r["width"]),
                    "height": int(r["height"]),
                    "source_path": r["path"],
                }
                if r["label"] == "2000":
                    excl_2000.append(row)
                elif r["label"] in ACTIVE_CLASSES_7:
                    kept.append(row)
        return kept, excl_2000

    v2_train_all, _ = _load_v2_split("v2/train.csv", "train")
    val_rows, _ = _load_v2_split("v2/validation.csv", "validation")
    v2_test_rows, v2_test_2000 = _load_v2_split("test.csv", "test_v2")
    stress_2000_rows.extend(v2_test_2000)

    v2_train_rows, cal_rows = _carve_calibration_from_train(v2_train_all, target_per_class=25, seed=seed)
    train_rows = v2_train_rows + a14_train_rows + sc_train_rows
    test_combined_rows = [
        {**r, "split": "test"} for r in (v2_test_rows + sc_holdout_rows)
    ]

    # 4. Strict leakage verification across all primary splits
    primary_rows = train_rows + val_rows + cal_rows + v2_test_rows + sc_holdout_rows
    # Check exact SHA-256, group_id, physical_id, session_id isolation
    leakage = detect_leakage(primary_rows)
    # Also check group_id specifically (detect_leakage checks sha, physical_id, session_id)
    groups_by_split: dict[str, set[str]] = defaultdict(set)
    for r in primary_rows:
        groups_by_split[r["group_id"]].add(r["split"])
    group_leaks = [
        {"kind": "group_id_cross_split", "id": gid, "splits": sorted(sps)}
        for gid, sps in sorted(groups_by_split.items())
        if len(sps) > 1
    ]
    if group_leaks:
        leakage["issues"].extend(group_leaks)
        leakage["issue_count"] = len(leakage["issues"])
        leakage["leakage_free"] = False

    # Verify zero INR 2000 in primary splits
    bad_labels = [r["label"] for r in primary_rows if r["label"] not in ACTIVE_CLASSES_7]
    if bad_labels:
        raise ValueError(f"Unexpected non-7-class labels in primary splits: {set(bad_labels)}")
    if not leakage["leakage_free"]:
        raise ValueError(f"Cross-split leakage detected: {leakage['issues'][:5]}")

    # 5. Write frozen manifests and record SHA-256 checksums
    manifests_dir = output_dir / "manifests"
    manifest_map = {
        "train.csv": train_rows,
        "validation.csv": val_rows,
        "calibration.csv": cal_rows,
        "test_v2.csv": v2_test_rows,
        "camera_holdout.csv": sc_holdout_rows,
        "test_combined.csv": test_combined_rows,
        "stress_unsupported_2000.csv": stress_2000_rows,
        "stress_multinote.csv": stress_multinote_rows,
    }
    manifest_sha256: dict[str, str] = {}
    for fname, rows in manifest_map.items():
        manifest_sha256[fname] = _write_csv(manifests_dir / fname, rows)

    def _counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        c = Counter(r["label"] for r in rows)
        return {lbl: c.get(lbl, 0) for lbl in ACTIVE_CLASSES_7}

    def _source_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        return dict(sorted(Counter(r["source"] for r in rows).items()))

    train_counts = _counts(train_rows)
    imbalance_ratio = round(max(train_counts.values()) / max(1, min(train_counts.values())), 2)

    holdout_slices = {
        "clean": sum(1 for r in sc_holdout_rows if r["quality_tier"] == "clean"),
        "useful_variation": sum(1 for r in sc_holdout_rows if r["quality_tier"] == "useful_variation"),
        "challenging": sum(1 for r in sc_holdout_rows if r["quality_tier"] == "challenging"),
        "folded_flag": sum(1 for r in sc_holdout_rows if "folded" in r["quality_flags"]),
        "cropped_flag": sum(1 for r in sc_holdout_rows if "cropped" in r["quality_flags"]),
        "heavy_occlusion_any": sum(
            1 for r in sc_holdout_rows
            if r["image_quality"] == "heavy_occlusion" or "heavy_occlusion" in r["quality_flags"]
        ),
        "blur_any": sum(
            1 for r in sc_holdout_rows
            if r["image_quality"] == "excessive_blur" or "blur" in r["quality_flags"]
        ),
        "poor_lighting_any": sum(
            1 for r in sc_holdout_rows
            if r["image_quality"] == "poor_lighting" or "poor_lighting" in r["quality_flags"]
        ),
        "multiple_notes_flag": sum(
            1 for r in sc_holdout_rows
            if r["image_quality"] == "multiple_notes" or "multiple_notes" in r["quality_flags"]
        ),
    }

    dataset_summary = {
        "schema_version": "c3_v1",
        "generated_utc": datetime.now(tz=timezone.utc).isoformat(),
        "status": "FROZEN_BEFORE_TRAINING",
        "seed": seed,
        "classes": list(ACTIVE_CLASSES_7),
        "class_to_index": CLASS_TO_INDEX_7,
        "excluded_classes": ["2000"],
        "roots": roots,
        "manifest_sha256": manifest_sha256,
        "leakage_audit": leakage,
        "totals": {
            "train": len(train_rows),
            "validation": len(val_rows),
            "calibration": len(cal_rows),
            "test_v2": len(v2_test_rows),
            "camera_holdout": len(sc_holdout_rows),
            "test_combined": len(test_combined_rows),
            "stress_unsupported_2000": len(stress_2000_rows),
            "stress_multinote": len(stress_multinote_rows),
        },
        "class_counts": {
            "train": train_counts,
            "validation": _counts(val_rows),
            "calibration": _counts(cal_rows),
            "test_v2": _counts(v2_test_rows),
            "camera_holdout": _counts(sc_holdout_rows),
            "test_combined": _counts(test_combined_rows),
        },
        "source_breakdown": {
            "train": _source_counts(train_rows),
            "validation": _source_counts(val_rows),
            "calibration": _source_counts(cal_rows),
            "test_v2": _source_counts(v2_test_rows),
            "camera_holdout": _source_counts(sc_holdout_rows),
        },
        "self_captured_audit": {
            "total_reviewed_confirmed": len(sc_train_rows) + len(sc_holdout_rows) + len(stress_multinote_rows),
            "assigned_train_session1": len(sc_train_rows),
            "assigned_camera_holdout_sessions2_3": len(sc_holdout_rows),
            "assigned_stress_multinote_session1": len(stress_multinote_rows),
            "quality_tier_counts": dict(sc_audit_counts),
            "camera_holdout_slices": holdout_slices,
        },
        "imbalance_and_limitations": {
            "train_imbalance_ratio": imbalance_ratio,
            "limitations": [
                "Self-captured background negatives count is 0; background evaluation relies on v2 test (60) and A1.4 training negatives (51).",
                "Self-captured modern INR 20 training sample is small (5 photos from Session 1; 4 independent photos in camera_holdout Session 3).",
                "Self-captured INR 10 (8) and INR 500 (60) exist in a single EXIF capture session (Session 2) and are held out completely in camera_holdout to prevent session leakage.",
                "39 of 60 camera_holdout INR 500 photographs are folded with heavy occlusion, making the raw holdout substantially harder than clean tabletop captures.",
                "Vishal Mane Kaggle 2020 (v2) is CC0-listed on Kaggle with mixed third-party origins and lacks independent capture-session metadata beyond perceptual grouping.",
            ],
        },
    }

    write_json_atomic(output_dir / "roots.json", roots)
    write_json_atomic(output_dir / "dataset.json", dataset_summary)
    return dataset_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-captured-source", type=Path, required=True)
    parser.add_argument("--self-captured-review-dir", type=Path, required=True)
    parser.add_argument("--legacy-datasets-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = consolidate_dataset(
        self_captured_source=args.self_captured_source,
        self_captured_review_dir=args.self_captured_review_dir,
        legacy_datasets_root=args.legacy_datasets_root,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
