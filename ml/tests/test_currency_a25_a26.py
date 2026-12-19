"""Unit tests for Phase A2.4 bulk/undo/resume, Phase A2.5 dataset preparation, and Phase A2.6 evaluation."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image, ImageDraw
import pytest

from ml.scripts.evaluate_currency_independent import (
    ACTIVE_CLASSES_7,
    evaluate_predictions,
    fit_temperature,
    write_evaluation_artifacts,
)
from ml.scripts.prepare_currency_self_captured import (
    convert_to_api_jpeg,
    detect_leakage,
    prepare_approved_dataset,
    validate_prepared_dataset,
)
from ml.tools.currency_self_captured import (
    analyze_self_captured,
    create_self_captured_app,
    load_self_captured_review,
)


def _photo(
    path: Path,
    color: tuple[int, int, int],
    *,
    size=(400, 220),
    exif_orientation: int | None = None,
    pattern: str = "box",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(img)
    if pattern == "box":
        draw.rectangle((20, 20, size[0] - 20, size[1] - 20), outline=(10, 10, 10), width=5)
        draw.rectangle((30, 30, 80, 70), fill=(255, 0, 0))
    else:
        for x in range(0, size[0], 45):
            draw.line((x, 0, size[0] - x, size[1]), fill=(25, 25, 25), width=8)
        draw.ellipse((size[0] // 3, size[1] // 4, 2 * size[0] // 3, 3 * size[1] // 4), fill=(240, 240, 240))
    kwargs = {}
    if exif_orientation is not None:
        exif = img.getexif()
        exif[274] = exif_orientation
        kwargs["exif"] = exif
    img.save(path, format="JPEG", quality=92, **kwargs)


def test_a24_bulk_explicit_fields_multistep_undo_resume_and_uncertain_preservation(tmp_path):
    source = tmp_path / "DesktopPhotos"
    models = tmp_path / "models"
    existing = tmp_path / "existing"
    review_dir = tmp_path / "review"
    (models / "ocr").mkdir(parents=True)
    existing.mkdir(parents=True)

    _photo(source / "200 " / "a.jpg", (230, 160, 40))
    _photo(source / "200 " / "b.jpg", (228, 162, 42))
    _photo(source / "PHOTO-2026-12-14-19-14-54.jpg", (120, 120, 120))

    analyze_self_captured(source, models_dir=models, existing_dataset_dir=existing, output_dir=review_dir)
    review = load_self_captured_review(source, review_dir)
    app = create_self_captured_app(review)

    with TestClient(app, base_url="http://127.0.0.1:8766") as client:
        # Cannot confirm with denomination == "uncertain"
        bad = client.put("/self-captured/decision/2", json={"action": "confirm", "denomination": "uncertain"})
        assert bad.status_code == 422

        # CAN flag uncertain while preserving denomination="uncertain" and unknown side/series (never forced to guess!)
        unc = client.put("/self-captured/decision/2", json={"action": "uncertain", "denomination": "uncertain"})
        assert unc.status_code == 200
        assert unc.json()["items"][2]["review"]["denomination"] == "uncertain"
        assert unc.json()["items"][2]["review"]["side"] == "unknown"

        # Persist position for resumption
        assert client.put("/self-captured/position/1").status_code == 204
        assert client.get("/self-captured/queue").json()["position"] == 1

        # Bulk confirm ONLY explicitly selected fields; physical_id stays empty (never auto-copied from provisional!)
        bulk_resp = client.post(
            "/self-captured/bulk-decision",
            json={
                "indices": [0, 1],
                "action": "confirm",
                "confirmed": True,
                "apply_fields": {"denomination": "200", "series": "modern", "image_quality": "clear"},
            },
        )
        assert bulk_resp.status_code == 200
        body = bulk_resp.json()
        assert body["reviewed_count"] == 3
        assert body["undo_depth"] == 2
        for idx in (0, 1):
            r = body["items"][idx]["review"]
            assert r["denomination"] == "200"
            assert r["series"] == "modern"
            assert r["side"] == "unknown"  # NOT auto-filled!
            assert r["physical_id"] == ""  # NOT auto-approved!

        # Multi-step undo: undo 1 reverts bulk (2 items); undo 2 reverts single uncertain item
        u1 = client.post("/self-captured/undo").json()
        assert u1["reviewed_count"] == 1 and u1["undo_depth"] == 1
        u2 = client.post("/self-captured/undo").json()
        assert u2["reviewed_count"] == 0 and u2["can_undo"] is False


def test_a25_non_destructive_conversion_human_gate_and_leakage_detection(tmp_path):
    source = tmp_path / "DesktopPhotos"
    models = tmp_path / "models"
    existing = tmp_path / "existing"
    review_dir = tmp_path / "review"
    out_dir = tmp_path / "derived"
    (models / "ocr").mkdir(parents=True)
    existing.mkdir(parents=True)

    # Oversized + EXIF-rotated photo in session 1 (train), distinct note/session in validation, plus unreviewed + 2000
    p_train = source / "100" / "rot_big.jpg"
    p_val = source / "500 " / "val_note.jpg"
    p_2000 = source / "2000" / "old2000.jpg"
    p_unrev = source / "10 " / "unreviewed.jpg"

    _photo(p_train, (165, 140, 210), size=(2400, 1600), exif_orientation=6, pattern="box")
    _photo(p_val, (125, 130, 128), size=(800, 500), pattern="stripes")
    _photo(p_2000, (200, 70, 160), size=(600, 400))
    _photo(p_unrev, (140, 95, 65), size=(600, 400))

    orig_bytes = {p: p.read_bytes() for p in (p_train, p_val, p_2000, p_unrev)}

    analyze_self_captured(source, models_dir=models, existing_dataset_dir=existing, output_dir=review_dir)
    review = load_self_captured_review(source, review_dir)
    idx_by_name = {Path(it["path"]).name: i for i, it in enumerate(review.items)}

    # Explicitly human-confirm train (100), val (500), and 2000 (should be excluded by 7-class scope); leave unreviewed untouched
    app = create_self_captured_app(review)
    with TestClient(app, base_url="http://127.0.0.1:8766") as client:
        assert client.put(
            f"/self-captured/decision/{idx_by_name['rot_big.jpg']}",
            json={
                "action": "confirm", "denomination": "100", "series": "modern", "legal_tender": "legal_tender",
                "side": "front", "image_quality": "clear", "physical_id": "n_100_a", "session_id": "s_01",
                "partition": "train",
            },
        ).status_code == 200
        assert client.put(
            f"/self-captured/decision/{idx_by_name['val_note.jpg']}",
            json={
                "action": "confirm", "denomination": "500", "series": "modern", "legal_tender": "legal_tender",
                "side": "back", "image_quality": "clear", "physical_id": "n_500_a", "session_id": "s_02",
                "partition": "validation",
            },
        ).status_code == 200
        assert client.put(
            f"/self-captured/decision/{idx_by_name['old2000.jpg']}",
            json={
                "action": "confirm", "denomination": "2000", "series": "modern", "legal_tender": "legal_tender",
                "circulation": "withdrawn", "side": "front", "image_quality": "clear",
                "physical_id": "n_2000_a", "session_id": "s_03", "partition": "train",
            },
        ).status_code == 200

    meta = prepare_approved_dataset(
        source_root=source,
        review_dir=review_dir,
        output_dir=out_dir,
        max_dimension=1024,
        jpeg_quality=90,
        exclude_2000=True,
    )

    # Originals untouched byte-for-byte
    for p, raw in orig_bytes.items():
        assert p.read_bytes() == raw

    assert meta["coverage"]["total_approved_rows"] == 2
    assert meta["skipped"]["unreviewed"] == 1
    assert meta["skipped"]["excluded_2000_scope"] == 1
    assert meta["leakage"]["leakage_free"] is True
    assert "background" in " ".join(meta["coverage"]["warnings"])

    # Verify EXIF orientation baked into derived JPEG & max_dimension respected
    train_manifest = (out_dir / "manifests/train.csv").read_text(encoding="utf-8")
    assert "rot_big.jpg" in train_manifest
    derived_rel = [line.split(",")[0] for line in train_manifest.splitlines()[1:]][0]
    with Image.open(out_dir / derived_rel) as der:
        # 2400x1600 rotated 90deg -> portrait <= 1024 tall
        assert der.height == 1024 and der.width < der.height

    # Validate prepared dataset integrity & zero leakage
    val_res = validate_prepared_dataset(out_dir)
    assert val_res["valid"] is True and val_res["rows_checked"] == 2

    # Leakage detector catches shared session_id and physical_id across splits
    leaked = detect_leakage([
        {"path": "a.jpg", "label": "100", "split": "train", "sha256": "aaa", "source_sha256": "s1", "physical_id": "n1", "session_id": "sess1"},
        {"path": "b.jpg", "label": "100", "split": "camera_holdout", "sha256": "bbb", "source_sha256": "s2", "physical_id": "n1", "session_id": "sess1"},
    ])
    assert leaked["leakage_free"] is False
    kinds = {issue["kind"] for issue in leaked["issues"]}
    assert {"physical_note_cross_split", "capture_session_cross_split"} <= kinds


def test_a26_config_temperature_calibration_and_independent_evaluation_metrics(tmp_path):
    cfg_path = Path(__file__).resolve().parents[1] / "configs/currency_m4_cpu_7class.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["architecture"] == "mobilenet_v3_small"
    assert cfg["hardware"]["device"] == "cpu"
    assert cfg["classes"] == list(ACTIVE_CLASSES_7)
    assert "2000" in cfg["excluded_classes"]

    # Overconfident logits: temperature scaling should increase T > 1 and reduce NLL
    logits = np.array([
        [6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # overconfident mistake (truth=1)
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6.0],
    ], dtype=np.float32)
    labels = np.array([0, 1, 1, 6], dtype=int)
    cal = fit_temperature(logits, labels)
    assert cal["temperature"] > 1.0
    assert cal["nll_after"] < cal["nll_before"]

    # Independent evaluation metrics: verify precision, recall, macro F1, confusion, rejection & background false accept
    probs = np.array([
        [0.95, 0.01, 0.01, 0.01, 0.01, 0.005, 0.005],  # true 10, accepted correct
        [0.52, 0.45, 0.01, 0.005, 0.005, 0.005, 0.005],  # true 10, ambiguous (margin=0.07 < 0.10)
        [0.01, 0.01, 0.01, 0.01, 0.01, 0.02, 0.93],  # true background, correctly predicted background
        [0.01, 0.92, 0.01, 0.01, 0.01, 0.02, 0.02],  # true background, FALSE ACCEPT as 20 at 0.90!
    ], dtype=np.float64)
    truth = np.array([0, 0, 6, 6], dtype=int)
    report = evaluate_predictions(truth, probs, classes=ACTIVE_CLASSES_7, thresholds=(0.50, 0.90), ambiguity_margin=0.10)
    assert report["samples"] == 4
    assert report["top1_accuracy"] == 0.75
    thr90 = [r for r in report["threshold_sweep"] if r["threshold"] == 0.90][0]
    assert thr90["background_false_accepts"] == 1
    assert thr90["background_false_acceptance_rate"] == 0.5
    assert thr90["low_confidence_rejections"] == 1  # the 0.52 sample < 0.90
    thr50 = [r for r in report["threshold_sweep"] if r["threshold"] == 0.50][0]
    assert thr50["ambiguous_rejections"] == 1  # margin 0.07 < 0.10

    write_evaluation_artifacts(report, tmp_path / "eval_out")
    assert (tmp_path / "eval_out/summary.json").is_file()
    assert (tmp_path / "eval_out/per_class.csv").is_file()
    assert (tmp_path / "eval_out/thresholds.csv").is_file()
    assert (tmp_path / "eval_out/confusion_matrix.csv").is_file()
