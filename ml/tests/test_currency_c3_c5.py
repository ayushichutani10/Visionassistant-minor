"""Unit tests for Phase C3 dataset consolidation helpers and Phase C5 evaluation/calibration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small

from backend.app.services import currency_model
from ml.scripts.consolidate_currency_c3 import (
    ACTIVE_CLASSES_7,
    _carve_calibration_from_train,
    _conservative_self_captured_session,
    _quality_tier,
)
from ml.scripts.evaluate_currency_c5 import (
    evaluate_rejection_stress,
    evaluate_slice_subset,
    export_calibrated_checkpoint,
    load_any_currency_checkpoint,
    probs_from_logits,
)


def test_conservative_session_merging_and_quality_tier():
    assert (
        _conservative_self_captured_session("sc_sess_03_20261214_stripped_exif_1280x960")
        == "sc_sess_03_20261214_evening_stripped"
    )
    assert (
        _conservative_self_captured_session("sc_sess_04_20261214_stripped_exif_1600x1200")
        == "sc_sess_03_20261214_evening_stripped"
    )
    assert (
        _conservative_self_captured_session("sc_sess_01_20261213_iphone16pro")
        == "sc_sess_01_20261213_iphone16pro"
    )
    assert _quality_tier("clear", []) == "clean"
    assert _quality_tier("clear", ["folded"]) == "useful_variation"
    assert _quality_tier("heavy_occlusion", ["folded"]) == "challenging"
    assert _quality_tier("excessive_blur", []) == "challenging"
    assert _quality_tier("multiple_notes", []) == "challenging"


def test_carve_calibration_preserves_group_isolation_across_all_7_classes():
    rows = []
    for cls in ACTIVE_CLASSES_7:
        # One large group (30) + 15 small groups (2 each) per class
        for i in range(30):
            rows.append({"label": cls, "group_id": f"{cls}_big", "split": "train", "id": f"{cls}_b_{i}"})
        for g in range(15):
            for j in range(2):
                rows.append({"label": cls, "group_id": f"{cls}_g{g}", "split": "train", "id": f"{cls}_{g}_{j}"})

    tr, cal = _carve_calibration_from_train(rows, target_per_class=10, max_group_size=10, seed=42)
    assert not ({r["group_id"] for r in tr} & {r["group_id"] for r in cal})
    for cls in ACTIVE_CLASSES_7:
        cal_c = sum(1 for r in cal if r["label"] == cls)
        tr_c = sum(1 for r in tr if r["label"] == cls)
        assert cal_c >= 10
        assert tr_c >= 30


def test_c5_stress_rejection_slice_eval_and_calibrated_export(tmp_path):
    # Test stress rejection on unsupported notes
    rows = [{"label": "2000", "quality_tier": "clean"} for _ in range(3)]
    probs = np.array([
        [0.92, 0.02, 0.01, 0.01, 0.01, 0.01, 0.02],  # confident false accept at 0.85
        [0.45, 0.40, 0.05, 0.03, 0.03, 0.02, 0.02],  # low_confidence + ambiguous -> abstained
        [0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.88],  # predicted background -> abstained
    ], dtype=np.float64)
    stress = evaluate_rejection_stress(rows, probs, thresholds=(0.85,))
    s85 = stress["threshold_sweep"][0]
    assert s85["safely_abstained"] == 2
    assert s85["false_accepts"] == 1

    # Test slice evaluation
    slice_rows = [{"label": "10"}, {"label": "20"}]
    slice_probs = np.array([
        [0.95, 0.01, 0.01, 0.01, 0.01, 0.005, 0.005],
        [0.50, 0.45, 0.01, 0.01, 0.01, 0.01, 0.01],
    ])
    sl = evaluate_slice_subset(slice_rows, slice_probs, np.array([True, True]), threshold=0.85)
    assert sl["samples"] == 2
    assert sl["accepted_count"] == 1
    assert sl["accepted_accuracy"] == 1.0
    assert sl["abstained_count"] == 1

    # Test calibrated checkpoint export + roundtrip load
    model = mobilenet_v3_small(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(ACTIVE_CLASSES_7))
    src_ckpt = tmp_path / "raw.pth"
    dst_ckpt = tmp_path / "cal.pth"
    torch.save({
        "architecture": currency_model.ARCHITECTURE,
        "class_to_index": currency_model.ACTIVE_CLASS_TO_INDEX,
        "input_size": [224, 224],
        "normalization": {"mean": list(currency_model.MEAN), "std": list(currency_model.STD)},
        "input_policy": currency_model.INPUT_POLICY,
        "temperature": 1.0,
        "model": model.state_dict(),
    }, src_ckpt)
    info = export_calibrated_checkpoint(
        src_ckpt,
        dst_ckpt,
        temperature=1.35,
        calibration_report={"temperature": 1.35, "nll_before": 0.4, "nll_after": 0.3},
        recommended_threshold=0.85,
    )
    assert info["temperature"] == 1.35
    _, classes, temp, payload = load_any_currency_checkpoint(dst_ckpt, device="cpu")
    assert classes == list(ACTIVE_CLASSES_7)
    assert temp == pytest.approx(1.35)
    assert payload["calibration"]["recommended_confidence_threshold"] == 0.85
    # Verify temperature softens logits
    logits = np.array([[4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    assert probs_from_logits(logits, 1.35)[0, 0] < probs_from_logits(logits, 1.0)[0, 0]
