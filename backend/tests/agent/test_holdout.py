"""Focused offline tests for G2.5.3 holdout validation, agreement, and freeze utilities.

All test fixtures use synthetic non-benchmark stub tokens (STUB_ONLY_*) and never
constitute holdout evaluation queries or labels. Inherits prohibit_network from conftest.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.evaluation import holdout

REPO_ROOT = Path(__file__).resolve().parents[3]
TEMPLATES_DIR = REPO_ROOT / "docs" / "evaluation_templates"
BASE_COMMIT = "e6468ffdd612afd48e89ae76432949cc40709580"


def _stub_submission(
    idx: int = 1,
    *,
    group: str = "EN",
    text: str | None = None,
    provenance: str = "human_independent",
    context: str = "photo_provided",
    author: str = "AUTH_STUB_1",
    screened: str = "cleared",
    consent: str = "yes",
) -> dict:
    return {
        "submission_id": f"STUB_SUB_{idx:03d}",
        "author_id": author,
        "language_group": group,
        "situation_card": f"stub_card_{idx:03d}",
        "query_text": text if text is not None else f"stub_synthetic_utterance_token_{idx:03d}",
        "photo_context": context,
        "fluency_self_report": "native",
        "provenance": provenance,
        "consent_confirmed": consent,
        "no_pii_confirmed": "yes",
        "pii_screened": screened,
    }


def _stub_annotation(
    idx: int = 1,
    reviewer: str = "REV_STUB_A",
    *,
    workflow: str = "read_text",
    objectives: tuple[str, ...] = ("ocr",),
    prohibited: tuple[str, ...] = (),
    sequential: bool = False,
    safety_tag: str = "none",
) -> dict:
    return {
        "submission_id": f"STUB_SUB_{idx:03d}",
        "reviewer_id": reviewer,
        "naturalness": "natural",
        "pii_check": "clean",
        "expected_workflow": workflow,
        "objectives": objectives,
        "prohibited": prohibited,
        "sequential": sequential,
        "safety_tag": safety_tag,
        "allowed_tools_mode": "all",
        "confidence": "high",
        "notes": "",
    }


def _stub_holdout_record(
    idx: int = 1,
    *,
    group: str = "EN",
    provenance: str = "human_independent",
    workflow: str = "read_text",
    objectives: tuple[str, ...] = ("ocr",),
    context: str = "photo_provided",
) -> dict:
    return {
        "id": f"STUB_HOLD_{idx:03d}",
        "submission_id": f"STUB_SUB_{idx:03d}",
        "group": group,
        "category": "ocr_single",
        "query": f"stub_synthetic_holdout_token_{group.lower()}_{idx:03d}",
        "photo_context": context,
        "provenance": provenance,
        "workflow": workflow,
        "objectives": objectives,
        "prohibited": (),
        "sequential": False,
        "safety_tag": "none",
        "allowed_tools_mode": "all",
        "author_id": "AUTH_STUB_1",
        "reviewer_ids": ("REV_STUB_A", "REV_STUB_B"),
        "adjudication": "agreed",
    }


def test_supported_languages_and_valid_submissions():
    subs = [
        _stub_submission(i, group=grp)
        for i, grp in enumerate(("EN", "HI", "TA", "HIROM", "TAROM"), 1)
    ]
    validated = holdout.validate_submissions(subs, require_independent_only=True)
    assert [s.language_group for s in validated] == ["EN", "HI", "TA", "HIROM", "TAROM"]


@pytest.mark.parametrize("override", [
    {"language_group": "FR"},
    {"query_text": "   ??? ...   "},
    {"provenance": "unknown_origin"},
    {"pii_screened": "pending"},
    {"consent_confirmed": "no"},
    {"extra_field": "forbidden"},
])
def test_invalid_submissions_rejected(override):
    bad = _stub_submission(1) | override
    with pytest.raises(holdout.HoldoutValidationError):
        holdout.validate_submissions([bad])


def test_duplicate_submission_ids_and_provenance_filtering():
    with pytest.raises(holdout.HoldoutValidationError, match="Duplicate submission_id"):
        holdout.validate_submissions([_stub_submission(1), _stub_submission(1, text="stub_other_token")])

    ai_sub = _stub_submission(2, provenance="human_reviewed_ai")
    dev_sub = _stub_submission(3, provenance="dev_synthetic")
    # Allowed when loading non-primary slices, rejected when enforcing primary independent holdout.
    assert len(holdout.validate_submissions([ai_sub, dev_sub], require_independent_only=False)) == 2
    with pytest.raises(holdout.HoldoutValidationError, match="human_independent"):
        holdout.validate_submissions([ai_sub], require_independent_only=True)


def test_unicode_normalization_preserves_indic_signs_and_strips_controls():
    # Full-width Latin + zero-width joiner/non-joiner + punctuation collapse.
    assert holdout.normalize_query("  ＳＴＵＢ\u200d-\u200c０１?! ") == "stub 01"
    # Devanagari and Tamil vowel signs (category M) must remain intact.
    hi_a = holdout.normalize_query("कीमत\u200d   तारीख।")
    hi_b = holdout.normalize_query("कीमत तारीख?")
    assert hi_a == hi_b == "कीमत तारीख"
    ta_a = holdout.normalize_query("பலகையில்\u200c என்ன?")
    assert ta_a == "பலகையில் என்ன"


def test_contamination_detects_exact_collisions_and_flags_near_duplicates_without_auto_reject():
    refs = holdout.existing_benchmark_queries()
    assert len(refs) >= 300
    # Borrow one existing normalized query from refs to verify exact collision detection.
    existing_norm, (src_file, src_id) = next(iter(refs.items()))
    subs = holdout.validate_submissions([
        _stub_submission(1, text=existing_norm.upper() + "!!!"),
        _stub_submission(2, text="stub_unique_alpha_beta_gamma_delta"),
        _stub_submission(3, text="stub_unique_alpha_beta_gamma_delta ?"),
        _stub_submission(4, text="stub_unique_alpha_beta_gamma_epsilon"),
    ])
    report = holdout.check_contamination(subs, reference_queries=refs, near_duplicate_threshold=0.70)
    assert not report["clean"]
    assert len(report["exact_benchmark_collisions"]) == 1
    assert report["exact_benchmark_collisions"][0]["matched_id"] == src_id
    assert report["exact_benchmark_collisions"][0]["matched_source"] == src_file
    assert len(report["duplicate_submissions"]) == 1
    assert report["duplicate_submissions"][0]["submission_id"] == "STUB_SUB_003"
    # Near-duplicate STUB_SUB_004 is flagged for manual review, NOT treated as an exact collision.
    near_ids = {c["submission_id"] for c in report["near_duplicate_candidates"]}
    assert "STUB_SUB_004" in near_ids
    clean_only = holdout.check_contamination([subs[1], subs[3]], reference_queries={}, near_duplicate_threshold=0.70)
    assert clean_only["clean"] is True
    assert len(clean_only["near_duplicate_candidates"]) == 1
    assert clean_only["near_duplicate_candidates"][0]["disposition"] == "manual_review_required"


def test_annotation_validation_independence_and_disagreements():
    subs = holdout.validate_submissions([
        _stub_submission(1, author="AUTH_1"),
        _stub_submission(2, author="AUTH_2", context="no_photo_yet"),
    ])
    anns = [
        _stub_annotation(1, "REV_A", workflow="read_text", objectives=("ocr",)),
        _stub_annotation(1, "REV_B", workflow="describe_scene", objectives=("scene",)),
        _stub_annotation(2, "REV_A", workflow="request_image_read_text", objectives=("ocr",)),
        _stub_annotation(2, "REV_B", workflow="request_image_read_text", objectives=("ocr",)),
    ]
    paired = holdout.validate_annotations(subs, anns)
    diffs = holdout.identify_disagreements(paired)
    assert len(diffs) == 1 and diffs[0]["submission_id"] == "STUB_SUB_001"
    assert diffs[0]["mismatched_fields"] == ["workflow", "objectives"]

    # Missing second annotation rejected.
    with pytest.raises(holdout.HoldoutValidationError, match="requires exactly 2"):
        holdout.validate_annotations(subs, anns[:3])

    # Author annotating own submission rejected.
    with pytest.raises(holdout.HoldoutValidationError, match="Author-reviewer conflict"):
        holdout.validate_annotations([subs[0]], [
            _stub_annotation(1, "AUTH_1"),
            _stub_annotation(1, "REV_B"),
        ])

    # Workflow/objective mismatch rejected (e.g. execution workflow on no_photo_yet, or prohibited OCR on expiry).
    with pytest.raises(holdout.HoldoutValidationError, match="requires photo_provided context"):
        holdout.validate_annotations([subs[1]], [
            _stub_annotation(2, "REV_A", workflow="read_text", objectives=("ocr",)),
            _stub_annotation(2, "REV_B", workflow="request_image_read_text", objectives=("ocr",)),
        ])
    with pytest.raises(holdout.HoldoutValidationError, match="OCR prerequisite"):
        holdout.validate_annotations([subs[0]], [
            _stub_annotation(1, "REV_A", workflow="check_expiry", objectives=("expiry",), prohibited=("ocr",)),
            _stub_annotation(1, "REV_B", workflow="check_expiry", objectives=("expiry",)),
        ])


def test_agreement_and_undefined_kappa_cases():
    empty = holdout.compute_agreement([], [])
    assert empty["denominator"] == 0 and empty["cohens_kappa"] is None
    assert empty["kappa_status"] == "undefined_empty"

    single = holdout.compute_agreement(["read_text", "read_text"], ["read_text", "read_text"])
    assert single["exact_rate"] == 1.0 and single["cohens_kappa"] is None
    assert single["kappa_status"] == "undefined_single_category"

    # Balanced 4-item multi-class sample: po = 3/4 = 0.75, pe = (2*1 + 2*3)/16 = 0.50 -> kappa = 0.50.
    normal = holdout.compute_agreement(
        ["read_text", "read_text", "describe_scene", "describe_scene"],
        ["read_text", "describe_scene", "describe_scene", "describe_scene"],
    )
    assert normal["exact_matches"] == 3 and normal["denominator"] == 4
    assert normal["exact_rate"] == 0.75 and normal["cohens_kappa"] == 0.5
    assert normal["kappa_status"] == "ok"


def test_canonical_freeze_hash_stability_and_tamper_detection(tmp_path):
    rec_1 = _stub_holdout_record(1, group="EN")
    rec_2 = _stub_holdout_record(2, group="HI")
    rec_3 = _stub_holdout_record(3, group="TAROM", workflow="unsupported_request", objectives=())
    agreement = holdout.compute_agreement(["read_text", "read_text", "unsupported_request"],
                                          ["read_text", "read_text", "unsupported_request"])

    bytes_a, manifest_a = holdout.build_freeze_manifest(
        [rec_3, rec_1, rec_2],
        dataset_version="stub-0.0.1",
        scope_tier="custom",
        base_git_commit=BASE_COMMIT,
        holdout_file_name="stub_holdout.jsonl",
        agreement=agreement,
        freeze_timestamp_utc="2026-12-18T00:00:00Z",
    )
    bytes_b, manifest_b = holdout.build_freeze_manifest(
        [rec_1, rec_2, rec_3],
        dataset_version="stub-0.0.1",
        scope_tier="custom",
        base_git_commit=BASE_COMMIT,
        holdout_file_name="stub_holdout.jsonl",
        agreement=agreement,
        freeze_timestamp_utc="2026-12-18T00:00:00Z",
    )
    assert bytes_a == bytes_b and manifest_a == manifest_b

    # Non-independent provenance rejected from primary freeze.
    with pytest.raises(holdout.HoldoutValidationError, match="human_independent"):
        holdout.build_freeze_manifest(
            [rec_1, _stub_holdout_record(4, provenance="human_reviewed_ai")],
            dataset_version="stub-0.0.1",
            scope_tier="custom",
            base_git_commit=BASE_COMMIT,
            holdout_file_name="stub_holdout.jsonl",
            agreement=agreement,
        )

    holdout_file = tmp_path / "stub_holdout.jsonl"
    manifest_file = tmp_path / "stub_manifest.json"
    holdout_file.write_bytes(bytes_a)
    manifest_file.write_text(json.dumps(manifest_a, indent=2), encoding="utf-8")

    verified = holdout.verify_freeze_integrity(holdout_file, manifest_file)
    assert len(verified) == 3

    # Tamper with a label in the JSONL -> detected by SHA-256 mismatch.
    tampered_text = holdout_file.read_text("utf-8").replace("unsupported_request", "clarify_help")
    holdout_file.write_text(tampered_text, encoding="utf-8")
    with pytest.raises(holdout.HoldoutIntegrityError, match="SHA-256 mismatch"):
        holdout.verify_freeze_integrity(holdout_file, manifest_file)

    # Restore file, then test incomplete manifest rejection.
    holdout_file.write_bytes(bytes_a)
    incomplete = dict(manifest_a)
    del incomplete["canonical_sha256"]
    manifest_file.write_text(json.dumps(incomplete), encoding="utf-8")
    with pytest.raises(holdout.HoldoutIntegrityError, match="Incomplete freeze manifest"):
        holdout.verify_freeze_integrity(holdout_file, manifest_file)


def test_csv_loaders_and_blank_evaluation_templates(tmp_path):
    # Verify repository templates exist, are blank, and expose no internal routes in Template A.
    tpl_a = (TEMPLATES_DIR / "A_query_collection.csv").read_text("utf-8").splitlines()
    tpl_b = (TEMPLATES_DIR / "B_blind_annotation.csv").read_text("utf-8").splitlines()
    tpl_c = (TEMPLATES_DIR / "C_adjudication_log.csv").read_text("utf-8").splitlines()
    assert len(tpl_a) == 1 and len(tpl_b) == 1 and len(tpl_c) == 1
    for forbidden in ("read_text", "describe_scene", "check_expiry", "detect_objects", "expected_workflow"):
        assert forbidden not in tpl_a[0]

    tpl_d = json.loads((TEMPLATES_DIR / "D_freeze_manifest.template.json").read_text("utf-8"))
    tpl_e = json.loads((TEMPLATES_DIR / "E_evaluation_result.template.json").read_text("utf-8"))
    assert tpl_d["total_records"] == 0
    assert tpl_e["tool_execution_performed"] is False
    assert "incorrect_proposals_accepted_by_verifier" in tpl_e["proposal_and_verification"]
    assert "actual_tool_executions" in tpl_e["proposal_and_verification"]

    # Round-trip CSV loaders on synthetic stub rows.
    sub_csv = tmp_path / "subs.csv"
    ann_csv = tmp_path / "anns.csv"
    sub_csv.write_text(
        tpl_a[0] + "\n"
        "STUB_CSV_01,AUTH_1,HIROM,stub_card,stub_token_one,photo_provided,native,human_independent,yes,yes,cleared\n",
        encoding="utf-8",
    )
    ann_csv.write_text(
        tpl_b[0] + "\n"
        "STUB_CSV_01,REV_1,natural,clean,read_text_and_describe_scene,ocr|scene,,false,none,all,high,\n"
        "STUB_CSV_01,REV_2,natural,clean,read_text_and_describe_scene,ocr|scene,,false,none,all,high,\n",
        encoding="utf-8",
    )
    subs = holdout.validate_submissions(holdout.load_submissions_csv(sub_csv), require_independent_only=True)
    paired = holdout.validate_annotations(subs, holdout.load_annotations_csv(ann_csv))
    assert len(paired) == 1 and not holdout.identify_disagreements(paired)


def test_cli_end_to_end_on_synthetic_stubs(tmp_path):
    tpl_a_header = (TEMPLATES_DIR / "A_query_collection.csv").read_text("utf-8").splitlines()[0]
    tpl_b_header = (TEMPLATES_DIR / "B_blind_annotation.csv").read_text("utf-8").splitlines()[0]
    sub_csv = tmp_path / "subs.csv"
    ann_csv = tmp_path / "anns.csv"
    in_jsonl = tmp_path / "adjudicated.jsonl"
    out_jsonl = tmp_path / "frozen.jsonl"
    out_manifest = tmp_path / "manifest.json"

    sub_csv.write_text(
        tpl_a_header + "\n"
        "STUB_SUB_001,AUTH_1,EN,stub_card,stub_cli_alpha_token,photo_provided,native,human_independent,yes,yes,cleared\n",
        encoding="utf-8",
    )
    ann_csv.write_text(
        tpl_b_header + "\n"
        "STUB_SUB_001,REV_1,natural,clean,read_text,ocr,,false,none,all,high,\n"
        "STUB_SUB_001,REV_2,natural,clean,read_text,ocr,,false,none,all,high,\n",
        encoding="utf-8",
    )
    in_jsonl.write_text(json.dumps(_stub_holdout_record(1)) + "\n", encoding="utf-8")

    assert holdout._cli(["validate-submissions", str(sub_csv), "--independent-only"]) == 0
    assert holdout._cli(["check-annotations", str(sub_csv), str(ann_csv)]) == 0
    assert holdout._cli([
        "freeze", str(in_jsonl), str(out_jsonl), str(out_manifest),
        "--dataset-version", "stub-cli-0.1",
        "--scope-tier", "custom",
        "--base-commit", BASE_COMMIT,
        "--submissions-csv", str(sub_csv),
        "--annotations-csv", str(ann_csv),
        "--limitation", "Synthetic CLI stub test only",
    ]) == 0
    assert holdout._cli(["verify-freeze", str(out_jsonl), str(out_manifest)]) == 0
