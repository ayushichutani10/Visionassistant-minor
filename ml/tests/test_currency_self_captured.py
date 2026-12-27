"""Unit tests for read-only self-captured currency audit and assisted review UI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import pytest

from ml.tools.currency_self_captured import (
    SelfCapturedReview,
    analyze_self_captured,
    create_self_captured_app,
    load_self_captured_review,
)


def _make_photo(path: Path, color: tuple[int, int, int], *, fmt: str = "JPEG", stripe: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (320, 180), color)
    draw = ImageDraw.Draw(img)
    draw.rectangle((40 + stripe, 30, 260, 150), outline=(20, 20, 20), width=4)
    draw.line((40, 90, 280, 90), fill=(250, 250, 250), width=3)
    img.save(path, format=fmt)


def test_analyze_self_captured_read_only_duplicates_corrupted_and_never_auto_approves(tmp_path):
    source = tmp_path / "Currency-Self-Captured"
    models = tmp_path / "models"
    existing = tmp_path / "existing"
    output = tmp_path / "review-out"
    (models / "ocr").mkdir(parents=True)
    existing.mkdir(parents=True)

    # 1. Valid folder-hinted photos (including trailing-space folder name like "200 ")
    p1 = source / "200 " / "note_a.jpg"
    p2 = source / "200 " / "note_a_copy.jpg"
    p3 = source / "200 " / "note_a_near.jpg"
    p4 = source / "PHOTO-2026-12-14-19-14-54.jpg"  # unsorted root
    p_corrupt = source / "500 " / "broken.jpg"
    p_unsupported = source / "500 " / "notes.txt"

    _make_photo(p1, (220, 160, 40))
    p2.write_bytes(p1.read_bytes())  # exact duplicate
    _make_photo(p3, (220, 160, 42), stripe=1)  # near duplicate
    _make_photo(p4, (130, 130, 130))
    p_corrupt.parent.mkdir(parents=True, exist_ok=True)
    p_corrupt.write_bytes(b"not a jpeg")
    p_unsupported.write_text("readme", encoding="utf-8")

    # Record original bytes to guarantee 100% read-only preservation
    originals = {p: p.read_bytes() for p in (p1, p2, p3, p4, p_corrupt, p_unsupported)}

    summary = analyze_self_captured(
        source,
        models_dir=models,
        existing_dataset_dir=existing,
        output_dir=output,
    )

    # Verify originals untouched byte-for-byte
    for p, content in originals.items():
        assert p.read_bytes() == content

    assert summary["status"] == "PROVISIONAL_AWAITING_HUMAN_REVIEW"
    assert summary["totals"]["total_discovered"] == 6
    assert summary["totals"]["readable"] == 4
    assert summary["totals"]["corrupted"] == 1
    assert summary["totals"]["unsupported_extension"] == 1
    assert summary["totals"]["exact_duplicate_groups"] == 1
    assert summary["totals"]["exact_duplicate_extra_files"] == 1
    assert summary["totals"]["near_duplicate_pairs"] >= 1

    proposals = json.loads((output / "self-captured-proposals.json").read_text(encoding="utf-8"))
    assert len(proposals) == 6
    # Never auto-approved or marked training_eligible
    assert all(item["training_eligible"] is False for item in proposals)
    assert all(item["rights"] == "self_captured_pending_confirmation" for item in proposals)

    # Unsorted root photo must remain unassigned until human review
    root_item = next(item for item in proposals if item["path"] == "PHOTO-2026-12-14-19-14-54.jpg")
    assert root_item["verified"]["source_folder"] == "<unsorted-root>"
    assert root_item["verified"]["folder_hint"] is None
    assert root_item["fields"]["partition"] == "unassigned"


def test_self_captured_review_server_save_undo_hash_guard_and_host_restriction(tmp_path):
    source = tmp_path / "Currency-Self-Captured"
    models = tmp_path / "models"
    existing = tmp_path / "existing"
    output = tmp_path / "review-out"
    (models / "ocr").mkdir(parents=True)
    existing.mkdir(parents=True)

    photo = source / "100" / "note1.jpg"
    _make_photo(photo, (165, 140, 200))
    orig_bytes = photo.read_bytes()

    analyze_self_captured(source, models_dir=models, existing_dataset_dir=existing, output_dir=output)
    review = load_self_captured_review(source, output)
    assert isinstance(review, SelfCapturedReview)

    app = create_self_captured_app(review)
    with TestClient(app, base_url="http://127.0.0.1:8766") as client:
        assert client.get("/").status_code == 200
        assert client.get("/self-captured").status_code == 200
        assert client.get("/self-captured/image/0").status_code == 200
        assert client.get("/self-captured/image/0?thumb=true").status_code == 200
        queue = client.get("/self-captured/queue").json()
        assert queue["total_count"] == 1 and queue["reviewed_count"] == 0

        # Invalid host rejected
        bad_host = client.get("/self-captured/queue", headers={"host": "evil.example"})
        assert bad_host.status_code == 403

        # Save human decision
        decision = {
            "action": "confirm",
            "denomination": "100",
            "series": "modern",
            "legal_tender": "legal_tender",
            "circulation": "unknown",
            "side": "front",
            "physical_id": "sc_note_100_001",
            "session_id": "sc_sess_01",
            "image_quality": "clear",
            "partition": "train",
            "notes": "Verified modern lavender 100 front",
        }
        saved = client.put("/self-captured/decision/0", json=decision)
        assert saved.status_code == 200
        assert saved.json()["reviewed_count"] == 1
        assert saved.json()["items"][0]["review"]["denomination"] == "100"
        assert saved.json()["items"][0]["review"]["partition"] == "train"

        # Undo decision
        undone = client.post("/self-captured/undo")
        assert undone.status_code == 200
        assert undone.json()["reviewed_count"] == 0
        assert undone.json()["items"][0]["review"] is None

        # Source file mutation detected via SHA-256 guard -> 409
        photo.write_bytes(orig_bytes + b"tampered")
        conflict = client.put("/self-captured/decision/0", json=decision)
        assert conflict.status_code == 409


def test_self_captured_ui_zoom_lighting_flag_and_port_fallback(tmp_path):
    import socket
    from ml.tools.currency_self_captured import pick_available_port

    source = tmp_path / "Currency-Self-Captured"
    models = tmp_path / "models"
    existing = tmp_path / "existing"
    output = tmp_path / "review-out"
    (models / "ocr").mkdir(parents=True)
    existing.mkdir(parents=True)

    photo = source / "500 " / "note_dark.jpg"
    _make_photo(photo, (45, 45, 45))
    analyze_self_captured(source, models_dir=models, existing_dataset_dir=existing, output_dir=output)
    review = load_self_captured_review(source, output)
    app = create_self_captured_app(review)

    with TestClient(app, base_url="http://127.0.0.1:8766") as client:
        html = client.get("/self-captured").text
        assert "data-zoom=\"2\"" in html
        assert "Suggested denomination (UNVERIFIED)" in html
        assert "poor_lighting" in html
        assert "denom-pills" in html

        # Save a decision with the explicit poor_lighting quality flag
        saved = client.put(
            "/self-captured/decision/0",
            json={
                "action": "uncertain",
                "denomination": "uncertain",
                "series": "unknown",
                "legal_tender": "unknown",
                "circulation": "unknown",
                "side": "unknown",
                "physical_id": "",
                "session_id": "",
                "image_quality": "poor_lighting",
                "partition": "unassigned",
                "notes": "Too dim to verify denomination",
            },
        )
        assert saved.status_code == 200
        body = saved.json()
        assert body["exact_duplicate_count"] == 0
        assert body["items"][0]["review"]["image_quality"] == "poor_lighting"

    # Port fallback when preferred port is occupied
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        busy_port = occupied.getsockname()[1]
        picked = pick_available_port(busy_port, host="127.0.0.1")
        assert picked != busy_port and picked > busy_port
