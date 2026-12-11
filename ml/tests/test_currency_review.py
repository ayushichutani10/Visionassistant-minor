import csv
import hashlib

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ml.tools.currency_review import Review, create_app


@pytest.fixture
def review_files(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    paths = ["twenty.png", "ten.png"]
    ledger = tmp_path / "ledger.csv"
    with ledger.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("path", "label", "decision", "source", "category", "physical_id", "session_id", "sha256"))
        for name, label, note in zip(paths, ("20", "10"), ("note-1", ""), strict=True):
            path = root / name
            with Image.new("RGB", (12, 12)) as image:
                image.save(path)
            writer.writerow((name, label, "awaiting_visual_review", "Meshram INR v1", label, note, "",
                             hashlib.sha256(path.read_bytes()).hexdigest()))
    return root, ledger, tmp_path / "decisions.json"


def client(review):
    return TestClient(create_app(review), base_url="http://127.0.0.1:8765")


def test_persistence_progress_resume_and_undo(review_files):
    browser = client(Review(*review_files))
    result = browser.get("/queue").json()
    assert result["remaining"] == 2
    assert result["items"][0]["label"] == "20"
    assert browser.get("/image/0?thumb=true").headers["content-type"] == "image/jpeg"
    result = browser.put("/decision/0", json={"status": "accept"}).json()
    assert result["reviewed"] == result["remaining"] == 1
    assert result["decisions"]["0"]["physical_id"] == "note-1"
    assert browser.put("/position/1").status_code == 204
    restarted = client(Review(*review_files))
    assert restarted.get("/queue").json()["position"] == 1
    assert restarted.post("/undo").json()["remaining"] == 2
    assert restarted.get("/queue").json()["position"] == 0
    assert restarted.post("/undo").json()["reviewed"] == 0


def test_invalid_decision_and_locked_group_do_not_persist(review_files):
    browser = client(Review(*review_files))
    assert browser.put("/decision/0", json={"status": "guessed"}).status_code == 422
    assert browser.put("/decision/0", json={"status": "accept", "corrected_label": "10"}).status_code == 422
    assert browser.put("/decision/0", json={"status": "accept", "physical_id": "note-2"}).status_code == 409
    assert browser.put("/decision/0", json={"status": "accept"}, headers={"Origin": "http://other.test"}).status_code == 403
    assert browser.get("/queue", headers={"Host": "other.test"}).status_code == 403
    assert not review_files[-1].exists()


def test_traversal_and_symlink_escape_are_rejected(review_files):
    raw, ledger, _ = review_files
    target = raw.parent / "outside.png"
    (raw / "escape.png").symlink_to(target)
    target.write_bytes((raw / "twenty.png").read_bytes())
    original = ledger.read_text()
    for bad_path in ("../outside.png", "escape.png", str(target)):
        ledger.write_text(original.replace("twenty.png", bad_path))
        with pytest.raises(ValueError, match="Invalid review image path"):
            Review(*review_files)
    ledger.write_text(original)
    browser = client(Review(*review_files))
    assert browser.get("/image/-1").status_code == 404
    assert browser.get("/image/1000").status_code == 404
    (raw / "twenty.png").write_bytes(b"changed")
    assert browser.put("/decision/0", json={"status": "accept"}).status_code == 409
