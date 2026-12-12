import csv
import hashlib
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ml.scripts.prepare_currency import CLASSES
from ml.scripts.prepare_currency_training_only import REVIEW_FIELDS
from ml.tools.currency_design import annotate, coverage, order_modern, valid_positive
from ml.tools.currency_expansion import audit_intake, reconcile, visual_hit
from ml.tools.currency_review import Review, create_app


def photo(path, index=0):
    path.parent.mkdir(exist_ok=True, parents=True)
    with Image.new("RGB", (16, 16), (index, 70, 120)) as image:
        image.save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def data(tmp_path):
    raw = tmp_path / "raw"
    ledger = tmp_path / "ledger.csv"
    rows = []
    for index, label in enumerate(CLASSES):
        name = f"base-{index}.png"
        rows.append((name, label, "include", "baseline", label, photo(raw / name, index), "", ""))
    for label, category in [("20", "INDIA20"), ("500", "INDIA500"), ("50", "INDIA50OLD")]:
        name = f"queue-{label}.png"
        rows.append((name, label, "awaiting_visual_review", "Meshram INR v1", category,
                     photo(raw / name, index + int(label) % 30 + int(label) // 30), "", ""))
    with ledger.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(REVIEW_FIELDS)
        writer.writerows(rows)
    return raw, ledger, tmp_path / "state.json"


def test_modern_priority_coverage_and_explicit_bulk_undo(data):
    review = Review(*data)
    browser = TestClient(create_app(review), base_url="http://127.0.0.1:8765")
    state = browser.get("/queue").json()
    assert [item["label"] for item in state["items"]] == ["20", "500", "50"]
    assert state["modern_order"] == [1, 0, 2]
    assert [item["series_hint"] for item in state["items"]] == ["unknown", "modern", "older"]
    assert state["coverage"]["by"]["series"]["unknown"]["pending"] == 3
    confirmed = {"indices": [0, 1], "status": "reject", "confirmed": True}
    assert browser.post("/bulk", json={**confirmed, "confirmed": False}).status_code == 422
    assert browser.post("/bulk", json={**confirmed, "status": "accept"}).status_code == 422
    assert browser.post("/bulk", json=confirmed).json()["reviewed"] == 2
    restored = TestClient(create_app(Review(*data)), base_url="http://127.0.0.1:8765")
    assert restored.post("/undo").json()["reviewed"] == 0


def test_design_and_currency_eligibility():
    modern = {"series": "modern", "legal_tender": "legal_tender", "circulation": "withdrawn"}
    assert valid_positive("2000", modern)
    assert valid_positive("20", {**modern, "series": "older"})
    assert not valid_positive("500", {**modern, "series": "older"})
    assert not valid_positive("1000", modern)
    assert not valid_positive("20", {**modern, "legal_tender": "demonetised"})


def test_intake_provenance_duplicate_gate_and_legacy_decisions(data, tmp_path):
    raw, _, state_path = data
    name = "modern-expansion/example.png"
    digest = photo(raw / name)
    row = {"path": name, "sha256": digest, "label": "20", "source": "test deposit", "category": "20",
           "author": "Example", "license": "CC BY 4.0", "source_url": "https://example.org/example.png"}
    assert visual_hit(((0, 0),), ((1, 1),))
    with pytest.raises(ValueError, match="provenance|source"):
        audit_intake(raw, [{**row, "source_url": "file:///tmp/photo.png"}], [])
    intake_row = audit_intake(raw, [row], ["base-0.png"])[0]
    assert intake_row["exact_matches"] == ["base-0.png"]
    assert "exact_match_review" in intake_row["flags"]
    review = Review(*data)
    legacy = review.state.copy()
    legacy.pop("supplement_paths")
    legacy["decisions"] = {"0": {"status": "accept", "notes": "old decision"}}
    legacy["undo"] = {"index": 0, "previous": None}
    state_path.write_text(json.dumps(legacy))
    intake = tmp_path / "intake.json"
    intake.write_text(json.dumps([intake_row]))
    upgraded = Review(*data, intake=intake)
    assert upgraded.snapshot()["decisions"]["0"]["notes"] == "old decision"
    browser = TestClient(create_app(upgraded), base_url="http://127.0.0.1:8765")
    assert browser.put("/decision/3", json={"status": "accept"}).status_code == 422
    assert browser.put("/decision/3", json={"status": "accept", "series": "modern",
                                         "legal_tender": "legal_tender", "side": "front"}).status_code == 200
    report = reconcile(upgraded, tmp_path / "version")
    assert sum(report["training_manifest"]["counts"].values()) == 8
    assert report["by"]["side"]["front"]["accepted"] == 1
    assert {p.name for p in (tmp_path / "version/manifests").iterdir()} == {"dataset.json", "train.csv"}

def test_confirmed_design_stays_separate_from_source_hints():
    def item(category, observed=None, decision=None):
        row = {"category": category, "label": "20", "source": "example", "coverage_status": "pending"}
        if observed:
            row["observed_series"] = observed
        return {**row, **annotate(row, decision)}

    rows = [item("INDIA500"), item("INDIA20"), item("pilot", "modern"),
            item("INDIA500", "modern", {"series": "older"})]
    assert [row["design_evidence"] for row in rows] == [
        "suspected_modern", "unknown", "confirmed_modern", "confirmed_older",
    ]
    assert [row["confirmed_series"] for row in rows] == ["unknown", "unknown", "modern", "older"]
    assert order_modern(rows, {}) == [2, 0, 1, 3]
    assert coverage(rows)["by"]["design_evidence"]["suspected_modern"] == {"pending": 1}
