import hashlib
import json

from fastapi.testclient import TestClient

from ml.tests.test_currency_review import review_files
from ml.tools.currency_assisted import AssistedReview, load_assisted, proposal
from ml.tools.currency_review import Review, create_app


def test_assisted_proposal_does_not_promote_review_or_infer_session():
    item = {"label": "2000", "path": "image.jpg", "sha256": "digest", "source": "Roboflow"}
    intake = {"observed_series": "modern", "observed_side": "back", "exact_matches": [],
              "near_matches": ["other.jpg"], "source_url": "https://example.org", "license": "CC BY 4.0",
              "attribution": "Example"}
    result = proposal(item, {}, None, intake)
    assert result["fields"]["circulation"] == "withdrawn"
    assert result["fields"]["legal_tender"] == "legal_tender"
    assert result["fields"]["side"] == "back"
    assert result["fields"]["session_id"] == ""
    assert result["rights"] == "unresolved"
    assert not result["training_eligible"]
    assert result["recommendation"] == "possible_duplicate"


def test_assisted_save_undo_and_image_check_preserve_original(review_files):
    raw, _, saved = review_files
    review = Review(*review_files)
    review.position(1)
    original = saved.read_bytes()
    item = {
        "path": "twenty.png", "sha256": hashlib.sha256((raw / "twenty.png").read_bytes()).hexdigest(),
        "training_eligible": False, "fields": {"denomination": "20", "series": "older", "side": "back"},
    }
    state = saved.with_name("assisted.json")

    def browser():
        return TestClient(create_app(Review(*review_files), AssistedReview(raw, [item], state)),
                          base_url="http://127.0.0.1:8765")

    with browser() as client:
        assert client.get("/assisted").status_code == 200
        assert client.get("/assisted/available").json()["available"]
        assert client.get("/assisted/image/0?thumb=true").status_code == 200
        assert client.get("/assisted/queue").json()["items"][0]["fields"]["side"] == "back"
        assert client.put("/assisted/decision/0", json={"action": "skip", "denomination": "20"}).status_code == 422
        confirmation = {"action": "confirm", "denomination": "20", "series": "older", "side": "front"}
        result = client.put("/assisted/decision/0", json=confirmation)
        assert result.status_code == 200
        assert not result.json()["items"][0]["training_eligible"]

    with browser() as client:
        assert client.get("/assisted/queue").json()["items"][0]["review"]["side"] == "front"
        assert client.post("/assisted/undo").json()["items"][0]["review"] is None
        (raw / "twenty.png").write_bytes(b"changed")
        assert client.put("/assisted/decision/0", json=confirmation).status_code == 409
    assert saved.read_bytes() == original

def test_modern_priority_audit_applies_only_to_matching_image_and_preserves_status(tmp_path):
    fields = {"denomination": "50", "side": "unknown", "physical_id": ""}
    base_item = {"roboflow": True, "training_eligible": False, "duplicate": False, "fields": fields}
    items = [{**base_item, "path": name, "sha256": sha} for name, sha in
             [("one.jpg", "one"), ("two.jpg", "two"), ("stale.jpg", "changed")]]
    audit = [{
        "path": name, "sha256": sha, "denomination": "50", "side": "back",
        "physical_id": "opaque-50", "visual_assessment": "modern", "denomination_assessment": "verified",
        "rank": rank, "reason": "Compare repeat views",
    } for name, sha, rank in [("one.jpg", "one", 1), ("two.jpg", "two", None), ("stale.jpg", "old", 2)]]
    (tmp_path / "proposals.json").write_text(json.dumps(items))
    (tmp_path / "modern-priority-audit.json").write_text(json.dumps(audit))

    first, repeat, stale = load_assisted(tmp_path, tmp_path).snapshot()["items"]
    assert first["modern_priority_rank"] == 1
    assert first["fields"]["side"] == "back"
    assert first["fields"]["physical_id"] == "opaque-50"
    assert first["duplicate"] and repeat["duplicate"]
    assert repeat["modern_priority_rank"] is None
    assert "modern_priority_rank" not in stale
    assert stale["fields"]["side"] == "unknown"
    assert not first["training_eligible"] and first["review"] is None
