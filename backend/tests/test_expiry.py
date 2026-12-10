from datetime import date
from io import BytesIO
from unittest.mock import Mock

import pytest
from PIL import Image

from backend.app.config import ExpirySettings
from backend.app.schemas import BoundingBox, ImageDimensions, OCRResult, TextRegion
from backend.app.services import expiry
from backend.app.services.expiry_dates import resolve_expiry

TODAY = date(2026, 12, 11)


def result(*lines, confidence=0.95, settings=None, columns=None):
    regions = []
    for index, line in enumerate(lines):
        left = columns[index] if columns else 10
        box = BoundingBox(x_min=left, y_min=index * 20, x_max=left + 250, y_max=index * 20 + 16)
        regions.append(TextRegion(text=line, confidence=confidence, bounding_box=box))
    recognized = OCRResult(
        text="\n".join(lines), regions=regions, languages=("en", "hi"),
        image_size=ImageDimensions(width=700, height=400),
    )
    return resolve_expiry(recognized, TODAY, settings or ExpirySettings())


@pytest.mark.parametrize(("raw", "normalized"), [
    ("31/12/2026", "2026-12-31"), ("31-12-2026", "2026-12-31"),
    ("31.12.2026", "2026-12-31"), ("31 / 12 / 26", "2026-12-31"),
    ("12/2026", "2026-12"), ("12/26", "2026-12"),
    ("2026-12-31", "2026-12-31"), ("31 Dec 2026", "2026-12-31"),
    ("DEC 2026", "2026-12"), ("31 December, 2026", "2026-12-31"),
    ("29-Feb-2028", "2028-02-29"), ("December 2026", "2026-12"),
    ("२४/१२/२०२६", "2026-12-24"),
])
def test_formats(raw, normalized):
    outcome = result("EXP DATE: " + raw)
    assert outcome.normalized_date == normalized
    assert outcome.precision == ("month" if len(normalized) == 7 else "day")
    assert outcome.classification == "expiry"


@pytest.mark.parametrize(("text", "status", "reason"), [
    ("EXP 29/02/2027", "unknown", "invalid_date"),
    ("EXP 31/04/2027", "unknown", "invalid_date"),
    ("EXP 16/15/2026", "unknown", "invalid_date"),
    ("EXP 12/0000", "unknown", "invalid_date"),
    ("EXP 13/02", "unknown", "partial_date"),
    ("EXP 31/", "unknown", "unreadable_date"),
    ("EXP 03/04/2027", "ambiguous", "ambiguous_format"),
    ("EXP 10/12", "ambiguous", "ambiguous_format"),
    ("EXP 2O/12/2026", "unknown", "uncertain_characters"),
    ("EXP 12/2O26", "unknown", "uncertain_characters"),
    ("MFD 13/11/2026", "not_found", "missing_expiry_label"),
    ("31/12/2026", "not_found", "missing_expiry_label"),
    ("", "not_found", "no_readable_text"),
    ("Many ingredients listed", "not_found", "no_date_found"),
    ("EXP 31 Dec 2026 or 31 Jan 2027", "ambiguous", "conflicting_dates"),
])
def test_rejections(text, status, reason):
    outcome = result(text)
    assert (outcome.status, outcome.reason) == (status, reason)
    assert outcome.normalized_date is None and outcome.days_remaining is None


def test_region_context():
    outcome = result("MFG: 15 May 2026", "PKD: 16 May 2026", "EXP", "31 December 2026")
    assert [row.classification for row in outcome.candidates] == ["manufacturing", "packaging", "expiry"]
    assert outcome.days_remaining == 20
    assert result("EXP", "31 December 2026", columns=[0, 500]).status == "unknown"
    outcome = result("Packed on 14 Jan 2026", "31/12/2026 EXP")
    assert [row.classification for row in outcome.candidates] == ["packaging", "expiry"]


@pytest.mark.parametrize(("lines", "expected"), [
    (("MFG 31 Aug 2026", "Best before 6 months from manufacture"), "2027-02-28"),
    (("PKD Sep 2026", "Best before 12 months from packing"), "2027-09"),
    (("MFD 31 Jan 2026", "Use within 90 days of manufacturing"), "2026-05-01"),
    (("MFG 29 Feb 2024", "Best before", "1 year from manufacture"), "2025-02-28"),
])
def test_relative_dates(lines, expected):
    outcome = result(*lines)
    assert outcome.normalized_date == expected
    assert outcome.precision == ("month" if len(expected) == 7 else "day")
    assert "calendar arithmetic" in outcome.calculation_assumption
    if expected.endswith("-02-28"):
        assert "last day" in outcome.calculation_assumption


@pytest.mark.parametrize(("lines", "reason"), [
    (("MFG Sep 2026", "Use within 90 days of manufacturing"), "reference_requires_day"),
    (("Best before 6 months from manufacture",), "missing_reference_date"),
    (("MFG 12/02/2026", "Best before 6 months from manufacture"), "uncertain_reference_date"),
    (("MFG 15 May 2026", "MFG 16 May 2026", "Best before 6 months from manufacture"), "conflicting_reference_dates"),
    (("MFG 15 May 2026", "Best before 6 months after opening"), "unreadable_duration"),
])
def test_relative_rejection(lines, reason):
    assert result(*lines).reason == reason


@pytest.mark.parametrize(("raw", "status", "days"), [
    ("10 Dec 2026", "expired", -1), ("11 Dec 2026", "expires_today", 0),
    ("12 Dec 2026", "expiring_soon", 1), ("11 Jan 2027", "not_expired", 31),
    ("Dec 2026", "unknown", None), ("Nov 2026", "expired", None), ("Feb 2027", "not_expired", None),
])
def test_date_status(raw, status, days):
    outcome = result("EXPIRES: " + raw)
    assert (outcome.status, outcome.days_remaining) == (status, days)


def test_threshold_and_conflicting_products():
    assert result("EXP 12 Dec 2026", settings=ExpirySettings(soon_days=0)).status == "not_expired"
    assert result("USE BY 31 Dec 2026", confidence=0.62).reason == "low_ocr_confidence"
    assert result("EXP 31 Dec 2026", "EXP 31 Jan 2027").status == "ambiguous"
    assert result("EXP 31 Dec 2026", "EXP 31/12/26").normalized_date == "2026-12-31"
    assert result("MFG 14 Aug 2026", "MFD 16 Aug 2026", "EXP 31 Dec 2026").status == "ambiguous"
    assert result("MFG 20 Jan 2027", "EXP 31 Dec 2026").reason == "reference_after_expiry"


def test_date_types_and_localized_speech():
    assert "refers to quality" in expiry.spoken_expiry(result("BB 31 Dec 2026"))
    use = result("USE BY 31 Dec 2026")
    assert use.classification == "use_by"
    assert "quality" not in expiry.spoken_expiry(use)
    assert "cannot establish product safety" in expiry.spoken_expiry(use)
    hindi = result("समाप्ति तिथि 31 Dec 2026")
    tamil = result("காலாவதி தேதி 31 Dec 2026")
    assert hindi.normalized_date == tamil.normalized_date == "2026-12-31"
    assert "समाप्ति" in expiry.spoken_expiry(hindi, "hi")
    assert "காலாவதி" in expiry.spoken_expiry(tamil, "ta")


@pytest.fixture
def upload():
    output = BytesIO()
    Image.new("RGB", (400, 200), "white").save(output, format="PNG")
    return output.getvalue()


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["expiry", "auto"])
async def test_api_runs_ocr_once(client, mock_ocr, upload, mode):
    mock_ocr.read_lines.return_value = [("Best Before 31 Dec 2026", 0.99, (5, 5, 350, 25))]
    response = await client.post("/api/v1/analyze", files={"image": ("label.png", upload)},
                                 data={"mode": mode, "query": "Check the best-before date"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok" and body["mode"] == mode and body["clarification"] is None
    outcome = body["service_result"]
    assert outcome["service_name"] == "expiry" and outcome["confidence"] is None
    assert outcome["result"]["normalized_date"] == "2026-12-31"
    assert outcome["result"]["classification"] == "best_before"
    assert body["spoken_response"] == outcome["spoken_response"]
    mock_ocr.read_lines.assert_called_once()


@pytest.mark.anyio
async def test_ocr_failure_preserves_error_envelope(client, monkeypatch, upload):
    read = Mock(side_effect=RuntimeError("private model path"))
    monkeypatch.setattr(expiry.ocr, "recognize_text", read)
    response = await client.post("/api/v1/analyze", files={"image": ("label.png", upload)}, data={"mode": "expiry"})
    assert response.status_code == 500
    body = response.json()
    assert body["service_result"]["service_name"] == "expiry"
    assert body["service_result"]["result"] is None
    assert body["service_result"]["warnings"][0]["code"] == "service_error"
    assert "private model path" not in response.text


@pytest.mark.anyio
async def test_invalid_upload_precedes_ocr(client, monkeypatch):
    read = Mock()
    monkeypatch.setattr(expiry.ocr, "recognize_text", read)
    response = await client.post("/api/v1/analyze", files={"image": ("label.jpg", b"invalid")}, data={"mode": "expiry"})
    assert response.status_code == 422
    read.assert_not_called()
