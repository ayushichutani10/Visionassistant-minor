from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Barrier
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from backend.app.config import CurrencySettings, load_currency_settings
from backend.app.schemas import ImageQuality
from backend.app.services import currency, currency_model
from backend.app.services.currency_model import CLASSES, CurrencyClassifier, Prediction
from backend.app.services.preprocessing import PreprocessedImage


@pytest.fixture
def image():
    original = Image.new("RGB", (40, 20))
    return PreprocessedImage(original, original, ImageQuality(laplacian_variance=0, mean_brightness=0, warnings=[]))


@pytest.fixture
def enabled(monkeypatch, tmp_path):
    settings = CurrencySettings(True, tmp_path / "checkpoint.pth", "cpu", 0.75)
    monkeypatch.setattr(currency, "load_currency_settings", lambda: settings)
    return settings


def mock_prediction(monkeypatch, label, first, second):
    classifier = Mock()
    classifier.predict.return_value = Prediction(label, first, second, 12.5)
    monkeypatch.setattr(currency, "_classifier", lambda settings: classifier)
    return classifier


@pytest.mark.parametrize("label", currency_model.ACTIVE_CLASSES)
def test_supported_classes(image, enabled, monkeypatch, label):
    mock_prediction(monkeypatch, label, 0.91, 0.05)
    result = currency.analyze(image)
    reason = "background" if label == "background" else None
    assert result.status == "ok"
    assert result.confidence == 0.91
    assert result.result == {
        "denomination": None if reason else int(label), "currency": "INR",
        "recognition_status": "rejected" if reason else "recognized",
        "rejection_reason": reason, "inference_duration_ms": 12.5,
    }
    if not reason:
        assert f"{label} rupee" in result.spoken_response


@pytest.mark.parametrize(("first", "second", "threshold", "reason"), [
    (0.73, 0.16, 0.75, "low_confidence"),
    (0.46, 0.42, 0.40, "ambiguous"),
])
def test_rejection_hides_denomination(image, monkeypatch, first, second, threshold, reason):
    monkeypatch.setattr(currency, "load_currency_settings",
                        lambda: CurrencySettings(enabled=True, confidence_threshold=threshold))
    mock_prediction(monkeypatch, "500", first, second)
    result = currency.analyze(image)
    assert result.result["rejection_reason"] == reason
    assert result.result["denomination"] is None
    assert "500" not in result.spoken_response


def test_unsupported_denomination_safely_abstains(image, enabled, monkeypatch):
    mock_prediction(monkeypatch, "2000", 0.96, 0.02)
    result = currency.analyze(image)
    assert result.status == "ok"
    assert result.result["recognition_status"] == "rejected"
    assert result.result["rejection_reason"] == "ambiguous"
    assert result.result["denomination"] is None
    assert "2000" not in result.spoken_response


def test_seven_class_calibrated_checkpoint_loads_and_applies_temperature(tmp_path):
    from torch import nn
    from torchvision.models import mobilenet_v3_small

    model = mobilenet_v3_small(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(currency_model.ACTIVE_CLASSES))
    # Force deterministic logits favoring index 4 ("200") with known gap
    with torch.no_grad():
        model.classifier[-1].weight.zero_()
        model.classifier[-1].bias.copy_(torch.tensor([0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0]))

    ckpt_t1 = tmp_path / "m7_t1.pth"
    ckpt_t2 = tmp_path / "m7_t2.pth"
    base = {
        "architecture": currency_model.ARCHITECTURE,
        "class_to_index": currency_model.ACTIVE_CLASS_TO_INDEX,
        "input_size": [224, 224],
        "normalization": {"mean": list(currency_model.MEAN), "std": list(currency_model.STD)},
        "input_policy": currency_model.INPUT_POLICY,
        "model": model.state_dict(),
    }
    torch.save({**base, "temperature": 1.0}, ckpt_t1)
    torch.save({**base, "temperature": 2.0}, ckpt_t2)

    img = Image.new("RGB", (120, 80), (180, 140, 60))
    pred_t1 = CurrencyClassifier(ckpt_t1, "cpu").predict(img)
    pred_t2 = CurrencyClassifier(ckpt_t2, "cpu").predict(img)
    assert pred_t1.label == "200" and pred_t2.label == "200"
    assert pred_t1.confidence > pred_t2.confidence  # higher T softens overconfident logits

    # Reject non-positive temperature
    ckpt_bad = tmp_path / "m7_bad_t.pth"
    torch.save({**base, "temperature": 0.0}, ckpt_bad)
    with pytest.raises(currency_model.ModelUnavailable):
        currency_model.load_model(ckpt_bad, "cpu")


def test_disabled_is_default_and_has_no_model_access(image, monkeypatch):
    monkeypatch.delenv("CURRENCY_ENABLED", raising=False)
    monkeypatch.setattr("backend.app.config.load_dotenv", lambda: None)
    load_currency_settings.cache_clear()
    try:
        classifier = Mock(side_effect=AssertionError("disabled service must skip loading"))
        monkeypatch.setattr(currency, "_classifier", classifier)
        result = currency.analyze(image)
        assert result.status == "not_implemented"
        assert result.result is result.confidence is None
        classifier.assert_not_called()
    finally:
        load_currency_settings.cache_clear()


@pytest.mark.parametrize("checkpoint", ["missing", "invalid", "incompatible_mapping", "invalid_state"])
def test_checkpoint_failures_are_handled(image, enabled, checkpoint):
    if checkpoint == "invalid":
        enabled.model_path.write_bytes(b"not a checkpoint")
    if checkpoint in {"incompatible_mapping", "invalid_state"}:
        torch.save({
            "class_to_index": {"background": 0} if checkpoint == "incompatible_mapping" else currency_model.CLASS_TO_INDEX,
            "architecture": currency_model.ARCHITECTURE, "input_size": [224, 224],
            "normalization": {"mean": list(currency_model.MEAN), "std": list(currency_model.STD)},
            "input_policy": currency_model.INPUT_POLICY, "model": {},
        }, enabled.model_path)
    result = currency.analyze(image)
    assert result.status == "error"
    assert result.result is result.confidence is None
    assert result.warnings[0].code == "currency_model_unavailable"
    assert str(enabled.model_path) not in result.model_dump_json()


def test_model_is_loaded_once_under_concurrency(image, enabled, monkeypatch):
    loader = Mock(return_value=(lambda x: torch.tensor([[12.0, 0, 0, 0, 0, 0, 0, 0]]), "cpu"))
    monkeypatch.setattr(currency_model, "load_model", loader)
    currency._classifier.cache_clear()
    gate = Barrier(4, timeout=10)

    def recognize():
        gate.wait()
        return currency.analyze(image).result["denomination"]

    try:
        with ThreadPoolExecutor(max_workers=4) as executor:
            assert list(executor.map(lambda _: recognize(), range(4))) == [10] * 4
        loader.assert_called_once_with(enabled.model_path, "cpu")
    finally:
        currency._classifier.cache_clear()


def test_uses_encoded_jpeg_draft_and_exif_path(monkeypatch, tmp_path):
    captured = []
    loader = lambda *_: (lambda x: captured.append(x) or torch.zeros((1, 8)), "cpu")
    monkeypatch.setattr(currency_model, "load_model", loader)
    original = Image.new("RGB", (1300, 800), (230, 50, 70))
    exif = original.getexif()
    exif[274] = 6
    buf = BytesIO()
    original.save(buf, format="JPEG", exif=exif)
    buf.seek(0)
    with Image.open(buf) as jpeg:
        jpeg.draft("RGB", (512, round(800 * 512 / 1300)))
        from PIL import ImageOps
        from torchvision import transforms

        fit = ImageOps.contain(ImageOps.exif_transpose(jpeg).convert("RGB"), (224, 224), Image.Resampling.LANCZOS)
    expected = Image.new("RGB", (224, 224), (124, 116, 104))
    expected.paste(fit, ((224 - fit.width) // 2, (224 - fit.height) // 2))
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(currency_model.MEAN, currency_model.STD)])
    CurrencyClassifier(tmp_path / "mock.pth", "cpu").predict(original, source=buf)
    assert buf.tell() == 0
    assert torch.equal(captured[0], transform(expected).unsqueeze(0))


def test_language_templates(image, enabled, monkeypatch):
    mock_prediction(monkeypatch, "50", 0.91, 0.05)
    result = currency.CurrencyResult.model_validate(currency.analyze(image).result)
    assert currency.spoken_currency(result, "en") == "This appears to be a 50 rupee note."
    assert "50 रुपये" in currency.spoken_currency(result, "hi")
    assert "50 ரூபாய்" in currency.spoken_currency(result, "ta")


@pytest.mark.anyio
@pytest.mark.parametrize(("mode", "query"), [("currency", ""), ("auto", "What denomination is this?")])
async def test_api_envelope_and_input_forwarding(client, enabled, monkeypatch, mode, query):
    classifier = mock_prediction(monkeypatch, "200", 0.93, 0.03)
    buf = BytesIO()
    Image.new("RGB", (40, 20)).save(buf, format="PNG")
    response = await client.post("/api/v1/analyze", files={"image": ("note.png", buf.getvalue())},
                                 data={"mode": mode, "query": query})
    body = response.json()
    assert response.status_code == 200
    assert body["mode"] == mode and body["status"] == "ok"
    assert body["clarification"] is None
    assert body["service_result"]["service_name"] == "currency"
    assert body["service_result"]["result"]["denomination"] == 200
    assert body["message"] == body["spoken_response"] == body["service_result"]["spoken_response"]
    assert classifier.predict.call_args.kwargs["source"] is not None


@pytest.mark.anyio
async def test_invalid_image_is_rejected_before_loading(client, enabled, monkeypatch):
    classifier = Mock()
    monkeypatch.setattr(currency, "_classifier", classifier)
    response = await client.post("/api/v1/analyze", files={"image": ("note.png", b"invalid")},
                                 data={"mode": "currency"})
    assert response.status_code == 422
    classifier.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize(("enabled_value", "expected_status", "expected_code"), [
    (False, 501, None), (True, 500, "currency_model_unavailable"),
])
async def test_currency_unavailable_api_preserves_envelope(
    client, monkeypatch, tmp_path, enabled_value, expected_status, expected_code
):
    settings = CurrencySettings(enabled_value, tmp_path / "missing.pth")
    monkeypatch.setattr(currency, "load_currency_settings", lambda: settings)
    buf = BytesIO()
    Image.new("RGB", (40, 20)).save(buf, format="PNG")
    response = await client.post("/api/v1/analyze", files={"image": ("note.png", buf.getvalue())},
                                 data={"mode": "currency"})
    assert response.status_code == expected_status
    service = response.json()["service_result"]
    assert service["result"] is service["confidence"] is None
    if expected_code:
        assert service["warnings"][0]["code"] == expected_code
    assert str(settings.model_path) not in response.text


@pytest.mark.anyio
async def test_inference_failure_uses_router_error_envelope(client, enabled, monkeypatch):
    classifier = mock_prediction(monkeypatch, "100", 0.95, 0.02)
    classifier.predict.side_effect = RuntimeError("internal failure")
    buf = BytesIO()
    Image.new("RGB", (40, 20)).save(buf, format="PNG")
    response = await client.post("/api/v1/analyze", files={"image": ("note.png", buf.getvalue())},
                                 data={"mode": "currency"})
    assert response.status_code == 500
    assert response.json()["service_result"]["warnings"][0]["code"] == "service_error"
    assert "internal failure" not in response.text


@pytest.mark.parametrize("arch", ["torchvision.mobilenet_v3_large", "torchvision.efficientnet_b0"])
def test_multi_architecture_calibrated_checkpoints_load_and_predict(tmp_path, arch):
    from torch import nn
    from torchvision.models import efficientnet_b0, mobilenet_v3_large

    builder = mobilenet_v3_large if "mobilenet" in arch else efficientnet_b0
    model = builder(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(currency_model.ACTIVE_CLASSES))
    with torch.no_grad():
        model.classifier[-1].weight.zero_()
        model.classifier[-1].bias.copy_(torch.tensor([0.0, 0.0, 0.0, 4.5, 0.0, 0.0, 0.0]))

    ckpt = tmp_path / f"{arch.split('.')[-1]}.pth"
    torch.save({
        "architecture": arch,
        "class_to_index": currency_model.ACTIVE_CLASS_TO_INDEX,
        "input_size": [224, 224],
        "normalization": {"mean": list(currency_model.MEAN), "std": list(currency_model.STD)},
        "input_policy": currency_model.INPUT_POLICY,
        "temperature": 1.25,
        "model": model.state_dict(),
    }, ckpt)

    pred = CurrencyClassifier(ckpt, "cpu").predict(Image.new("RGB", (120, 80), (140, 110, 160)))
    assert pred.label == "100"
    assert 0.5 < pred.confidence <= 1.0
    assert 0.0 <= pred.normalized_entropy <= 1.0


def test_unallowlisted_architecture_is_rejected(tmp_path):
    ckpt = tmp_path / "bad_arch.pth"
    torch.save({
        "architecture": "torchvision.resnet152",
        "class_to_index": currency_model.ACTIVE_CLASS_TO_INDEX,
        "input_size": [224, 224],
        "normalization": {"mean": list(currency_model.MEAN), "std": list(currency_model.STD)},
        "input_policy": currency_model.INPUT_POLICY,
        "model": {},
    }, ckpt)
    with pytest.raises(currency_model.ModelUnavailable):
        currency_model.load_model(ckpt, "cpu")


def test_high_entropy_prediction_abstains_and_never_implies_counterfeit_detection(image, enabled, monkeypatch):
    classifier = Mock()
    classifier.predict.return_value = Prediction("500", 0.86, 0.05, 9.0, normalized_entropy=0.72)
    monkeypatch.setattr(currency, "_classifier", lambda settings: classifier)
    res = currency.analyze(image)
    assert res.result["recognition_status"] == "rejected"
    assert res.result["rejection_reason"] == "ambiguous"
    assert res.result["denomination"] is None
    assert "500" not in res.spoken_response
    for lang in ("en", "hi", "ta"):
        for text in currency.CURRENCY_MESSAGES[lang].values():
            low = text.lower()
            assert "counterfeit" not in low and "genuine" not in low and "authentic" not in low and "fake" not in low
