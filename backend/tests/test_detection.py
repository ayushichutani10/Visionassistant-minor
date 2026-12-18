from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from threading import Barrier

import pytest
from PIL import Image

from backend.app.config import PreprocessingSettings
from backend.app.services import detection
from backend.app.services.preprocessing import preprocess_image
from backend.app.services.router import route_analysis


@pytest.fixture
def image():
    upload = BytesIO()
    with Image.new("RGB", (120, 60)) as original:
        original.save(upload, format="PNG")
    return preprocess_image(upload, PreprocessingSettings(60, 60, 100, 45, 215))


def test_detections_map_to_original_image_and_group_spoken_output(image, mock_detector):
    mock_detector.set_predictions([
        ([22, 11, 32, 25], 0.80, 0),
        ([-2, -3, 16, 20], 0.94, 1),
        ([24, 3, 36, 11], 0.88, 0),
        ([42, 4, 61, 33], 0.71, 2),
        ([5, 5, 10, 10], 0.34, 2),
    ])

    result = detection.analyze(image)

    assert result.status == "ok"
    assert result.confidence == 0.94
    assert result.result["image_size"] == {"width": 120, "height": 60}
    assert result.result["count"] == 4
    objects = result.result["objects"]
    assert [obj["position"] for obj in objects] == ["left", "center", "center", "right"]
    assert objects[0] == {
        "label": "chair", "confidence": 0.94, "position": "left",
        "bounding_box": {"x_min": 0, "y_min": 0, "x_max": 32, "y_max": 40},
    }
    assert objects[-1]["bounding_box"] == {"x_min": 84, "y_min": 8, "x_max": 120, "y_max": 60}
    assert result.spoken_response == (
        "Two people are visible in the center. There is a chair on your left. There is a bottle on your right."
    )
    mock_detector.model.predict.assert_called_once_with(
        source=image.resized, device="cpu", conf=0.35, max_det=20, save=False, verbose=False
    )


def test_configured_threshold_and_limit(image, mock_detector, monkeypatch):
    settings = replace(mock_detector.settings, confidence=0.75, max_detections=1)
    monkeypatch.setattr(detection, "load_detection_settings", lambda: settings)
    mock_detector.set_predictions([
        ([2, 1, 15, 20], 0.75, 1),
        ([22, 11, 32, 25], 0.71, 0),
        ([42, 4, 55, 25], 0.86, 2),
    ])

    result = detection.analyze(image)

    assert result.result["count"] == 1
    assert result.result["objects"][0]["label"] == "bottle"
    assert mock_detector.model.predict.call_args.kwargs["conf"] == 0.75
    assert mock_detector.model.predict.call_args.kwargs["max_det"] == 1


def test_confidence_filter_can_remove_every_detection(image, mock_detector):
    mock_detector.set_predictions([([2, 1, 15, 20], 0.34, 1)])

    result = detection.analyze(image)

    assert result.status == "ok"
    assert result.confidence is None
    assert result.result["objects"] == []
    assert result.spoken_response == "No recognizable objects were detected."


def test_lazy_initialization_and_concurrent_reuse(image, mock_detector):
    mock_detector.loader.assert_not_called()
    barrier = Barrier(4, timeout=5)

    def analyze():
        barrier.wait()
        return detection.analyze(image)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(analyze) for _ in range(4)]
        assert all(future.result().status == "ok" for future in futures)

    mock_detector.loader.assert_called_once_with(mock_detector.settings.model_path)
    assert mock_detector.model.predict.call_count == 4


def test_missing_weights_are_rejected_before_loading(tmp_path):
    with pytest.raises(FileNotFoundError, match="local YOLO"):
        detection._load_model(tmp_path / "yolo11n.pt")


def test_model_loading_failure_is_retriable(image, mock_detector):
    mock_detector.loader.side_effect = [RuntimeError("invalid checkpoint"), mock_detector.model]

    failure = route_analysis("object", image)
    recovered = route_analysis("object", image)

    assert failure.status == "error"
    assert failure.result is failure.confidence is None
    assert failure.warnings[0].code == "service_error"
    assert "checkpoint" not in failure.spoken_response
    assert recovered.status == "ok"
    assert mock_detector.loader.call_count == 2


@pytest.mark.anyio
async def test_inference_failure_preserves_api_error_contract(client, mock_detector):
    mock_detector.model.predict.side_effect = RuntimeError("internal inference failure")
    upload = BytesIO()
    Image.new("RGB", (32, 24)).save(upload, format="PNG")

    response = await client.post(
        "/api/v1/analyze", files={"image": ("image.png", upload.getvalue())}, data={"mode": "object"}
    )

    assert response.status_code == 500
    body = response.json()
    assert body["image"] == {"width": 32, "height": 24, "format": "PNG"}
    assert body["service_result"]["service_name"] == "detection"
    assert body["service_result"]["result"] is None
    assert body["service_result"]["warnings"][0]["code"] == "service_error"
    assert "internal inference failure" not in response.text


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["object", "auto"])
async def test_detection_endpoint_returns_oriented_boxes(client, mock_detector, mode):
    upload = BytesIO()
    original = Image.new("RGB", (80, 40))
    exif = original.getexif()
    exif[274] = 6
    original.save(upload, format="PNG", exif=exif)
    mock_detector.set_predictions([([1, 2, 9, 30], 0.8, 1)])

    response = await client.post(
        "/api/v1/analyze",
        files={"image": ("image.png", upload.getvalue())},
        data={"mode": mode, "query": "What objects are around me?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["mode"] == mode
    assert body["image"] == {"width": 80, "height": 40, "format": "PNG"}
    assert body["processed_size"] == {"width": 40, "height": 80}
    assert body["clarification"] is None
    result = body["service_result"]
    assert result["service_name"] == "detection"
    assert result["result"] == {
        "image_size": {"width": 40, "height": 80},
        "count": 1,
        "objects": [{
            "label": "chair", "confidence": 0.8, "position": "left",
            "bounding_box": {"x_min": 1, "y_min": 2, "x_max": 9, "y_max": 30},
        }],
    }
    assert body["message"] == body["spoken_response"] == result["spoken_response"]


def test_warmup_runs_synthetic_rgb_with_production_config_and_is_idempotent(mock_detector):
    assert not detection.is_loaded()
    assert not detection.is_warmed()

    assert detection.warmup() is True
    assert detection.is_loaded() is True
    assert detection.is_warmed() is True
    mock_detector.loader.assert_called_once_with(mock_detector.settings.model_path)
    mock_detector.model.predict.assert_called_once()
    kwargs = mock_detector.model.predict.call_args.kwargs
    assert kwargs["source"].mode == "RGB"
    assert kwargs["source"].size == detection.WARMUP_IMAGE_SIZE
    assert kwargs["device"] == "cpu"
    assert kwargs["conf"] == 0.35
    assert kwargs["max_det"] == 20
    assert kwargs["save"] is False
    assert kwargs["verbose"] is False

    # Repeated warm-up is a no-op.
    assert detection.warmup() is True
    mock_detector.loader.assert_called_once()
    mock_detector.model.predict.assert_called_once()


def test_warmup_is_thread_safe_under_concurrency(mock_detector):
    barrier = Barrier(4, timeout=5)

    def call_warmup():
        barrier.wait()
        return detection.warmup()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [future.result() for future in [pool.submit(call_warmup) for _ in range(4)]]

    assert results == [True, True, True, True]
    mock_detector.loader.assert_called_once_with(mock_detector.settings.model_path)
    mock_detector.model.predict.assert_called_once()


def test_warmup_distinguishes_loaded_from_warmed_on_predict_failure(mock_detector, caplog):
    mock_detector.model.predict.side_effect = [RuntimeError("/secret/local/path failure"), mock_detector.model.predict.return_value]

    with caplog.at_level("WARNING"):
        assert detection.warmup() is False

    assert detection.is_loaded() is True
    assert detection.is_warmed() is False
    assert "/secret/local/path" not in caplog.text

    # Retrying warm-up reuses the loaded model without reloading weights.
    assert detection.warmup() is True
    assert detection.is_loaded() is True
    assert detection.is_warmed() is True
    mock_detector.loader.assert_called_once()
    assert mock_detector.model.predict.call_count == 2


def test_warmup_handles_missing_weights_safely(monkeypatch, tmp_path, caplog):
    missing = tmp_path / "missing_yolo11n.pt"
    monkeypatch.setattr(detection, "_model", None)
    monkeypatch.setattr(detection, "_model_warmed", False)
    monkeypatch.setattr(detection, "load_detection_settings", lambda: detection.load_detection_settings.__wrapped__())
    monkeypatch.setenv("YOLO_MODEL_PATH", str(missing))

    with caplog.at_level("WARNING"):
        assert detection.warmup() is False

    assert detection.is_loaded() is False
    assert detection.is_warmed() is False
    assert str(missing) not in caplog.text
