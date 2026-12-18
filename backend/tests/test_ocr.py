from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from threading import Barrier, Event
from unittest.mock import Mock

import pytest
from PIL import Image

from backend.app.config import OCRSettings, PreprocessingSettings
from backend.app.services import ocr
from backend.app.services.preprocessing import preprocess_image
from backend.app.services.router import route_analysis


@pytest.fixture
def image():
    upload = BytesIO()
    Image.new("RGB", (120, 60), "white").save(upload, format="PNG")
    return preprocess_image(upload, PreprocessingSettings(60, 60, 100, 45, 215))


@pytest.mark.parametrize("text", ["Welcome", "आपका स्वागत है", "Library — स्वागत है"])
def test_ocr_preserves_recognized_unicode(image, mock_ocr, text):
    mock_ocr.read_lines.return_value = [(text, 0.95, (10, 3, 28, 13))]

    result = ocr.recognize_text(image)

    assert result.text == text
    assert result.languages == ("en", "hi")
    assert result.image_size.model_dump() == {"width": 120, "height": 60}
    assert result.regions[0].model_dump() == {
        "text": text,
        "confidence": 0.95,
        "bounding_box": {"x_min": 20, "y_min": 6, "x_max": 56, "y_max": 26},
    }
    mock_ocr.read_lines.assert_called_once_with(mock_ocr.reader, image.resized)


def test_reading_order_and_configured_confidence_filter(image, mock_ocr, monkeypatch):
    settings = replace(mock_ocr.settings, languages=("hi", "en"), confidence=0.65)
    monkeypatch.setattr(ocr, "load_ocr_settings", lambda: settings)
    # The first column is read in full before the second.
    mock_ocr.read_lines.return_value = [
        ("Library\n", 0.90, (-1, 2, 20, 8)),
        ("स्वागत है", 0.65, (2, 14, 24, 20)),
        ("Hours", 0.85, (29, 3, 62, 10)),
        ("uncertain", 0.64, (30, 14, 55, 19)),
        (" ", 0.99, (30, 22, 55, 28)),
    ]

    response = ocr.analyze(image)

    assert response.result["text"] == "Library\nस्वागत है\nHours"
    assert response.result["languages"] == ["hi", "en"]
    assert response.result["regions"][0]["bounding_box"]["x_min"] == 0
    assert response.result["regions"][-1]["bounding_box"]["x_max"] == 120
    assert response.confidence == pytest.approx(0.80)
    assert response.spoken_response.startswith("Some text may be missing or inaccurate.\nLibrary\nस्वागत है")
    assert response.spoken_response.endswith(image.quality.warnings[-1].message)
    assert [warning.code for warning in response.warnings] == ["blurry", "too_bright", "low_text_confidence"]


def test_empty_after_confidence_filter(image, mock_ocr):
    mock_ocr.read_lines.return_value = [("barely legible", 0.2, (1, 2, 10, 12))]

    response = ocr.analyze(image)

    assert response.status == "ok"
    assert response.result["text"] == ""
    assert response.result["regions"] == []
    assert response.confidence is None
    assert response.spoken_response == "No readable text was detected. Try moving closer or improving the lighting."
    assert response.warnings == image.quality.warnings


def test_lazy_concurrent_reader_reuse(image, mock_ocr):
    mock_ocr.loader.assert_not_called()
    barrier = Barrier(4, timeout=5)

    def recognize():
        barrier.wait()
        return ocr.recognize_text(image)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [pool.submit(recognize) for _ in range(4)]
        assert all(result.result().text == "" for result in results)

    mock_ocr.loader.assert_called_once_with(mock_ocr.settings)
    assert mock_ocr.read_lines.call_count == 4


def test_missing_language_file_is_rejected(tmp_path):
    (tmp_path / "eng.traineddata").touch()
    settings = OCRSettings(tmp_path, ("en", "hi"), 0.5)

    with pytest.raises(FileNotFoundError, match="hin.traineddata"):
        ocr._load_reader(settings)


def test_native_adapter_skips_nontext_and_clears_page(image):
    reader = Mock()
    iterator = reader.GetIterator.return_value
    iterator.Empty.side_effect = [True, False]
    iterator.GetUTF8Text.return_value = "Library"
    iterator.Confidence.return_value = 90
    iterator.BoundingBox.return_value = (1, 2, 30, 18)
    iterator.Next.side_effect = [True, False]

    assert ocr._read_lines(reader, image.resized) == [("Library", 0.9, (1, 2, 30, 18))]
    reader.SetImage.assert_called_once_with(image.resized)
    reader.Recognize.assert_called_once()
    reader.Clear.assert_called_once()


def test_initialization_can_be_retried(image, mock_ocr):
    mock_ocr.loader.side_effect = [RuntimeError("invalid model"), mock_ocr.reader]

    failure = route_analysis("ocr", image)
    recovered = route_analysis("ocr", image)

    assert failure.status == "error"
    assert failure.result is failure.confidence is None
    assert failure.warnings[0].code == "service_error"
    assert "invalid model" not in failure.spoken_response
    assert recovered.status == "ok"
    assert mock_ocr.loader.call_count == 2


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["ocr", "auto"])
async def test_ocr_endpoint_with_exif_orientation(client, mock_ocr, mode):
    upload = BytesIO()
    image = Image.new("RGB", (80, 40))
    exif = image.getexif()
    exif[274] = 6
    image.save(upload, format="PNG", exif=exif)
    mock_ocr.read_lines.return_value = [("Welcome — नमस्ते", 0.95, (1, 2, 12, 24))]

    response = await client.post(
        "/api/v1/analyze",
        files={"image": ("label.png", upload.getvalue())},
        data={"mode": mode, "query": "What does this say?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == mode
    assert body["image"] == {"width": 80, "height": 40, "format": "PNG"}
    assert body["processed_size"] == {"width": 40, "height": 80}
    assert body["clarification"] is None
    assert body["spoken_response"].startswith("Welcome — नमस्ते")
    result = body["service_result"]
    assert result["service_name"] == "ocr"
    assert result["result"] == {
        "text": "Welcome — नमस्ते",
        "image_size": {"width": 40, "height": 80},
        "languages": ["en", "hi"],
        "regions": [{
            "text": "Welcome — नमस्ते",
            "confidence": 0.95,
            "bounding_box": {"x_min": 1, "y_min": 2, "x_max": 12, "y_max": 24},
        }],
    }


@pytest.mark.anyio
async def test_ocr_inference_failure_preserves_error_contract(client, image, mock_ocr):
    mock_ocr.read_lines.side_effect = RuntimeError("engine failure")
    upload = BytesIO()
    image.original.save(upload, format="PNG")

    response = await client.post(
        "/api/v1/analyze", files={"image": ("label.png", upload.getvalue())}, data={"mode": "ocr"}
    )

    assert response.status_code == 500
    body = response.json()
    assert body["status"] == "error"
    assert body["service_result"]["service_name"] == "ocr"
    assert body["service_result"]["result"] is None
    assert body["service_result"]["warnings"][0]["code"] == "service_error"
    assert "engine failure" not in response.text


def test_bounded_cache_reuses_alternating_and_ordered_profiles(image, mock_ocr):
    readers = {}

    def make_reader(settings):
        reader = Mock(name=f"reader-{settings.languages}")
        readers[settings.languages] = reader
        return reader

    mock_ocr.loader.side_effect = make_reader

    for profile in [("en",), ("hi",), ("ta",), ("en", "hi")]:
        ocr.recognize_text(image, languages=profile)
    assert mock_ocr.loader.call_count == 4
    assert ocr.is_loaded() is True
    assert ocr.cached_profiles() == (("en",), ("hi",), ("ta",), ("en", "hi"))

    # Alternating retained profiles hits cache without reloading.
    for profile in [("ta",), ("en",), ("en", "hi"), ("hi",)]:
        ocr.recognize_text(image, languages=profile)
    assert mock_ocr.loader.call_count == 4

    # Reversed language order ("hi", "en") is a distinct key and evicts LRU ("ta",).
    ocr.recognize_text(image, languages=("hi", "en"))
    assert mock_ocr.loader.call_count == 5
    assert len(ocr.cached_profiles()) == ocr.MAX_CACHED_READERS
    assert ("ta",) not in ocr.cached_profiles()
    assert ("hi", "en") in ocr.cached_profiles()
    readers[("ta",)].End.assert_called_once()
    for kept in (("en",), ("en", "hi"), ("hi",), ("hi", "en")):
        readers[kept].End.assert_not_called()


def test_cache_key_normalizes_model_dir_and_shares_across_confidence(image, mock_ocr, monkeypatch):
    unresolved = mock_ocr.settings.model_dir / "." / "nested" / ".."
    alt_settings = OCRSettings(unresolved, ("en", "hi"), 0.80)

    ocr.recognize_text(image)
    monkeypatch.setattr(ocr, "load_ocr_settings", lambda: alt_settings)
    ocr.recognize_text(image)

    mock_ocr.loader.assert_called_once()


def test_failed_reader_init_preserves_existing_cache_entries(image, mock_ocr):
    en_reader = Mock(name="en")
    mock_ocr.loader.side_effect = [en_reader, RuntimeError("bad tamil model")]

    ocr.recognize_text(image, languages=("en",))
    with pytest.raises(RuntimeError, match="bad tamil model"):
        ocr.recognize_text(image, languages=("ta",))

    assert ocr.cached_profiles() == (("en",),)
    en_reader.End.assert_not_called()
    # Subsequent call still reuses cached English reader.
    ocr.recognize_text(image, languages=("en",))
    assert mock_ocr.loader.call_count == 2


def test_close_readers_is_idempotent_and_defers_end_during_active_inference(image, mock_ocr):
    started, release = Event(), Event()
    active_reader = Mock(name="active")
    idle_reader = Mock(name="idle")
    mock_ocr.loader.side_effect = [active_reader, idle_reader]

    def slow_read(reader, img):
        if reader is active_reader:
            started.set()
            assert release.wait(5)
        return []

    ocr.recognize_text(image, languages=("en",))
    ocr.recognize_text(image, languages=("hi",))
    mock_ocr.read_lines.side_effect = slow_read

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(ocr.recognize_text, image, languages=("en",))
        assert started.wait(5)

        # Calling close_readers() repeatedly while ("en",) is mid-inference:
        # idle ("hi",) ends immediately; active ("en",) waits until lease release.
        ocr.close_readers()
        ocr.close_readers()
        idle_reader.End.assert_called_once()
        active_reader.End.assert_not_called()
        assert ocr.is_loaded() is False
        assert ocr.is_warmed() is False

        release.set()
        future.result(timeout=5)

    active_reader.End.assert_called_once()
    # Repeated cleanup after completion does not call End() again.
    ocr.close_readers()
    active_reader.End.assert_called_once()
    idle_reader.End.assert_called_once()


def test_concurrent_multi_profile_access_is_thread_safe(image, mock_ocr):
    mock_ocr.loader.side_effect = lambda settings: Mock(name=f"reader-{settings.languages}")
    profiles = [("en",), ("hi",), ("ta",), ("en", "hi")]
    barrier = Barrier(len(profiles), timeout=5)

    def run(profile):
        barrier.wait()
        return ocr.recognize_text(image, languages=profile)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [future.result() for future in [pool.submit(run, p) for p in profiles]]

    assert [r.languages for r in results] == profiles
    assert mock_ocr.loader.call_count == 4
    assert len(ocr.cached_profiles()) == 4


def test_ocr_warmup_loads_only_default_profile_and_handles_failure(mock_ocr, caplog):
    assert ocr.is_loaded() is False
    assert ocr.is_warmed() is False

    assert ocr.warmup() is True
    assert ocr.is_loaded() is True
    assert ocr.is_warmed() is True
    assert ocr.cached_profiles() == (("en", "hi"),)
    mock_ocr.loader.assert_called_once_with(mock_ocr.settings)

    # Idempotent repeat does not reload.
    assert ocr.warmup() is True
    mock_ocr.loader.assert_called_once()

    # Failure does not leak local path and marks warmed False.
    ocr.close_readers()
    mock_ocr.loader.side_effect = ocr.MissingOCRWeights("/private/ocr/hin.traineddata")
    with caplog.at_level("WARNING"):
        assert ocr.warmup() is False
    assert ocr.is_loaded() is False
    assert ocr.is_warmed() is False
    assert "/private/ocr" not in caplog.text


def test_total_live_native_readers_strictly_bounded_under_active_retirement(image, mock_ocr):
    created = []
    started = [Event() for _ in range(ocr.MAX_LIVE_READERS)]
    release = Event()

    def make_reader(settings):
        reader = Mock(name=f"live-{len(created)}")
        created.append(reader)
        return reader

    def hold_read(reader, img):
        idx = created.index(reader)
        started[idx].set()
        assert release.wait(5)
        return []

    mock_ocr.loader.side_effect = make_reader
    mock_ocr.read_lines.side_effect = hold_read

    profiles = [
        ("en",), ("hi",), ("ta",), ("en", "hi"),
        ("hi", "en"), ("en", "ta"), ("ta", "en"),
    ]
    assert len(profiles) == ocr.MAX_LIVE_READERS + 1

    with ThreadPoolExecutor(max_workers=ocr.MAX_LIVE_READERS) as pool:
        futures = []
        for idx in range(ocr.MAX_LIVE_READERS):
            futures.append(pool.submit(ocr.recognize_text, image, languages=profiles[idx]))
            assert started[idx].wait(5)

        assert ocr.live_reader_count() == ocr.MAX_LIVE_READERS
        assert len(ocr.cached_profiles()) == ocr.MAX_CACHED_READERS
        assert ocr.retired_reader_count() == ocr.MAX_LIVE_READERS - ocr.MAX_CACHED_READERS
        # None of the actively running retired readers have ended yet.
        assert all(reader.End.call_count == 0 for reader in created)

        # 7th distinct profile fails fast without deadlock or exceeding MAX_LIVE_READERS.
        with pytest.raises(ocr.OCRReaderCapacityError):
            ocr.recognize_text(image, languages=profiles[-1])
        assert ocr.live_reader_count() == ocr.MAX_LIVE_READERS

        # Release all active inferences: retired readers end automatically once leases finish.
        release.set()
        for f in futures:
            f.result(timeout=5)

    assert ocr.retired_reader_count() == 0
    assert ocr.live_reader_count() == ocr.MAX_CACHED_READERS
    for retired_reader in created[: ocr.MAX_LIVE_READERS - ocr.MAX_CACHED_READERS]:
        retired_reader.End.assert_called_once()
    for retained_reader in created[ocr.MAX_LIVE_READERS - ocr.MAX_CACHED_READERS :]:
        retained_reader.End.assert_not_called()

    ocr.close_readers()
    ocr.close_readers()
    assert ocr.live_reader_count() == 0
    assert all(reader.End.call_count == 1 for reader in created)


def test_live_reader_capacity_not_released_before_end_completes(image, mock_ocr):
    end_started, release_end = Event(), Event()
    read_started = [Event() for _ in range(ocr.MAX_LIVE_READERS - 1)]
    release_reads = Event()
    created = []

    def make_reader(settings):
        reader = Mock(name=f"closing-{len(created)}")
        idx = len(created)
        if idx == 0:
            def slow_end():
                end_started.set()
                assert release_end.wait(5)
            reader.End.side_effect = slow_end
        created.append(reader)
        return reader

    def hold_read(reader, img):
        idx = created.index(reader)
        if idx > 0:
            read_started[idx - 1].set()
            assert release_reads.wait(5)
        return []

    mock_ocr.loader.side_effect = make_reader
    mock_ocr.read_lines.side_effect = hold_read

    profiles = [("en",), ("hi",), ("ta",), ("en", "hi"), ("hi", "en"), ("en", "ta"), ("ta", "en")]
    # Reader 0 is idle in cache; then close_readers() blocks inside reader 0's End().
    ocr.recognize_text(image, languages=profiles[0])
    with ThreadPoolExecutor(max_workers=ocr.MAX_LIVE_READERS) as pool:
        close_future = pool.submit(ocr.close_readers)
        assert end_started.wait(5)
        assert ocr.live_reader_count() == 1  # Capacity still held while End() is running.

        # Fill remaining 5 live slots with active inferences -> 6 total (5 active + 1 closing).
        active_futs = []
        for idx in range(ocr.MAX_LIVE_READERS - 1):
            active_futs.append(pool.submit(ocr.recognize_text, image, languages=profiles[idx + 1]))
            assert read_started[idx].wait(5)

        assert ocr.live_reader_count() == ocr.MAX_LIVE_READERS
        # 7th reader MUST fail while reader 0 is still inside End().
        with pytest.raises(ocr.OCRReaderCapacityError):
            ocr.recognize_text(image, languages=profiles[-1])

        release_end.set()
        close_future.result(timeout=5)
        assert ocr.live_reader_count() == ocr.MAX_LIVE_READERS - 1
        release_reads.set()
        for f in active_futs:
            f.result(timeout=5)

    ocr.close_readers()
    assert ocr.live_reader_count() == 0
    assert all(reader.End.call_count == 1 for reader in created)
