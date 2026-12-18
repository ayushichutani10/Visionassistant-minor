from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.config import DetectionSettings, OCRSettings
from backend.app.main import app
from backend.app.services import detection, ocr


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client(anyio_backend):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client


@pytest.fixture
def mock_detector(monkeypatch, tmp_path):
    settings = DetectionSettings(tmp_path / "yolo11n.pt", 0.35, 20, "cpu")
    model = Mock()
    loader = Mock(return_value=model)
    monkeypatch.setattr(detection, "_model", None)
    monkeypatch.setattr(detection, "_model_warmed", False)
    monkeypatch.setattr(detection, "_load_model", loader)
    monkeypatch.setattr(detection, "load_detection_settings", lambda: settings)

    def set_predictions(rows):
        model.predict.return_value = [SimpleNamespace(
            boxes=SimpleNamespace(
                xyxy=np.array([row[0] for row in rows]),
                conf=np.array([row[1] for row in rows]),
                cls=np.array([row[2] for row in rows]),
            ),
            names={0: "person", 1: "chair", 2: "bottle"},
        )]

    set_predictions([])
    return SimpleNamespace(model=model, loader=loader, set_predictions=set_predictions, settings=settings)


@pytest.fixture
def mock_ocr(monkeypatch, tmp_path):
    settings = OCRSettings(tmp_path, ("en", "hi"), 0.50)
    reader = Mock()
    loader = Mock(return_value=reader)
    read_lines = Mock(return_value=[])
    monkeypatch.setattr(ocr, "_readers", OrderedDict())
    monkeypatch.setattr(ocr, "_retired", [])
    monkeypatch.setattr(ocr, "_live_readers", 0)
    monkeypatch.setattr(ocr, "_has_loaded_readers", False)
    monkeypatch.setattr(ocr, "_ocr_warmed", False)
    monkeypatch.setattr(ocr, "_load_reader", loader)
    monkeypatch.setattr(ocr, "_read_lines", read_lines)
    monkeypatch.setattr(ocr, "load_ocr_settings", lambda: settings)
    return SimpleNamespace(settings=settings, reader=reader, loader=loader, read_lines=read_lines)
