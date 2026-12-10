from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.config import DetectionSettings
from backend.app.main import app
from backend.app.services import detection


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
