from pathlib import Path
import sys
from unittest.mock import MagicMock

import httpx
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
import pytest

from backend.app.agent import dependencies
from backend.app.agent.config import AgentSettings
from backend.app.agent.dependencies import (
    AgentDependencyError,
    ensure_agent_dependencies,
    missing_agent_dependencies,
)
from backend.app.config import PreprocessingSettings, Settings
from backend.app.main import create_app
from backend.app.services import detection, ocr

pytestmark = pytest.mark.anyio

BACKEND_DIR = Path(__file__).resolve().parents[1]


def _parse_exact_pins(path: Path) -> dict[str, str]:
    pins: dict[str, str] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("-r "):
            continue
        req = Requirement(line)
        key = canonicalize_name(req.name)
        assert key not in pins, f"Duplicate pin {key} at {path.name}:{lineno}"
        specs = list(req.specifier)
        assert len(specs) == 1 and specs[0].operator == "==", f"Non-exact pin at {path.name}:{lineno}: {line}"
        pins[key] = specs[0].version
    return pins


def test_constraints_cover_direct_requirements_and_exclude_unrelated_packages():
    core_pins = _parse_exact_pins(BACKEND_DIR / "requirements.txt")
    agent_pins = _parse_exact_pins(BACKEND_DIR / "requirements-agent.txt")
    constraint_pins = _parse_exact_pins(BACKEND_DIR / "constraints-macos-arm64-py311.txt")

    for name, version in core_pins.items():
        assert constraint_pins.get(name) == version, f"Core pin mismatch for {name}"
    for name, version in agent_pins.items():
        assert constraint_pins.get(name) == version, f"Agent pin mismatch for {name}"

    assert "pip" not in constraint_pins
    assert "pi-heif" not in constraint_pins
    assert len(constraint_pins) >= len(core_pins) + len(agent_pins)


async def test_core_only_startup_succeeds_when_agent_dependencies_missing(monkeypatch):
    monkeypatch.setattr(dependencies, "find_spec", lambda _name: None)
    monkeypatch.delenv("AGENT_ENABLED", raising=False)
    monkeypatch.delenv("MODEL_WARMUP", raising=False)

    application = create_app(AgentSettings(enabled=False))

    async with application.router.lifespan_context(application):
        assert application.state.agent is None
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://test") as client:
            health = await client.get("/health")
            ready = await client.get("/health/ready")
            assert health.status_code == 200
            assert ready.status_code == 200
            assert ready.json()["agent_enabled"] is False


def test_agent_enabled_create_app_fails_clearly_without_sensitive_paths(monkeypatch, caplog):
    monkeypatch.setattr(dependencies, "find_spec", lambda _name: None)

    with caplog.at_level("ERROR"):
        with pytest.raises(AgentDependencyError) as exc_info:
            create_app(AgentSettings(enabled=True))

    err = exc_info.value
    message = str(err)
    assert err.missing == ("langgraph", "langsmith")
    assert "AGENT_ENABLED=true" in message
    assert "backend/requirements-agent.txt" in message
    assert "constraints-macos-arm64-py311.txt" in message
    assert "AGENT_ENABLED=false" in message
    assert "/Users/" not in message
    assert "/home/" not in message
    assert "~/" not in message
    assert "site-packages" not in message
    assert any("missing required optional agent dependencies" in rec.message for rec in caplog.records)


def test_missing_agent_dependencies_reports_only_absent_package(monkeypatch):
    monkeypatch.setattr(
        dependencies,
        "find_spec",
        lambda name: object() if name == "langgraph" else None,
    )
    monkeypatch.delitem(sys.modules, "langsmith", raising=False)

    assert missing_agent_dependencies() == ("langsmith",)
    with pytest.raises(AgentDependencyError) as exc_info:
        ensure_agent_dependencies()
    assert exc_info.value.missing == ("langsmith",)


async def test_lifespan_aborts_before_warmup_when_agent_dependencies_missing(monkeypatch):
    monkeypatch.setattr(dependencies, "find_spec", lambda _name: object())
    app_settings = Settings(
        cors_origins=("http://localhost:5500",),
        log_level="INFO",
        max_upload_bytes=10 * 1024 * 1024,
        preprocessing=PreprocessingSettings(2048, 2048, 100.0, 45.0, 215.0),
        model_warmup=True,
    )
    application = create_app(AgentSettings(enabled=True), app_settings=app_settings)

    det_warmup = MagicMock(return_value=True)
    ocr_warmup = MagicMock(return_value=True)
    monkeypatch.setattr(detection, "warmup", det_warmup)
    monkeypatch.setattr(ocr, "warmup", ocr_warmup)
    monkeypatch.setattr(dependencies, "find_spec", lambda _name: None)

    with pytest.raises(AgentDependencyError) as exc_info:
        async with application.router.lifespan_context(application):
            pytest.fail("Lifespan must not yield when agent dependencies are missing")

    assert exc_info.value.missing == ("langgraph", "langsmith")
    det_warmup.assert_not_called()
    ocr_warmup.assert_not_called()
    assert application.state.agent is None
    assert application.state.model_warmup_status == "skipped"


async def test_lifespan_wraps_transitive_missing_dependency_before_warmup(monkeypatch):
    monkeypatch.setattr(dependencies, "find_spec", lambda _name: object())
    app_settings = Settings(
        cors_origins=("http://localhost:5500",),
        log_level="INFO",
        max_upload_bytes=10 * 1024 * 1024,
        preprocessing=PreprocessingSettings(2048, 2048, 100.0, 45.0, 215.0),
        model_warmup=True,
    )
    application = create_app(AgentSettings(enabled=True), app_settings=app_settings)

    det_warmup = MagicMock(return_value=True)
    ocr_warmup = MagicMock(return_value=True)
    monkeypatch.setattr(detection, "warmup", det_warmup)
    monkeypatch.setattr(ocr, "warmup", ocr_warmup)
    monkeypatch.setitem(sys.modules, "backend.app.agent.http_runtime", None)

    with pytest.raises(AgentDependencyError) as exc_info:
        async with application.router.lifespan_context(application):
            pytest.fail("Lifespan must not yield when runtime import fails")

    assert exc_info.value.missing == ("backend",)
    det_warmup.assert_not_called()
    ocr_warmup.assert_not_called()
    assert application.state.agent is None
    assert application.state.model_warmup_status == "skipped"
