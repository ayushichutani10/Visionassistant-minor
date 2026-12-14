"""Offline multi-turn smoke checks. Report timings and counters without image content."""

import argparse
import asyncio
import importlib.util
import json
import os
import socket
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch


async def run(directory: Path):
    from .app.agent.sessions import MemorySessions, Owner
    from .app.agent.images import SessionImage
    from .app.agent.config import AgentSettings
    from .app.agent.schemas import PlannerContext
    from .app.config import load_settings, load_currency_settings, load_detection_settings
    from .app.services import detection, ocr, expiry
    from .smoke_expiry import synthetic_label
    from .smoke_multilingual_ocr import EXPECTED, visible_text

    assert not load_currency_settings().enabled
    settings = load_detection_settings()
    assert settings.device == "cpu" and settings.model_path.is_file()
    bus = (Path(importlib.util.find_spec("ultralytics").origin).parent / "assets/bus.jpg").read_bytes()
    label = synthetic_label(("MFG 15 MAY 2026", "EXP 31 DECEMBER 2030"))
    config = load_settings()
    warm = SessionImage.from_upload(BytesIO(bus), config)
    assert warm.claim()
    image = warm.acquire_image()
    try:
        start = monotonic()
        assert detection.analyze(image).status == "ok"
        print(json.dumps({"warmup_ms": round((monotonic() - start) * 1000, 2)}))
    finally:
        warm.release_image()
        warm.close()

    db = MemorySessions(AgentSettings(enabled=True))
    owner = Owner()
    with (patch.object(ocr, "_read_lines", wraps=ocr._read_lines) as read,
          patch.object(detection._model, "predict", wraps=detection._model.predict) as detect,
          patch.object(expiry, "resolve_expiry", wraps=expiry.resolve_expiry) as dates):
        def counts():
            return read.call_count, detect.call_count, dates.call_count

        async def check(case, state, query, data=None, expected=(0, 0, 0), status="completed", reuse=False):
            frame = SessionImage.from_upload(BytesIO(data), config) if data else None
            before = counts()
            reply = await db.turn(owner, state.session_id, state.revision, case,
                                  PlannerContext(query=query, ocr_languages=("en",)), frame)
            delta = tuple(a - b for a, b in zip(counts(), before))
            print(json.dumps(dict(case=case, ms=round(reply.elapsed_ms, 2), calls=delta,
                                  status=reply.response.status, reuse=reply.reused)), flush=True)
            assert delta == expected and reply.response.status == status and reply.reused == reuse
            assert not frame or frame.closed
            return reply

        first = await check("1-read", db.create(owner), "Read this label", label, (1, 0, 0))
        date = await check("1-date", first.session, "When does it expire?", expected=(0, 0, 1), reuse=True)
        assert date.response.observations[-1].step.observation.data.normalized_date == "2030-12-31"
        second = await check("2-read", db.create(owner), "Read this label", label, (1, 0, 0))
        again = await check("2-repeat", second.session, "Read it again", reuse=True)
        assert again.response.speech_segments[-1].text == second.response.speech_segments[-1].text
        scene = await check("3-detect", db.create(owner), "Identify objects", bus, (0, 1, 0))
        hindi = await check("3-hindi", scene.session, "Say it in Hindi", reuse=True)
        assert "बस" in hindi.response.response_text
        new = await check("4-replace", again.session, "What about this one?",
                          (directory / "english.png").read_bytes(), (1, 0, 0))
        repeat = await check("4-repeat", new.session, "Tell me again", reuse=True)
        assert new.session.image_revision == 2
        assert visible_text(repeat.response.speech_segments[-1].text) == visible_text(EXPECTED["english"])
        cleared = await check("5-clear", repeat.session, "Forget the previous image")
        missing = await check("5-follow", cleared.session, "What does it say?", status="image_required")
        assert not missing.response.observations
        print(json.dumps({"total_ocr_detection_expiry": counts()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    attempts = []

    def deny(*args, **kwargs):
        attempts.append(True)
        raise RuntimeError("Network access prohibited")

    socket.socket.connect = socket.socket.connect_ex = socket.getaddrinfo = deny
    with TemporaryDirectory(prefix="b5-smoke-") as temp:
        os.environ.update(YOLO_OFFLINE="true", YOLO_CONFIG_DIR=temp, MPLCONFIGDIR=temp,
                          LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
        asyncio.run(run(args.directory))
    assert not attempts
    print("Zero network attempts")
