"""Offline HTTP smoke checks. Report timings and counters without image content."""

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
    import httpx
    from .app.main import create_app
    from .app.agent import api
    from uuid import uuid4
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

    app = create_app(AgentSettings(enabled=True))
    samples = {"body": 0., "prepare": 0., "ocr": 0., "predict": 0., "expiry": 0.}

    def timed(name, fn):
        def measure(*args, **kwargs):
            start = monotonic()
            try:
                return fn(*args, **kwargs)
            finally:
                samples[name] += (monotonic() - start) * 1000
        return measure

    original = api.read_turn

    async def parse(*args):
        start = monotonic()
        try:
            return await original(*args)
        finally:
            samples["body"] += (monotonic() - start) * 1000

    with (patch.object(ocr, "_read_lines", wraps=timed("ocr", ocr._read_lines)) as read,
          patch.object(detection._model, "predict", wraps=timed("predict", detection._model.predict)) as detect,
          patch.object(expiry, "resolve_expiry", wraps=timed("expiry", expiry.resolve_expiry)) as dates,
          patch.object(SessionImage, "from_upload", staticmethod(timed("prepare", SessionImage.from_upload))),
          patch.object(api, "read_turn", parse)):
        def counts():
            return read.call_count, detect.call_count, dates.call_count

        async with (app.router.lifespan_context(app),
                    httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                      base_url="http://local/api/v1/agent/") as client):
            async def call(case, method, path, status=200, expected=(0, 0, 0), **kwargs):
                before = counts()
                samples.update(dict.fromkeys(samples, 0.))
                start = monotonic()
                response = await client.request(method, path, **kwargs)
                ms = (monotonic() - start) * 1000
                delta = tuple(a-b for a, b in zip(counts(), before))
                data = response.json() if response.content else {}
                print(json.dumps(dict(case=case, http=response.status_code, status=data.get("status"),
                                      calls=delta, ms=round(ms, 2), earlier=data.get("earlier_photo"),
                                      replay=data.get("replayed"),
                                      **{k: round(v, 2) for k, v in samples.items()})), flush=True)
                assert response.status_code == status and delta == expected and response.headers["cache-control"] == "no-store"
                assert status == 201 or "token" not in data
                return data

            async def create():
                return await call("create", "POST", "sessions", 201)

            def headers(s):
                return {"Authorization": "Bearer " + s["token"]}

            async def turn(case, s, query, image=None, lang="en", expected=(0, 0, 0), status=200, retry=None):
                fields = retry or dict(session_id=s["session_id"], query=query, expected_revision=s["revision"],
                                       language=lang, ocr_languages=lang, request_id=str(uuid4()))
                payload = dict(json=fields) if image is None else dict(data=fields, files={"image": ("input", image)})
                data = await call(case, "POST", "followup" if image is None else "analyze", status, expected,
                                  headers=headers(s), **payload)
                if status == 200:
                    s["revision"] = data["revision"]
                return data, fields

            a = await create()
            await turn("1-label", a, "Read this label", label, expected=(1, 0, 0))
            date, _ = await turn("1-expiry", a, "When does it expire?", expected=(0, 0, 1))
            assert date["earlier_photo"] and date["observations"][-1]["date"] == "2030-12-31"
            for case, name, lang, query in [("2", "hindi", "hi", "क्या लिखा है?"),
                                            ("3", "tamil", "ta", "தமிழ் எழுத்தைப் படி")]:
                s = await create()
                result, _ = await turn(case, s, query, (directory / (name+".png")).read_bytes(), lang, (1, 0, 0))
                assert result["language"] == lang
                assert visible_text(result["speech_segments"][-1]["text"]) == visible_text(EXPECTED[name])
            scene = await create()
            await turn("4-bus", scene, "Identify objects", bus, expected=(0, 1, 0))
            hindi, _ = await turn("4-hindi", scene, "Say it in Hindi", lang="hi")
            assert "बस" in hindi["response_text"] and hindi["earlier_photo"]
            second = (directory / "english.png").read_bytes()
            new, _ = await turn("5-replace", a, "Read this label", second, expected=(1, 0, 0))
            repeat, _ = await turn("5-repeat", a, "Tell me again")
            assert new["image_revision"] == 2 and repeat["earlier_photo"]
            assert visible_text(repeat["speech_segments"][-1]["text"]) == visible_text(EXPECTED["english"])
            path = "sessions/" + a["session_id"]
            cleared = await call("6-clear", "POST", path + "/clear",
                                 headers=headers(a) | {"X-Expected-Revision": str(a["revision"])})
            a["revision"] = cleared["revision"]
            missing, _ = await turn("6-follow", a, "Read it again")
            assert missing["status"] == "image_required"
            other = dict(a, token=scene["token"])
            await turn("7-denied", other, "Read it", label, status=401)
            assert samples["prepare"] == 0
            result, _ = await turn("8-currency", a, "How many rupees is this note?")
            assert result["status"] == "unsupported" and not result["observations"]
            first, fields = await turn("9-upload", a, "Read this label", label, expected=(1, 0, 0))
            replay, _ = await turn("9-retry", a, "Read this label", label, retry=fields)
            assert replay["replayed"] and replay["revision"] == first["revision"]
            await call("10-delete", "DELETE", path, 204,
                       headers=headers(a) | {"X-Expected-Revision": str(a["revision"])})
            await turn("10-denied", a, "repeat", status=401)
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
    with TemporaryDirectory(prefix="b6-smoke-") as temp:
        os.environ.update(YOLO_OFFLINE="true", YOLO_CONFIG_DIR=temp, MPLCONFIGDIR=temp,
                          LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
        asyncio.run(run(args.directory))
    assert not attempts
    print("Zero network attempts")
