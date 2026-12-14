"""Offline, opt-in B4 checks using only developer fixtures and installed local models."""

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


async def run(directory: Path):
    from .app.agent.graph import AgentSettings, PlannerContext, TrustedImageContext, loaded_models, run_agent
    from .app.config import load_currency_settings, load_detection_settings, load_settings
    from .app.services import detection
    from .smoke_expiry import synthetic_label
    from .smoke_multilingual_ocr import EXPECTED, visible_text

    assert not load_currency_settings().enabled
    settings = load_detection_settings()
    assert settings.device == "cpu" and settings.model_path.is_file()
    bus = (Path(importlib.util.find_spec("ultralytics").origin).parent / "assets/bus.jpg").read_bytes()
    config = load_settings()
    warm = TrustedImageContext.from_upload(BytesIO(bus), config)
    warm.claim()
    image = warm.acquire_image()
    try:
        start = monotonic()
        assert detection.analyze(image).status == "ok"
        print(json.dumps({"warmup_ms": round((monotonic()-start)*1000, 2), "loaded": loaded_models()}))
    finally:
        warm.release_image()
        warm.close()

    async def check(name, query, lang, payload, status, verify):
        request = PlannerContext(query=query, language=lang, ocr_languages=(lang,))
        image = TrustedImageContext.from_upload(BytesIO(payload), config) if payload else None
        result = await run_agent(request, image, settings=AgentSettings(enabled=True))
        passed = (result.status == status and result.language == lang and bool(result.response_text)
                  and verify(result))
        print(json.dumps({"case": name, "status": result.status, "ms": round(result.processing_time_ms, 2),
                          "steps": [o.step.tool for o in result.observations], "passed": passed}), flush=True)
        assert passed and (not image or image.closed), name

    for name, lang, query in (("english", "en", "Read this sign"), ("hindi", "hi", "क्या लिखा है?"),
                              ("tamil", "ta", "தமிழ் எழுத்தைப் படி")):
        await check(name, query, lang, (directory / (name + ".png")).read_bytes(), "completed",
                    lambda r: visible_text(r.speech_segments[-1].text) == visible_text(EXPECTED[name])
                    and r.speech_segments[-1].kind == "source")
    await check("bus", "What objects are in front of me?", "hi", bus, "completed",
                lambda r: "बस" in r.response_text and any(
                    obj.label == "bus" for obj in r.observations[0].step.observation.data.objects))
    await check("tamil_expiry", "இந்தப் பொருளின் காலாவதி தேதி என்ன?", "ta",
                (directory / "tamil_expiry.png").read_bytes(), "completed",
                lambda r: r.observations[-1].step.observation.data.normalized_date == "2030-12-31"
                and "2030" in r.response_text)
    await check("read_and_expiry", "Read this label and check the expiry date", "en",
                synthetic_label(("MFG 15 MAY 2026", "EXP 31 DECEMBER 2030")), "completed",
                lambda r: len(r.observations) == 2 and r.speech_segments[1].kind == "source"
                and r.observations[-1].step.observation.data.normalized_date == "2030-12-31")
    await check("uncertain", "Check the expiry date", "en", synthetic_label(("USE BY 03/04/2030",)),
                "clarification_required", lambda r: r.observations[-1].step.observation.data.status == "ambiguous"
                and r.recapture == "date_label")
    await check("currency", "How many rupees is this note?", "hi", bus, "unsupported",
                lambda r: not r.observations)
    await check("ambiguous", "this one", "ta", None, "clarification_required",
                lambda r: r.clarification == "ambiguous_query")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    attempts = []

    def deny(*args, **kwargs):
        attempts.append(True)
        raise RuntimeError("Network access prohibited")

    socket.socket.connect = socket.socket.connect_ex = socket.getaddrinfo = deny
    with TemporaryDirectory(prefix="b4-smoke-") as temp:
        os.environ.update(YOLO_OFFLINE="true", YOLO_CONFIG_DIR=temp, MPLCONFIGDIR=temp,
                          LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
        asyncio.run(run(args.directory))
    assert not attempts
    print("Zero network attempts")
