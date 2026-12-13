"""Opt-in B3 real-service smoke checks, entirely local and outside pytest.

Generate the existing multilingual fixtures first (see AGENT_TOOL_EXECUTION.md).
Only developer-specified fixture paths enter this CLI, never provider arguments.
"""

import argparse
import asyncio
import importlib.util
from io import BytesIO
import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from time import monotonic


async def run(directory: Path, warmup_detection: bool, report: Path):
    from PIL import Image

    from .app.agent.config import AgentSettings
    from .app.agent.executor import ExecutionEngine
    from .app.agent.image_context import TrustedImageContext
    from .app.agent.planner import plan_request
    from .app.agent.providers.fake import FakeProvider
    from .app.agent.schemas import AgentPlan, PlanStep, PlannerContext
    from .app.agent.tools.registry import EXECUTABLE_TOOLS
    from .app.agent.workers import WorkerPool
    from .app.config import load_currency_settings, load_detection_settings, load_ocr_settings, load_settings
    from .app.services import detection
    from .smoke_expiry import synthetic_label
    from .smoke_multilingual_ocr import EXPECTED, visible_text

    assert not load_currency_settings().enabled
    assert load_detection_settings().device == "cpu"
    assert load_detection_settings().model_path.is_file()
    assert all((load_ocr_settings().model_dir / f"{code}.traineddata").is_file() for code in ("eng", "hin", "tam"))
    asset = Path(importlib.util.find_spec("ultralytics").origin).parent / "assets/bus.jpg"
    assert asset.is_file(), "Installed package bus fixture required; no download is attempted"
    pool = WorkerPool()
    engine = ExecutionEngine(AgentSettings(enabled=True), workers=pool)
    rows = []
    warmup_ms = None

    async def check(name, payload, mode, profile, verify, *, combined=False):
        context = PlannerContext(mode=mode, image_available=True, ocr_languages=profile)
        if combined:
            proposal = AgentPlan(goal="read_text_and_describe_scene", action="execute", steps=(
                PlanStep(id="s1", tool="read_text"), PlanStep(id="s2", tool="detect_objects")))
            planned = await plan_request(context, AgentSettings(enabled=True, provider="fake"),
                                         allowed_tools=EXECUTABLE_TOOLS,
                                         provider=FakeProvider(raw_response=proposal.model_dump_json()))
        else:
            planned = await plan_request(context, AgentSettings(enabled=True), allowed_tools=EXECUTABLE_TOOLS)
        assert planned.status == "ok"
        for repetition in range(2):
            image = TrustedImageContext.from_upload(BytesIO(payload), load_settings())
            outcome = await engine.execute(planned.plan, image)
            passed = outcome.status in {"ok", "no_result", "clarification_required"} and verify(outcome)
            row = {"case": name, "repetition": repetition + 1, "passed": passed, "status": outcome.status,
                   "execution_ms": round(outcome.processing_time_ms, 2),
                   "steps": [{"tool": step.tool, "status": step.status, "error": step.error_code,
                              "ms": round(step.processing_time_ms, 2)} for step in outcome.steps]}
            rows.append(row)
            print(json.dumps(row), flush=True)
            assert passed, f"Local smoke failed: {name}"

    try:
        if warmup_detection:
            # Explicit CLI measurement of native startup, outside request budgets.
            # This does not add application startup behavior or widen tool limits.
            prepared = TrustedImageContext.from_upload(BytesIO(asset.read_bytes()), load_settings())
            prepared.claim()
            image = prepared.acquire_image()
            started = monotonic()
            try:
                native = detection.analyze(image)
                assert native.status == "ok"
            finally:
                warmup_ms = round((monotonic() - started) * 1000, 2)
                prepared.release_image()
                prepared.close()
            print(json.dumps({"standalone_detection_startup_ms": warmup_ms}), flush=True)
        for name, language in (("english", "en"), ("hindi", "hi"), ("tamil", "ta")):
            await check(name, (directory / f"{name}.png").read_bytes(), "ocr", (language,),
                        lambda outcome, name=name: visible_text(outcome.steps[0].observation.data.text)
                        == visible_text(EXPECTED[name]))
        await check("tamil_expiry", (directory / "tamil_expiry.png").read_bytes(), "expiry", ("ta",),
                    lambda outcome: outcome.steps[-1].observation.data.normalized_date == "2030-12-31")
        await check("expiry_confirmed", synthetic_label(("MFG 15 MAY 2026", "EXP 31 DECEMBER 2030")),
                    "expiry", ("en",),
                    lambda outcome: outcome.steps[-1].observation.data.normalized_date == "2030-12-31")
        await check("expiry_ambiguous", synthetic_label(("USE BY 03/04/2030",)), "expiry", ("en",),
                    lambda outcome: outcome.steps[-1].observation.data.status == "ambiguous")
        blank = BytesIO()
        Image.new("RGB", (640, 480), (160, 160, 160)).save(blank, format="PNG")
        await check("expiry_empty", blank.getvalue(), "expiry", ("en",),
                    lambda outcome: outcome.steps[-1].observation.data.reason == "no_readable_text")
        await check("detection_bus", asset.read_bytes(), "object", None,
                    lambda outcome: "bus" in {item.label for item in outcome.steps[0].observation.data.objects})
        await check("detection_empty", blank.getvalue(), "object", None,
                    lambda outcome: outcome.steps[0].observation.data.count == 0)
        await check("ocr_and_detection", (directory / "english.png").read_bytes(), "auto", None,
                    lambda outcome: visible_text(outcome.steps[0].observation.data.text) == visible_text(EXPECTED["english"]),
                    combined=True)
    finally:
        # CLI shutdown happens after the async calls; native work is allowed to finish.
        pool.shutdown()
        report.write_text(json.dumps({"standalone_detection_startup_ms": warmup_ms,
                                      "runs": rows}, indent=2) + "\n")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture_directory", type=Path)
    parser.add_argument("--report", type=Path, required=True, help="Write non-sensitive metrics outside protected artifacts")
    parser.add_argument("--warmup-detection", action="store_true",
                        help="Measure a standalone native startup before checking bounded warm execution")
    args = parser.parse_args()
    attempts = []

    def denied(*unused, **kwargs):
        attempts.append(True)
        raise RuntimeError("Network forbidden during local smoke test")

    socket.socket.connect = denied
    socket.socket.connect_ex = denied
    socket.getaddrinfo = denied
    with TemporaryDirectory(prefix="vision-b3-smoke-") as temporary:
        os.environ.update({"YOLO_OFFLINE": "true", "YOLO_CONFIG_DIR": temporary, "MPLCONFIGDIR": temporary,
                           "LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false"})
        rows = asyncio.run(run(args.fixture_directory, args.warmup_detection, args.report))
    assert not attempts, "A library attempted network access"
    report = json.loads(args.report.read_text())
    report["network_attempts"] = len(attempts)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Passed {len(rows)} real-service runs across {len(rows)//2} cases; zero network attempts.")


if __name__ == "__main__":
    main()
