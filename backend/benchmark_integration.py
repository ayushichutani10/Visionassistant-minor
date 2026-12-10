"""Measure local analysis API latency with supplied non-test fixtures."""

import argparse
import asyncio
import json
import os
import resource
import subprocess
import sys
from collections import defaultdict
from functools import wraps
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from httpx import ASGITransport, AsyncClient

from .app.main import app
from .app.services import currency_model, detection, ocr
from .smoke_multilingual_ocr import EXPECTED, visible_text


def memory():
    try:
        resident_kib = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]))
    except (OSError, subprocess.CalledProcessError, ValueError):
        resident_kib = None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"rss_mib": round(resident_kib / 1024, 1) if resident_kib is not None else None,
            "peak_rss_mib": round(peak / (1024 ** (2 if sys.platform == "darwin" else 1)), 1)}


def summary(values):
    return {"median": round(median(values), 1), "p95": round(sorted(values)[ceil(.95 * len(values)) - 1], 1)}


async def run(args):
    startup = memory()
    initializations = defaultdict(list)
    devices = {}

    def timed(name, load):
        @wraps(load)
        def measure(*values, **kwargs):
            start = perf_counter()
            loaded = load(*values, **kwargs)
            initializations[name].append(round((perf_counter() - start) * 1000, 1))
            if name == "currency":
                devices[name] = loaded[1]
            return loaded
        return measure

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://benchmark") as client:
        async def send(case, content):
            name, path, service, form, check = case
            start = perf_counter()
            response = await client.post("/api/v1/analyze", files={"image": (path.name, content)}, data=form)
            elapsed = (perf_counter() - start) * 1000
            body = response.json()
            result = body.get("service_result")
            if (response.status_code != 200 or not result or result["service_name"] != service
                    or body["language"]["response"] != form["language"] or not check(result["result"])):
                raise RuntimeError(f"{name} fixture verification failed (HTTP {response.status_code})")
            if "ocr_languages" in form:
                assert body["language"]["ocr_languages"] == form["ocr_languages"].split(",")
            return elapsed, result["processing_time_ms"], result["result"].get("inference_duration_ms")

        object_case = ("object", args.object, "detection", {"mode": "object", "language": "en"},
                       lambda result: "bus" in {obj["label"] for obj in result["objects"]})
        currency_case = ("currency", args.currency, "currency", {"mode": "currency", "language": "ta"},
                         lambda result: result["recognition_status"] == "rejected")
        cases = [case for case in (object_case, currency_case) if case[1] is not None]
        ocr_cases = []
        if args.ocr:
            for name, profile, language in (("english", "en", "en"), ("hindi", "hi", "hi"),
                                            ("tamil", "ta", "ta"), ("mixed", "en,hi,ta", "en")):
                ocr_cases.append((name, args.ocr / f"{name}.png", "ocr",
                                  {"mode": "ocr", "ocr_languages": profile, "language": language},
                                  lambda result, name=name: visible_text(result["text"]) == EXPECTED[name]))
            cases.extend(ocr_cases)
            cases.extend([
                ("expiry", args.ocr / "tamil_expiry.png", "expiry",
                 {"mode": "expiry", "ocr_languages": "ta", "language": "ta"},
                 lambda result: result["normalized_date"] == "2030-12-31"),
                ("auto", args.ocr / "tamil.png", "ocr",
                 {"mode": "auto", "query": "தமிழ் எழுத்தைப் படி", "language": "hi"},
                 lambda result: visible_text(result["text"]) == EXPECTED["tamil"]
                 and result["languages"] == ["ta"]),
            ])
        samples = {}
        with (patch.object(detection, "_load_model", timed("object", detection._load_model)),
              patch.object(ocr, "_load_reader", timed("ocr", ocr._load_reader)),
              patch.object(currency_model, "load_model", timed("currency", currency_model.load_model)),
              patch.dict(os.environ, {"CURRENCY_ENABLED": "true"} if args.currency else {})):
            for case in cases:
                content = case[1].read_bytes()
                first_api, first_service, _ = await send(case, content)
                before = memory()
                warm = [await send(case, content) for _ in range(args.repetitions)]
                after = memory()
                samples[case[0]] = {
                    "first_api_ms": round(first_api, 1), "first_service_ms": round(first_service, 1),
                    "warm_api_ms": summary([row[0] for row in warm]),
                    "warm_service_ms": summary([row[1] for row in warm]),
                    "memory_before": before, "memory_after": after,
                }
                if case[0] == "currency":
                    samples[case[0]]["warm_inference_ms"] = summary([row[2] for row in warm])
            concurrent = {}
            for label, group in [("ocr_profiles", ocr_cases),
                                 ("object", [object_case] * 3 if args.object else []),
                                 ("currency", [currency_case] * 3 if args.currency else [])]:
                if group:
                    warm = await asyncio.gather(*(send(case, case[1].read_bytes()) for case in group))
                    concurrent[label] = {"requests": len(group), "api_ms": summary([row[0] for row in warm])}
    if args.object:
        devices["object"] = str(detection._model.predictor.device)
    if args.ocr:
        devices["ocr"] = "cpu"
    print(json.dumps({"startup": startup, "repetitions": args.repetitions,
                      "initialization_ms": initializations, "cases": samples,
                      "concurrent": concurrent, "devices": devices, "final": memory()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ocr", type=Path, help="Generated multilingual OCR fixture directory")
    parser.add_argument("--object", type=Path, help="Approved Ultralytics bus image")
    parser.add_argument("--currency", type=Path, help="Synthetic non-banknote rejection fixture")
    parser.add_argument("--repetitions", type=int, default=12)
    args = parser.parse_args()
    if args.repetitions < 1 or not (args.ocr or args.object or args.currency):
        parser.error("Supply at least one fixture option and a positive repetition count")
    asyncio.run(run(args))
