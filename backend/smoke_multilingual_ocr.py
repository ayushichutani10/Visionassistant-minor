"""Verify OCR Unicode output and compare profile timings using local fixtures."""

import argparse
import asyncio
import json
from pathlib import Path
from statistics import median
from unicodedata import normalize

from httpx import ASGITransport, AsyncClient

from .app.main import app

EXPECTED = {
    "english": "Welcome to the library\nPlease keep quiet",
    "hindi": "नमस्ते दुनिया\nआपका स्वागत है",
    "tamil": "வணக்கம் உலகம்\nதமிழ் மொழி",
    "mixed": "Welcome to the library\nआपका स्वागत है\nவணக்கம் உலகம்",
}


def visible_text(value: str) -> str:
    # Tamil tessdata can add zero-width non-joiners. Keep them in the API
    # output and ignore them only when verifying the rendered fixture.
    return normalize("NFC", value.replace("\u200c", ""))


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--repetitions", type=int, default=3, help="Warm requests per fixture and profile")
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    failed = False
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://smoke") as client:
        async def read(profile, name, language="en"):
            response = await client.post(
                "/api/v1/analyze",
                files={"image": (name + ".png", (args.directory / (name + ".png")).read_bytes(), "image/png")},
                data={"mode": "ocr", "ocr_languages": profile, "language": language},
            )
            assert response.status_code == 200, response.text
            body = response.json()
            assert body["language"]["ocr_languages"] == profile.split(",")
            assert body["language"]["response"] == language
            return body["service_result"]

        for profile, names in (("en,hi", ("english", "hindi")), ("ta", ("tamil",)),
                               ("en,hi,ta", ("english", "hindi", "tamil", "mixed"))):
            cold = await read(profile, names[0])
            for name in names:
                language = {"hindi": "hi", "tamil": "ta"}.get(name, "en")
                results = [await read(profile, name, language) for _ in range(args.repetitions)]
                texts = [row["result"]["text"] for row in results]
                exact = all(normalize("NFC", text) == normalize("NFC", EXPECTED[name]) for text in texts)
                matches = all(visible_text(text) == visible_text(EXPECTED[name]) for text in texts)
                print(json.dumps({
                    "profile": profile, "fixture": name, "extracted_text": texts[0],
                    "exact_match": exact, "visible_text_match": matches,
                    "profile_first_request_ms": round(cold["processing_time_ms"], 1),
                    "warm_median_ms": round(median(row["processing_time_ms"] for row in results), 1),
                }, ensure_ascii=False))
                failed |= not matches
        expiry = await client.post(
            "/api/v1/analyze",
            files={"image": ("tamil_expiry.png", (args.directory / "tamil_expiry.png").read_bytes(), "image/png")},
            data={"mode": "expiry", "ocr_languages": "ta", "language": "ta"},
        )
        assert expiry.status_code == 200, expiry.text
        expiry_result = expiry.json()["service_result"]["result"]
        print(json.dumps({
            "fixture": "tamil_expiry", "extracted_text": expiry_result["recognized_text"],
            "normalized_date": expiry_result["normalized_date"], "classification": expiry_result["classification"],
        }, ensure_ascii=False))
        failed |= expiry_result["normalized_date"] != "2030-12-31" or expiry_result["classification"] != "expiry"
    if failed:
        raise SystemExit("An OCR fixture differed from the expected text.")


if __name__ == "__main__":
    asyncio.run(main())
