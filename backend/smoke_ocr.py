"""Run the real OCR endpoint against a local image and installed language models."""

import argparse
import asyncio
import json
from pathlib import Path
from unicodedata import normalize

from httpx import ASGITransport, AsyncClient

from .app.main import app


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--expect-text", help="Require this text in the OCR result")
    args = parser.parse_args()

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://smoke") as client:
        with args.image.open("rb") as image:
            response = await client.post(
                "/api/v1/analyze", files={"image": (args.image.name, image)}, data={"mode": "ocr"}
            )

    body = response.json()
    print(f"HTTP {response.status_code}")
    print(json.dumps(body, indent=2, ensure_ascii=False))
    if response.status_code != 200 or body["status"] != "ok":
        raise SystemExit("OCR smoke test failed")

    text = body["service_result"]["result"]["text"]
    if not text:
        raise SystemExit("OCR smoke test found no readable text")
    if args.expect_text is not None:
        if normalize("NFC", args.expect_text) not in normalize("NFC", text):
            raise SystemExit(f"Expected to find {args.expect_text!r} in extracted text")
        print(f"Verified expected text: {args.expect_text}")


if __name__ == "__main__":
    asyncio.run(main())
