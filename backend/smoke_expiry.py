"""Exercise the expiry endpoint with local images or generated product labels."""

import argparse
import asyncio
from io import BytesIO
import json
from pathlib import Path

from httpx import ASGITransport, AsyncClient
from PIL import Image, ImageDraw, ImageFont

from .app.main import app


def synthetic_label(lines: tuple[str, ...]) -> bytes:
    font_path = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
    font = ImageFont.truetype(font_path, 72) if font_path.is_file() else ImageFont.load_default(size=72)
    width = max(1500, max(font.getbbox(line)[2] for line in lines) + 160)
    image = Image.new("RGB", (width, 610), "white")
    draw = ImageDraw.Draw(image)
    for index, line in enumerate(lines):
        draw.text((80, 90 + index * 115), line, font=font, fill="black")
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


async def check(client, filename, data, expected_date, expected_status, expected_kind):
    response = await client.post(
        "/api/v1/analyze", files={"image": (filename, data)}, data={"mode": "expiry"}
    )
    body = response.json()
    print(f"{filename}: HTTP {response.status_code}")
    print(json.dumps(body, indent=2, ensure_ascii=False))
    if response.status_code != 200 or body["status"] != "ok":
        raise SystemExit("Expiry smoke test failed")
    result = body["service_result"]["result"]
    for field, expected in (("normalized_date", expected_date), ("status", expected_status),
                            ("classification", expected_kind)):
        if expected is not None and result[field] != expected:
            raise SystemExit(f"Expected {field}={expected!r}, got {result[field]!r}")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path)
    parser.add_argument("--synthetic", action="store_true", help="Run three generated product labels")
    parser.add_argument("--expect-date")
    parser.add_argument("--expect-status")
    args = parser.parse_args()
    if args.synthetic == (args.image is not None):
        parser.error("Provide a local image or --synthetic")
    if args.synthetic and (args.expect_date is not None or args.expect_status is not None):
        parser.error("Generated labels have built-in expectations")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://smoke") as client:
        if args.synthetic:
            cases = [
                ("printed", ("MFG: 15 MAY 2026", "EXP: 31 DECEMBER 2030"), "2030-12-31", None, "expiry"),
                ("relative", ("PKD: 31 AUG 2030", "BEST BEFORE 6 MONTHS FROM PACKING"),
                 "2031-02-28", None, "best_before"),
                ("ambiguous", ("USE BY: 03/04/2030",), None, "ambiguous", None),
            ]
            for name, lines, expected_date, expected_status, expected_kind in cases:
                await check(client, f"{name}.png", synthetic_label(lines), expected_date, expected_status, expected_kind)
        else:
            with args.image.open("rb") as file:
                await check(client, args.image.name, file, args.expect_date, args.expect_status, None)


if __name__ == "__main__":
    asyncio.run(main())
