"""Run the real detection endpoint against a local image and installed checkpoint."""

import argparse
import asyncio
import json
from pathlib import Path

from httpx import ASGITransport, AsyncClient

from .app.main import app


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--expect-label", help="Require this label in the detections")
    args = parser.parse_args()

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://smoke") as client:
        with args.image.open("rb") as image:
            response = await client.post(
                "/api/v1/analyze", files={"image": (args.image.name, image)}, data={"mode": "object"}
            )
    body = response.json()
    print(json.dumps(body, indent=2))
    if response.status_code != 200 or body["status"] != "ok":
        raise SystemExit(f"Detection smoke test failed (HTTP {response.status_code})")

    result = body["service_result"]["result"]
    labels = {obj["label"] for obj in result["objects"]}
    if args.expect_label and args.expect_label not in labels:
        raise SystemExit(f"Expected to detect {args.expect_label!r}, found {sorted(labels)}")


if __name__ == "__main__":
    asyncio.run(main())
