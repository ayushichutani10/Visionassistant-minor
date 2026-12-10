"""Exercise the currency upload API against a local checkpoint and image."""

import argparse
import asyncio
import json
from pathlib import Path

from httpx import ASGITransport, AsyncClient

from .app.main import app


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--expect-denomination", type=int)
    parser.add_argument("--expect-rejection", choices=("background", "low_confidence", "ambiguous"))
    args = parser.parse_args()
    if args.expect_denomination is not None and args.expect_rejection is not None:
        parser.error("Choose a denomination or rejection assertion")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://smoke") as client:
        with args.image.open("rb") as image:
            response = await client.post(
                "/api/v1/analyze", files={"image": (args.image.name, image)}, data={"mode": "currency"}
            )
    body = response.json()
    print(f"HTTP {response.status_code}")
    print(json.dumps(body, indent=2, ensure_ascii=False))
    if response.status_code != 200 or body["status"] != "ok":
        raise SystemExit("Currency smoke test failed. Check CURRENCY_ENABLED and the checkpoint.")
    result = body["service_result"]["result"]
    if args.expect_denomination is not None and result["denomination"] != args.expect_denomination:
        raise SystemExit("Expected denomination did not match")
    if args.expect_rejection is not None and result["rejection_reason"] != args.expect_rejection:
        raise SystemExit("Expected rejection did not match")


if __name__ == "__main__":
    asyncio.run(main())
