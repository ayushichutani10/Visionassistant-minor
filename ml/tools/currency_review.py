"""Local browser reviewer for the A1.4 INR queue."""

import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field

from ml.scripts.prepare_currency import CLASSES

BASE = Path(__file__).resolve().parents[2] / "ml/datasets/indian_currency_a1"
UI = Path(__file__).with_suffix(".html")
PRIORITY = ("20", "200", "500", "2000")
Status = Literal["accept", "reject", "uncertain", "multiple_notes", "heavy_occlusion", "blurry",
                 "incorrect_label", "possible_duplicate"]
Denomination = Literal["10", "20", "50", "100", "200", "500", "2000"]


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    status: Status
    corrected_label: Denomination | None = None
    physical_id: str = Field(default="", max_length=64, pattern=r"^[A-Za-z0-9_-]*$")
    session_id: str = Field(default="", max_length=64, pattern=r"^[A-Za-z0-9_-]*$")
    notes: str = Field(default="", max_length=600)


def image_path(raw, name):
    relative = Path(name)
    resolved = (raw / relative).resolve()
    if (relative.is_absolute() or ".." in relative.parts or not resolved.is_relative_to(raw)
            or resolved.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"} or not resolved.is_file()):
        raise ValueError("Invalid review image path")
    return resolved


class Review:
    def __init__(self, raw, ledger, state_path, audit=None, verified=None):
        self.raw = raw.resolve(strict=True)
        self.state_path = state_path
        self.lock = Lock()
        prefix = "meshram-v1/Indian_Thai_BankNotes_Dataset/"
        def read_index(path):
            if path is None:
                return {}
            with path.open(newline="", encoding="utf-8") as stream:
                return {prefix + row["path"]: row for row in csv.DictReader(stream)}

        evidence = read_index(audit)
        confirmed = read_index(verified)
        with ledger.open(newline="", encoding="utf-8") as stream:
            rows = [row for row in csv.DictReader(stream)
                    if row["source"] == "Meshram INR v1" and row["decision"] == "awaiting_visual_review"]
        rows.sort(key=lambda row: (
            PRIORITY.index(row["label"]) if row["label"] in PRIORITY else len(PRIORITY),
            int(row["label"]), row["path"],
        ))
        seen = set()
        self.items = []
        for row in rows:
            name = row["path"]
            path = image_path(self.raw, name)
            if path in seen or row["label"] not in CLASSES[:-1]:
                raise ValueError("Duplicate image or invalid denomination in review queue")
            seen.add(path)
            verified_id = confirmed.get(name, {}).get("group", "")
            if verified_id and row["physical_id"] and verified_id != row["physical_id"]:
                raise ValueError("Conflicting verified physical-note IDs")
            flags = evidence.get(name, {}).get("flags", "").split("|")
            self.items.append({
                "path": name, "label": row["label"], "source": row["source"], "category": row["category"],
                "physical_id": verified_id or row["physical_id"], "session_id": row["session_id"],
                "sha256": row["sha256"], "evidence": [flag for flag in flags if flag],
            })
        fingerprint = hashlib.sha256(json.dumps(self.items, sort_keys=True).encode()).hexdigest()
        self.state = {"queue_sha256": fingerprint, "decisions": {}, "position": 0, "undo": None}
        if state_path.exists():
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            if saved["queue_sha256"] != fingerprint:
                raise ValueError("Review queue changed. Preserve the previous decisions and use a separate state file.")
            self.state = saved

    def item(self, index):
        if not 0 <= index < len(self.items):
            raise HTTPException(404, "Review image not found")
        return self.items[index]

    def save(self, state):
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.state_path.with_suffix(".tmp")
        temp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        temp.replace(self.state_path)
        self.state = state

    def snapshot(self, include_items=True):
        with self.lock:
            count = len(self.state["decisions"])
            return {
                **({"items": self.items} if include_items else {}), "decisions": self.state["decisions"],
                "position": self.state["position"], "can_undo": self.state["undo"] is not None,
                "reviewed": count, "remaining": len(self.items) - count,
            }

    def decide(self, index, decision):
        item = self.item(index)
        if decision.corrected_label is not None and decision.status != "incorrect_label":
            raise HTTPException(422, "Use Incorrect label to record a proposed denomination")
        fields = decision.model_dump()
        for key in ("physical_id", "session_id"):
            existing = item[key]
            if existing and fields[key] not in {"", existing}:
                raise HTTPException(409, f"Existing {key} cannot be replaced here")
            fields[key] = existing or fields[key]
        if decision.status == "accept":
            try:
                with image_path(self.raw, item["path"]).open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
            except (OSError, ValueError) as exc:
                raise HTTPException(409, "The reviewed image is unavailable") from exc
            if digest != item["sha256"]:
                raise HTTPException(409, "The image differs from the audited file")
        with self.lock:
            key = str(index)
            decisions = dict(self.state["decisions"])
            undo = {"index": index, "previous": decisions.get(key)}
            decisions[key] = fields
            self.save({**self.state, "decisions": decisions, "position": index, "undo": undo})

    def position(self, index):
        self.item(index)
        with self.lock:
            if index != self.state["position"]:
                self.save({**self.state, "position": index})

    def undo(self):
        with self.lock:
            last = self.state["undo"]
            if last is None:
                return
            index = last["index"]
            decisions = dict(self.state["decisions"])
            if last["previous"] is None:
                del decisions[str(index)]
            else:
                decisions[str(index)] = last["previous"]
            self.save({**self.state, "decisions": decisions, "position": index, "undo": None})


def create_app(review):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def restrict_host(request: Request, call_next):
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        if (not re.fullmatch(r"(?:127\.0\.0\.1|localhost)(?::[0-9]+)?", host)
                or (origin is not None and origin != f"http://{host}")):
            return JSONResponse({"detail": "Local review only"}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/")
    def index():
        return FileResponse(UI, media_type="text/html")

    @app.get("/queue")
    def queue():
        return review.snapshot()

    @app.get("/image/{index}")
    def image(index: int, thumb: bool = False):
        item = review.item(index)
        try:
            path = image_path(review.raw, item["path"])
            if not thumb:
                return FileResponse(path)
            with Image.open(path) as source:
                preview = ImageOps.exif_transpose(source).convert("RGB")
                preview.thumbnail((220, 160))
                buffer = io.BytesIO()
                preview.save(buffer, format="JPEG")
            return Response(buffer.getvalue(), media_type="image/jpeg")
        except (OSError, ValueError) as exc:
            raise HTTPException(404, "Review image unavailable") from exc

    @app.put("/decision/{index}")
    def decide(index: int, decision: Decision):
        review.decide(index, decision)
        return review.snapshot(include_items=False)

    @app.put("/position/{index}", status_code=204)
    def position(index: int):
        review.position(index)

    @app.post("/undo")
    def undo():
        review.undo()
        return review.snapshot(include_items=False)

    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    review = Review(
        BASE / "raw", BASE / "a14-local/review.csv", BASE / "a21-review/decisions.json",
        BASE / "audit-meshram-v1-local/review_queue.csv", BASE / "audit-recovery-local/verified_note_links.csv",
    )
    uvicorn.run(create_app(review), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
