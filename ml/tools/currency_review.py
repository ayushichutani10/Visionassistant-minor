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
from ml.tools.currency_design import (
    Circulation, LegalTender, Series, Side, annotate, coverage, design_hint, order_modern, valid_positive,
)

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
    series: Series = "unknown"
    legal_tender: LegalTender = "unknown"
    circulation: Circulation = "unknown"
    side: Side = "unknown"


class BulkDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    indices: list[int] = Field(min_length=1, max_length=24)
    status: Literal["reject", "uncertain", "possible_duplicate"]
    confirmed: Literal[True]


def image_path(raw, name):
    relative = Path(name)
    resolved = (raw / relative).resolve()
    if (relative.is_absolute() or ".." in relative.parts or not resolved.is_relative_to(raw)
            or resolved.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"} or not resolved.is_file()):
        raise ValueError("Invalid review image path")
    return resolved


class Review:
    def __init__(self, raw, ledger, state_path, audit=None, verified=None, intake=None):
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
            original = list(csv.DictReader(stream))
        self.inventory = original
        rows = [row for row in original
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
        self.legacy_size = len(self.items)
        self.supplement = {}
        if intake and intake.exists():
            for row in json.loads(intake.read_text(encoding="utf-8")):
                name = row["path"]
                path = image_path(self.raw, name)
                if (not name.startswith("modern-expansion/") or path in seen
                        or row["label"] not in CLASSES[:-1] or not row.get("license")
                        or not row.get("source_url") or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"])):
                    raise ValueError("Invalid or duplicate audited intake row")
                seen.add(path)
                self.supplement[name] = row
        # Legacy decisions use the original stable indices. Persist the appended
        # path order before saving decisions on newly acquired photos.
        appended = self.state.get("supplement_paths", [])
        if any(name not in self.supplement for name in appended):
            raise ValueError("A previously reviewed intake file is no longer in the inventory")
        appended = appended + sorted(self.supplement.keys() - set(appended))
        self.state = {**self.state, "supplement_paths": appended}
        for name in appended:
            row = self.supplement[name]
            self.items.append({
                "path": name, "label": row["label"], "source": row["source"], "category": row["category"],
                "physical_id": row.get("verified_note_id", ""), "session_id": "", "sha256": row["sha256"],
                "evidence": row["flags"] + ([f"Observed intake side: {row['observed_side']}"]
                                           if row.get("observed_side") else []),
                "series_hint": row.get("series_hint", "unknown"),
                "observed_series": row.get("observed_series", "unknown"),
            })

    def coverage_rows(self, decisions):
        queued = {item["path"]: (index, item) for index, item in enumerate(self.items)}
        for row in self.inventory + list(self.supplement.values()):
            queued_row = queued.get(row["path"])
            index, item = queued_row if queued_row else (None, row)
            decision = decisions.get(str(index))
            status = (("accepted" if decision["status"] == "accept" else
                       "rejected" if decision["status"] == "reject" else "flagged") if decision else
                      "pending" if queued_row else "accepted" if row.get("decision") == "include" else "withheld")
            yield {**item, **annotate(item, decision), "coverage_status": status,
                   "physical_id": (decision or {}).get("physical_id") or item.get("physical_id", ""),
                   "session_id": (decision or {}).get("session_id") or item.get("session_id", ""),
                   "verified_physical_id": item.get("physical_id", "") or item.get("verified_note_id", "")}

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
            decisions = self.state["decisions"]
            count = len(decisions)
            rows = list(self.coverage_rows(decisions))
            report = coverage(rows)
            items = [{**item, **annotate(item, decisions.get(str(index)))}
                     for index, item in enumerate(self.items)]
            modern_counts = {}
            for row in rows:
                if row["coverage_status"] == "accepted" and row["confirmed_series"] == "modern":
                    modern_counts[row["label"]] = modern_counts.get(row["label"], 0) + 1
            return {
                **({"items": [{**item, **annotate(item, None)} for item in self.items]}
                   if include_items else {}), "decisions": decisions,
                "coverage": report, "modern_order": order_modern(items, modern_counts),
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
            if (decision.legal_tender == "demonetised"
                    or item["label"] == "500" and decision.series == "older"):
                raise HTTPException(422, "Demonetised designs cannot be accepted as supported INR")
            if index >= self.legacy_size and not valid_positive(item["label"], fields):
                raise HTTPException(422, "New photos require an explicitly reviewed design and legal-tender status")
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

    def bulk(self, selection):
        ids = selection.indices
        if len(set(ids)) != len(ids):
            raise HTTPException(422, "Select each image only once")
        for index in ids:
            self.item(index)
        with self.lock:
            decisions = dict(self.state["decisions"])
            previous = {str(index): decisions.get(str(index)) for index in ids}
            for index in ids:
                key = str(index)
                item = self.items[index]
                fields = decisions.get(key) or Decision(
                    status=selection.status, physical_id=item["physical_id"], session_id=item["session_id"]
                ).model_dump()
                decisions[key] = {**fields, "status": selection.status, "corrected_label": None}
            self.save({**self.state, "decisions": decisions,
                       "undo": {"index": ids[0], "batch_previous": previous}})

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
            previous = last["batch_previous"] if "batch_previous" in last else {str(index): last["previous"]}
            for key, value in previous.items():
                if value is None:
                    decisions.pop(key, None)
                else:
                    decisions[key] = value
            self.save({**self.state, "decisions": decisions, "position": index, "undo": None})


def create_app(review, assisted=None, self_captured=None):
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

    def image_response(raw, item, thumb):
        try:
            path = image_path(raw, item["path"])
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

    @app.get("/image/{index}")
    def image(index: int, thumb: bool = False):
        return image_response(review.raw, review.item(index), thumb)

    if assisted is not None:
        from ml.tools.currency_assisted import AssistedDecision

        @app.get("/assisted")
        def assisted_index():
            return FileResponse(UI.with_name("currency_assisted.html"), media_type="text/html")

        @app.get("/assisted/queue")
        def assisted_queue():
            return assisted.snapshot()

        @app.get("/assisted/image/{index}")
        def assisted_image(index: int, thumb: bool = False):
            return image_response(assisted.raw, assisted.item(index), thumb)

        @app.put("/assisted/decision/{index}")
        def assisted_decide(index: int, decision: AssistedDecision):
            assisted.decide(index, decision)
            return assisted.snapshot()

        @app.post("/assisted/undo")
        def assisted_undo():
            index = assisted.undo()
            return {**assisted.snapshot(), "position": index}

    @app.get("/assisted/available")
    def assisted_available():
        return {"available": assisted is not None}

    if self_captured is not None:
        from pydantic import ValidationError
        from ml.tools.currency_self_captured import (
            SelfCapturedBulkDecision, SelfCapturedDecision, render_browser_jpeg, safe_source_path,
        )

        @app.get("/self-captured")
        def self_captured_index():
            return FileResponse(UI.with_name("currency_self_captured.html"), media_type="text/html")

        @app.get("/self-captured/queue")
        def self_captured_queue():
            return self_captured.snapshot()

        @app.get("/self-captured/image/{index}")
        def self_captured_image(index: int, thumb: bool = False):
            try:
                item = self_captured.item(index)
                path = safe_source_path(self_captured.source_root, item["path"])
                return Response(render_browser_jpeg(path, thumb=thumb), media_type="image/jpeg")
            except (OSError, ValueError) as exc:
                raise HTTPException(404, "Review image unavailable") from exc

        @app.put("/self-captured/decision/{index}")
        def self_captured_decide(index: int, decision: SelfCapturedDecision):
            try:
                self_captured.decide(index, decision)
            except ValueError as exc:
                msg = str(exc)
                raise HTTPException(404 if "not found" in msg else 409, msg) from exc
            return self_captured.snapshot()

        @app.post("/self-captured/bulk-decision")
        def self_captured_bulk(bulk: SelfCapturedBulkDecision):
            try:
                self_captured.bulk_decide(bulk)
            except ValidationError as exc:
                raise HTTPException(422, str(exc.errors()[0]["msg"])) from exc
            except ValueError as exc:
                msg = str(exc)
                status = 404 if "not found" in msg else 409 if "hash" in msg else 422
                raise HTTPException(status, msg) from exc
            return self_captured.snapshot()

        @app.put("/self-captured/position/{index}", status_code=204)
        def self_captured_position(index: int):
            try:
                self_captured.set_position(index)
            except ValueError as exc:
                raise HTTPException(404, str(exc)) from exc

        @app.post("/self-captured/undo")
        def self_captured_undo():
            position = self_captured.undo()
            return {**self_captured.snapshot(), "position": position}

    @app.get("/self-captured/available")
    def self_captured_available():
        return {"available": self_captured is not None}

    @app.put("/decision/{index}")
    def decide(index: int, decision: Decision):
        review.decide(index, decision)
        return review.snapshot(include_items=False)

    @app.post("/bulk")
    def bulk(selection: BulkDecision):
        review.bulk(selection)
        return review.snapshot(include_items=False)

    @app.put("/position/{index}", status_code=204)
    def position(index: int):
        review.position(index)

    @app.post("/undo")
    def undo():
        review.undo()
        return review.snapshot(include_items=False)

    return app


def local_review():
    return Review(
        BASE / "raw", BASE / "a14-local/review.csv", BASE / "a21-review/decisions.json",
        BASE / "audit-meshram-v1-local/review_queue.csv", BASE / "audit-recovery-local/verified_note_links.csv",
        BASE / "modern-expansion-local/intake.json",
    )


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    from ml.tools.currency_assisted import LOCAL, load_assisted

    review = local_review()
    uvicorn.run(create_app(review, load_assisted(review.raw, BASE / LOCAL)), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
