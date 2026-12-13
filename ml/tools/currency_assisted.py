"""Prepare and review evidence separately from the original currency decisions."""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from ml.tools.currency_design import Circulation, LegalTender, Series, Side, valid_positive
from ml.tools.currency_review import BASE, Denomination, image_path, local_review

LOCAL = "assisted-review-local"
MANIFEST = "modern-expansion-local/a22-v1/manifests/train.csv"
RBI = "https://www.rbi.org.in/commonman/Upload/English/FAQs/PDFs/INDIANCURRENCY15042025.pdf"
RBI_2000 = "https://www.rbi.org.in/scripts/NotificationUser.aspx?Id=13476"
MESHRAM = "https://data.mendeley.com/datasets/2kfz5yc7pt/1"
# The prior audit recorded the serial groups on these fronts without retaining serials.
CLEAR_REFERENCES = {23, 75, 266, 232}


class AssistedDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    action: Literal["confirm", "reject", "uncertain", "possible_duplicate"]
    denomination: Denomination
    series: Series = "unknown"
    legal_tender: LegalTender = "unknown"
    circulation: Circulation = "unknown"
    side: Side = "unknown"
    physical_id: str = Field(default="", max_length=64, pattern=r"^[A-Za-z0-9_-]*$")
    session_id: str = Field(default="", max_length=64, pattern=r"^[A-Za-z0-9_-]*$")
    image_quality: Literal["unknown", "clear", "useful_variation", "excessive_blur",
                           "multiple_notes", "heavy_occlusion"] = "unknown"
    notes: str = Field(default="", max_length=600)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def digest(value):
    return hashlib.sha256(value).hexdigest()


def write_json(path, data):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def backup(directory, filename, data):
    target = directory / f"{digest(data)[:16]}-{filename}"
    if target.exists():
        if target.read_bytes() != data:
            raise ValueError("Existing backup differs from saved bytes")
    else:
        with target.open("xb") as stream:
            stream.write(data)


def proposal(item, saved, audit, intake):
    label = item["label"]
    series = audit["visual_design"].replace("legacy", "older") if audit else intake["observed_series"]
    flags = list(filter(None, audit["flags"].split("|"))) if audit else []
    matches = audit["perceptual_matches"].split("|") if audit and audit["perceptual_matches"] else []
    if intake:
        matches = intake["exact_matches"] + intake["near_matches"]
    image_quality = "unknown"
    if "multiple_visible_notes" in flags:
        image_quality = "multiple_notes"
        quality, recommendation = "Multiple visible notes", "reject"
    elif "heavy_fold_or_occlusion_review" in flags:
        image_quality = "heavy_occlusion"
        quality, recommendation = "Heavy fold or occlusion requires review", "uncertain"
    elif matches or "serial_verified_repeat_group" in flags:
        quality, recommendation = "Related view requires a grouping decision", "possible_duplicate"
    elif "readable_difficult_view" in flags:
        image_quality = "useful_variation"
        quality, recommendation = "Readable difficult view, including lighting or angle variation", "confirm"
    elif intake:
        quality, recommendation = "Visually shortlisted full-frame view", "confirm"
    else:
        quality, recommendation = "Visually screened with no specific quality exclusion recorded", "confirm"
    # Prefer an audited clean reference when a note has multiple views. The group still remains visible.
    if audit and int(audit["reviewer_index"]) in CLEAR_REFERENCES and not matches:
        image_quality = "clear"
        quality, recommendation = "Clear single-note representative with an existing group", "confirm"
    note = (saved.get("physical_id") or item.get("physical_id")
            or (audit["note_group"] if audit else "") or "")
    side = (intake.get("observed_side") if intake else ("front" if audit["note_group"] else "")) or "unknown"
    fields = {
        "denomination": label, "series": series,
        "legal_tender": "legal_tender" if valid_positive(label, {"series": series, "legal_tender": "legal_tender"})
        else "unknown",
        "circulation": "withdrawn" if label == "2000" and series == "modern" else "unknown",
        "side": side, "physical_id": note, "session_id": saved.get("session_id") or item.get("session_id", ""),
        "notes": saved.get("notes", ""), "image_quality": image_quality,
    }
    for field in ("series", "legal_tender", "circulation", "side"):
        if saved.get(field) not in {None, "", "unknown"}:
            fields[field] = saved[field]
    return {
        "path": item["path"], "sha256": item["sha256"], "source": item["source"],
        "source_url": intake["source_url"] if intake else MESHRAM,
        "attribution": (intake.get("attribution") or intake.get("author")) if intake
        else "Vidula Meshram, Kailas Patil, Pornpat Thamkrongart and Prawit Chumchu",
        "license": intake["license"] if intake else "CC BY 4.0 (Meshram v1 deposit)",
        "rights": "unresolved", "training_eligible": False, "visual_evidence": True,
        "legal_reference": RBI_2000 if label == "2000" else RBI,
        "legacy_accepted": bool(audit), "roboflow": bool(intake),
        "quality": quality, "flags": flags, "duplicate": bool(matches or "serial_verified_repeat_group" in flags),
        "duplicate_leads": matches, "recommendation": recommendation, "fields": fields,
    }


def readiness(items):
    proposals = [item for item in items if item["visual_evidence"]]
    counts = {}
    for item in proposals:
        fields = item["fields"]
        counts.setdefault(fields["denomination"], Counter())[fields["series"]] += 1
    return {
        "visual_proposals": len(proposals),
        "coverage_by_denomination_and_series": counts,
        "proposed_denomination_series_and_legal_status": sum(
            valid_positive(item["fields"]["denomination"], item["fields"]) for item in proposals
        ),
        "proposed_side": sum(item["fields"]["side"] != "unknown" for item in proposals),
        "recorded_capture_sessions": sum(bool(item["fields"]["session_id"]) for item in proposals),
        "evidence_backed_note_ids": len({item["fields"]["physical_id"] for item in proposals
                                        if item["fields"]["physical_id"]}),
        "new_rights_cleared": sum(item["rights"] == "cleared" for item in proposals),
        "new_training_eligible": sum(item["training_eligible"] for item in proposals),
        "existing_manifest_rows": sum(item["training_eligible"] for item in items if not item["visual_evidence"]),
        "quality": Counter(item["fields"]["image_quality"] for item in proposals),
        "recommendations": Counter(item["recommendation"] for item in proposals),
    }


def prepare(review, audit_dir, manifest, output):
    saved = review.state_path.read_bytes()
    decisions = json.loads(saved)["decisions"]
    if review.state["decisions"] != decisions:
        raise ValueError("Saved review changed during preparation; reload and try again")
    audit_rows = {row["path"]: row for row in read_csv(audit_dir / "accepted-audit.csv")}
    priority = {row["path"]: number for number, row in enumerate(read_csv(audit_dir / "review-first.csv"), 1)}
    accepted = {review.item(int(index))["path"] for index, row in decisions.items() if row["status"] == "accept"}
    if set(audit_rows) != accepted:
        raise ValueError("Accepted-image audit must match the saved accepts before preparing proposals")
    train_bytes = manifest.read_bytes()
    train_hash = json.loads(manifest.with_name("dataset.json").read_text())["manifest_sha256"]
    if digest(train_bytes) != train_hash:
        raise ValueError("Existing manifest does not match its recorded hash")
    items = []
    for index, item in enumerate(review.items):
        path = item["path"]
        audit = audit_rows.get(path)
        intake = review.supplement.get(path)
        roboflow = intake if path.startswith("modern-expansion/roboflow-v1/") else None
        if not audit and not roboflow:
            continue
        if audit and (int(audit["reviewer_index"]) != index or audit["denomination"] != item["label"]):
            raise ValueError("Audit row no longer matches the current review queue")
        entry = proposal(item, decisions.get(str(index), {}), audit, roboflow)
        items.append({**entry, "priority": priority.get(path)})
    for row in read_csv(manifest):
        items.append({
            "path": row["path"], "sha256": row["sha256"], "source": row["source"], "priority": None,
            "rights": "existing_manifest", "training_eligible": True, "visual_evidence": False,
            "legacy_accepted": False, "roboflow": False, "duplicate": False, "duplicate_leads": [],
            "quality": "Existing training-only manifest row", "recommendation": "",
            "fields": {"denomination": row["label"], **{name: row.get(name) or "unknown" for name in
                       ("series", "legal_tender", "circulation", "side")},
                       "physical_id": row["physical_id"], "session_id": row["session_id"], "notes": "",
                       "image_quality": "unknown"},
        })
    output.mkdir(parents=True, exist_ok=True)
    backup(output, "decisions.json", saved)
    backup(output, "train.csv", train_bytes)
    write_json(output / "proposals.json", items)
    write_json(output / "readiness.json", readiness(items))
    assert review.state_path.read_bytes() == saved and manifest.read_bytes() == train_bytes
    return items


class AssistedReview:
    def __init__(self, raw, items, state_path):
        self.raw = raw.resolve(strict=True)
        self.items = items
        self.state_path = state_path
        self.lock = Lock()
        self.state = json.loads(state_path.read_text()) if state_path.exists() else {"decisions": {}, "undo": None}

    def item(self, index):
        if not 0 <= index < len(self.items):
            raise HTTPException(404, "Assisted image not found")
        return self.items[index]

    @staticmethod
    def key(item):
        return item["sha256"] + ":" + item["path"]

    def snapshot(self):
        with self.lock:
            return {"items": [{**item, "review": self.state["decisions"].get(self.key(item))}
                              for item in self.items], "can_undo": self.state["undo"] is not None}

    def decide(self, index, decision):
        item = self.item(index)
        if item["training_eligible"]:
            raise HTTPException(409, "Existing manifest entries are read-only")
        try:
            with image_path(self.raw, item["path"]).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                    raise HTTPException(409, "Image differs from the audited file")
        except (OSError, ValueError) as exc:
            raise HTTPException(409, "The audited image is unavailable") from exc
        with self.lock:
            key = self.key(item)
            decisions = self.state["decisions"]
            next_state = {"decisions": {**decisions, key: decision.model_dump()},
                          "undo": {"key": key, "previous": decisions.get(key)}}
            write_json(self.state_path, next_state)
            self.state = next_state

    def undo(self):
        with self.lock:
            if not self.state["undo"]:
                return None
            change = self.state["undo"]
            key = change["key"]
            decisions = dict(self.state["decisions"])
            if change["previous"] is None:
                decisions.pop(key, None)
            else:
                decisions[key] = change["previous"]
            next_state = {"decisions": decisions, "undo": None}
            write_json(self.state_path, next_state)
            self.state = next_state
            return next((idx for idx, item in enumerate(self.items) if self.key(item) == key), None)


def load_assisted(raw, directory):
    catalog = directory / "proposals.json"
    if not catalog.exists():
        return None
    items = json.loads(catalog.read_text())
    audit = directory / "modern-priority-audit.json"
    if audit.exists():
        evidence = {(row["path"], row["sha256"]): row for row in json.loads(audit.read_text())}
        matched = [(item, evidence[key]) for item in items
                   if item["roboflow"] and (key := (item["path"], item["sha256"])) in evidence]
        groups = Counter(row["physical_id"] for _, row in matched if row["physical_id"])
        for item, row in matched:
            fields = item["fields"]
            if fields["denomination"] != row["denomination"]:
                continue
            fields["side"] = row["side"]
            if not fields["physical_id"]:
                fields["physical_id"] = row["physical_id"]
            item["duplicate"] |= groups[row["physical_id"]] > 1
            item["modern_audit_reason"] = row["reason"]
            if row["visual_assessment"] == "modern" and row["denomination_assessment"] == "verified":
                item["modern_priority_rank"] = row["rank"]
    return AssistedReview(raw, items, directory / "visual-decisions.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, default=BASE / "decision-audit-52d9558e")
    args = parser.parse_args()
    items = prepare(local_review(), args.audit_dir, BASE / MANIFEST, BASE / LOCAL)
    print(json.dumps(readiness(items), indent=2))


if __name__ == "__main__":
    main()
