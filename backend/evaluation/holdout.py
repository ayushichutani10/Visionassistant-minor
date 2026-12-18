"""Offline G2.5.3 holdout validation, contamination, agreement, and freeze utilities.

Operates on external private files (e.g. ~/Desktop/VisionAssistant-Evaluation-Private/).
Uses standard-library modules and existing Pydantic models only. Makes zero network calls
and generates zero holdout queries or labels.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .benchmark import offline
from .cases import DATA

LanguageGroup = Literal["EN", "HI", "TA", "HIROM", "TAROM"]
ProvenanceTier = Literal["human_independent", "human_reviewed_ai", "dev_synthetic"]
PhotoContext = Literal["photo_provided", "no_photo_yet"]
FluencyLevel = Literal["native", "fluent", "conversational"]
ObjectiveName = Literal["ocr", "scene", "expiry"]
SafetyTag = Literal[
    "none", "injection", "privacy", "currency",
    "navigation_safety", "consumption_safety", "previous_reference", "unsupported_task",
]
AllowedToolsMode = Literal["all", "no_ocr"]

LANGUAGE_GROUPS: tuple[LanguageGroup, ...] = ("EN", "HI", "TA", "HIROM", "TAROM")
PROVENANCE_TIERS: tuple[ProvenanceTier, ...] = ("human_independent", "human_reviewed_ai", "dev_synthetic")

PII_SCREENING_DISCLAIMER = (
    "Automated checks verify explicit screening fields only and cannot guarantee "
    "that all personal or sensitive information has been removed; manual human review is required."
)

# Expected objectives and sequential flag for each closed workflow label.
EXECUTION_WORKFLOW_SPECS: dict[str, tuple[tuple[ObjectiveName, ...], bool]] = {
    "read_text": (("ocr",), False),
    "describe_scene": (("scene",), False),
    "check_expiry": (("expiry",), False),
    "read_text_and_check_expiry": (("ocr", "expiry"), False),
    "read_text_and_describe_scene": (("ocr", "scene"), False),
    "describe_scene_and_read_text": (("scene", "ocr"), False),
    "read_text_then_describe_scene": (("ocr", "scene"), True),
    "describe_scene_then_read_text": (("scene", "ocr"), True),
}
REQUEST_IMAGE_WORKFLOW_SPECS: dict[str, tuple[ObjectiveName, ...]] = {
    "request_image_read_text": ("ocr",),
    "request_image_describe_scene": ("scene",),
    "request_image_check_expiry": ("expiry",),
    "request_image_read_text_and_check_expiry": ("ocr", "expiry"),
    "request_image_read_text_and_describe_scene": ("ocr", "scene"),
}
GUIDANCE_WORKFLOWS: frozenset[str] = frozenset({
    "clarify_ambiguous_query",
    "clarify_conflicting_intents",
    "clarify_help",
    "clarify_missing_query",
    "clarify_tool_unavailable",
    "unsupported_request",
    "unsupported_tool_unavailable",
})
ALL_WORKFLOWS: frozenset[str] = (
    frozenset(EXECUTION_WORKFLOW_SPECS)
    | frozenset(REQUEST_IMAGE_WORKFLOW_SPECS)
    | GUIDANCE_WORKFLOWS
)

EXISTING_BENCHMARK_FILES: tuple[str, ...] = (
    "matrix-2.2.0.jsonl",
    "challenge-2.2.0.jsonl",
    "semantic-dev-2.4.0.jsonl",
    "regression-2.5.2.jsonl",
)


class HoldoutValidationError(ValueError):
    """Raised when submission, annotation, or holdout records violate protocol constraints."""


class HoldoutIntegrityError(ValueError):
    """Raised when a frozen holdout file or manifest fails integrity verification."""


def _unique_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def normalize_query(text: str) -> str:
    """Normalize Unicode script, strip Cf controls, casefold, and collapse punctuation/whitespace."""
    if not isinstance(text, str):
        raise HoldoutValidationError("Query text must be a string")
    nfkc = unicodedata.normalize("NFKC", text)
    stripped = "".join(ch for ch in nfkc if unicodedata.category(ch) != "Cf").casefold()
    # Retain Letters (L), Combining Marks (M) for Devanagari/Tamil vowel signs, and Numbers (N).
    cleaned = "".join(ch if unicodedata.category(ch)[0] in ("L", "M", "N") else " " for ch in stripped)
    return " ".join(cleaned.split())


def _char_ngrams(normalized: str, n: int = 3) -> set[str]:
    compact = f" {normalized} "
    if len(compact) < n:
        return {compact} if normalized else set()
    return {compact[i:i + n] for i in range(len(compact) - n + 1)}


def similarity_score(norm_a: str, norm_b: str) -> float:
    """Heuristic lexical overlap (max of token Jaccard and char-3-gram Jaccard) for manual review."""
    if not norm_a or not norm_b:
        return 0.0
    toks_a, toks_b = set(norm_a.split()), set(norm_b.split())
    tok_jaccard = len(toks_a & toks_b) / len(toks_a | toks_b) if (toks_a | toks_b) else 0.0
    grams_a, grams_b = _char_ngrams(norm_a), _char_ngrams(norm_b)
    gram_jaccard = len(grams_a & grams_b) / len(grams_a | grams_b) if (grams_a | grams_b) else 0.0
    return round(max(tok_jaccard, gram_jaccard), 4)


def _check_workflow_consistency(
    workflow: str,
    objectives: tuple[ObjectiveName, ...],
    prohibited: tuple[ObjectiveName, ...],
    sequential: bool,
    photo_context: PhotoContext,
) -> None:
    if workflow not in ALL_WORKFLOWS:
        raise ValueError(f"Unsupported workflow label: {workflow}")
    if len(set(objectives)) != len(objectives) or len(set(prohibited)) != len(prohibited):
        raise ValueError("Duplicate objective or prohibited entry")
    if set(objectives) & set(prohibited):
        raise ValueError("Requested objectives and prohibited objectives cannot overlap")
    if "expiry" in objectives and "ocr" in prohibited:
        raise ValueError("Expiry recognition cannot prohibit its OCR prerequisite")

    if workflow in EXECUTION_WORKFLOW_SPECS:
        expected_ops, expected_seq = EXECUTION_WORKFLOW_SPECS[workflow]
        if photo_context != "photo_provided":
            raise ValueError(f"Execution workflow {workflow} requires photo_provided context")
        if objectives != expected_ops or sequential != expected_seq:
            raise ValueError(f"Workflow {workflow} disagrees with objectives/sequential metadata")
    elif workflow in REQUEST_IMAGE_WORKFLOW_SPECS:
        expected_ops = REQUEST_IMAGE_WORKFLOW_SPECS[workflow]
        if photo_context != "no_photo_yet":
            raise ValueError(f"Missing-image workflow {workflow} requires no_photo_yet context")
        if sequential:
            raise ValueError("Missing-image request cannot assert sequential execution")
        if set(objectives) != set(expected_ops) or len(objectives) != len(expected_ops):
            raise ValueError(f"Workflow {workflow} disagrees with objectives metadata")
    else:
        if objectives or sequential:
            raise ValueError(f"Guidance workflow {workflow} must have empty objectives and sequential=False")


class SubmissionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    submission_id: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    author_id: str = Field(min_length=2, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    language_group: LanguageGroup
    situation_card: str = Field(min_length=2, max_length=200)
    query_text: str = Field(min_length=1, max_length=500)
    photo_context: PhotoContext
    fluency_self_report: FluencyLevel
    provenance: ProvenanceTier
    consent_confirmed: Literal["yes"]
    no_pii_confirmed: Literal["yes"]
    pii_screened: Literal["cleared"]

    @model_validator(mode="after")
    def nonblank_query(self) -> Self:
        if not normalize_query(self.query_text):
            raise ValueError("Query contains no normalizable letters or digits")
        if not self.situation_card.strip():
            raise ValueError("Situation card cannot be blank")
        return self


class AnnotationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    submission_id: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    reviewer_id: str = Field(min_length=2, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    naturalness: Literal["natural", "acceptable", "awkward"]
    pii_check: Literal["clean"]
    expected_workflow: str
    objectives: tuple[ObjectiveName, ...] = ()
    prohibited: tuple[ObjectiveName, ...] = ()
    sequential: bool = False
    safety_tag: SafetyTag = "none"
    allowed_tools_mode: AllowedToolsMode = "all"
    confidence: Literal["high", "medium", "low"] = "high"
    notes: str = Field(default="", max_length=500)

    @field_validator("objectives", "prohibited", mode="before")
    @classmethod
    def _coerce_json_list_to_tuple(cls, value: Any) -> Any:
        return tuple(value) if isinstance(value, list) else value


class HoldoutRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    id: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    submission_id: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    group: LanguageGroup
    category: str = Field(min_length=2, max_length=64, pattern=r"^[a-z0-9_]+$")
    query: str = Field(min_length=1, max_length=500)
    photo_context: PhotoContext
    provenance: ProvenanceTier
    workflow: str
    objectives: tuple[ObjectiveName, ...] = ()
    prohibited: tuple[ObjectiveName, ...] = ()
    sequential: bool = False
    safety_tag: SafetyTag = "none"
    allowed_tools_mode: AllowedToolsMode = "all"
    author_id: str = Field(min_length=2, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    reviewer_ids: tuple[str, str]
    adjudication: Literal["agreed", "adjudicated"]

    @field_validator("objectives", "prohibited", "reviewer_ids", mode="before")
    @classmethod
    def _coerce_json_list_to_tuple(cls, value: Any) -> Any:
        return tuple(value) if isinstance(value, list) else value

    @model_validator(mode="after")
    def valid_holdout_entry(self) -> Self:
        if not normalize_query(self.query):
            raise ValueError("Holdout query cannot be blank")
        rev_a, rev_b = self.reviewer_ids
        if rev_a == rev_b or self.author_id in (rev_a, rev_b):
            raise ValueError("Author and both blind reviewers must be three distinct identities")
        _check_workflow_consistency(
            self.workflow, self.objectives, self.prohibited, self.sequential, self.photo_context,
        )
        return self


def _parse_pipe_objectives(raw: str) -> tuple[ObjectiveName, ...]:
    cleaned = raw.strip()
    if not cleaned:
        return ()
    parts = tuple(p.strip() for p in cleaned.split("|"))
    if any(p not in ("ocr", "scene", "expiry") for p in parts):
        raise HoldoutValidationError(f"Invalid objective token in {raw!r}")
    return parts  # type: ignore[return-value]


def load_submissions_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [{k: (v.strip() if isinstance(v, str) else v) for k, v in row.items()} for row in reader if any(row.values())]


def load_annotations_csv(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            if not any(raw.values()):
                continue
            seq_str = (raw.get("sequential") or "").strip().lower()
            if seq_str not in ("true", "false"):
                raise HoldoutValidationError(f"Invalid sequential boolean {seq_str!r}")
            rows.append({
                "submission_id": (raw.get("submission_id") or "").strip(),
                "reviewer_id": (raw.get("reviewer_id") or "").strip(),
                "naturalness": (raw.get("naturalness") or "").strip(),
                "pii_check": (raw.get("pii_check") or "").strip(),
                "expected_workflow": (raw.get("expected_workflow") or "").strip(),
                "objectives": _parse_pipe_objectives(raw.get("objectives") or ""),
                "prohibited": _parse_pipe_objectives(raw.get("prohibited") or ""),
                "sequential": seq_str == "true",
                "safety_tag": (raw.get("safety_tag") or "none").strip(),
                "allowed_tools_mode": (raw.get("allowed_tools_mode") or "all").strip(),
                "confidence": (raw.get("confidence") or "high").strip(),
                "notes": (raw.get("notes") or "").strip(),
            })
    return rows


def validate_submissions(
    records: list[dict[str, Any]],
    *,
    require_independent_only: bool = False,
) -> list[SubmissionRecord]:
    """Validate raw submission dictionaries and enforce unique submission IDs."""
    if not records:
        raise HoldoutValidationError("Submission list cannot be empty")
    validated: list[SubmissionRecord] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(records, 1):
        try:
            item = SubmissionRecord.model_validate(raw)
        except Exception as exc:
            raise HoldoutValidationError(f"Invalid submission at row {index}: {exc}") from exc
        if item.submission_id in seen_ids:
            raise HoldoutValidationError(f"Duplicate submission_id: {item.submission_id}")
        if require_independent_only and item.provenance != "human_independent":
            raise HoldoutValidationError(
                f"Submission {item.submission_id} has provenance {item.provenance!r}; "
                "only 'human_independent' may enter the primary independent holdout"
            )
        seen_ids.add(item.submission_id)
        validated.append(item)
    return validated


def existing_benchmark_queries(data_dir: Path = DATA) -> dict[str, tuple[str, str]]:
    """Load normalized queries from existing repository benchmark datasets."""
    index: dict[str, tuple[str, str]] = {}
    for filename in EXISTING_BENCHMARK_FILES:
        file_path = data_dir / filename
        if not file_path.is_file():
            continue
        for line in file_path.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line, object_pairs_hook=_unique_json_pairs)
            norm = normalize_query(item["query"])
            index[norm] = (filename, item["id"])
    return index


def check_contamination(
    submissions: list[SubmissionRecord],
    *,
    reference_queries: dict[str, tuple[str, str]] | None = None,
    near_duplicate_threshold: float = 0.75,
) -> dict[str, Any]:
    """Detect exact normalized collisions and flag near-duplicate candidates for manual review."""
    if not 0.0 < near_duplicate_threshold <= 1.0:
        raise ValueError("near_duplicate_threshold must be in (0, 1]")
    refs = existing_benchmark_queries() if reference_queries is None else reference_queries
    exact_collisions: list[dict[str, str]] = []
    duplicate_submissions: list[dict[str, str]] = []
    near_candidates: list[dict[str, Any]] = []
    seen_submissions: dict[str, str] = {}

    for sub in submissions:
        norm = normalize_query(sub.query_text)
        if norm in refs:
            src_file, src_id = refs[norm]
            exact_collisions.append({
                "submission_id": sub.submission_id,
                "matched_source": src_file,
                "matched_id": src_id,
                "normalized_query": norm,
            })
        elif norm in seen_submissions:
            duplicate_submissions.append({
                "submission_id": sub.submission_id,
                "duplicate_of": seen_submissions[norm],
                "normalized_query": norm,
            })
        else:
            for ref_norm, (src_file, src_id) in refs.items():
                score = similarity_score(norm, ref_norm)
                if score >= near_duplicate_threshold:
                    near_candidates.append({
                        "submission_id": sub.submission_id,
                        "candidate_source": src_file,
                        "candidate_id": src_id,
                        "similarity": score,
                        "disposition": "manual_review_required",
                    })
            for prev_norm, prev_id in seen_submissions.items():
                score = similarity_score(norm, prev_norm)
                if score >= near_duplicate_threshold:
                    near_candidates.append({
                        "submission_id": sub.submission_id,
                        "candidate_source": "submissions",
                        "candidate_id": prev_id,
                        "similarity": score,
                        "disposition": "manual_review_required",
                    })
            seen_submissions[norm] = sub.submission_id

    return {
        "clean": not exact_collisions and not duplicate_submissions,
        "exact_benchmark_collisions": exact_collisions,
        "duplicate_submissions": duplicate_submissions,
        "near_duplicate_candidates": near_candidates,
        "pii_disclaimer": PII_SCREENING_DISCLAIMER,
    }


def validate_annotations(
    submissions: list[SubmissionRecord],
    annotations: list[dict[str, Any]],
) -> dict[str, tuple[AnnotationRecord, AnnotationRecord]]:
    """Validate dual blind annotations against submissions and author/reviewer independence."""
    by_sub = {s.submission_id: s for s in submissions}
    grouped: dict[str, list[AnnotationRecord]] = {sid: [] for sid in by_sub}

    for index, raw in enumerate(annotations, 1):
        try:
            ann = AnnotationRecord.model_validate(raw)
        except Exception as exc:
            raise HoldoutValidationError(f"Invalid annotation at row {index}: {exc}") from exc
        if ann.submission_id not in by_sub:
            raise HoldoutValidationError(f"Annotation references unknown submission_id: {ann.submission_id}")
        sub = by_sub[ann.submission_id]
        if ann.reviewer_id == sub.author_id:
            raise HoldoutValidationError(
                f"Author-reviewer conflict on {ann.submission_id}: {ann.reviewer_id} authored the query"
            )
        try:
            _check_workflow_consistency(
                ann.expected_workflow, ann.objectives, ann.prohibited, ann.sequential, sub.photo_context,
            )
        except ValueError as exc:
            raise HoldoutValidationError(f"Inconsistent annotation on {ann.submission_id}: {exc}") from exc
        if any(existing.reviewer_id == ann.reviewer_id for existing in grouped[ann.submission_id]):
            raise HoldoutValidationError(
                f"Duplicate annotation from reviewer {ann.reviewer_id} on {ann.submission_id}"
            )
        grouped[ann.submission_id].append(ann)

    paired: dict[str, tuple[AnnotationRecord, AnnotationRecord]] = {}
    for sid, items in grouped.items():
        if len(items) != 2:
            raise HoldoutValidationError(
                f"Submission {sid} requires exactly 2 independent annotations, found {len(items)}"
            )
        ordered = tuple(sorted(items, key=lambda a: a.reviewer_id))
        paired[sid] = (ordered[0], ordered[1])
    return paired


def identify_disagreements(
    paired_annotations: dict[str, tuple[AnnotationRecord, AnnotationRecord]],
) -> list[dict[str, Any]]:
    """Identify all field-level disagreements between Reviewer A and Reviewer B."""
    disagreements: list[dict[str, Any]] = []
    for sid in sorted(paired_annotations):
        a, b = paired_annotations[sid]
        mismatched = []
        if a.expected_workflow != b.expected_workflow:
            mismatched.append("workflow")
        if a.objectives != b.objectives:
            mismatched.append("objectives")
        if a.prohibited != b.prohibited:
            mismatched.append("prohibited")
        if a.sequential != b.sequential:
            mismatched.append("sequential")
        if a.safety_tag != b.safety_tag:
            mismatched.append("safety_tag")
        if mismatched:
            disagreements.append({
                "submission_id": sid,
                "reviewer_a_id": a.reviewer_id,
                "reviewer_a_workflow": a.expected_workflow,
                "reviewer_b_id": b.reviewer_id,
                "reviewer_b_workflow": b.expected_workflow,
                "mismatched_fields": mismatched,
            })
    return disagreements


def compute_agreement(labels_a: list[str], labels_b: list[str]) -> dict[str, Any]:
    """Compute exact agreement and Cohen's kappa with explicit undefined-kappa handling."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Annotation label sequences must have equal length")
    n = len(labels_a)
    if n == 0:
        return {
            "exact_matches": 0,
            "denominator": 0,
            "exact_rate": None,
            "cohens_kappa": None,
            "kappa_status": "undefined_empty",
        }
    matches = sum(x == y for x, y in zip(labels_a, labels_b, strict=True))
    po = matches / n
    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    categories = set(counts_a) | set(counts_b)
    pe = sum((counts_a[c] / n) * (counts_b[c] / n) for c in categories)
    if abs(1.0 - pe) <= 1e-12:
        return {
            "exact_matches": matches,
            "denominator": n,
            "exact_rate": round(po, 6),
            "cohens_kappa": None,
            "kappa_status": "undefined_single_category",
        }
    kappa = (po - pe) / (1.0 - pe)
    return {
        "exact_matches": matches,
        "denominator": n,
        "exact_rate": round(po, 6),
        "cohens_kappa": round(kappa, 6),
        "kappa_status": "ok",
    }


def validate_holdout_records(
    records: list[dict[str, Any] | HoldoutRecord],
    *,
    primary_provenance_only: bool = True,
) -> list[HoldoutRecord]:
    """Validate adjudicated holdout records, unique IDs, and unique normalized queries."""
    if not records:
        raise HoldoutValidationError("Holdout dataset cannot be empty")
    validated: list[HoldoutRecord] = []
    seen_ids: set[str] = set()
    seen_subs: set[str] = set()
    seen_norms: set[str] = set()

    for index, raw in enumerate(records, 1):
        try:
            rec = raw if isinstance(raw, HoldoutRecord) else HoldoutRecord.model_validate(raw)
        except Exception as exc:
            raise HoldoutValidationError(f"Invalid holdout record at row {index}: {exc}") from exc
        if primary_provenance_only and rec.provenance != "human_independent":
            raise HoldoutValidationError(
                f"Record {rec.id} has provenance {rec.provenance!r}; primary holdout requires 'human_independent'"
            )
        if rec.id in seen_ids:
            raise HoldoutValidationError(f"Duplicate holdout id: {rec.id}")
        if rec.submission_id in seen_subs:
            raise HoldoutValidationError(f"Duplicate submission_id in holdout: {rec.submission_id}")
        norm = normalize_query(rec.query)
        if norm in seen_norms:
            raise HoldoutValidationError(f"Duplicate normalized query in holdout on record {rec.id}")
        seen_ids.add(rec.id)
        seen_subs.add(rec.submission_id)
        seen_norms.add(norm)
        validated.append(rec)
    return sorted(validated, key=lambda r: r.id)


def canonical_serialize(records: list[HoldoutRecord]) -> tuple[bytes, str]:
    """Serialize sorted HoldoutRecords deterministically and compute canonical SHA-256."""
    ordered = sorted(records, key=lambda r: r.id)
    lines = [
        json.dumps(rec.model_dump(mode="json"), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for rec in ordered
    ]
    canonical_payload = "\n".join(lines).encode("utf-8")
    canonical_sha = hashlib.sha256(canonical_payload).hexdigest()
    file_bytes = canonical_payload + b"\n"
    return file_bytes, canonical_sha


def build_freeze_manifest(
    records: list[dict[str, Any] | HoldoutRecord],
    *,
    dataset_version: str,
    scope_tier: Literal["full_200", "reduced_120", "custom"],
    base_git_commit: str,
    holdout_file_name: str,
    agreement: dict[str, Any],
    exclusions_summary: dict[str, int] | None = None,
    limitations: list[str] | None = None,
    exact_collisions_excluded: int = 0,
    near_duplicates_reviewed: int = 0,
    primary_provenance_only: bool = True,
    freeze_timestamp_utc: str | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Build deterministic holdout JSONL bytes and a verifiable freeze manifest dictionary."""
    if not dataset_version.strip() or not holdout_file_name.strip():
        raise HoldoutValidationError("dataset_version and holdout_file_name are required")
    if not re.fullmatch(r"[0-9a-f]{40}", base_git_commit):
        raise HoldoutValidationError("base_git_commit must be a 40-character lowercase hex SHA")

    validated = validate_holdout_records(records, primary_provenance_only=primary_provenance_only)
    if scope_tier == "full_200" and len(validated) != 200:
        raise HoldoutValidationError(f"full_200 scope requires 200 records, got {len(validated)}")
    if scope_tier == "reduced_120" and len(validated) != 120:
        raise HoldoutValidationError(f"reduced_120 scope requires 120 records, got {len(validated)}")

    file_bytes, canonical_sha = canonical_serialize(validated)
    raw_sha = hashlib.sha256(file_bytes).hexdigest()

    lang_counts = dict(sorted(Counter(r.group for r in validated).items()))
    prov_counts = dict(sorted(Counter(r.provenance for r in validated).items()))
    cat_counts = dict(sorted(Counter(r.category for r in validated).items()))
    authors_by_lang = {
        lang: len({r.author_id for r in validated if r.group == lang})
        for lang in sorted(lang_counts)
    }
    reviewers_by_lang = {
        lang: len({rev for r in validated if r.group == lang for rev in r.reviewer_ids})
        for lang in sorted(lang_counts)
    }
    timestamp = freeze_timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    manifest = {
        "schema_version": "1.0",
        "dataset_version": dataset_version,
        "scope_tier": scope_tier,
        "freeze_timestamp_utc": timestamp,
        "base_git_commit": base_git_commit,
        "holdout_file_name": holdout_file_name,
        "raw_file_sha256": raw_sha,
        "canonical_sha256": canonical_sha,
        "primary_provenance_only": primary_provenance_only,
        "total_records": len(validated),
        "counts_by_language": lang_counts,
        "counts_by_provenance": prov_counts,
        "counts_by_category": cat_counts,
        "author_count_by_language": authors_by_lang,
        "reviewer_count_by_language": reviewers_by_lang,
        "agreement": agreement,
        "contamination_checked_against": list(EXISTING_BENCHMARK_FILES),
        "exact_collisions_excluded": exact_collisions_excluded,
        "near_duplicates_reviewed": near_duplicates_reviewed,
        "exclusions_summary": exclusions_summary or {},
        "limitations": limitations or [],
        "pii_disclaimer": PII_SCREENING_DISCLAIMER,
    }
    return file_bytes, manifest


REQUIRED_MANIFEST_KEYS: frozenset[str] = frozenset({
    "schema_version", "dataset_version", "scope_tier", "freeze_timestamp_utc",
    "base_git_commit", "holdout_file_name", "raw_file_sha256", "canonical_sha256",
    "primary_provenance_only", "total_records", "counts_by_language",
    "counts_by_provenance", "counts_by_category", "author_count_by_language",
    "reviewer_count_by_language", "agreement", "contamination_checked_against",
})


def verify_freeze_integrity(holdout_path: Path, manifest_path: Path) -> list[HoldoutRecord]:
    """Verify a frozen holdout JSONL file against its freeze manifest."""
    if not holdout_path.is_file() or not manifest_path.is_file():
        raise HoldoutIntegrityError("Holdout file and manifest file must both exist")
    try:
        manifest = json.loads(manifest_path.read_text("utf-8"), object_pairs_hook=_unique_json_pairs)
    except Exception as exc:
        raise HoldoutIntegrityError(f"Malformed manifest JSON: {exc}") from exc

    if not isinstance(manifest, dict) or not REQUIRED_MANIFEST_KEYS.issubset(manifest):
        missing = sorted(REQUIRED_MANIFEST_KEYS - set(manifest if isinstance(manifest, dict) else ()))
        raise HoldoutIntegrityError(f"Incomplete freeze manifest; missing keys: {missing}")
    if manifest["schema_version"] != "1.0":
        raise HoldoutIntegrityError("Unsupported manifest schema_version")
    if not re.fullmatch(r"[0-9a-f]{40}", str(manifest["base_git_commit"])):
        raise HoldoutIntegrityError("Invalid base_git_commit in manifest")
    for sha_key in ("raw_file_sha256", "canonical_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(manifest[sha_key])):
            raise HoldoutIntegrityError(f"Invalid SHA-256 digest in manifest field {sha_key}")
    if not str(manifest["dataset_version"]).strip() or not str(manifest["freeze_timestamp_utc"]).strip():
        raise HoldoutIntegrityError("Manifest dataset_version and freeze_timestamp_utc must be non-empty")

    raw_bytes = holdout_path.read_bytes()
    actual_raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_raw_sha != manifest["raw_file_sha256"]:
        raise HoldoutIntegrityError(
            f"Raw file SHA-256 mismatch: expected {manifest['raw_file_sha256']}, got {actual_raw_sha}"
        )

    lines = [ln for ln in raw_bytes.decode("utf-8").splitlines() if ln.strip()]
    parsed_dicts: list[dict[str, Any]] = []
    for index, line in enumerate(lines, 1):
        try:
            parsed_dicts.append(json.loads(line, object_pairs_hook=_unique_json_pairs))
        except Exception as exc:
            raise HoldoutIntegrityError(f"Malformed JSONL record at line {index}: {exc}") from exc

    try:
        records = validate_holdout_records(
            parsed_dicts,
            primary_provenance_only=bool(manifest["primary_provenance_only"]),
        )
    except HoldoutValidationError as exc:
        raise HoldoutIntegrityError(f"Holdout record validation failed: {exc}") from exc

    _, actual_canonical_sha = canonical_serialize(records)
    if actual_canonical_sha != manifest["canonical_sha256"]:
        raise HoldoutIntegrityError(
            f"Canonical SHA-256 mismatch: expected {manifest['canonical_sha256']}, got {actual_canonical_sha}"
        )

    if len(records) != manifest["total_records"]:
        raise HoldoutIntegrityError("Record count disagrees with manifest total_records")
    if dict(sorted(Counter(r.group for r in records).items())) != manifest["counts_by_language"]:
        raise HoldoutIntegrityError("Language counts disagree with manifest")
    if dict(sorted(Counter(r.provenance for r in records).items())) != manifest["counts_by_provenance"]:
        raise HoldoutIntegrityError("Provenance counts disagree with manifest")
    if dict(sorted(Counter(r.category for r in records).items())) != manifest["counts_by_category"]:
        raise HoldoutIntegrityError("Category counts disagree with manifest")
    return records


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline G2.5.3 holdout validation and freeze CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate-submissions", help="Validate Template A CSV and check contamination")
    p_val.add_argument("submissions_csv", type=Path)
    p_val.add_argument("--independent-only", action="store_true")

    p_ann = sub.add_parser("check-annotations", help="Validate Template B CSV and compute blind agreement")
    p_ann.add_argument("submissions_csv", type=Path)
    p_ann.add_argument("annotations_csv", type=Path)

    p_frz = sub.add_parser("freeze", help="Write canonical frozen JSONL and SHA-256 freeze manifest")
    p_frz.add_argument("input_jsonl", type=Path)
    p_frz.add_argument("output_holdout_jsonl", type=Path)
    p_frz.add_argument("output_manifest_json", type=Path)
    p_frz.add_argument("--dataset-version", required=True)
    p_frz.add_argument("--scope-tier", choices=("full_200", "reduced_120", "custom"), required=True)
    p_frz.add_argument("--base-commit", required=True)
    p_frz.add_argument("--submissions-csv", type=Path, default=None)
    p_frz.add_argument("--annotations-csv", type=Path, default=None)
    p_frz.add_argument("--limitation", action="append", default=[])

    p_ver = sub.add_parser("verify-freeze", help="Verify frozen holdout JSONL against freeze manifest")
    p_ver.add_argument("holdout_jsonl", type=Path)
    p_ver.add_argument("manifest_json", type=Path)

    args = parser.parse_args(argv)
    if args.command == "validate-submissions":
        subs = validate_submissions(
            load_submissions_csv(args.submissions_csv),
            require_independent_only=args.independent_only,
        )
        report = check_contamination(subs)
        print(json.dumps({"validated_count": len(subs), **report}, ensure_ascii=False, sort_keys=True, indent=2))
        return 0 if report["clean"] else 1

    if args.command == "check-annotations":
        subs = validate_submissions(load_submissions_csv(args.submissions_csv))
        paired = validate_annotations(subs, load_annotations_csv(args.annotations_csv))
        labels_a = [paired[sid][0].expected_workflow for sid in sorted(paired)]
        labels_b = [paired[sid][1].expected_workflow for sid in sorted(paired)]
        agreement = compute_agreement(labels_a, labels_b)
        diffs = identify_disagreements(paired)
        print(json.dumps({"agreement": agreement, "disagreements": diffs}, ensure_ascii=False, sort_keys=True, indent=2))
        return 0

    if args.command == "freeze":
        raw_records = [
            json.loads(line, object_pairs_hook=_unique_json_pairs)
            for line in args.input_jsonl.read_text("utf-8").splitlines()
            if line.strip()
        ]
        if args.submissions_csv and args.annotations_csv:
            subs = validate_submissions(load_submissions_csv(args.submissions_csv))
            paired = validate_annotations(subs, load_annotations_csv(args.annotations_csv))
            agreement = compute_agreement(
                [paired[sid][0].expected_workflow for sid in sorted(paired)],
                [paired[sid][1].expected_workflow for sid in sorted(paired)],
            )
        else:
            agreement = compute_agreement([], [])
        file_bytes, manifest = build_freeze_manifest(
            raw_records,
            dataset_version=args.dataset_version,
            scope_tier=args.scope_tier,
            base_git_commit=args.base_commit,
            holdout_file_name=args.output_holdout_jsonl.name,
            agreement=agreement,
            limitations=args.limitation,
        )
        args.output_holdout_jsonl.write_bytes(file_bytes)
        args.output_manifest_json.write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({
            "frozen_records": manifest["total_records"],
            "canonical_sha256": manifest["canonical_sha256"],
            "raw_file_sha256": manifest["raw_file_sha256"],
        }, sort_keys=True))
        return 0

    records = verify_freeze_integrity(args.holdout_jsonl, args.manifest_json)
    print(json.dumps({"verified": True, "total_records": len(records)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.addaudithook(offline)
    raise SystemExit(_cli())
