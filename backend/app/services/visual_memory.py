"""Bounded in-memory conversational visual memory & object reference resolution (Phase L3.2, L3.5, L3.7).

Retains structured per-session visual metadata (never raw camera frames or disk files):
- Recent questions and concise answers (capped at 6 turns)
- Frame identifiers (`f1`, `f2`, ...) and UTC capture timestamps
- Detected object labels, active subject, OCR snippets, and scene changes
- Multi-object reference resolution (`it`, `this`, `the one on the left`, `the smaller one`,
  `the previous object`, `the other object`) with conservative ambiguity detection.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

EvidenceSource = Literal[
    "ocr_text",
    "object_detector",
    "vlm_description",
    "estimated_attribute",
    "uncertain",
]

MAX_MEMORY_TURNS = 6
MAX_MEMORY_CHARS = 2048

_AMBIGUOUS_SINGLE_REF = re.compile(
    r"\b(?:what does its label say|read its label|what is written on it|what colour is it|"
    r"what color is it|is it damaged|describe it|what is it made of|is its cap open|what is beside it)\b",
    re.I,
)
_QUALIFIED_OBJECT_REF = re.compile(
    r"\b(?:left|right|center|middle|smaller|larger|bigger|taller|shorter|first|second|other|"
    r"previous|earlier|red|blue|green|black|white|yellow|brown|in my hand|holding)\b",
    re.I,
)
_EARLIER_FRAME_REF = re.compile(
    r"\b(?:previous (?:photo|image|object|one|frame)|earlier (?:photo|image|object|one)|"
    r"object i showed you earlier|thing i showed you earlier|before this|last photo|since the previous image)\b|"
    r"पिछली तस्वीर|पहले वाली|முந்தைய படம்",
    re.I,
)
_OTHER_OBJECT_REF = re.compile(r"\b(?:the other (?:one|object|item|bottle|cup|mug)|other one)\b", re.I)

CONTEXT_SWITCH_DHASH_BITS = 18


@dataclass(frozen=True)
class VisualTurnRecord:
    frame_id: str
    captured_at: str
    query: str
    response_summary: str
    detected_objects: tuple[str, ...] = ()
    ocr_snippet: str = ""
    active_subject: str | None = None
    focus_scope: str = "full_frame"
    evidence_source: EvidenceSource = "vlm_description"
    scene_change: str | None = None
    frame_dhash: int | None = None
    scene_epoch: int = 0


@dataclass(frozen=True)
class ReferenceResolution:
    resolved_subject: str | None
    referenced_frame_id: str | None
    refers_to_earlier_frame: bool = False
    needs_clarification: bool = False
    clarification_prompt: dict[str, str] | None = None
    candidate_objects: tuple[str, ...] = ()


def _infer_active_subject(detected_objects: tuple[str, ...], response_summary: str) -> str | None:
    non_person = [obj for obj in detected_objects if obj != "person"]
    if len(non_person) == 1:
        return non_person[0]
    if len(non_person) > 1:
        return ", ".join(dict.fromkeys(non_person[:3]))
    # Look for concise noun phrase in VLM reply (e.g., "a pair of black glasses", "a brass key").
    match = re.search(
        r"\b(?:holding|is|see|looks like)\s+(?:a pair of |an? |the )?([a-z][a-z -]{2,28})(?:[.,]|$)",
        response_summary.lower(),
    )
    if match:
        candidate = match.group(1).strip()
        if candidate not in {"person", "hand", "image", "picture", "photo", "nothing"}:
            return candidate
    return None


@dataclass
class VisualMemory:
    """Per-session bounded visual memory. Cleared completely on clear/delete/TTL expiry."""

    turns: list[VisualTurnRecord] = field(default_factory=list)
    frame_counter: int = 0
    current_frame_id: str | None = None
    current_captured_at: str | None = None
    current_frame_dhash: int | None = None
    current_scene_epoch: int = 0
    preferred_language: str | None = None

    def register_frame(self, frame_dhash: int | None = None) -> tuple[str, str]:
        self.frame_counter += 1
        fid = f"f{self.frame_counter}"
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.current_frame_id = fid
        self.current_captured_at = ts
        if frame_dhash is not None:
            self.current_frame_dhash = frame_dhash
        return fid, ts

    def dhash_distance(self, new_dhash: int | None) -> int | None:
        """Return perceptual Hamming distance between `new_dhash` and the previous turn's frame."""
        if new_dhash is None or not self.turns:
            return None
        prev_hash = self.turns[-1].frame_dhash if self.turns[-1].frame_dhash is not None else self.current_frame_dhash
        if prev_hash is None:
            return None
        return (prev_hash ^ new_dhash).bit_count()

    def is_context_switched(self, new_dhash: int | None) -> bool:
        """Return True when the current image visually diverges sharply from the previous turn's frame."""
        dist = self.dhash_distance(new_dhash)
        return dist is not None and dist >= CONTEXT_SWITCH_DHASH_BITS

    def clear(self) -> None:
        self.turns.clear()
        self.current_frame_id = None
        self.current_captured_at = None
        self.current_frame_dhash = None
        self.current_scene_epoch = 0
        self.preferred_language = None

    def detect_contradiction(self, current_text: str, current_objects: tuple[str, ...] = ()) -> str | None:
        """Detect explicit state or presence changes vs the previous turn in the same scene epoch."""
        if not self.turns:
            return None
        prev = self.turns[-1]
        if prev.scene_epoch != self.current_scene_epoch:
            return None
        prev_low = prev.response_summary.lower()
        curr_low = (current_text or "").lower()
        state_pairs = (("open", "closed"), ("empty", "full"), ("on", "off"))
        for a, b in state_pairs:
            if (re.search(rf"\b{a}\b", prev_low) and re.search(rf"\b{b}\b", curr_low)) or (
                re.search(rf"\b{b}\b", prev_low) and re.search(rf"\b{a}\b", curr_low)
            ):
                return f"Note: earlier ({prev.frame_id}) the state appeared different; in the current frame it changed."
        prev_objs = set(prev.detected_objects) - {"person"}
        curr_objs = set(current_objects) - {"person"}
        if prev_objs and curr_objs and prev_objs.isdisjoint(curr_objs):
            return f"Earlier ({prev.frame_id}) I saw {', '.join(sorted(prev_objs))}; in the current view I see {', '.join(sorted(curr_objs))}."
        return None

    def record_turn(
        self,
        *,
        query: str,
        response_text: str,
        detected_objects: tuple[str, ...] = (),
        ocr_text: str = "",
        focus_scope: str = "full_frame",
        evidence_source: EvidenceSource = "vlm_description",
        frame_id: str | None = None,
        captured_at: str | None = None,
        frame_dhash: int | None = None,
    ) -> VisualTurnRecord:
        fid = frame_id or self.current_frame_id or f"f{max(1, self.frame_counter)}"
        ts = captured_at or self.current_captured_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        eff_hash = frame_dhash if frame_dhash is not None else self.current_frame_dhash
        if eff_hash is not None:
            self.current_frame_dhash = eff_hash
        q_clean = " ".join((query or "").strip().split())[:140]
        r_clean = " ".join((response_text or "").strip().split())[:220]
        ocr_clean = " ".join((ocr_text or "").strip().split())[:140]
        dedup_objs = tuple(dict.fromkeys(detected_objects))[:6]

        scene_change = None
        if self.turns:
            prev_objs = set(self.turns[-1].detected_objects) - {"person"}
            curr_objs = set(dedup_objs) - {"person"}
            if prev_objs != curr_objs and (prev_objs or curr_objs):
                added = sorted(curr_objs - prev_objs)
                removed = sorted(prev_objs - curr_objs)
                parts = []
                if added:
                    parts.append(f"appeared: {', '.join(added)}")
                if removed:
                    parts.append(f"no longer in view: {', '.join(removed)}")
                scene_change = "; ".join(parts)

        switched = self.is_context_switched(eff_hash)
        if switched:
            self.current_scene_epoch += 1

        subject = _infer_active_subject(dedup_objs, r_clean)
        if subject is None and self.turns and not switched:
            subject = self.turns[-1].active_subject

        rec = VisualTurnRecord(
            frame_id=fid,
            captured_at=ts,
            query=q_clean,
            response_summary=r_clean,
            detected_objects=dedup_objs,
            ocr_snippet=ocr_clean,
            active_subject=subject,
            focus_scope=focus_scope,
            evidence_source=evidence_source,
            scene_change=scene_change,
            frame_dhash=eff_hash,
            scene_epoch=self.current_scene_epoch,
        )
        self.turns.append(rec)
        if len(self.turns) > MAX_MEMORY_TURNS:
            self.turns = self.turns[-MAX_MEMORY_TURNS:]

        # Enforce strict total character budget across retained turns.
        while len(self.turns) > 1 and sum(len(t.query) + len(t.response_summary) + len(t.ocr_snippet) for t in self.turns) > MAX_MEMORY_CHARS:
            self.turns.pop(0)
        return rec

    def as_pairs(self, *, current_scene_only: bool = True) -> tuple[tuple[str, str], ...]:
        """Bounded (query, answer) history tuples for VLM prompts.

        By default (`current_scene_only=True`), isolates visual observations to the active
        `current_scene_epoch` so pre-scene-switch objects never leak into new-scene follow-ups.
        """
        source_turns = (
            [t for t in self.turns if t.scene_epoch == self.current_scene_epoch]
            if current_scene_only
            else list(self.turns)
        )
        pairs: list[tuple[str, str]] = []
        for t in source_turns[-4:]:
            meta = f"[{t.frame_id}]"
            if t.detected_objects:
                meta += f" objects={','.join(t.detected_objects[:4])}"
            if t.ocr_snippet:
                meta += f" ocr='{t.ocr_snippet[:60]}'"
            pairs.append((f"{meta} {t.query}", t.response_summary))
        return tuple(pairs)

    def historical_pairs(self) -> tuple[tuple[str, str], ...]:
        """Return bounded history explicitly distinguishing earlier scenes from the current scene."""
        pairs: list[tuple[str, str]] = []
        for t in self.turns[-4:]:
            scope = "CURRENT SCENE" if t.scene_epoch == self.current_scene_epoch else "EARLIER SCENE"
            meta = f"[{scope} {t.frame_id}]"
            if t.detected_objects:
                meta += f" objects={','.join(t.detected_objects[:4])}"
            if t.ocr_snippet:
                meta += f" ocr='{t.ocr_snippet[:60]}'"
            pairs.append((f"{meta} {t.query}", t.response_summary))
        return tuple(pairs)

    def resolve_reference(self, query: str) -> ReferenceResolution:
        """Resolve contextual object/frame references conservatively; clarify if genuinely ambiguous."""
        if not self.turns:
            return ReferenceResolution(resolved_subject=None, referenced_frame_id=None)

        text = (query or "").strip()
        latest = self.turns[-1]
        refers_earlier = bool(_EARLIER_FRAME_REF.search(text))

        if refers_earlier and len(self.turns) >= 2:
            earlier = self.turns[-2]
            return ReferenceResolution(
                resolved_subject=earlier.active_subject,
                referenced_frame_id=earlier.frame_id,
                refers_to_earlier_frame=True,
                candidate_objects=earlier.detected_objects,
            )

        distinct_non_person = tuple(dict.fromkeys(o for o in latest.detected_objects if o != "person"))

        if _OTHER_OBJECT_REF.search(text) and len(distinct_non_person) >= 2:
            return ReferenceResolution(
                resolved_subject=distinct_non_person[1],
                referenced_frame_id=latest.frame_id,
                candidate_objects=distinct_non_person,
            )

        # If the previous frame had multiple distinct non-person objects (e.g., two bottles / mug + bottle)
        # and the user uses an unqualified singular pronoun ("What does its label say?", "What colour is it?"),
        # request concise clarification instead of guessing the wrong object!
        mentions_plural_in_reply = bool(
            re.search(r"\b(?:two|three|several|both|multiple)\s+(?:bottles?|cups?|mugs?|objects?|items?|boxes?|packets?)\b", latest.response_summary, re.I)
        )
        if (
            _AMBIGUOUS_SINGLE_REF.search(text)
            and not _QUALIFIED_OBJECT_REF.search(text)
            and (len(distinct_non_person) >= 2 or mentions_plural_in_reply)
        ):
            opts = " or ".join(distinct_non_person[:2]) if len(distinct_non_person) >= 2 else "the one on the left or the one on the right"
            return ReferenceResolution(
                resolved_subject=None,
                referenced_frame_id=latest.frame_id,
                needs_clarification=True,
                candidate_objects=distinct_non_person,
                clarification_prompt={
                    "en": f"I can see more than one object. Do you mean {opts}?",
                    "hi": f"मुझे एक से अधिक वस्तुएँ दिखाई दे रही हैं। क्या आप बाईं ओर वाली या दाईं ओर वाली वस्तु के बारे में पूछ रहे हैं?",
                    "ta": "ஒன்றுக்கு மேற்பட்ட பொருள்கள் தெரிகின்றன. இடதுபுறம் உள்ளதா அல்லது வலதுபுறம் உள்ளதா என்பதைச் சொல்லுங்கள்.",
                },
            )

        return ReferenceResolution(
            resolved_subject=latest.active_subject,
            referenced_frame_id=latest.frame_id,
            refers_to_earlier_frame=False,
            candidate_objects=distinct_non_person,
        )
