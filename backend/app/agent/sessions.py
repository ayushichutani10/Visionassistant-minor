"""Internal single-loop session boundary. No transport identity or persistent storage."""

import asyncio
import re
from contextvars import Context
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from hashlib import sha256
from math import isfinite
from secrets import token_urlsafe
from time import monotonic
from typing import Callable, Protocol

from pydantic import Field, TypeAdapter

from ..config import load_expiry_settings
from ..language import Language
from ..services.visual_memory import VisualMemory
from .config import AgentSettings
from .execution_models import DetectionObservation, OCRObservation, StepExecution
from .followups import GOALS, resolve
from .graph import TURN_SECONDS, _run_agent
from .images import SessionImage
from .responses import Response, Segment, compose
from .schemas import ClarificationCode, Goal, PlannerContext, SessionError, StrictModel
from .workers import WorkerPool

_STEPS = TypeAdapter(tuple[StepExecution, ...])
_PREVIOUS = {"en": "From the earlier photo.", "hi": "पिछली तस्वीर से।", "ta": "முந்தைய படத்திலிருந்து."}
_CLEARED = {"en": "Previous context cleared.", "hi": "पिछला संदर्भ हटा दिया गया है।",
            "ta": "முந்தைய தகவல்கள் நீக்கப்பட்டன."}


class Owner:
    """Opaque server-held identity. Only the same instance authorizes access."""
    __slots__ = ()


class Limits(StrictModel):
    sessions: int = Field(default=32, ge=1, le=32)
    active: int = Field(default=4, ge=1, le=4)
    turns: int = Field(default=6, ge=1, le=6)
    observation_bytes: int = Field(default=32768, ge=1, le=32768)
    state_bytes: int = Field(default=65536, ge=2048, le=65536)
    idle: int = Field(default=900, ge=1, le=900)
    lifetime: int = Field(default=3600, ge=1, le=3600)
    image_ttl: int = Field(default=120, ge=1, le=120)
    retry_ttl: int = Field(default=30, ge=1, le=30)


@dataclass(frozen=True, slots=True)
class Session:
    session_id: str = field(repr=False)
    created: float
    activity: float
    revision: int = 0
    image_revision: int = 0
    captured: float | None = None
    language: Language | None = None
    goal: Goal | None = None
    pending: ClarificationCode | None = None
    requested: Goal | None = None


@dataclass(frozen=True)
class Reply:
    session: Session
    response: Response = field(repr=False)
    reused: bool = False
    replayed: bool = False
    elapsed_ms: float = 0


class SessionStore(Protocol):
    def create(self, owner: Owner) -> Session: ...
    def get(self, owner: Owner, sid: str) -> Session: ...
    def clear(self, owner: Owner, sid: str, revision: int) -> Session: ...
    def delete(self, owner: Owner, sid: str, revision: int) -> None: ...
    def cleanup(self) -> int: ...
    async def turn(self, owner: Owner, sid: str, revision: int, request_id: str,
                   request: PlannerContext, image: SessionImage | None = None, *,
                   deadline: float | None = None) -> Reply: ...


@dataclass(frozen=True, repr=False)
class _Retry:
    key: bytes
    fingerprint: bytes
    until: float


@dataclass(repr=False)
class _Entry:
    owner: Owner
    state: Session
    busy: bool = False
    evidence: bytes = b""
    recent: tuple[_Retry, ...] = ()
    replay: bytes = b""
    expiry_day: date | None = None
    reused: bool = False
    visual_memory: VisualMemory = field(default_factory=VisualMemory)

    def forget(self):
        self.evidence = self.replay = b""
        self.expiry_day = None
        self.reused = False
        self.recent = ()
        self.visual_memory.clear()
        self.state = replace(self.state, captured=None, goal=None, pending=None, requested=None)


def _day():
    return datetime.now(load_expiry_settings().timezone).date()


class MemorySessions:
    """One instance per agent process, created on its serving event loop."""

    def __init__(self, settings: AgentSettings = AgentSettings(), limits: Limits = Limits(),
                 *, clock: Callable[[], float] = monotonic,
                 on_remove: Callable[[str], None] | None = None,
                 workers: WorkerPool | None = None):
        self._loop = asyncio.get_running_loop()
        self._clock = clock  # retention clock only, never replaces the real execution deadline
        self._limits = Limits.model_validate(limits.model_dump())
        self._settings = AgentSettings(enabled=settings.enabled, max_plan_steps=settings.max_plan_steps)
        self._workers = workers
        self._entries: dict[str, _Entry] = {}
        self._active = 0
        self._timer = None
        self._on_remove = on_remove
        self._closed = False

    def _remove(self, sid):
        self._entries.pop(sid).forget()
        if self._on_remove:
            self._on_remove(sid)

    def close(self):
        """Invalidate outstanding snapshots and stop the application-owned sweep."""
        self._closed = True
        if self._timer:
            self._timer.cancel()
            self._timer = None
        for sid in list(self._entries):
            self._remove(sid)

    def cleanup(self) -> int:
        if asyncio.get_running_loop() is not self._loop:
            raise SessionError("wrong_loop")
        now = self._clock()
        before = len(self._entries)
        for sid, entry in list(self._entries.items()):
            state = entry.state
            if now >= min(state.activity + self._limits.idle, state.created + self._limits.lifetime):
                self._remove(sid)
            elif state.captured is not None and now >= state.captured + self._limits.image_ttl:
                entry.forget()
            elif entry.recent:
                if entry.recent[-1].until <= now:
                    entry.replay = b""
                entry.recent = tuple(r for r in entry.recent if r.until > now)
        return before - len(self._entries)

    def _sweep(self):
        self.cleanup()
        self._timer = None
        if self._entries:
            self._timer = self._loop.call_later(1, self._sweep, context=Context())

    def create(self, owner: Owner) -> Session:
        self.cleanup()
        if self._closed:
            raise SessionError("agent_disabled")
        if type(owner) is not Owner:
            raise SessionError("inaccessible")
        if len(self._entries) >= self._limits.sessions:
            raise SessionError("capacity")
        sid = token_urlsafe(32)
        now = self._clock()
        state = Session(sid, now, now)
        self._entries[sid] = _Entry(owner, state)
        if self._timer is None:
            self._timer = self._loop.call_later(1, self._sweep, context=Context())
        return replace(state)

    def _entry(self, owner, sid):
        self.cleanup()
        entry = self._entries.get(sid) if type(sid) is str and len(sid) == 43 else None
        if entry is None or entry.owner is not owner:
            raise SessionError("inaccessible")
        return entry

    def get(self, owner, sid):
        return replace(self._entry(owner, sid).state)

    @staticmethod
    def _check(entry, revision):
        if type(revision) is not int or revision != entry.state.revision:
            raise SessionError("stale_revision")

    def clear(self, owner, sid, revision):
        entry = self._entry(owner, sid)
        self._check(entry, revision)
        entry.forget()
        entry.state = replace(entry.state, activity=self._clock(), revision=revision + 1, language=None)
        return replace(entry.state)

    def delete(self, owner, sid, revision):
        entry = self._entry(owner, sid)
        self._check(entry, revision)
        self._remove(sid)

    async def turn(self, owner, sid, revision, request_id, request, image=None, *, deadline=None):
        start = monotonic()
        try:
            if deadline is not None and (type(deadline) not in (float, int) or not isfinite(deadline)):
                raise SessionError("invalid_deadline")
            end = min(start + TURN_SECONDS, deadline) if deadline is not None else start + TURN_SECONDS
            if not self._settings.enabled:
                raise SessionError("agent_disabled")
            entry = self._entry(owner, sid)
            if (not isinstance(request, PlannerContext) or type(request_id) is not str
                    or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", request_id)
                    or type(revision) is not int or not 0 <= revision < 2**63
                    or (image is not None and not isinstance(image, SessionImage))):
                raise SessionError("invalid_request")
            try:
                # Local-only policy. Never retain or forward an approved cloud query.
                request = PlannerContext.model_validate(request.model_dump(warnings=False))
            except ValueError:
                raise SessionError("invalid_request") from None
            if monotonic() >= end:
                raise SessionError("turn_timeout")
            key = sha256(request_id.encode()).digest()
            fingerprint = sha256(revision.to_bytes(8) + request.model_dump_json().encode()
                                 + (image.digest if image else b"")).digest()
            if entry.busy:
                raise SessionError("busy")
            for record in entry.recent:
                if record.key != key:
                    continue
                if record.fingerprint != fingerprint:
                    raise SessionError("request_conflict")
                if record is not entry.recent[-1] or not entry.replay:
                    raise SessionError("retry_unavailable")
                replay = Response.model_validate_json(entry.replay)
                if entry.expiry_day is not None and entry.expiry_day != _day():
                    raise SessionError("retry_unavailable")
                self.cleanup()
                if not entry.replay:
                    raise SessionError("retry_unavailable")
                if monotonic() >= end:
                    raise SessionError("turn_timeout")
                return Reply(replace(entry.state), replay, entry.reused,
                             True, (monotonic() - start) * 1000)
            self._check(entry, revision)
            if self._active >= self._limits.active:
                raise SessionError("capacity")
            entry.busy = True
            self._active += 1
            original = entry.state
            try:
                return await self._process(entry, key, fingerprint, request, image, start, end)
            finally:
                # Retakes and clears invalidate evidence before awaiting the graph.
                # Fence that change even if cancellation or serialization aborts publication.
                if entry.state is not original and entry.state.revision == revision:
                    entry.state = replace(entry.state, revision=revision + 1)
                entry.busy = False
                self._active -= 1
        except SessionError:
            raise
        except Exception:
            raise SessionError("session_error") from None
        finally:
            # Rejected inputs and replay uploads never enter the graph. Never
            # close a context claimed by another turn or an outstanding worker.
            if isinstance(image, SessionImage) and image.claim():
                image.close()

    async def _process(self, entry, key, fingerprint, request, image, start, end):
        task = asyncio.current_task()
        cancellations = task.cancelling()
        state = entry.state
        previous = (state.requested or state.goal) if image else state.goal
        req, action = resolve(request, state.language, previous, image is not None,
                              state.image_revision > 1, state.requested)
        if action in {"clear", "reset"}:
            entry.forget()
            state = replace(entry.state, language=None if action == "reset" else state.language)
        elif image is not None:
            # Retakes fence off all previous evidence even if inference later fails.
            entry.evidence = entry.replay = b""
            entry.visual_memory.register_frame()
            state = replace(state, image_revision=state.image_revision + 1, captured=self._clock(),
                            pending=None, requested=None, goal=None)
        entry.state = state
        saved = _STEPS.validate_json(entry.evidence) if entry.evidence else ()
        evaluation_day = _day() if action is None else None
        if action in {"clear", "reset"}:
            text = _CLEARED[req.language]
            response = Response(language=req.language, status="completed", response_text=text,
                                speech_segments=(Segment(kind="guidance", language=req.language, text=text),))
        elif action == "missing":
            response = compose(req.language, "image_required", clarification="missing_image")
        elif action in {"clarify", "retake"}:
            response = compose(req.language, "clarification_required", clarification="ambiguous_query")
        else:
            response = await _run_agent(req, image, settings=self._settings, deadline=end,
                                        saved=saved, workers=self._workers,
                                        conversation_history=entry.visual_memory.as_pairs(),
                                        visual_memory=entry.visual_memory)
            if entry.visual_memory.current_frame_id is not None:
                response = response.model_copy(update={
                    "frame_id": entry.visual_memory.current_frame_id,
                    "captured_at": entry.visual_memory.current_captured_at,
                })
        reused = bool(saved and response.observations)
        if reused and response.status not in {"error", "timeout", "cancelled", "unavailable"}:
            prefix = _PREVIOUS[req.language]
            response = response.model_copy(update={
                "response_text": prefix + "\n" + response.response_text,
                "speech_segments": (Segment(kind="guidance", language=req.language, text=prefix),
                                    *response.speech_segments)})
        limits = self._limits
        evidence = entry.evidence
        if image is not None and response.status not in {"timeout", "cancelled", "error", "unavailable"}:
            sources = tuple(item.step for item in response.observations
                            if item.step.status == "ok" and item.step.tool in {"read_text", "detect_objects"})
            if sources:
                data = _STEPS.dump_json(sources)
                if len(data) <= min(limits.observation_bytes, limits.state_bytes - 2048):
                    evidence = data
        success = response.status in {"completed", "no_result", "clarification_required",
                                      "recapture_required", "image_required", "unsupported"}
        replay = response.model_dump_json().encode() if success else b""
        if (len(replay) + len(evidence) > limits.state_bytes - 2048
                or response.observations and (not evidence or len(replay) > limits.observation_bytes)):
            replay = b""
        dated = any(item.step.tool == "check_expiry" for item in response.observations)
        if dated and replay and evaluation_day != _day():
            replay = b""
        # Check after all potentially costly serialization, just before publication.
        self.cleanup()
        if self._entries.get(state.session_id) is not entry or entry.state is not state:
            raise SessionError("stale_context")
        now = self._clock()
        cancelled = task.cancelling() > cancellations
        if (cancelled or monotonic() >= end) and response.status != "cancelled":
            response = compose(req.language, "cancelled" if cancelled else "timeout",
                               error="cancelled" if cancelled else "turn_timeout", evidence=response.observations)
            evidence, replay, success = entry.evidence, b"", False
        recent = (*entry.recent, _Retry(key, fingerprint, now + limits.retry_ttl))[-limits.turns:]
        language = state.language if action in {"clear", "reset"} or not success else req.language
        # A language change or implicit repeat must refer to the immediately
        # preceding result, never to unrelated text behind a refusal.
        goal = response.goal if success and response.goal in GOALS and response.observations else None
        requested = response.goal if response.status == "image_required" else None
        if action == "retake" and success:
            requested = previous
        updated = replace(state, revision=state.revision + 1, activity=now, language=language,
                          goal=goal, pending=response.clarification, requested=requested)
        entry.evidence, entry.replay, entry.recent = evidence, replay, recent
        if action in {"clear", "reset"}:
            entry.visual_memory.clear()
        elif (
            response.status in {"completed", "partial", "no_result"}
            and req.query.strip()
            and response.response_text.strip()
        ):
            det_labels: list[str] = []
            ocr_snippet = ""
            for item in response.observations:
                obs = item.step.observation
                if isinstance(obs, DetectionObservation):
                    det_labels.extend(o.label for o in obs.data.objects)
                elif isinstance(obs, OCRObservation) and obs.data.text:
                    ocr_snippet = obs.data.text
            entry.visual_memory.record_turn(
                query=req.query,
                response_text=response.response_text,
                detected_objects=tuple(det_labels),
                ocr_text=ocr_snippet,
                focus_scope="hand_focus" if response.hand_regions else ("focus_region" if response.focus_region else "full_frame"),
                evidence_source=response.evidence_source or "vlm_description",
                frame_id=response.frame_id,
                captured_at=response.captured_at,
            )
        entry.expiry_day = evaluation_day if dated and replay else None
        entry.reused, entry.state = reused, updated
        return Reply(replace(updated), response, reused, False, (monotonic() - start) * 1000)
