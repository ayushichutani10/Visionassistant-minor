"""Opt-in, local-only agent routes. Authorization precedes all upload processing."""

import asyncio
import json
import re
from typing import Annotated

from fastapi import APIRouter, Header, Request, Response, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.routing import APIRoute
from fastapi.security import HTTPBearer
from starlette.requests import ClientDisconnect
from starlette._utils import get_route_path

from ..config import load_currency_settings, load_detection_settings, load_expiry_settings, load_ocr_settings
from ..language import LANGUAGE_CODES, message, normalize_ocr_languages, parse_accept_language
from ..schemas import DetectionResult
from ..services import detection, ocr
from ..services.continuous_vision import continuous_vision_manager
from ..services.image_quality import assess_image_quality
from ..services.image_validation import ImageValidationError, validate_and_load_image
from ..services.local_stt import MAX_STT_AUDIO_BYTES, stt_runtime_status, transcribe_audio_bytes
from ..services.preprocessing import preprocess_image
from ..services.vlm_provider import sanitize_vlm_text, vlm_runtime_status
from .api_models import Capabilities, Cleared, Created, PublicError, Result, TurnRequest, public_result
from .schemas import PlannerContext, SessionError
from .uploads import MIB, Problem, limited, read_turn

_AUTH = [Security(HTTPBearer(auto_error=False, scheme_name="AgentSession"))]
_REVISION = Annotated[int, Header(alias="X-Expected-Revision", ge=0, le=2**53 - 1)]
_ERRORS = {code: {"model": PublicError} for code in (400, 401, 403, 409, 413, 415, 422, 429, 500, 503, 504)}
_MESSAGES = {
    401: ("Start a new session.", "नया सत्र शुरू करें।", "புதிய அமர்வைத் தொடங்குங்கள்."),
    409: ("Check the session revision and request ID, then try again.",
          "सत्र का संस्करण और अनुरोध आईडी जाँचें।", "அமர்வு பதிப்பையும் கோரிக்கை எண்ணையும் சரிபார்க்கவும்."),
    429: ("The service is busy. Try again later.",
          "सेवा व्यस्त है। बाद में प्रयास करें।",
          "சேவை தற்போது பிஸியாக உள்ளது. பின்னர் முயலுங்கள்."),
    503: ("The assistant is currently unavailable.", "सहायक अभी उपलब्ध नहीं है।",
          "உதவியாளர் தற்போது கிடைக்கவில்லை."),
    504: ("Time ran out. Please try again.", "समय समाप्त हो गया। फिर से कोशिश करें।",
          "நேரம் முடிந்தது. மீண்டும் முயலுங்கள்."),
}
_ERROR_MESSAGE_KEYS = {
    "too_large": "too_large",
    "invalid_image": "invalid_image",
    "empty_image": "empty_image",
    "unsupported_image": "unsupported_image",
    "image_dimensions": "image_dimensions",
    "missing_image": "missing_image",
    "media_type": "media_type",
    "invalid_multipart": "invalid_upload",
    "duplicate_field": "invalid_request",
    "origin_denied": "origin_denied",
    "disconnected": "disconnected",
    "service_busy": "service_busy",
}
_SESSION_CODES = {"inaccessible": 401, "capacity": 429, "busy": 409, "request_conflict": 409,
                  "stale_revision": 409, "retry_unavailable": 409, "turn_timeout": 504,
                  "invalid_request": 422, "agent_disabled": 503}


def error(request, status, code):
    lang = getattr(request.state, "language", None) or parse_accept_language(request.headers.get("accept-language"))
    if code == "service_busy":
        detail = message(lang, "service_busy")
    elif status == 503 and code != "agent_disabled":
        detail = message(lang, "service_temporarily_unavailable")
    elif status in _MESSAGES:
        detail = _MESSAGES[status][("en", "hi", "ta").index(lang)]
    else:
        key = _ERROR_MESSAGE_KEYS.get(code, "service_error" if status >= 500 else "invalid_request")
        detail = message(lang, key)
    payload = PublicError(code=code, language=lang, message=detail,
                          revision=getattr(request.state, "revision", None) if status == 409 else None)
    return JSONResponse(payload.model_dump(), status,
                        headers={"WWW-Authenticate": "Bearer"} if status == 401 else None)


class AgentQueryGuard:
    """Reject query strings before the router can reflect them in slash redirects."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (scope["type"] == "http" and scope.get("query_string")
                and get_route_path(scope).startswith("/api/v1/agent/")):
            scope["query_string"] = b""
            result = error(Request(scope), 400, "invalid_request")
            result.headers["Cache-Control"] = "no-store"
            return await result(scope, receive, send)
        await self.app(scope, receive, send)


class AgentRoute(APIRoute):
    def get_route_handler(self):
        endpoint = super().get_route_handler()

        async def handle(request):
            runtime = request.app.state.agent
            admitted = False
            try:
                if any(len(request.headers.getlist(name)) > 1 for name in (
                        "authorization", "content-type", "content-length", "transfer-encoding",
                        "x-expected-revision", "origin", "host")):
                    raise Problem(400, "invalid_request")
                if "transfer-encoding" in request.headers and "content-length" in request.headers:
                    raise Problem(400, "invalid_request")
                revision = request.headers.get("x-expected-revision")
                if revision is not None:
                    if self.name not in {"clear_session", "delete_session"}:
                        raise Problem(400, "invalid_request")
                    if not re.fullmatch(r"[0-9]{1,16}", revision):
                        raise Problem(422, "invalid_request")
                origin = request.headers.get("origin")
                same_origin = f"{request.url.scheme}://{request.url.netloc}"
                if origin and origin != same_origin and origin not in request.app.state.settings.cors_origins:
                    raise Problem(403, "origin_denied")
                if self.name not in {"capabilities", "stt_status"}:
                    if runtime is None:
                        raise Problem(503, "agent_disabled")
                    # Retain the original store across shutdown or a new lifespan.
                    request.state.runtime = runtime
                    if self.name != "create_session":
                        match = re.fullmatch(r"Bearer ([A-Za-z0-9_-]{43})",
                                             request.headers.get("authorization", ""), re.I | re.ASCII)
                        if not match:
                            raise Problem(401, "inaccessible")
                        sid, owner = runtime.authenticate(match[1])
                        if request.path_params.get("session_id", sid) != sid:
                            raise Problem(401, "inaccessible")
                        request.state.sid, request.state.owner = sid, owner
                    if runtime.ingress >= 8:
                        raise Problem(429, "capacity")
                    runtime.ingress += 1
                    admitted = True
                    if self.name not in {
                        "analyze_image",
                        "analyze_image_stream",
                        "followup",
                        "companion_guidance",
                        "companion_observe",
                        "stt_transcribe",
                    }:
                        async with asyncio.timeout(5) as budget:
                            async for chunk in limited(request, 1024):
                                if chunk:
                                    raise Problem(422, "invalid_request")
                            if asyncio.get_running_loop().time() >= budget.when():
                                raise TimeoutError
                result = await endpoint(request)
            except Problem as exc:
                result = error(request, exc.status, exc.code)
            except SessionError as exc:
                code = str(exc)
                if code == "stale_context":
                    try:
                        current(request)
                        code = "stale_revision"
                    except SessionError:
                        code = "inaccessible"
                result = error(request, _SESSION_CODES.get(code, 500),
                               code if code in _SESSION_CODES else "service_error")
            except RequestValidationError:
                result = error(request, 422, "invalid_request")
            except ImageValidationError as exc:
                detail = str(exc).lower()
                if "dimension" in detail:
                    key = "image_dimensions"
                elif "empty" in detail:
                    key = "empty_image"
                else:
                    key = {413: "too_large", 415: "unsupported_image"}.get(exc.status_code, "invalid_image")
                result = error(request, exc.status_code, key)
            except TimeoutError:
                result = error(request, 504, "ingress_timeout")
            except ClientDisconnect:
                result = error(request, 400, "disconnected")
            except Exception:
                result = error(request, 500, "service_error")
            finally:
                if admitted:
                    runtime.ingress -= 1
            result.headers["Cache-Control"] = "no-store"
            return result

        return handle


router = APIRouter(prefix="/api/v1/agent", tags=["Agent"], route_class=AgentRoute, responses=_ERRORS)
companion_router = APIRouter(prefix="/api/v1/companion", tags=["Companion"], route_class=AgentRoute, responses=_ERRORS)


@router.get("/capabilities")
async def capabilities(request: Request) -> Capabilities:
    available = []
    weights = configured = False
    try:
        available = [lang for lang, code in LANGUAGE_CODES.items()
                     if (load_ocr_settings().model_dir / f"{code}.traineddata").is_file()]
    except (ValueError, OSError, KeyError):
        pass
    try:
        path = load_detection_settings().model_path
        weights = path.suffix.lower() == ".pt" and path.is_file()
    except (ValueError, OSError, KeyError):
        pass
    try:
        load_expiry_settings()
        configured = True
    except (ValueError, OSError, KeyError):
        pass
    currency_ready = False
    try:
        c_settings = load_currency_settings()
        currency_ready = bool(c_settings.enabled and c_settings.model_path.is_file())
    except (ValueError, OSError, KeyError):
        pass
    vlm = vlm_runtime_status()
    return Capabilities(enabled=request.app.state.agent is not None, languages=["en", "hi", "ta"],
                        ocr_languages_available=available, detection_weights_available=weights,
                        ocr_reader_loaded=ocr.is_loaded(),
                        detector_loaded=detection.is_loaded(),
                        detector_warmed=detection.is_warmed(),
                        expiry_configured=configured,
                        vlm_enabled=bool(vlm["enabled"]),
                        vlm_model=vlm["model"],
                        currency=currency_ready,
                        max_upload_bytes=min(10*MIB, request.app.state.settings.max_upload_bytes))


@companion_router.get("/stt/status")
async def stt_status() -> dict:
    """Honest local offline Speech-to-Text availability status (Phase L28 & A8)."""
    return stt_runtime_status()


@companion_router.post("/stt/transcribe", dependencies=_AUTH)
async def stt_transcribe(request: Request) -> JSONResponse:
    """Bounded local offline WAV/PCM transcription with silence & noise validation (Phase A8)."""
    lang = parse_accept_language(request.headers.get("accept-language"))
    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    raw_audio = bytearray()
    async with asyncio.timeout(10):
        async for chunk in limited(request, MAX_STT_AUDIO_BYTES):
            raw_audio.extend(chunk)
    if content_type not in {"audio/wav", "audio/x-wav", "audio/wave", "application/octet-stream"}:
        return JSONResponse(
            {
                "status": "error",
                "code": "unsupported_audio",
                "language": lang,
                "message": "Send a 16-bit PCM WAV clip (audio/wav, <= 5 MB, <= 30 s).",
            },
            status_code=415,
        )
    try:
        res = await asyncio.to_thread(transcribe_audio_bytes, bytes(raw_audio), language=lang)
    except ValueError as exc:
        return JSONResponse(
            {"status": "error", "code": "invalid_audio", "language": lang, "message": str(exc)},
            status_code=422,
        )
    except RuntimeError as exc:
        return JSONResponse(
            {
                "status": "unavailable",
                "code": "local_stt_unavailable",
                "language": lang,
                "message": str(exc),
                "fallback": "browser_web_speech",
            },
            status_code=503,
        )
    return JSONResponse(
        {
            "status": "completed",
            "transcript": res.transcript,
            "language": res.language,
            "confidence": res.confidence,
            "is_silence": res.is_silence,
            "noise_level": res.noise_level,
            "duration_seconds": res.duration_seconds,
            "provider": res.provider,
            "is_offline": res.is_offline,
            "warnings": list(res.warnings),
        },
        status_code=200,
    )


@companion_router.post("/guidance", dependencies=_AUTH)
async def companion_guidance(request: Request) -> dict:
    """Fast structured camera positioning & capture-readiness guidance for Vedant (Phase A6)."""
    lang = parse_accept_language(request.headers.get("accept-language"))
    mirrored = request.headers.get("x-camera-mirrored", "").strip().lower() in {"true", "1", "yes"}
    task = request.headers.get("x-guidance-task", "general").strip().lower()
    if task not in {"general", "ocr", "object"}:
        task = "general"
    include_objects = request.headers.get("x-include-objects", "").strip().lower() in {"true", "1", "yes"}

    maximum = min(10 * MIB, request.app.state.settings.max_upload_bytes)
    raw = bytearray()
    async with asyncio.timeout(10):
        async for chunk in limited(request, maximum):
            raw.extend(chunk)
    if not raw:
        raise Problem(422, "empty_image")

    def _run() -> dict:
        from io import BytesIO
        stream = BytesIO(bytes(raw))
        _, loaded = validate_and_load_image(stream, maximum)
        prep = None
        try:
            dets = []
            if include_objects:
                prep = preprocess_image(stream, request.app.state.settings.preprocessing, decoded=loaded)
                loaded = None
                svc = detection.analyze(prep)
                if svc.status == "ok" and isinstance(svc.result, dict):
                    dets = DetectionResult.model_validate(svc.result).objects
                img_for_q = prep.original
            else:
                img_for_q = loaded
            report = assess_image_quality(img_for_q, dets, mirrored=mirrored)
            return {
                "status": "completed",
                "language": lang,
                "task": task,
                "mirrored": mirrored,
                "guidance": report.to_structured_guidance(lang, task=task),
            }
        finally:
            if loaded is not None:
                try:
                    loaded.close()
                except Exception:
                    pass
            if prep is not None:
                try:
                    prep.original.close()
                except Exception:
                    pass

    return await asyncio.to_thread(_run)


@companion_router.post("/observe", dependencies=_AUTH)
async def companion_observe(request: Request) -> dict:
    """Continuous visual observation with dHash deduplication, conservative tracking, and opt-in proactive events (Phases A11 & A12).

    Never invokes the local VLM on passive camera frames.
    """
    lang = parse_accept_language(request.headers.get("accept-language"))
    mirrored = request.headers.get("x-camera-mirrored", "").strip().lower() in {"true", "1", "yes"}
    proactive_enabled = request.headers.get("x-proactive-enabled", "").strip().lower() in {"true", "1", "yes"}
    watch_object = request.headers.get("x-watch-object", "").strip()[:40] or None
    ts_raw = request.headers.get("x-frame-timestamp-ms", "").strip()
    client_ts_ms = int(ts_raw) if ts_raw.isdigit() else None
    seq_raw = request.headers.get("x-request-sequence", "").strip()
    request_seq = int(seq_raw) if seq_raw.isdigit() else None

    maximum = min(10 * MIB, request.app.state.settings.max_upload_bytes)
    raw = bytearray()
    async with asyncio.timeout(10):
        async for chunk in limited(request, maximum):
            raw.extend(chunk)
    if not raw:
        raise Problem(422, "empty_image")

    sid = request.state.sid

    def _run() -> dict:
        from io import BytesIO
        stream = BytesIO(bytes(raw))
        _, loaded = validate_and_load_image(stream, maximum)
        prep = None
        try:
            stale, dup, _, next_ms = continuous_vision_manager.check_frame_admission(
                sid, loaded, client_timestamp_ms=client_ts_ms, request_seq=request_seq
            )
            if stale:
                return {
                    "status": "completed",
                    "stale_rejected": True,
                    "skipped_duplicate": False,
                    "recommended_next_ms": next_ms,
                    "proactive_notifications": [],
                }
            if dup:
                return {
                    "status": "completed",
                    "stale_rejected": False,
                    "skipped_duplicate": True,
                    "recommended_next_ms": next_ms,
                    "proactive_notifications": [],
                }
            prep = preprocess_image(stream, request.app.state.settings.preprocessing, decoded=loaded)
            loaded = None
            svc = detection.analyze(prep)
            if svc.status == "ok" and isinstance(svc.result, dict):
                det_res = DetectionResult.model_validate(svc.result)
                objects = det_res.objects
                img_size = det_res.image_size
            else:
                from ..schemas import ImageDimensions
                objects = []
                img_size = ImageDimensions(width=prep.original.width, height=prep.original.height)
            payload = continuous_vision_manager.update_after_detection(
                sid,
                prep.original,
                objects,
                img_size,
                language=lang,
                mirrored=mirrored,
                proactive_enabled=proactive_enabled,
                watch_object=watch_object,
            )
            return {"status": "completed", "language": lang, **payload}
        finally:
            if loaded is not None:
                try:
                    loaded.close()
                except Exception:
                    pass
            if prep is not None:
                try:
                    prep.original.close()
                except Exception:
                    pass

    return await asyncio.to_thread(_run)


@router.post("/sessions", status_code=201)
async def create_session(request: Request) -> Created:
    return request.state.runtime.create()


def current(request):
    store = request.state.runtime.sessions
    state = store.get(request.state.owner, request.state.sid)
    request.state.revision = state.revision
    return store


@router.post("/sessions/{session_id}/clear", dependencies=_AUTH)
async def clear_session(request: Request, session_id: str, revision: _REVISION) -> Cleared:
    state = current(request).clear(request.state.owner, session_id, revision)
    continuous_vision_manager.clear_session(session_id)
    return Cleared(session_id=session_id, revision=state.revision)


@router.delete("/sessions/{session_id}", dependencies=_AUTH, status_code=204)
async def delete_session(request: Request, session_id: str, revision: _REVISION) -> Response:
    current(request).delete(request.state.owner, session_id, revision)
    continuous_vision_manager.clear_session(session_id)
    return Response(status_code=204)


def schema(upload):
    body = TurnRequest.model_json_schema()
    media = "application/json"
    if upload:
        media = "multipart/form-data"
        body["properties"]["image"] = {"type": "string", "format": "binary"}
        body["required"].append("image")
    return {"requestBody": {"required": True, "content": {media: {"schema": body}}}}


async def watch_disconnect(request, task):
    # Start only after consuming the request. Never race the body parser.
    while True:
        if (await request.receive())["type"] == "http.disconnect":
            task.cancel()
            return


async def turn(request, response, upload):
    runtime = request.state.runtime
    sid = request.state.sid
    if sid in runtime.active:
        raise Problem(409, "busy")
    runtime.active.add(sid)
    watcher = source = image = None
    try:
        async with asyncio.timeout(20) as budget:
            data, source = await read_turn(request, upload)
            if asyncio.get_running_loop().time() >= budget.when():
                raise TimeoutError
        request.state.language = data.language
        store = current(request)
        try:
            profile = normalize_ocr_languages(data.ocr_languages) if data.ocr_languages is not None else None
            mirrored = request.headers.get("x-camera-mirrored", "").strip().lower() in {"true", "1", "yes"}
            context = PlannerContext(
                query=data.query,
                language=data.language,
                mode=data.mode,
                ocr_languages=profile,
                mirrored=mirrored,
            )
        except ValueError:
            raise Problem(422, "invalid_request") from None
        watcher = asyncio.create_task(watch_disconnect(request, asyncio.current_task()))
        if source is not None:
            owned, source = source, None
            image = await runtime.prepare(owned, request.app.state.settings)
            current(request)
        reply = await store.turn(request.state.owner, sid, data.expected_revision,
                                 data.request_id, context, image)
        response.status_code = {"unavailable": 503, "error": 500, "timeout": 504}.get(reply.response.status, 200)
        return public_result(reply, data.request_id)
    finally:
        runtime.active.discard(sid)
        if watcher:
            watcher.cancel()
        if source:
            source.close()
        if image is not None and image.claim():
            image.close()


_TURN_ERRORS = {code: {"model": Result | PublicError} for code in (500, 503, 504)}


@router.post("/analyze", dependencies=_AUTH, openapi_extra=schema(True), responses=_TURN_ERRORS)
async def analyze_image(request: Request, response: Response) -> Result:
    return await turn(request, response, True)


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")
_NO_STREAM_GOALS = {"check_expiry", "read_text_and_check_expiry", "recognize_currency", "unsupported_request"}


@companion_router.post("/analyze/stream", dependencies=_AUTH, openapi_extra=schema(True), responses=_TURN_ERRORS)
async def analyze_image_stream(request: Request, response: Response) -> StreamingResponse:
    """Bounded SSE sentence-streaming endpoint (Phase L29 + iOS/Proxy Keepalive Repair).

    Validates upload and session synchronously before opening the SSE stream (preserving standard
    HTTP error codes), then immediately opens `text/event-stream`, emits `event: status` and
    periodic keepalive comments during inference so reverse proxies never stall, streams
    validated non-medical/non-expiry sentences, and always emits a terminal `event: final` or
    `event: error`.
    """
    runtime = request.state.runtime
    sid = request.state.sid
    owner = request.state.owner
    if sid in runtime.active:
        raise Problem(409, "busy")
    runtime.active.add(sid)
    source = image = None
    try:
        async with asyncio.timeout(20) as budget:
            data, source = await read_turn(request, True)
            if asyncio.get_running_loop().time() >= budget.when():
                raise TimeoutError
        request.state.language = data.language
        store = current(request)
        try:
            profile = normalize_ocr_languages(data.ocr_languages) if data.ocr_languages is not None else None
            mirrored = request.headers.get("x-camera-mirrored", "").strip().lower() in {"true", "1", "yes"}
            context = PlannerContext(
                query=data.query,
                language=data.language,
                mode=data.mode,
                ocr_languages=profile,
                mirrored=mirrored,
            )
        except ValueError:
            raise Problem(422, "invalid_request") from None
        if source is not None:
            owned, source = source, None
            image = await runtime.prepare(owned, request.app.state.settings)
            current(request)
    except BaseException:
        runtime.active.discard(sid)
        if source:
            source.close()
        if image is not None and image.claim():
            image.close()
        raise

    async def event_stream():
        watcher = None
        turn_task = None
        try:
            yield f"event: status\ndata: {json.dumps({'stage': 'analyzing', 'message': 'Analyzing captured frame.'})}\n\n"
            turn_task = asyncio.create_task(
                store.turn(owner, sid, data.expected_revision, data.request_id, context, image)
            )
            watcher = asyncio.create_task(watch_disconnect(request, turn_task))
            while not turn_task.done():
                done, _ = await asyncio.wait({turn_task}, timeout=2.5)
                if not done:
                    yield ": keepalive\n\n"

            reply = await turn_task
            result = public_result(reply, data.request_id)
            payload = result.model_dump()
            allow_sentences = (
                result.status in {"completed", "partial"}
                and (getattr(result, "query_category", None) not in _NO_STREAM_GOALS)
                and not any(obs.tool == "check_expiry" for obs in result.observations)
                and bool(result.response_text.strip())
            )
            yield f"event: status\ndata: {json.dumps({'stage': 'ready', 'model_used': result.model_used})}\n\n"
            if allow_sentences:
                sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(result.response_text.strip()) if s.strip()]
                for idx, sentence in enumerate(sentences):
                    safe = sanitize_vlm_text(sentence, language=result.language)
                    if safe:
                        yield (
                            f"event: sentence\ndata: "
                            f"{json.dumps({'index': idx, 'text': safe, 'language': result.language}, ensure_ascii=False)}\n\n"
                        )
            yield f"event: final\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        except asyncio.CancelledError:
            if turn_task and not turn_task.done():
                turn_task.cancel()
            raise
        except SessionError as exc:
            code = str(exc)
            lang = getattr(request.state, "language", None) or "en"
            err_payload = {
                "status": "error",
                "code": code,
                "language": lang,
                "message": message(lang, "service_error"),
            }
            yield f"event: error\ndata: {json.dumps(err_payload, ensure_ascii=False)}\n\n"
        except Exception:
            lang = getattr(request.state, "language", None) or "en"
            err_payload = {
                "status": "error",
                "code": "service_error",
                "language": lang,
                "message": message(lang, "service_error"),
            }
            yield f"event: error\ndata: {json.dumps(err_payload, ensure_ascii=False)}\n\n"
        finally:
            if turn_task and not turn_task.done():
                turn_task.cancel()
            if watcher:
                watcher.cancel()
            runtime.active.discard(sid)
            if image is not None and image.claim():
                image.close()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@router.post("/followup", dependencies=_AUTH, openapi_extra=schema(False), responses=_TURN_ERRORS)
async def followup(request: Request, response: Response) -> Result:
    return await turn(request, response, False)
