from typing import Annotated

from fastapi import APIRouter, File, Form, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from starlette.exceptions import HTTPException
from starlette.types import Message

from .language import (
    Language, inferred_language, message, normalize_language, normalize_ocr_languages, parse_accept_language,
)
from .schemas import (
    AnalysisMode, AnalyzeError, AnalyzeResponse, Clarification, ImageDimensions, ImageMetadata,
    LanguageMetadata, QueryGuidanceResponse,
)
from .services.admission import NATIVE_ADMISSION, NativeResource
from .services.image_validation import ImageValidationError, validate_and_load_image
from .services import ocr
from .services.localized_responses import localize_quality, localize_service
from .services.preprocessing import preprocess_image
from .services.query_intents import plan_route
from .services.router import clarify_route, execute_route, service_enabled

MULTIPART_OVERHEAD_BYTES = 2 * 1024 * 1024 + 16 * 1024
_NATIVE_SERVICE_RESOURCE: dict[str, NativeResource] = {
    "ocr": "ocr",
    "expiry": "ocr",
    "detection": "detection",
}
_ERROR_KEYS = {
    "image: Field required": "missing_image",
    "Image is empty": "empty_image",
    "Image content is invalid or corrupted": "invalid_image",
    "Supported image formats are JPEG, PNG, and WEBP": "unsupported_image",
    "Request exceeds the multipart body size limit": "too_large",
    "invalid_language": "invalid_language",
    "invalid_ocr_languages": "invalid_ocr_languages",
    "unsupported_ocr_selection": "unsupported_ocr_selection",
    "service_busy": "service_busy",
}
_LOCALIZED_ENGLISH_ERRORS = {
    "invalid_language", "invalid_ocr_languages", "unsupported_ocr_selection", "service_busy",
    "Image is empty", "Image content is invalid or corrupted",
    "Supported image formats are JPEG, PNG, and WEBP",
}


def _error_detail(detail: str, status: int, language: Language) -> str:
    if language == "en" and detail not in _LOCALIZED_ENGLISH_ERRORS and not detail.startswith("Image dimensions"):
        return detail
    key = _ERROR_KEYS.get(detail)
    if key is None:
        if status == 413:
            key = "too_large"
        elif detail.startswith("Image dimensions"):
            key = "image_dimensions"
        else:
            key = "invalid_request"
    return message(language, key)


class AnalyzeRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def handle(request: Request):
            max_body_bytes = request.app.state.settings.max_upload_bytes + MULTIPART_OVERHEAD_BYTES
            received_bytes = 0

            async def receive() -> Message:
                nonlocal received_bytes
                message = await request.receive()
                if message["type"] == "http.request":
                    received_bytes += len(message.get("body", b""))
                    if received_bytes > max_body_bytes:
                        raise HTTPException(413, "Request exceeds the multipart body size limit")
                return message

            forwarded = Request(request.scope, receive=receive)
            try:
                return await handler(forwarded)
            except RequestValidationError as exc:
                detail = "; ".join(
                    f"{error['loc'][-1]}: {error['msg']}" for error in exc.errors()
                )
                form = exc.body
                requested = form.get("language") if hasattr(form, "get") else None
                fallback = parse_accept_language(request.headers.get("accept-language"))
                try:
                    language = normalize_language(requested) if isinstance(requested, str) else fallback
                except ValueError:
                    language = fallback
                return JSONResponse(
                    AnalyzeError(detail=_error_detail(detail, 422, language)).model_dump(), status_code=422
                )
            except (HTTPException, ImageValidationError) as exc:
                detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
                fallback = parse_accept_language(request.headers.get("accept-language"))
                language = getattr(forwarded.state, "response_language", fallback)
                return JSONResponse(
                    AnalyzeError(detail=_error_detail(str(detail), exc.status_code, language)).model_dump(),
                    status_code=exc.status_code,
                )

        return handle


router = APIRouter(prefix="/api/v1", route_class=AnalyzeRoute)
ROUTING_STATUS_CODES = {"ok": 200, "clarification_required": 200, "not_implemented": 501, "error": 500}


@router.post(
    "/analyze",
    form_limits={"max_files": 1, "max_fields": 4},
    responses={
        **{code: {"model": AnalyzeError} for code in (400, 413, 415, 422, 503)},
        500: {"model": AnalyzeResponse, "description": "Recognition service failed"},
        501: {"model": AnalyzeResponse, "description": "Recognition service is not implemented"},
    },
)
def analyze(
    request: Request,
    response: Response,
    image: Annotated[UploadFile | None, File()] = None,
    mode: Annotated[AnalysisMode, Form()] = "auto",
    query: Annotated[str | None, Form(description="Optional user query for recognition")] = None,
    language: Annotated[str | None, Form(description="Preferred response language")] = None,
    ocr_languages: Annotated[str | None, Form(description="Comma-separated document OCR languages")] = None,
) -> AnalyzeResponse | QueryGuidanceResponse:
    routing = plan_route(mode, query, rule_version="a22")
    inferred = inferred_language(routing.language)
    header_lang = parse_accept_language(request.headers.get("accept-language"))
    request.state.response_language = inferred if routing.language in {"hi", "hinglish", "ta", "tanglish"} else header_lang
    try:
        requested = normalize_language(language) if language is not None else None
    except ValueError as exc:
        raise HTTPException(422, "invalid_language") from exc
    response_language = requested or request.state.response_language
    request.state.response_language = response_language
    try:
        ocr_profile = normalize_ocr_languages(ocr_languages) if ocr_languages is not None else None
    except ValueError as exc:
        raise HTTPException(422, "invalid_ocr_languages") from exc
    if ocr_profile and routing.selected_service not in {"ocr", "expiry"}:
        raise HTTPException(422, "unsupported_ocr_selection")
    if ocr_profile is None and routing.preferred_ocr_language:
        ocr_profile = (routing.preferred_ocr_language,)
    metadata = LanguageMetadata(requested=requested, detected_query=routing.language, response=response_language)
    if image is None:
        if routing.intent in {"help", "unsupported"}:
            clarification = clarify_route(routing, response_language)
            return QueryGuidanceResponse(
                message=clarification.spoken_response, spoken_response=clarification.spoken_response,
                clarification=clarification, routing=routing, language=metadata,
            )
        raise HTTPException(422, "image: Field required")
    settings = request.app.state.settings
    info, decoded = validate_and_load_image(image.file, settings.max_upload_bytes)
    try:
        processed = preprocess_image(image.file, settings.preprocessing, decoded=decoded)
    except BaseException:
        decoded.close()
        raise
    resource = (
        _NATIVE_SERVICE_RESOURCE.get(routing.selected_service)
        if routing.selected_service and service_enabled(routing.selected_service)
        else None
    )
    permit = None
    try:
        if resource is not None:
            permit = NATIVE_ADMISSION.acquire_bounded(resource, source="legacy")
            if permit is None:
                raise HTTPException(503, "service_busy")
        try:
            outcome = execute_route(
                routing, processed, query, source=image.file, language=response_language, ocr_languages=ocr_profile
            )
        finally:
            if permit is not None:
                permit.release()
        processed_width, processed_height = processed.resized.width, processed.resized.height
        quality = localize_quality(processed.quality, response_language)
    finally:
        processed.original.close()
        if processed.resized is not processed.original:
            processed.resized.close()
    clarification = isinstance(outcome, Clarification)
    if not clarification and outcome.status == "error" and any(w.code == "service_busy" for w in outcome.warnings):
        raise HTTPException(503, "service_busy")
    response.status_code = ROUTING_STATUS_CODES[outcome.status]
    if not clarification:
        outcome = localize_service(outcome, quality, response_language)
        if routing.selected_service in {"ocr", "expiry"} and outcome.status == "ok":
            metadata.ocr_languages = ocr_profile or ocr.load_ocr_settings().languages
        routing.availability = {
            "ok": "enabled", "not_implemented": "disabled", "error": "unavailable",
        }[outcome.status]
    return AnalyzeResponse(
        status=outcome.status,
        mode=mode,
        image=ImageMetadata(format=info.format, width=info.width, height=info.height),
        processed_size=ImageDimensions(width=processed_width, height=processed_height),
        quality=quality,
        message=(
            "Image validated. Recognition is not implemented."
            if outcome.status == "not_implemented" and response_language == "en"
            else outcome.spoken_response
        ),
        spoken_response=outcome.spoken_response,
        service_result=None if clarification else outcome,
        clarification=outcome if clarification else None,
        routing=routing,
        language=metadata,
    )
