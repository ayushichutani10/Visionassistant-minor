from typing import Annotated

from fastapi import APIRouter, File, Form, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from starlette.exceptions import HTTPException
from starlette.types import Message

from .schemas import (
    AnalysisMode, AnalyzeError, AnalyzeResponse, Clarification, ImageDimensions, ImageMetadata,
    QueryGuidanceResponse,
)
from .services.image_validation import ImageValidationError, validate_image
from .services.preprocessing import preprocess_image
from .services.query_intents import plan_route
from .services.router import clarify_route, execute_route

MULTIPART_OVERHEAD_BYTES = 2 * 1024 * 1024 + 16 * 1024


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

            try:
                return await handler(Request(request.scope, receive=receive))
            except RequestValidationError as exc:
                detail = "; ".join(
                    f"{error['loc'][-1]}: {error['msg']}" for error in exc.errors()
                )
                return JSONResponse(AnalyzeError(detail=detail).model_dump(), status_code=422)
            except (HTTPException, ImageValidationError) as exc:
                detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
                return JSONResponse(
                    AnalyzeError(detail=str(detail)).model_dump(), status_code=exc.status_code
                )

        return handle


router = APIRouter(prefix="/api/v1", route_class=AnalyzeRoute)
ROUTING_STATUS_CODES = {"ok": 200, "clarification_required": 200, "not_implemented": 501, "error": 500}


@router.post(
    "/analyze",
    form_limits={"max_files": 1, "max_fields": 2},
    responses={
        **{code: {"model": AnalyzeError} for code in (400, 413, 415, 422)},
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
) -> AnalyzeResponse | QueryGuidanceResponse:
    routing = plan_route(mode, query)
    if image is None:
        if routing.intent in {"help", "unsupported"}:
            clarification = clarify_route(routing)
            return QueryGuidanceResponse(
                message=clarification.spoken_response, spoken_response=clarification.spoken_response,
                clarification=clarification, routing=routing,
            )
        raise HTTPException(422, "image: Field required")
    settings = request.app.state.settings
    info = validate_image(image.file, settings.max_upload_bytes)
    processed = preprocess_image(image.file, settings.preprocessing)
    outcome = execute_route(routing, processed, query, source=image.file)
    response.status_code = ROUTING_STATUS_CODES[outcome.status]
    clarification = isinstance(outcome, Clarification)
    if not clarification:
        routing.availability = {
            "ok": "enabled", "not_implemented": "disabled", "error": "unavailable",
        }[outcome.status]
    return AnalyzeResponse(
        status=outcome.status,
        mode=mode,
        image=ImageMetadata(format=info.format, width=info.width, height=info.height),
        processed_size=ImageDimensions(width=processed.resized.width, height=processed.resized.height),
        quality=processed.quality,
        message=(
            "Image validated. Recognition is not implemented."
            if outcome.status == "not_implemented"
            else outcome.spoken_response
        ),
        spoken_response=outcome.spoken_response,
        service_result=None if clarification else outcome,
        clarification=outcome if clarification else None,
        routing=routing,
    )
