"""Transport allowlists. Never serialize the internal session or execution graph."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, field_validator

from ..language import Language, normalize_language
from ..schemas import AnalysisMode, BoundingBox, ExpiryStatus, ImageDimensions
from .execution_models import CurrencyObservation, DetectionObservation, ExpiryObservation, OCRObservation
from .responses import Recapture, Segment, Status
from .schemas import ClarificationCode, StrictModel

SessionID = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{43}$")]
Revision = Annotated[int, Field(ge=0, le=2**53 - 1)]


class TurnRequest(StrictModel):
    session_id: SessionID
    request_id: str = Field(json_schema_extra={"format": "uuid"}, min_length=36, max_length=36)
    expected_revision: Revision
    query: str = Field(min_length=1, max_length=2000, repr=False)
    mode: AnalysisMode = "auto"
    language: Language | None = None
    ocr_languages: str | None = Field(default=None, max_length=17,
                                       description="Comma-separated document languages, e.g. en,hi")

    @field_validator("request_id")
    @classmethod
    def canonical(cls, value):
        if str(UUID(value)) != value:
            raise ValueError("Expected canonical UUID")
        return value

    @field_validator("query")
    @classmethod
    def valid_query(cls, value):
        if not value.strip() or "\0" in value:
            raise ValueError("Empty or invalid query")
        return value

    @field_validator("language", mode="before")
    @classmethod
    def language_code(cls, value):
        return normalize_language(value) if isinstance(value, str) else value


class Created(StrictModel):
    session_id: SessionID
    token: str = Field(repr=False)
    revision: int
    idle_seconds: int
    lifetime_seconds: int
    evidence_seconds: int
    retry_seconds: int


class Cleared(StrictModel):
    session_id: SessionID
    revision: int
    status: Literal["cleared"] = "cleared"


class Capabilities(StrictModel):
    enabled: bool
    languages: list[Language]
    ocr_languages_available: list[Language]
    detection_weights_available: bool
    ocr_reader_loaded: bool
    detector_loaded: bool
    detector_warmed: bool = False
    expiry_configured: bool
    vlm_enabled: bool = False
    vlm_model: str | None = None
    currency: bool = False
    cloud_planning: Literal[False] = False
    max_upload_bytes: int


class PublicError(StrictModel):
    status: Literal["error"] = "error"
    code: str
    message: str
    language: Language
    revision: int | None = None


class ObjectInfo(StrictModel):
    label: str
    position: Literal["left", "center", "right"]
    confidence: float
    bounding_box: BoundingBox | None = None


class Observation(StrictModel):
    tool: Literal["read_text", "detect_objects", "check_expiry", "recognize_currency"]
    assessment: Literal["observed", "uncertain", "empty", "failed", "skipped"]
    confidence: float | None = None
    text: str | None = Field(default=None, repr=False)
    objects: list[ObjectInfo] | None = None
    date: str | None = None
    precision: Literal["day", "month"] | None = None
    date_status: ExpiryStatus | None = None
    denomination: int | None = None
    recognition_status: Literal["recognized", "rejected"] | None = None
    rejection_reason: Literal["background", "low_confidence", "ambiguous"] | None = None


class Result(StrictModel):
    schema_version: Literal["1"] = "1"
    request_id: str
    session_id: SessionID
    revision: int
    image_revision: int
    status: Status
    language: Language
    response_text: str = Field(repr=False)
    speech_segments: list[Segment] = Field(repr=False)
    observations: list[Observation] = Field(repr=False)
    warnings: list[str]
    clarification: ClarificationCode | None
    recapture: Recapture | Literal["new_image"] | None
    earlier_photo: bool
    replayed: bool
    processing_time_ms: float
    image_size: ImageDimensions | None = None
    focus_region: BoundingBox | None = None
    hand_regions: list[BoundingBox] = Field(default_factory=list)
    model_used: str | None = None
    query_category: str | None = None
    frame_id: str | None = None
    captured_at: str | None = None
    evidence_source: str | None = None
    camera_guidance: str | None = None


def public_result(reply, request_id):
    response = reply.response
    observations = []
    for item in response.observations:
        source = item.step.observation
        fields = {}
        if isinstance(source, OCRObservation):
            # An interrupted graph can retain OCR evidence without a final goal.
            if response.goal in {"read_text", "read_text_and_check_expiry", "read_text_and_describe_scene"}:
                fields["text"] = source.data.text
        elif isinstance(source, DetectionObservation):
            fields["objects"] = [
                ObjectInfo(
                    label=obj.label,
                    position=obj.position,
                    confidence=obj.confidence,
                    bounding_box=obj.bounding_box,
                )
                for obj in source.data.objects
            ]
        elif isinstance(source, ExpiryObservation):
            fields.update(date=source.data.normalized_date, precision=source.data.precision,
                          date_status=source.data.status)
        elif isinstance(source, CurrencyObservation):
            fields.update(
                denomination=source.data.denomination,
                recognition_status=source.data.recognition_status,
                rejection_reason=source.data.rejection_reason,
            )
        observations.append(Observation(tool=item.step.tool, assessment=item.assessment,
                                        confidence=source.confidence if source else None, **fields))
    return Result(request_id=request_id, session_id=reply.session.session_id, revision=reply.session.revision,
                  image_revision=reply.session.image_revision, status=response.status, language=response.language,
                  response_text=response.response_text, speech_segments=list(response.speech_segments),
                  observations=observations, warnings=list(response.warnings), clarification=response.clarification,
                  recapture="new_image" if response.status == "image_required" else response.recapture,
                  earlier_photo=reply.reused, replayed=reply.replayed, processing_time_ms=reply.elapsed_ms,
                  image_size=response.image_size, focus_region=response.focus_region,
                  hand_regions=list(response.hand_regions), model_used=response.model_used,
                  query_category=response.query_category,
                  frame_id=response.frame_id, captured_at=response.captured_at,
                  evidence_source=response.evidence_source, camera_guidance=response.camera_guidance)
