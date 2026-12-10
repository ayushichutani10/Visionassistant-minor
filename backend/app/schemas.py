from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, JsonValue, model_validator

from .language import Language

AnalysisMode = Literal["auto", "ocr", "currency", "expiry", "object"]
ImageFormat = Literal["JPEG", "PNG", "WEBP"]
ServiceName = Literal["ocr", "currency", "expiry", "detection"]
QueryIntent = Literal["object_detection", "scene_description", "text_recognition",
                      "currency_recognition", "expiry_recognition", "help", "unsupported", "ambiguous"]
QueryLanguage = Literal["en", "hi", "ta", "hinglish", "tanglish", "mixed", "unsupported", "unknown"]


class RoutingMetadata(BaseModel):
    intent: QueryIntent
    selected_service: ServiceName | None = None
    language: QueryLanguage
    reason: Literal["explicit_mode", "matched_intent", "help", "missing_query", "unclear_query",
                    "conflicting_intents", "negated_request", "unsupported_request", "unsupported_language",
                    "unsupported_ocr_language"]
    ambiguous: bool = False
    availability: Literal["not_applicable", "enabled", "disabled", "unavailable"] = "not_applicable"
    preferred_ocr_language: Language | None = Field(default=None, exclude=True)


class LanguageMetadata(BaseModel):
    requested: Language | None = None
    detected_query: QueryLanguage
    response: Language
    ocr_languages: tuple[Language, ...] | None = None


class ServiceWarning(BaseModel):
    code: str
    message: str


class QualityWarning(ServiceWarning):
    code: Literal["blurry", "too_dark", "too_bright"]


class ImageQuality(BaseModel):
    laplacian_variance: float
    mean_brightness: float
    warnings: list[QualityWarning]


class ImageDimensions(BaseModel):
    width: int
    height: int


class ImageMetadata(ImageDimensions):
    format: ImageFormat


class BoundingBox(BaseModel):
    x_min: float
    y_min: float
    x_max: float
    y_max: float


class DetectedObject(BaseModel):
    label: str
    confidence: Annotated[float, Field(ge=0, le=1)]
    bounding_box: BoundingBox
    position: Literal["left", "center", "right"]


class DetectionResult(BaseModel):
    image_size: ImageDimensions
    count: int
    objects: list[DetectedObject]


class TextRegion(BaseModel):
    text: str
    confidence: Annotated[float, Field(ge=0, le=1)]
    bounding_box: BoundingBox


class OCRResult(BaseModel):
    text: str
    regions: list[TextRegion]
    image_size: ImageDimensions
    languages: tuple[str, ...]


DateClassification = Literal["expiry", "manufacturing", "best_before", "use_by", "packaging", "unclassified"]
DatePrecision = Literal["day", "month"]
ExpiryStatus = Literal["expired", "not_expired", "expires_today", "expiring_soon", "unknown", "ambiguous", "not_found"]


class DateCandidate(BaseModel):
    text: str
    classification: DateClassification
    normalized_date: str | None = None
    precision: DatePrecision | None = None
    ocr_confidence: Annotated[float, Field(ge=0, le=1)]
    issue: str | None = None
    possible_dates: list[str] = Field(default_factory=list)
    calculation_assumption: str | None = None


class ExpiryResult(BaseModel):
    recognized_text: str
    candidates: list[DateCandidate]
    classification: DateClassification | None = None
    normalized_date: str | None = None
    precision: DatePrecision | None = None
    status: ExpiryStatus
    days_remaining: int | None = None
    reason: str | None = None
    calculation_assumption: str | None = None


class CurrencyResult(BaseModel):
    denomination: Literal[10, 20, 50, 100, 200, 500, 2000] | None
    currency: Literal["INR"] = "INR"
    recognition_status: Literal["recognized", "rejected"]
    rejection_reason: Literal["background", "low_confidence", "ambiguous"] | None
    inference_duration_ms: Annotated[float, Field(ge=0, allow_inf_nan=False)]


class AnalyzeError(BaseModel):
    status: Literal["error"] = "error"
    detail: str


class ServiceResult(BaseModel):
    service_name: ServiceName
    status: Literal["ok", "not_implemented", "error"]
    result: JsonValue = None
    confidence: Annotated[float, Field(ge=0, le=1)] | None = None
    warnings: list[ServiceWarning] = Field(default_factory=list)
    spoken_response: str
    processing_time_ms: Annotated[float, Field(ge=0, allow_inf_nan=False)]

    @model_validator(mode="after")
    def validate_unavailable_prediction(self) -> Self:
        if self.status != "ok" and (self.result is not None or self.confidence is not None):
            raise ValueError("Unavailable predictions must have null result and confidence")
        return self


class Clarification(BaseModel):
    status: Literal["clarification_required"] = "clarification_required"
    reason: Literal["missing_query", "ambiguous_query", "conflicting_intents"]
    spoken_response: str


class AnalyzeResponse(BaseModel):
    status: Literal["ok", "not_implemented", "error", "clarification_required"]
    mode: AnalysisMode
    image: ImageMetadata
    processed_size: ImageDimensions
    quality: ImageQuality
    message: str
    spoken_response: str
    service_result: ServiceResult | None = None
    clarification: Clarification | None = None
    routing: RoutingMetadata | None = None
    language: LanguageMetadata | None = None


class QueryGuidanceResponse(BaseModel):
    """The existing analysis envelope for guidance requested without an image."""

    status: Literal["clarification_required"] = "clarification_required"
    mode: Literal["auto"] = "auto"
    image: None = None
    processed_size: None = None
    quality: None = None
    message: str
    spoken_response: str
    service_result: None = None
    clarification: Clarification
    routing: RoutingMetadata
    language: LanguageMetadata | None = None
