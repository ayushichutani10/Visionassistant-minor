"""Internal evidence contracts; no assistant response synthesis or executable text."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from ..schemas import CurrencyResult, DetectionResult, ExpiryResult, ImageQuality, OCRResult, ServiceWarning
from .schemas import ClarificationCode, StepId, StrictModel, ToolIdentifier

ExecutionError = Literal[
    "agent_disabled", "invalid_plan", "invalid_arguments", "invalid_image", "image_required",
    "context_consumed", "tool_unavailable", "model_unavailable", "ocr_resources_unavailable",
    "service_failed", "invalid_service_result", "execution_busy", "tool_timeout",
    "execution_timeout", "cancelled", "dependency_failed", "budget_exceeded",
]
StepStatus = Literal[
    "ok", "no_result", "clarification_required", "unavailable", "timeout", "cancelled",
    "dependency_failed", "error",
]
COMPLETED_STATUSES = frozenset({"ok", "no_result", "clarification_required"})


class EvidenceBase(StrictModel):
    confidence: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    warnings: tuple[ServiceWarning, ...] = Field(default=(), repr=False)
    quality: ImageQuality = Field(repr=False)


class OCRObservation(EvidenceBase):
    tool: Literal["read_text"] = "read_text"
    data: OCRResult = Field(repr=False)


class DetectionObservation(EvidenceBase):
    tool: Literal["detect_objects"] = "detect_objects"
    data: DetectionResult = Field(repr=False)


class ExpiryObservation(EvidenceBase):
    tool: Literal["check_expiry"] = "check_expiry"
    confidence: None = None
    data: ExpiryResult = Field(repr=False)


class CurrencyObservation(EvidenceBase):
    tool: Literal["recognize_currency"] = "recognize_currency"
    data: CurrencyResult = Field(repr=False)


Observation = Annotated[
    OCRObservation | DetectionObservation | ExpiryObservation | CurrencyObservation,
    Field(discriminator="tool"),
]


class ToolOutcome(StrictModel):
    status: StepStatus
    observation: Observation | None = Field(default=None, repr=False)
    error_code: ExecutionError | None = None

    @model_validator(mode="after")
    def evidence_status(self) -> Self:
        if self.status in COMPLETED_STATUSES:
            if self.observation is None or self.error_code is not None:
                raise ValueError("Completed tools require evidence and no error")
        elif self.observation is not None or self.error_code is None:
            raise ValueError("Failed tools require an error and no evidence")
        return self


class DependencyOutcome(StrictModel):
    step_id: StepId
    status: Literal["satisfied", "failed"]


class StepExecution(ToolOutcome):
    step_id: StepId
    tool: ToolIdentifier
    processing_time_ms: float = Field(ge=0, allow_inf_nan=False)
    dependencies: tuple[DependencyOutcome, ...] = ()

    @model_validator(mode="after")
    def matching_tool(self) -> Self:
        if self.observation is not None and self.observation.tool != self.tool:
            raise ValueError("Evidence must match the tool")
        return self


class ExecutionResult(StrictModel):
    status: Literal[
        "ok", "no_result", "clarification_required", "image_required", "unavailable",
        "timeout", "cancelled", "partial_success", "error",
    ]
    steps: tuple[StepExecution, ...] = Field(default=(), max_length=4, repr=False)
    error_code: ExecutionError | None = None
    clarification_code: ClarificationCode | None = None
    processing_time_ms: float = Field(ge=0, allow_inf_nan=False)


class ExecutionLimits(StrictModel):
    overall_timeout: float = Field(default=15.0, gt=0, le=15, allow_inf_nan=False)
    ocr_timeout: float = Field(default=6.0, gt=0, le=6, allow_inf_nan=False)
    detection_timeout: float = Field(default=5.0, gt=0, le=5, allow_inf_nan=False)
    expiry_timeout: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)
    max_inferences: int = Field(default=2, ge=1, le=2)
