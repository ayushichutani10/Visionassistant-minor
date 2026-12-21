"""Closed planning schemas with no executable or observational output fields."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..language import Language, normalize_language
from ..schemas import AnalysisMode

ToolIdentifier = Literal[
    "detect_objects", "read_text", "check_expiry", "assess_image_quality", "recognize_currency"
]
AVAILABLE_TOOLS: tuple[ToolIdentifier, ...] = (
    "detect_objects", "read_text", "check_expiry", "assess_image_quality"
)
PlannerAction = Literal["execute", "clarify", "request_image", "unsupported"]
ProviderName = Literal["deterministic", "fake", "gemini", "groq"]
ProviderStatus = Literal["ok", "unavailable", "timeout", "invalid_output", "refused"]
ClarificationCode = Literal[
    "missing_query", "ambiguous_query", "conflicting_intents", "missing_image",
    "unsupported_request", "tool_unavailable", "help"
]
Goal = Literal[
    "describe_scene", "read_text", "check_expiry", "read_text_and_check_expiry",
    "assess_image_quality", "recognize_currency", "clarify_request", "unsupported_request",
    "read_text_and_describe_scene"
]
GOAL_TO_TOOLS = {
    "describe_scene": {"detect_objects"}, "read_text": {"read_text"},
    "check_expiry": {"read_text", "check_expiry"},
    "read_text_and_check_expiry": {"read_text", "check_expiry"},
    "read_text_and_describe_scene": {"read_text", "detect_objects"},
    "assess_image_quality": {"assess_image_quality"},
    "recognize_currency": {"recognize_currency"},
}
StepId = Annotated[str, Field(pattern=r"^s[1-4]$")]
ErrorCode = Literal[
    "agent_disabled", "cloud_disabled", "privacy_not_approved", "query_not_approved",
    "provider_not_configured", "provider_unavailable", "provider_timeout", "provider_refused",
    "invalid_provider_output", "unauthorized_tool", "image_unavailable", "plan_limit_exceeded"
]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)


class PlannerContext(StrictModel):
    query: str = Field(default="", max_length=2000, repr=False)
    mode: AnalysisMode = "auto"
    language: Language | None = None
    image_available: bool = False
    ocr_languages: tuple[Language, ...] | None = Field(default=None, min_length=1, max_length=3)
    mirrored: bool = False
    # A trusted caller must provide a reviewed, non-sensitive query explicitly.
    # This is deliberately separate from the local query and excluded from dumps.
    approved_cloud_query: str | None = Field(default=None, min_length=1, max_length=2000,
                                             repr=False, exclude=True)

    @field_validator("language", mode="before")
    @classmethod
    def language_alias(cls, value):
        return normalize_language(value) if isinstance(value, str) else value

    @field_validator("approved_cloud_query")
    @classmethod
    def nonempty_approved_query(cls, value):
        if value is not None and not value.strip():
            raise ValueError("Approved query must contain text")
        return value


class ToolArguments(StrictModel):
    image: Literal["current"] = "current"
    ocr_languages: tuple[Language, ...] | None = Field(default=None, min_length=1, max_length=3)
    ocr_step_id: StepId | None = None


class PlanStep(StrictModel):
    id: StepId
    tool: ToolIdentifier
    arguments: ToolArguments = Field(default_factory=ToolArguments)
    depends_on: tuple[StepId, ...] = Field(default=(), max_length=3)

    @model_validator(mode="after")
    def tool_arguments(self) -> Self:
        if self.arguments.ocr_languages is not None and self.tool != "read_text":
            raise ValueError("OCR languages are valid only for read_text")
        if self.tool == "check_expiry":
            if self.arguments.ocr_step_id is None:
                raise ValueError("Expiry requires an OCR step reference")
        elif self.arguments.ocr_step_id is not None:
            raise ValueError("OCR step references are valid only for check_expiry")
        if len(set(self.depends_on)) != len(self.depends_on):
            raise ValueError("Duplicate dependency")
        return self


class AgentPlan(StrictModel):
    schema_version: Literal["1"] = "1"
    goal: Goal
    action: PlannerAction
    steps: tuple[PlanStep, ...] = Field(default=(), max_length=4)
    clarification_code: ClarificationCode | None = None

    @model_validator(mode="after")
    def coherent_plan(self) -> Self:
        if self.action == "execute":
            if not self.steps or self.clarification_code is not None:
                raise ValueError("Execution requires steps and no clarification")
            actual = {step.tool for step in self.steps}
            required = GOAL_TO_TOOLS.get(self.goal)
            if required is None or not required <= actual or actual - required - {"assess_image_quality"}:
                raise ValueError("Goal and proposed tools disagree")
        else:
            codes = {
                "clarify": {"missing_query", "ambiguous_query", "conflicting_intents", "help", "tool_unavailable"},
                "request_image": {"missing_image"},
                "unsupported": {"unsupported_request", "tool_unavailable"},
            }
            if self.steps or self.clarification_code not in codes[self.action]:
                raise ValueError("Guidance requires an appropriate code and no steps")
            if self.action == "clarify" and self.goal != "clarify_request":
                raise ValueError("Clarification must use the clarification goal")
            if self.action == "unsupported" and self.goal != "unsupported_request":
                raise ValueError("Unsupported action must use the unsupported goal")
            if self.action == "request_image" and self.goal not in GOAL_TO_TOOLS:
                raise ValueError("Image requests require a supported visual goal")

        previous: dict[str, PlanStep] = {}
        tools_seen = set()
        for step in self.steps:
            if step.id in previous or step.tool in tools_seen:
                raise ValueError("Duplicate step or tool")
            if any(dependency not in previous for dependency in step.depends_on):
                raise ValueError("Dependencies must reference preceding steps")
            if step.tool == "check_expiry":
                source = step.arguments.ocr_step_id
                if source not in step.depends_on or previous[source].tool != "read_text":
                    raise ValueError("Expiry must depend on the referenced OCR step")
            previous[step.id] = step
            tools_seen.add(step.tool)
        return self


class PlanResult(StrictModel):
    status: ProviderStatus
    provider: ProviderName
    model: str | None = Field(default=None, max_length=128, pattern=r"^([A-Za-z0-9._-]+|openai/gpt-oss-120b)$")
    plan: AgentPlan | None = None
    error_code: ErrorCode | None = None
    fallback_from: ProviderStatus | None = None
    fallback_error_code: ErrorCode | None = None

    @model_validator(mode="after")
    def result_status(self) -> Self:
        if self.status == "ok":
            if self.plan is None or self.error_code is not None:
                raise ValueError("Successful planning requires a plan")
        elif self.plan is not None or self.error_code is None:
            raise ValueError("Failed planning requires a sanitized error and no plan")
        if self.fallback_from is not None:
            if self.provider != "deterministic" or self.fallback_from == "ok" or self.fallback_error_code is None:
                raise ValueError("Invalid fallback metadata")
        elif self.fallback_error_code is not None:
            raise ValueError("Fallback error requires fallback status")
        return self


class SessionError(Exception):
    """Only a stable code, never identifiers or request data."""
