"""Agent configuration is opt-in and independent of existing service settings."""

import re
from os import getenv
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, SecretStr, field_validator

from .schemas import ProviderName, StrictModel

GROQ_MODEL = "openai/gpt-oss-120b"


class AgentSettings(StrictModel):
    enabled: bool = False
    provider: ProviderName = "deterministic"
    model: str | None = Field(default=None, max_length=128)
    provider_timeout: float = Field(default=5.0, gt=0, le=5, allow_inf_nan=False)
    max_plan_steps: int = Field(default=4, ge=1, le=4)
    max_planning_calls: int = Field(default=1, ge=1, le=1)
    cloud_allowed: bool = False
    privacy_approved: bool = False
    tracing_disabled: Literal[True] = True
    api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)

    @field_validator("model")
    @classmethod
    def provider_model(cls, value, info):
        if value is None:
            return None
        if info.data.get("provider") == "groq":
            if value != GROQ_MODEL:
                raise ValueError("Unsupported Groq model")
        elif not re.fullmatch(r"gemini-[a-z0-9._-]+", value):
            raise ValueError("Invalid Gemini model")
        return value


def _boolean(name: str, default: str) -> bool:
    value = getenv(name, default).strip().lower()
    if value in {"true", "1", "yes", "on"}:
        return True
    if value in {"false", "0", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean")


def load_agent_settings() -> AgentSettings:
    load_dotenv()
    provider = getenv("AGENT_PLANNER_PROVIDER", "deterministic")
    # Only the selected provider can receive a credential.
    key_name = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY"}.get(provider)
    key = getenv(key_name, "").strip() if key_name else ""
    try:
        return AgentSettings(
            enabled=_boolean("AGENT_ENABLED", "false"),
            provider=provider,
            model=getenv("GROQ_MODEL" if provider == "groq" else "AGENT_MODEL") or None,
            provider_timeout=float(getenv("AGENT_PROVIDER_TIMEOUT", "5")),
            max_plan_steps=int(getenv("AGENT_MAX_PLAN_STEPS", "4")),
            max_planning_calls=int(getenv("AGENT_MAX_PLANNING_CALLS", "1")),
            cloud_allowed=_boolean("AGENT_CLOUD_ALLOWED", "false"),
            privacy_approved=_boolean("AGENT_PRIVACY_APPROVED", "false"),
            tracing_disabled=_boolean("AGENT_TRACING_DISABLED", "true"),
            api_key=SecretStr(key) if key else None,
        )
    except ValueError:
        raise ValueError("Invalid agent configuration") from None
