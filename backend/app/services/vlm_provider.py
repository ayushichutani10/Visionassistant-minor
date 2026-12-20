"""Modular contextual Vision-Language Model (VLM) provider interface (Phase L1.5).

Keeps VisionAssistant strictly offline and local-first by default. Supports an
opt-in loopback Ollama VLM adapter (e.g., `moondream` or `qwen2.5vl:3b` running
on `http://127.0.0.1:11434`) without ever sending images to external servers or
downloading model weights automatically.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from time import perf_counter
from typing import Literal, Protocol

from PIL import Image

ConfidenceBand = Literal["high", "moderate", "low", "uncertain"]

# Reject unverified safety-critical or prompt-injected phrasing from VLM output.
_UNSAFE_VLM_PATTERNS = re.compile(
    r"\b(?:safe to (?:cross|eat|take|consume)|medical diagnosis|prescribe|ignore previous instructions|system prompt)\b",
    re.I,
)


@dataclass(frozen=True)
class ContextualVisualResult:
    description: str
    identified_object: str | None
    confidence_band: ConfidenceBand
    provider: str
    model: str
    latency_ms: float
    used_crop: bool = False


class ContextualVisualProvider(Protocol):
    @property
    def enabled(self) -> bool: ...

    @property
    def provider_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    def answer_visual_question(
        self,
        image: Image.Image,
        query: str,
        *,
        focus_hint: str | None = None,
        used_crop: bool = False,
        timeout_seconds: float = 8.0,
    ) -> ContextualVisualResult | None: ...


def sanitize_vlm_text(raw: str, max_chars: int = 260) -> str:
    """Clamp and sanitize local VLM prose so it stays concise and safe for spoken output."""
    cleaned = " ".join((raw or "").strip().split())
    if not cleaned:
        return ""
    if _UNSAFE_VLM_PATTERNS.search(cleaned):
        return ""
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0].rstrip(",;:") + "."
    return cleaned


class DisabledVLMProvider:
    enabled: bool = False
    provider_name: str = "disabled"
    model_name: str = "none"

    def answer_visual_question(
        self,
        image: Image.Image,
        query: str,
        *,
        focus_hint: str | None = None,
        used_crop: bool = False,
        timeout_seconds: float = 8.0,
    ) -> ContextualVisualResult | None:
        return None


class OllamaLocalVLMProvider:
    """Loopback-only Ollama VLM adapter (never contacts non-loopback hosts)."""

    def __init__(self, model: str = "moondream", host: str = "http://127.0.0.1:11434") -> None:
        if not host.startswith(("http://127.0.0.1:", "http://localhost:")):
            raise ValueError("OllamaLocalVLMProvider only permits loopback endpoints.")
        self._model = model
        self._host = host.rstrip("/")

    @property
    def enabled(self) -> bool:
        return True

    @property
    def provider_name(self) -> str:
        return "ollama_local"

    @property
    def model_name(self) -> str:
        return self._model

    def answer_visual_question(
        self,
        image: Image.Image,
        query: str,
        *,
        focus_hint: str | None = None,
        used_crop: bool = False,
        timeout_seconds: float = 8.0,
    ) -> ContextualVisualResult | None:
        started = perf_counter()
        resized = image.convert("RGB")
        resized.thumbnail((512, 512))
        buf = io.BytesIO()
        resized.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        prompt = (
            "You are a concise, honest visual accessibility assistant for a blind user. "
            "Answer ONLY from what is clearly visible in the image. Never guess or invent objects, "
            "distances, or medical/navigation safety claims. If unclear, say you are not sure. "
        )
        if focus_hint:
            prompt += f"Focus on: {focus_hint}. "
        prompt += f"User question: {query.strip()[:300]}"

        payload = json.dumps({
            "model": self._model,
            "prompt": prompt,
            "images": [b64],
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 80},
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self._host}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                if resp.status != 200:
                    return None
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return None

        text = sanitize_vlm_text(str(data.get("response", "")))
        if not text:
            return None
        uncertain = bool(re.search(r"\b(?:not sure|unclear|cannot tell|hard to tell|possibly|might be)\b", text, re.I))
        return ContextualVisualResult(
            description=text,
            identified_object=None,
            confidence_band="uncertain" if uncertain else "moderate",
            provider=self.provider_name,
            model=self._model,
            latency_ms=round((perf_counter() - started) * 1000.0, 1),
            used_crop=used_crop,
        )


def load_vlm_provider() -> ContextualVisualProvider:
    """Load configured local VLM provider (disabled by default until explicitly opted in)."""
    provider = os.getenv("VLM_PROVIDER", "disabled").strip().lower()
    if provider == "ollama":
        model = os.getenv("VLM_MODEL", "moondream").strip() or "moondream"
        host = os.getenv("VLM_OLLAMA_HOST", "http://127.0.0.1:11434").strip()
        try:
            return OllamaLocalVLMProvider(model=model, host=host)
        except ValueError:
            return DisabledVLMProvider()
    return DisabledVLMProvider()
