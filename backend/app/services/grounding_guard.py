"""Phases A7 & A13 — Evidence-Aware Grounding Guard, Hallucination Prevention & Language Consistency.

Validates VLM responses against hard measurable image signals and conversation history:
- Prevents prompt-echo responses (e.g., 3B model repeating a Tanglish/Hinglish question verbatim).
- Strips uncalibrated invented confidence percentages ("98% sure") from spoken output.
- Overrides overconfident identification on pitch-dark or severely blurred/clipped frames.
- Applies prompt-injection and safety-guarantee sanitization.
- Flags explicit contradictions against previous turns so stale observations are never
  presented as current facts.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from ..language import Language
from .visual_memory import VisualMemory
from .vlm_provider import sanitize_vlm_text

_UNCALIBRATED_PCT_RE = re.compile(
    r"\s*\(?\b(?:with\s+)?\d{1,3}(?:\.\d+)?%\s*(?:confidence|confident|certain|certainty|sure|accuracy|probability)\b\)?",
    re.I,
)
_METRIC_DISTANCE_RE = re.compile(
    r"\b(?:about|approximately|around|roughly)?\s*\d+(?:\.\d+)?\s*(?:meters?|metres?|cm|centimeters?|feet|ft|inches)\s*(?:away|ahead|from you)\b",
    re.I,
)

_UNCERTAIN_FALLBACK: dict[Language, str] = {
    "en": "I cannot identify that clearly from this view. Please hold the item steady and slightly closer in good light.",
    "hi": "इस तस्वीर से मैं इसकी पक्की पहचान नहीं कर पा रहा हूँ। कृपया वस्तु को अच्छी रोशनी में थोड़ा पास और स्थिर रखें।",
    "ta": "இந்தப் படத்திலிருந்து என்னால் தெளிவாக அடையாளம் காண முடியவில்லை. நல்ல வெளிச்சத்தில் பொருளைச் சற்று அருகில் நிலையாகப் பிடியுங்கள்.",
}

_BLUR_GUARD_COPY: dict[Language, str] = {
    "en": "The image is too blurry to identify details reliably. Please hold the camera steady and try again.",
    "hi": "तस्वीर बहुत धुंधली है, इसलिए विवरण पक्के तौर पर नहीं पहचाने जा सकते। कृपया कैमरा स्थिर रखकर दोबारा कोशिश करें।",
    "ta": "படம் மிகவும் மங்கலாக இருப்பதால் விவரங்களை உறுதியாகக் கூற முடியவில்லை. கேமராவை நிலையாகப் பிடித்து மீண்டும் முயலுங்கள்.",
}


@dataclass(frozen=True)
class GroundedAnswer:
    text: str
    uncertain: bool
    flags: tuple[str, ...]
    contradiction_note: str | None = None


def _norm(s: str) -> str:
    cleaned = unicodedata.normalize("NFKC", s or "").casefold()
    cleaned = re.sub(r"[^\w\s]", "", cleaned)
    return " ".join(cleaned.split())


def validate_vlm_answer(
    raw_text: str,
    query: str,
    language: Language,
    *,
    mean_brightness: float | None = None,
    laplacian_variance: float | None = None,
    memory: VisualMemory | None = None,
    detected_objects: tuple[str, ...] = (),
) -> GroundedAnswer:
    """Validate and harden VLM output against echo, fake percentages, severe blur, and contradictions."""
    flags: list[str] = []
    text = sanitize_vlm_text(raw_text, language=language)

    # 1. Catch verbatim prompt echo (observed on 3B VLM for some Tanglish/Hinglish prompts).
    if not text or (_norm(text) == _norm(query) and len(_norm(query)) >= 4):
        flags.append("echo_or_empty_replaced")
        return GroundedAnswer(
            text=_UNCERTAIN_FALLBACK.get(language, _UNCERTAIN_FALLBACK["en"]),
            uncertain=True,
            flags=tuple(flags),
        )

    # 2. Severe quality guard: never allow confident claims on severely blurred real frames (0.0 < lap < 5.0).
    if laplacian_variance is not None and 0.0 < laplacian_variance < 5.0 and (mean_brightness is None or mean_brightness >= 22.0):
        flags.append("severe_blur_override")
        return GroundedAnswer(
            text=_BLUR_GUARD_COPY.get(language, _BLUR_GUARD_COPY["en"]),
            uncertain=True,
            flags=tuple(flags),
        )

    # 3. Strip uncalibrated fake confidence percentages and unsupported monocular metric distance claims.
    cleaned = _UNCALIBRATED_PCT_RE.sub("", text)
    if cleaned != text:
        flags.append("stripped_uncalibrated_percentage")
        text = re.sub(r"\s{2,}", " ", cleaned).strip()

    no_dist = _METRIC_DISTANCE_RE.sub("nearby", text)
    if no_dist != text:
        flags.append("softened_monocular_distance")
        text = no_dist

    # 4. Contradiction / temporal change awareness against prior turn.
    contradiction = memory.detect_contradiction(text, detected_objects) if memory is not None else None
    if contradiction:
        flags.append("temporal_change_noted")

    uncertain = bool(
        re.search(
            r"\b(?:cannot|can't|not sure|unsure|unclear|not clearly visible|hard to tell|possibly|might be)\b|"
            r"स्पष्ट नहीं|निश्चित नहीं|தெளிவாகத் தெரியவில்லை|உறுதியாக",
            text,
            re.I,
        )
    )
    return GroundedAnswer(
        text=text,
        uncertain=uncertain,
        flags=tuple(flags),
        contradiction_note=contradiction,
    )
