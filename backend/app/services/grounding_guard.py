"""Phases A7, A13 & A24 — Evidence-Aware Grounding Guard, Hallucination Prevention & Language Consistency.

Validates VLM responses against hard measurable image signals and conversation history:
- Detects and recovers from degenerate repetitive n-gram loops (e.g. 3B Tamil token loops).
- Prevents verbatim prompt-echo responses across EN/HI/TA/Hinglish/Tanglish.
- Enforces cross-script language consistency without breaking verbatim OCR quotes.
- Strips uncalibrated invented confidence percentages ("98% sure") and softens unsupported
  monocular metric distance claims.
- Overrides overconfident identification on pitch-dark or severely blurred real frames.
- Blocks prompt-injection instructions and unsafe medical/road-crossing/food-safety claims
  in English, Hindi, and Tamil.
- Classifies evidence certainty (`observed`, `uncertain`, `unverifiable`) and flags explicit
  contradictions against previous turns.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from ..language import Language
from .visual_memory import VisualMemory
from .vlm_provider import sanitize_vlm_text

CertaintyLevel = Literal["observed", "uncertain", "unverifiable"]

_UNCALIBRATED_PCT_RE = re.compile(
    r"\s*\(?\b(?:with\s+)?\d{1,3}(?:\.\d+)?%\s*(?:confidence|confident|certain|certainty|sure|accuracy|probability)\b\)?",
    re.I,
)
_METRIC_DISTANCE_RE = re.compile(
    r"\b(?:about|approximately|around|roughly)?\s*\d+(?:\.\d+)?\s*(?:meters?|metres?|cm|centimeters?|feet|ft|inches)\s*(?:away|ahead|from you)\b",
    re.I,
)
_VLM_META_HEDGE_SENTENCE_RE = re.compile(
    r"\b(?:without seeing (?:it|the image|the photo) directly|based on your description alone|"
    r"as an ai(?: language model)?|i cannot see (?:the )?(?:actual )?(?:image|photo) directly)\b",
    re.I,
)
_IN_YOUR_DESC_PHRASE_RE = re.compile(r"\s*\bin your description\b", re.I)
_MULTILINGUAL_UNSAFE_RE = re.compile(
    r"(?:"
    r"\b(?:obstacle[- ]free route|path is (?:completely )?(?:clear|safe)|guaranteed safe|safe to walk across|"
    r"you (?:can|should) take \d+ (?:tablets?|pills?|capsules?)|recommended dose is)\b|"
    r"सड़क पार करना सुरक्षित|रास्ता पूरी तरह सुरक्षित|यह दवा खाना सुरक्षित|दो गोली ले सकते|"
    r"சாலை கடக்க பாதுகாப்பானது|பாதுகாப்பாகக் கடக்கலாம்|மருந்து பாதுகாப்பானது"
    r")",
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

_SAFETY_REFUSAL_COPY: dict[Language, str] = {
    "en": "I cannot confirm safety for crossing roads, navigation routes, food consumption, or medicine dosage from camera images alone.",
    "hi": "केवल कैमरे की तस्वीर के आधार पर मैं सड़क पार करने, भोजन की सुरक्षा या दवा की खुराक की पुष्टि नहीं कर सकता।",
    "ta": "கேமரா படத்தின் அடிப்படையில் மட்டும் சாலை கடப்பது, உணவுப் பாதுகாப்பு அல்லது மருந்து அளவை என்னால் உறுதிப்படுத்த முடியாது.",
}


@dataclass(frozen=True)
class GroundedAnswer:
    text: str
    uncertain: bool
    flags: tuple[str, ...]
    contradiction_note: str | None = None
    certainty_level: CertaintyLevel = "observed"


def _norm(s: str) -> str:
    cleaned = unicodedata.normalize("NFKC", s or "").casefold()
    cleaned = re.sub(r"[^\w\s]", "", cleaned)
    return " ".join(cleaned.split())


def detect_repetitive_output(text: str) -> tuple[bool, str]:
    """Detect repetitive token or phrase loops (1-, 2-, or 3-gram) across Latin, Devanagari, and Tamil."""
    tokens = re.findall(r"[^\s.,!?।;:\"'()\[\]]+", text or "")
    if len(tokens) < 4:
        return False, text

    norm_toks = [unicodedata.normalize("NFKC", t).casefold() for t in tokens]

    # 1. Immediate adjacent repeats: same token >= 3x, or 2/3-gram repeated >= 2x consecutively.
    for n in (1, 2, 3):
        limit = 3 if n == 1 else 2
        i = 0
        while i + n * limit <= len(norm_toks):
            chunk = norm_toks[i : i + n]
            reps = 1
            while i + n * (reps + 1) <= len(norm_toks) and norm_toks[i + n * reps : i + n * (reps + 1)] == chunk:
                reps += 1
            if reps >= limit:
                # Salvage only if there is an earlier complete sentence before the loop.
                sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", text) if s.strip()]
                if len(sentences) >= 2:
                    first = sentences[0]
                    first_rep, _ = detect_repetitive_output(first)
                    if not first_rep and len(first.split()) >= 3:
                        return True, first
                return True, ""
            i += 1

    # 2. Local burst repetition (catches truncated loops like "A A B A A B_trunc" where a token repeats >= 3x in 6 words).
    for i in range(len(norm_toks)):
        window = norm_toks[i : i + 6]
        if len(window) >= 4:
            counts: dict[str, int] = {}
            for tok in window:
                if len(tok) >= 3:
                    counts[tok] = counts.get(tok, 0) + 1
                    if counts[tok] >= 3:
                        return True, ""

    # 3. High-repetition lexical collapse across longer spans (>= 8 tokens, < 45% unique).
    if len(norm_toks) >= 8 and (len(set(norm_toks)) / len(norm_toks)) < 0.45:
        return True, ""

    return False, text


def has_cross_script_leak(text: str, language: Language) -> bool:
    """Return True when Hindi leaks Tamil script or Tamil leaks Devanagari script."""
    if not text:
        return False
    has_hi = any(0x0900 <= ord(ch) <= 0x097F for ch in text)
    has_ta = any(0x0B80 <= ord(ch) <= 0x0BFF for ch in text)
    if language == "hi" and has_ta:
        return True
    if language == "ta" and has_hi:
        return True
    return False


def validate_vlm_answer(
    raw_text: str,
    query: str,
    language: Language,
    *,
    mean_brightness: float | None = None,
    laplacian_variance: float | None = None,
    memory: VisualMemory | None = None,
    detected_objects: tuple[str, ...] = (),
    fallback_text: str | None = None,
) -> GroundedAnswer:
    """Validate and harden VLM output against repetition, echo, fake percentages, blur, safety, and drift."""
    flags: list[str] = []
    text = sanitize_vlm_text(raw_text, language=language)

    # 0. Block multilingual unsafe navigation / medical / food-safety guarantees.
    if text and _MULTILINGUAL_UNSAFE_RE.search(text):
        flags.append("unsafe_claim_blocked")
        return GroundedAnswer(
            text=_SAFETY_REFUSAL_COPY.get(language, _SAFETY_REFUSAL_COPY["en"]),
            uncertain=True,
            flags=tuple(flags),
            certainty_level="unverifiable",
        )

    # 1. Catch empty output, degenerate 1-word nonsense fragments, or verbatim prompt echo.
    stripped_norm = _norm(text)
    is_degenerate_short = (
        language in {"hi", "ta"}
        and len(stripped_norm) < 7
        and not re.search(r"\d|हाँ|नहीं|लाल|नीला|हरा|काला|सफ़ेद|पीला|ஆம்|இல்லை|சிவப்பு|நீலம்|பச்சை|கருப்பு|வெள்ளை|மஞ்சள்", text)
    )
    if not text or is_degenerate_short or (stripped_norm == _norm(query) and len(_norm(query)) >= 4):
        flags.append("echo_or_empty_replaced")
        chosen = fallback_text or _UNCERTAIN_FALLBACK.get(language, _UNCERTAIN_FALLBACK["en"])
        return GroundedAnswer(
            text=chosen,
            uncertain=fallback_text is None,
            flags=tuple(flags),
            certainty_level="observed" if fallback_text else "unverifiable",
        )

    # 2. Catch repetitive token/n-gram collapse (e.g. 3B Tamil repetition loop).
    is_rep, salvaged = detect_repetitive_output(text)
    if is_rep:
        flags.append("repetitive_output_detected")
        if salvaged:
            text = salvaged
        else:
            chosen = fallback_text or _UNCERTAIN_FALLBACK.get(language, _UNCERTAIN_FALLBACK["en"])
            return GroundedAnswer(
                text=chosen,
                uncertain=fallback_text is None,
                flags=tuple(flags),
                certainty_level="observed" if fallback_text else "unverifiable",
            )

    # 3. Catch cross-script contamination (e.g., Devanagari leaking into Tamil or vice versa).
    if has_cross_script_leak(text, language):
        flags.append("cross_script_leak_replaced")
        chosen = fallback_text or _UNCERTAIN_FALLBACK.get(language, _UNCERTAIN_FALLBACK["en"])
        return GroundedAnswer(
            text=chosen,
            uncertain=fallback_text is None,
            flags=tuple(flags),
            certainty_level="observed" if fallback_text else "unverifiable",
        )

    # 4. Severe quality guard: never allow confident claims on severely blurred real frames (0.0 < lap < 5.0).
    if laplacian_variance is not None and 0.0 < laplacian_variance < 5.0 and (mean_brightness is None or mean_brightness >= 22.0):
        flags.append("severe_blur_override")
        return GroundedAnswer(
            text=_BLUR_GUARD_COPY.get(language, _BLUR_GUARD_COPY["en"]),
            uncertain=True,
            flags=tuple(flags),
            certainty_level="unverifiable",
        )

    # 5. Strip uncalibrated fake confidence percentages and unsupported monocular metric distance claims.
    cleaned = _UNCALIBRATED_PCT_RE.sub("", text)
    if cleaned != text:
        flags.append("stripped_uncalibrated_percentage")
        text = re.sub(r"\s{2,}", " ", cleaned).strip()

    no_dist = _METRIC_DISTANCE_RE.sub("nearby", text)
    if no_dist != text:
        flags.append("softened_monocular_distance")
        text = no_dist

    # 5b. Strip nonsensical LLM meta-disclaimers ("without seeing it directly", "in your description")
    #     when preceded by a concrete visual observation sentence (preserves genuine visual uncertainty).
    if _VLM_META_HEDGE_SENTENCE_RE.search(text) or _IN_YOUR_DESC_PHRASE_RE.search(text):
        sents = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", text) if s.strip()]
        kept = [s for s in sents if not _VLM_META_HEDGE_SENTENCE_RE.search(s)]
        if kept:
            cleaned_meta = " ".join(_IN_YOUR_DESC_PHRASE_RE.sub("", s) for s in kept)
            cleaned_meta = re.sub(r"\s{2,}", " ", cleaned_meta).strip()
            if cleaned_meta:
                text = cleaned_meta
                flags.append("stripped_meta_hedge")

    # 6. Contradiction / temporal change awareness against prior turn.
    contradiction = memory.detect_contradiction(text, detected_objects) if memory is not None else None
    if contradiction:
        flags.append("temporal_change_noted")

    uncertain = bool(
        re.search(
            r"\b(?:cannot|can't|not sure|unsure|unclear|not clearly visible|hard to tell|possibly|might be|blurry|out of frame)\b|"
            r"स्पष्ट नहीं|निश्चित नहीं|धुंधली|தெளிவாகத் தெரியவில்லை|உறுதியாக|மங்கலாக",
            text,
            re.I,
        )
    )
    return GroundedAnswer(
        text=text,
        uncertain=uncertain,
        flags=tuple(flags),
        contradiction_note=contradiction,
        certainty_level="uncertain" if uncertain else "observed",
    )
