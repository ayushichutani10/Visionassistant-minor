"""Semantic visual query classification beyond hardcoded phrase aliases (Phase L1.3).

Distinguishes held-object identification, referenced objects, target object
location, colour/appearance, product OCR, temporal comparison, and general
scene description across English, Hindi, Tamil, Hinglish, and Tanglish while
preserving deterministic safety enforcement.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

VisualQueryCategory = Literal[
    "held_object",
    "referenced_object",
    "object_location",
    "color_appearance",
    "product_identification",
    "ocr_text",
    "temporal_comparison",
    "scene_description",
    "followup_clarification",
]

# Maps common everyday spoken nouns to canonical labels (marking whether in COCO-80).
OBJECT_SYNONYMS: dict[str, tuple[str, bool]] = {
    "phone": ("cell phone", True),
    "mobile": ("cell phone", True),
    "smartphone": ("cell phone", True),
    "cell phone": ("cell phone", True),
    "bottle": ("bottle", True),
    "water bottle": ("bottle", True),
    "cup": ("cup", True),
    "mug": ("cup", True),
    "book": ("book", True),
    "chair": ("chair", True),
    "table": ("dining table", True),
    "laptop": ("laptop", True),
    "remote": ("remote", True),
    "backpack": ("backpack", True),
    "bag": ("handbag", True),
    "scissors": ("scissors", True),
    "mouse": ("mouse", True),
    "keyboard": ("keyboard", True),
    "umbrella": ("umbrella", True),
    "clock": ("clock", True),
    "tie": ("tie", True),
    "bus": ("bus", True),
    "glasses": ("eyeglasses", False),
    "eyeglasses": ("eyeglasses", False),
    "spectacles": ("eyeglasses", False),
    "chashma": ("eyeglasses", False),
    "keys": ("keys", False),
    "key": ("keys", False),
    "chabi": ("keys", False),
    "wallet": ("wallet", False),
    "purse": ("wallet", False),
    "pen": ("pen", False),
    "pencil": ("pen", False),
    "earbuds": ("earbuds", False),
    "airpods": ("earbuds", False),
    "headphones": ("headphones", False),
    "earphones": ("earbuds", False),
    "charger": ("charger", False),
    "medicine": ("medicine", False),
    "watch": ("watch", False),
}

_HELD_PATTERNS = re.compile(
    r"(?:in|on) my hands?|am i holding|i am holding|i m holding|holding right now|"
    r"visible in my hand|what am i showing(?: you)?|object in my hand|"
    r"mere haath(?:on)? (?:mein|me|mai)|haath (?:mein|me) kya|"
    r"मेरे हाथ(?:ों)? में|हाथ में क्या|"
    r"என் கையில்|கையில் என்ன|en kai(?:yila|yil) enna",
    re.I,
)

_COLOR_PATTERNS = re.compile(
    r"\b(?:what colou?rs?|which colou?r|colou?r of (?:this|the|it)|is (?:this|it) (?:red|blue|green|black|white|yellow))\b|"
    r"(?:iska|yeh|ye|is) rang kya|कौन सा रंग|रंग क्या है|என்ன நிறம்|enna colour|enna color",
    re.I,
)

_LOCATION_PATTERNS = re.compile(
    r"\b(?:where (?:is|are) (?:my |the |a )?(?P<target>[a-z ]{2,24})|find (?:my |the )?(?P<find_target>[a-z ]{2,24})|can you find (?:my |the )?(?P<can_find>[a-z ]{2,24}))\b|"
    r"(?:mera|meri|mere) (?P<hi_target>[a-z]{2,18}) kaha[n]? hai|"
    r"(?:मेरा|मेरी|मेरे) (?P<dev_target>\S+) कहाँ है|"
    r"என் (?P<ta_target>\S+) எங்கே",
    re.I,
)

_TEMPORAL_PATTERNS = re.compile(
    r"\b(?:is (?:this|it) the same(?: object| item| thing)?|can you see (?:it|this) now|did (?:it|anything|the scene) change|"
    r"still there|do you see (?:it|this) now)\b|"
    r"(?:kya|kia) (?:yeh|ye) wahi (?:cheez|object) hai|ab dikh raha hai|क्या अब दिख रहा है|இப்போது தெரிகிறதா",
    re.I,
)

_PRODUCT_PATTERNS = re.compile(
    r"\b(?:product name|what product|ingredients?|instructions?|directions?|mrp|price|brand)\b|"
    r"सामग्री|निर्देश|कीमत|உள்ளடக்கம்|பயன்படுத்தும் முறை|விலை",
    re.I,
)

_OCR_PATTERNS = re.compile(
    r"\b(?:what(?: is|'s| s) (?:written|printed)|read (?:this|it|the text|everything|aloud|label|sign)|ocr|scan text)\b|"
    r"क्या लिखा है|kya likha hai|என்ன எழுதி|படியுங்கள்|படி",
    re.I,
)

_REFERENCED_PATTERNS = re.compile(
    r"^(?:what(?: is|'s| s) (?:this|that)(?: object| item| thing)?|can you identify (?:this|that)(?: object| item| thing)?|"
    r"identify (?:this|that)(?: object| item| thing)?|tell me what (?:this|that) is|"
    r"(?:ye|yeh|yah) kya(?: cheez)? hai|यह क्या है|இது என்ன)$",
    re.I,
)


@dataclass(frozen=True)
class VisualQueryIntent:
    category: VisualQueryCategory
    requires_fresh_frame: bool
    target_object: str | None = None
    target_in_coco: bool | None = None


def _normalize(text: str | None) -> str:
    cleaned = unicodedata.normalize("NFKC", text or "").strip()
    cleaned = re.sub(r"[?!.।]+$", "", cleaned).strip()
    return re.sub(r"\s+", " ", cleaned)


def _resolve_target(raw: str | None) -> tuple[str | None, bool | None]:
    if not raw:
        return None, None
    key = re.sub(r"\b(?:right now|please|here|around|nearby)\b", "", raw.lower()).strip()
    if key in OBJECT_SYNONYMS:
        return OBJECT_SYNONYMS[key]
    for word in key.split():
        if word in OBJECT_SYNONYMS:
            return OBJECT_SYNONYMS[word]
    return (key or None), False if key else None


def classify_visual_query(query: str | None) -> VisualQueryIntent:
    """Classify a natural visual query into a semantic category and frame policy."""
    text = _normalize(query)
    if not text:
        return VisualQueryIntent(category="followup_clarification", requires_fresh_frame=False)

    if _HELD_PATTERNS.search(text):
        return VisualQueryIntent(category="held_object", requires_fresh_frame=True)

    if _COLOR_PATTERNS.search(text):
        return VisualQueryIntent(category="color_appearance", requires_fresh_frame=True)

    loc_match = _LOCATION_PATTERNS.search(text)
    if loc_match:
        raw_target = next((v for v in loc_match.groupdict().values() if v), None)
        canonical, in_coco = _resolve_target(raw_target)
        return VisualQueryIntent(
            category="object_location",
            requires_fresh_frame=True,
            target_object=canonical,
            target_in_coco=in_coco,
        )

    if _TEMPORAL_PATTERNS.search(text):
        return VisualQueryIntent(category="temporal_comparison", requires_fresh_frame=True)

    if _PRODUCT_PATTERNS.search(text):
        return VisualQueryIntent(category="product_identification", requires_fresh_frame=True)

    if _OCR_PATTERNS.search(text):
        explicit_previous = bool(re.search(r"\b(?:previous|again|earlier|repeat)\b", text, re.I))
        return VisualQueryIntent(category="ocr_text", requires_fresh_frame=not explicit_previous)

    if _REFERENCED_PATTERNS.search(text):
        return VisualQueryIntent(category="referenced_object", requires_fresh_frame=True)

    return VisualQueryIntent(category="scene_description", requires_fresh_frame=True)
