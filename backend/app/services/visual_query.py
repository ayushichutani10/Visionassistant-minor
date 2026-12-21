"""Semantic visual query classification for general-purpose visual intelligence (Phases L1.3 & L2).

Distinguishes held-object identification, colour/appearance, object location,
temporal comparisons, OCR/product questions, general open-ended visual QA
(clothes, stains, damage, appliances, buttons, food/container contents, textures,
materials, screens, comparisons, unfamiliar questions), and scene descriptions.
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
    "general_visual_qa",
    "followup_clarification",
]

# Everyday objects mapped to (canonical_label, in_coco80)
OBJECT_SYNONYMS: dict[str, tuple[str, bool]] = {
    "phone": ("cell phone", True),
    "mobile": ("cell phone", True),
    "smartphone": ("cell phone", True),
    "bottle": ("bottle", True),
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
    "ring": ("jewellery", False),
    "necklace": ("jewellery", False),
    "bracelet": ("jewellery", False),
    "earring": ("jewellery", False),
    "jewellery": ("jewellery", False),
    "jewelry": ("jewellery", False),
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
    r"\b(?:what colou?rs?|which colou?r|colou?r of (?:this|the|it)|is (?:this|it) (?:red|blue|green|black|white|yellow|brown|pink|purple|orange|grey|gray)|"
    r"do these match|do they match)\b|"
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
    r"\b(?:is (?:this|it) the same(?: object| item| thing)?|can you see (?:it|this) (?:better )?now|"
    r"is (?:it|this) clearer now|did (?:it|anything|the scene) change|"
    r"what changed|still there|do you see (?:it|this) now|how about now)\b|"
    r"(?:kya|kia) (?:yeh|ye) wahi (?:cheez|object) hai|ab (?:behtar |saaf )?dikh raha hai|"
    r"क्या अब (?:बेहतर |साफ़ )?दिख रहा है|இப்போது (?:நன்றாக )?தெரிகிறதா",
    re.I,
)

_PRODUCT_PATTERNS = re.compile(
    r"\b(?:product name|what product|ingredients?|instructions?|directions?|mrp|price|brand)\b|"
    r"सामग्री|निर्देश|कीमत|உள்ளடக்கம்|பயன்படுத்தும் முறை|விலை",
    re.I,
)

_OCR_PATTERNS = re.compile(
    r"\b(?:what(?: is|'s| s) (?:written|printed)|read (?:this|it|the text|everything|aloud|label|sign|the side|its side)|"
    r"written on (?:its|the|this) side|ocr|scan text)\b|"
    r"क्या लिखा है|kya likha hai|side (?:par|pe|mein) kya likha|என்ன எழுதி|படியுங்கள்|படி",
    re.I,
)

_REFERENCED_PATTERNS = re.compile(
    r"^(?:what(?: is|'s| s) (?:this|that)(?: object| item| thing)?|can you identify (?:this|that)(?: object| item| thing)?|"
    r"identify (?:this|that)(?: object| item| thing)?|tell me what (?:this|that) is|"
    r"(?:ye|yeh|yah) kya(?: cheez)? hai|यह क्या है|இது என்ன)$",
    re.I,
)

_GENERAL_VISUAL_QA_PATTERNS = re.compile(
    r"\b(?:stain|stained|dirty|clean|damage|damaged|broken|crack|cracked|torn|rip|ripped|scratch|scratched|dent|dented|"
    r"texture|material|fabric|metal|plastic|wood|glass|leather|cotton|shape|size|pattern|striped|checked|plain|"
    r"button|buttons|dial|knob|switch|control|controls|appliance|microwave|oven|washing machine|kettle|stove|ac|remote|"
    r"screen|monitor|display|showing|on the screen|error message|battery|indicator|light on|is the light|"
    r"food|drink|inside|container|bowl|plate|cup|jar|packet|box|bottle|open|closed|empty|full|half|"
    r"shirt|dress|pants|jeans|jacket|shoe|shoes|sock|socks|clothes|clothing|wearing|outfit|"
    r"compare|difference|which (?:one|is|button|object|side|colour|color)|how many|count|left or right|"
    r"look like|looks like|what kind of|what type of|is this|is it|are these|are there|does this|does it|"
    r"can you check|tell me about|describe (?:the|this|it|my))\b|"
    r"(?:दाग|टूटा|खराब|बटन|स्क्रीन|कपड़े|शर्ट|अंदर क्या|कितने|कौन सा|तुलना|"
    r"daag|toota|tuta|kharab|button|screen|kapde|andar kya|kitne|kaun sa|kis side|kis taraf|kis rang|"
    r"கறை|உடைந்த|பட்டன்|திரை|ஆடை|உள்ளே என்ன|எத்தனை|எந்த|ஒப்பிடு)",
    re.I,
)

_PRONOUN_FOLLOWUP_PATTERNS = re.compile(
    r"\b(?:is it|does it|what colour is it|what color is it|its side|on it|about it|see it|is this|on this|tell me more)\b|"
    r"(?:iska|isme|is par|ispe|yeh kaisa|इसका|इसमें|इस पर|இதன்|இதில்|இது)",
    re.I,
)

_NON_VISUAL_OR_UNSAFE_BLOCK = re.compile(
    r"\b(?:weather|forecast|play (?:some )?music|play a song|tell me a joke|what time is it|"
    r"call (?:my|the police|an ambulance)|send a message|exchange rate|translate|"
    r"directions to|navigate to|route to|safe to cross|cross(?:ing)? the (?:road|street|highway)|"
    r"medical advice|diagnose|diagnosis|prescribe|counterfeit|fake note|real note|who is this person)\b",
    re.I,
)


@dataclass(frozen=True)
class VisualQueryIntent:
    category: VisualQueryCategory
    requires_fresh_frame: bool
    target_object: str | None = None
    target_in_coco: bool | None = None
    refers_to_active_subject: bool = False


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


def is_open_visual_question(query: str | None) -> bool:
    """Return True when an unfamiliar natural question asks about visible image properties."""
    text = _normalize(query)
    if len(text) < 4:
        return False
    if _NON_VISUAL_OR_UNSAFE_BLOCK.search(text):
        return False
    if _GENERAL_VISUAL_QA_PATTERNS.search(text):
        return True
    # Natural English/Hindi/Tamil interrogative visual queries with >= 3 tokens.
    words = text.split()
    if len(words) >= 3 and re.search(
        r"^(?:what|which|where|who|how|am|is|are|does|do|can|could|tell|describe|check|look|show)\b|"
        r"(?:क्यों|क्या|कौन|कैसा|कैसी|कहाँ|कितने|बताओ|बताइए|देखो|"
        r"என்ன|எந்த|எப்படி|எங்கே|எத்தனை|சொல்லு|பாருங்கள்)",
        text,
        re.I,
    ):
        return True
    return False


def classify_visual_query(query: str | None) -> VisualQueryIntent:
    """Classify a natural visual query into a semantic category and frame policy."""
    text = _normalize(query)
    if not text:
        return VisualQueryIntent(category="followup_clarification", requires_fresh_frame=False)

    refers_active = bool(_PRONOUN_FOLLOWUP_PATTERNS.search(text))

    if _HELD_PATTERNS.search(text):
        return VisualQueryIntent(category="held_object", requires_fresh_frame=True, refers_to_active_subject=refers_active)

    if _TEMPORAL_PATTERNS.search(text):
        return VisualQueryIntent(category="temporal_comparison", requires_fresh_frame=True, refers_to_active_subject=True)

    if _COLOR_PATTERNS.search(text):
        explicit_previous = bool(re.search(r"\b(?:previous|earlier)\b", text, re.I))
        return VisualQueryIntent(category="color_appearance", requires_fresh_frame=not explicit_previous, refers_to_active_subject=refers_active)

    loc_match = _LOCATION_PATTERNS.search(text)
    if loc_match:
        raw_target = next((v for v in loc_match.groupdict().values() if v), None)
        canonical, in_coco = _resolve_target(raw_target)
        return VisualQueryIntent(
            category="object_location",
            requires_fresh_frame=True,
            target_object=canonical,
            target_in_coco=in_coco,
            refers_to_active_subject=refers_active,
        )

    if _PRODUCT_PATTERNS.search(text):
        return VisualQueryIntent(category="product_identification", requires_fresh_frame=True, refers_to_active_subject=refers_active)

    if _OCR_PATTERNS.search(text):
        explicit_previous = bool(re.search(r"\b(?:previous|again|earlier|repeat)\b", text, re.I))
        return VisualQueryIntent(category="ocr_text", requires_fresh_frame=not explicit_previous, refers_to_active_subject=refers_active)

    if _REFERENCED_PATTERNS.search(text):
        return VisualQueryIntent(category="referenced_object", requires_fresh_frame=True, refers_to_active_subject=refers_active)

    if _GENERAL_VISUAL_QA_PATTERNS.search(text):
        return VisualQueryIntent(category="general_visual_qa", requires_fresh_frame=True, refers_to_active_subject=refers_active)

    return VisualQueryIntent(category="scene_description", requires_fresh_frame=True, refers_to_active_subject=refers_active)
