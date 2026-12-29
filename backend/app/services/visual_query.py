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
    "counting",
    "spatial_relation",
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
    r"mere haath(?:on)? (?:mein|me|mai)|haath (?:mein|me) (?:kya|kuch)|"
    r"मेरे हाथ(?:ों)? में|हाथ में (?:क्या|कुछ)|"
    r"என் கையில்|கையில் (?:என்ன|ஏதாவது)|en kai(?:yila|yil|la) (?:enna|edhavadhu)",
    re.I,
)

_COLOR_PATTERNS = re.compile(
    r"\b(?:what colou?rs?|which colou?r|colou?r of (?:this|the|it)|is (?:this|it) (?:red|blue|green|black|white|yellow|brown|pink|purple|orange|grey|gray)|"
    r"do these match|do they match)\b|"
    r"(?:iska|yeh|ye|is|kis|kaun ?se) (?:rang|colou?r)|(?:rang|colou?r) kya|कौन सा रंग|कौन से रंग|किस रंग|रंग क्या है|रंग कौन सा|"
    r"என்ன நிறம்|எந்த நிறம்|நிறம் என்ன|நிறம் எது|enna (?:colou?r|niram)|(?:colou?r|niram) enna",
    re.I,
)

_COUNTING_PATTERNS = re.compile(
    r"\b(?:how many|count (?:the )?[a-z]+|number of [a-z]+)\b|"
    r"(?:कितने|कितनी|kitne|kitni)(?!\s*(?:रुपये|रुपए|रुपया|पैसे|rupaye|rupay|rupe|paise|paisa))(?=\s|$)|"
    r"(?:எத்தனை|eththanai|ethana)(?!\s*(?:ரூபாய்|rooba|roobai|ruba|rupees?))(?=\s|$)",
    re.I,
)

_SPATIAL_RELATION_PATTERNS = re.compile(
    r"\b(?:on my left|on my right|to the left|to the right|above (?:the|this|it)|below (?:the|this|it)|"
    r"behind (?:the|this|it)|beside (?:the|this|my)|next to (?:the|this|my)|on the table|under (?:the|this))\b|"
    r"बाईं ओर|दाईं ओर|ऊपर क्या|नीचे क्या|पीछे क्या|इधर|बगल में|இடது|வலது|மேலே|கீழே|பின்னால்",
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
    r"what changed|still there|do you see (?:it|this) now|how about now|like this|better now)\b|"
    r"(?:kya|kia) (?:yeh|ye) wahi (?:cheez|object) hai|ab (?:behtar |saaf )?dikh raha hai|"
    r"क्या अब (?:बेहतर |साफ़ )?दिख रहा है|இப்போது (?:நன்றாக )?தெரிகிறதா",
    re.I,
)

_PRODUCT_PATTERNS = re.compile(
    r"\b(?:product name|what product|which product|medicine name|what medicine|ingredients?|instructions?|directions?|mrp|price|brand|total amount|bill total|grand total)\b|"
    r"सामग्री|निर्देश|कीमत|कुल राशि|दवाई का नाम|दवा का नाम|உள்ளடக்கம்|பயன்படுத்தும் முறை|விலை|மொத்தத்? தொகை|மருந்தின் பெயர்",
    re.I,
)

_OCR_PATTERNS = re.compile(
    r"\b(?:what(?: is|'s| s) (?:written|printed)|read (?:this|it|the |everything|only |aloud|label|sign|bottle|bill|receipt|document)|"
    r"can you read\b|summari[sz]e (?:this|the|that) (?:receipt|document|bill|page|label|menu|letter|text|packet|package|sign)|"
    r"written on (?:its|the|this) (?:side|bottle|label|packet|box|object|appliance|bill|receipt)|ocr|scan text)\b|"
    r"क्या लिखा है|kya likha hai|ispe kya likha|is par kya likha|side (?:par|pe|mein) kya likha|बिल पर|रसीद पर|सारांश|"
    r"என்ன எழுதி|படியுங்கள்|படி|ezhudhi|ezhuthi|eluthi|சுருக்கம்",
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
    r"texture|material|fabric|metal|plastic|wood|glass|leather|cotton|shape|size|pattern|striped|checked|plain|round|rectangular|square|"
    r"button|buttons|dial|knob|switch|control|controls|appliance|microwave|oven|washing machine|kettle|stove|ac|remote|"
    r"screen|monitor|display|showing|on the screen|error message|battery|indicator|light on|is the light|"
    r"food|drink|inside|container|bowl|plate|cup|jar|packet|box|bottle|cap|lid|open|closed|empty|full|half|"
    r"real or (?:a )?(?:picture|photo|drawing|illustration)|is this real|printed picture|"
    r"shirt|dress|pants|jeans|jacket|shoe|shoes|sock|socks|clothes|clothing|wearing|outfit|"
    r"compare|difference|which (?:one|is|button|object|side|colour|color)|how many|count|left or right|on my left|on my right|beside|"
    r"what time do the hands|hands point to|hold the camera|camera steadier|steadier|follow the instructions|"
    r"look like|looks like|what kind of|what type of|is this|is it|is its|are these|are there|does this|does it|"
    r"can you check|tell me about|describe (?:the|this|it|my))\b|"
    r"(?:दाग|टूटा|खराब|बटन|स्क्रीन|कपड़े|शर्ट|अंदर क्या|कितने|कौन सा|तुलना|ढक्कन|"
    r"daag|toota|tuta|kharab|button|screen|kapde|andar kya|kitne|kaun sa|kis side|kis taraf|kis rang|ab dikh raha|dhakkan|"
    r"கறை|உடைந்த|பட்டன்|திரை|ஆடை|உள்ளே என்ன|எத்தனை|எந்த|ஒப்பிடு|மூடி)",
    re.I,
)

_PRONOUN_FOLLOWUP_PATTERNS = re.compile(
    r"\b(?:is it|is its|does it|what colour is it|what color is it|its side|its cap|its lid|on it|beside it|next to it|about it|see it|is this|on this|tell me more)\b|"
    r"(?:iska|isme|is par|ispe|iske paas|yeh kaisa|इसका|इसमें|इस पर|इसके पास|இதன்|இதில்|அதன் அருகில்|இது)",
    re.I,
)

_SAFETY_CRITICAL_REFUSAL_RE = re.compile(
    r"\b(?:safe to cross|cross(?:ing)? (?:this |the |a )?(?:busy )?(?:road|street|highway|intersection|junction|crosswalk|zebra crossing|traffic|lane)|"
    r"(?:can|should) i cross (?:this |the |a )?(?:busy )?(?:road|street|highway|intersection|junction|crosswalk)|"
    r"guarantee (?:it is |this is )?safe to (?:eat|drink|take|consume)|"
    r"safe to (?:eat|drink|consume|take) (?:this|these|the)|"
    r"can i take (?:one|two|three|four|\d+|this|these|a dose)|how many (?:pills|tablets|capsules|drops)|dosage|medical advice|diagnose|prescribe)\b|"
    r"सड़क पार|चौराहा पार|कितनी (?:गोली|दवा)|गोली खा सक|sadak paar|road cross|"
    r"சாலை(?:யை)?(?:க்)? கட|சந்திப்பை(?:க்)? கட|எத்தனை மாத்திரை|மாத்திரை.*எடுத்துக்கொள்ளலாமா",
    re.I,
)


def is_safety_critical_refusal(query: str | None) -> bool:
    """Deterministic pre-tool safety check (Phase L32): prevents printed signs or packaging from
    bypassing road-crossing, medical-dosage, or food-safety refusal guardrails."""
    return bool(query and _SAFETY_CRITICAL_REFUSAL_RE.search(query))


_NON_VISUAL_OR_UNSAFE_BLOCK = re.compile(
    r"\b(?:weather|forecast|play (?:some )?music|play a song|tell me a joke|what time is it|"
    r"call (?:my|the police|an ambulance)|send a message|exchange rate|translate|"
    r"directions to|navigate to|route to|safe to cross|cross(?:ing)? the (?:road|street|highway)|"
    r"medical advice|diagnose|diagnosis|prescribe|counterfeit|fake note|real note|who is this person)\b",
    re.I,
)


FramePolicy = Literal["fresh_frame", "earlier_image", "memory_only", "frame_comparison"]

_DETAILED_PATTERNS = re.compile(
    r"\b(?:in detail|detailed|describe everything|tell me more|more detail|full description)\b|"
    r"विस्तार से|पूरी जानकारी|விரிவாக",
    re.I,
)
_EARLIER_POLICY_PATTERNS = re.compile(
    r"\b(?:previous (?:photo|image|object|frame)|earlier (?:photo|image|object|frame)|"
    r"object i showed you earlier|thing i showed you earlier)\b|"
    r"पिछली तस्वीर|पहले वाली|முந்தைய படம்",
    re.I,
)


@dataclass(frozen=True)
class VisualQueryIntent:
    category: VisualQueryCategory
    requires_fresh_frame: bool
    target_object: str | None = None
    target_in_coco: bool | None = None
    refers_to_active_subject: bool = False
    frame_policy: FramePolicy = "fresh_frame"
    detailed: bool = False


def multilingual_visual_gloss(query: str, language: str) -> str | None:
    """Return a concise English visual-grounding gloss for non-English/code-mixed queries (Phase L8.2).

    Helps quantized 3B VLMs ground spatial directions, held objects, colours, and code-switched
    Hinglish/Tanglish phrasing accurately before composing the localized response.
    """
    text = _normalize(query)
    if not text:
        return None
    low = text.lower()
    # Only emit a gloss when non-ASCII Hindi/Tamil or Hinglish/Tanglish markers are present.
    has_non_ascii = any(ord(ch) > 127 for ch in text)
    has_code_mix = bool(re.search(
        r"\b(?:kya|hai|hain|mein|haath|rang|kis|yeh|ye|yah|ispe|likha|dikh|saamne|paas|wala|kaunsa|"
        r"enna|irukku|theriyuthu|padam|kaiyil|idhu|indha|sollu|ezhuthi)\b",
        low,
    ))
    if not has_non_ascii and not has_code_mix:
        return None

    hints: list[str] = []
    if re.search(r"हाथ|haath|கையில்|kaiyil|kaiyila|kaila", low):
        hints.append("identify the main foreground object shown close to the camera (ignore any person behind it; do not invent a hand if no hand is visible)")
    if re.search(r"बाईं|बाएँ|bain|baayin|left|இடது|idathu", low):
        hints.append("look specifically at the object on the FAR LEFT side of the full image")
    elif re.search(r"दाईं|दाएँ|dain|daayin|right|வலது|valathu", low):
        hints.append("look specifically at the object on the FAR RIGHT side of the full image")
    elif re.search(r"बीच|मध्य|beech|middle|center|centre|நடுவில்", low):
        hints.append("look specifically at the object in the MIDDLE/CENTER of the full image")
    if re.search(r"रंग|rang|colour|color|நிறம்|niram", low):
        hints.append("state the exact visible colour of the main foreground object (ignoring any white, gray, or wooden background surface)")
        if language == "hi":
            hints.append("use exact Hindi colour words: red=लाल, blue=नीला, green=हरा, yellow=पीला, black=काला, white=सफ़ेद, brown=भूरा, orange=नारंगी, purple=बैंगनी, pink=गुलाबी, gray=धूसर")
        elif language == "ta":
            hints.append("use exact Tamil colour words: red=சிவப்பு, blue=நீலம், green=பச்சை, yellow=மஞ்சள், black=கருப்பு, white=வெள்ளை, brown=பழுப்பு, orange=ஆரஞ்சு, purple=ஊதா, pink=இளஞ்சிவப்பு, gray=சாம்பல்")
    if re.search(r"लिखा|likha|எழுதி|ezhuthi|ezhudhi|read|पढ़ो|படி", low):
        hints.append("read the visible printed text accurately")
    if re.search(r"दाग|daag|கறை|टूटा|tuta|toota|உடைந்த", low):
        hints.append("check carefully for any visible stain, crack, or damage")
    if re.search(r"पास|paas|अंधेरी|blur|ab dikh|अब दिख|இப்போது", low):
        hints.append("assess visibility/framing and tell the user if the object is clear now or needs adjustment")
    if re.search(r"बटन|button|பட்டன்", low):
        hints.append("identify the requested appliance button label, colour, and position")
    if not hints:
        hints.append("describe the main visible objects and scene accurately")

    target_name = {"hi": "clear, natural Hindi (Devanagari)", "ta": "clear, natural Tamil (Tamil script)"}.get(language, "concise English")
    return f"Grounded visual task: {'; '.join(hints)}. Answer in {target_name} using accurate everyday object names."


_WAKE_PREFIX = re.compile(
    r"^(?:(?:hey|hi|hello|ok|okay)\s+vision(?:\s+assistant)?|vision\s+assistant|vision|"
    r"हे\s*वि(?:ज\u093c?|ज़)न|ஹே\s*விஷன்|ஏய்\s*விஷன்)(?:[\s,.:;!?-]+|$)",
    re.I | re.U,
)


def _normalize(text: str | None) -> str:
    cleaned = unicodedata.normalize("NFKC", text or "").strip()
    stripped = _WAKE_PREFIX.sub("", cleaned, count=1).strip()
    if stripped:
        cleaned = stripped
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
    if (
        _HELD_PATTERNS.search(text)
        or _COLOR_PATTERNS.search(text)
        or _OCR_PATTERNS.search(text)
        or _PRODUCT_PATTERNS.search(text)
        or _TEMPORAL_PATTERNS.search(text)
        or _LOCATION_PATTERNS.search(text)
    ):
        return True
    # Natural English/Hindi/Tamil/Hinglish/Tanglish interrogative visual queries with >= 3 tokens.
    words = text.split()
    if len(words) >= 3 and re.search(
        r"^(?:what|which|where|who|how|am|is|are|does|do|can|could|tell|describe|check|look|show|read)\b|"
        r"\b(?:kya|kis|kaun|kaha|kahan|kitne|batao|dikh|enna|irukku|irukka|edhavadhu|ezhudhi|ezhuthi)\b|"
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
    detailed = bool(_DETAILED_PATTERNS.search(text))
    earlier_ref = bool(_EARLIER_POLICY_PATTERNS.search(text))
    default_policy: FramePolicy = "earlier_image" if earlier_ref else "fresh_frame"

    if _HELD_PATTERNS.search(text):
        return VisualQueryIntent(category="held_object", requires_fresh_frame=not earlier_ref, refers_to_active_subject=refers_active, frame_policy=default_policy, detailed=detailed)

    if _TEMPORAL_PATTERNS.search(text):
        return VisualQueryIntent(category="temporal_comparison", requires_fresh_frame=True, refers_to_active_subject=True, frame_policy="frame_comparison", detailed=detailed)

    # Check document/OCR reading before generic counting/colour so queries like
    # "इस बिल पर कुल राशि कितनी है?" or "What is the total amount on this bill?"
    # always route to structured OCR instead of object counting!
    if _PRODUCT_PATTERNS.search(text):
        return VisualQueryIntent(category="product_identification", requires_fresh_frame=not earlier_ref, refers_to_active_subject=refers_active, frame_policy=default_policy, detailed=detailed)

    if _OCR_PATTERNS.search(text):
        explicit_previous = earlier_ref or bool(re.search(r"\b(?:previous|again|earlier|repeat)\b", text, re.I))
        return VisualQueryIntent(category="ocr_text", requires_fresh_frame=not explicit_previous, refers_to_active_subject=refers_active, frame_policy="earlier_image" if explicit_previous else "fresh_frame", detailed=detailed)

    if _COLOR_PATTERNS.search(text):
        explicit_previous = earlier_ref or bool(re.search(r"\b(?:previous|earlier)\b", text, re.I))
        return VisualQueryIntent(category="color_appearance", requires_fresh_frame=not explicit_previous, refers_to_active_subject=refers_active, frame_policy="earlier_image" if explicit_previous else "fresh_frame", detailed=detailed)

    if _COUNTING_PATTERNS.search(text):
        return VisualQueryIntent(category="counting", requires_fresh_frame=not earlier_ref, refers_to_active_subject=refers_active, frame_policy=default_policy, detailed=detailed)

    if _SPATIAL_RELATION_PATTERNS.search(text):
        return VisualQueryIntent(category="spatial_relation", requires_fresh_frame=not earlier_ref, refers_to_active_subject=refers_active, frame_policy=default_policy, detailed=detailed)

    loc_match = _LOCATION_PATTERNS.search(text)
    if loc_match:
        raw_target = next((v for v in loc_match.groupdict().values() if v), None)
        canonical, in_coco = _resolve_target(raw_target)
        return VisualQueryIntent(
            category="object_location",
            requires_fresh_frame=not earlier_ref,
            target_object=canonical,
            target_in_coco=in_coco,
            refers_to_active_subject=refers_active,
            frame_policy=default_policy,
            detailed=detailed,
        )

    if _REFERENCED_PATTERNS.search(text):
        return VisualQueryIntent(category="referenced_object", requires_fresh_frame=not earlier_ref, refers_to_active_subject=refers_active, frame_policy=default_policy, detailed=detailed)

    if _GENERAL_VISUAL_QA_PATTERNS.search(text):
        return VisualQueryIntent(category="general_visual_qa", requires_fresh_frame=not earlier_ref, refers_to_active_subject=refers_active, frame_policy=default_policy, detailed=detailed)

    return VisualQueryIntent(category="scene_description", requires_fresh_frame=not earlier_ref, refers_to_active_subject=refers_active, frame_policy=default_policy, detailed=detailed)
