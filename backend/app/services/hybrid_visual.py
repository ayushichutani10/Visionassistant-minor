"""Hybrid visual intelligence orchestrator (Phases L1.2–L1.6 & L2).

Combines fast YOLO11n object detection, OpenCV hand-aware localization, HSV colour
analysis, Tesseract OCR hints, bounded conversational visual memory, and the local
Vision-Language Model (VLM) provider into concise, honest EN/HI/TA spoken responses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from PIL import Image

from ..coco_labels import COCO_LABELS
from ..language import Language, message
from ..schemas import BoundingBox, DetectedObject, DetectionResult
from .continuous_vision import compute_dhash
from .grounding_guard import validate_vlm_answer
from .hand_localization import (
    ForegroundColourEvidence,
    analyze_dominant_colour,
    chromatic_colour_distribution,
    chromatic_foreground_stats,
    default_center_focus_region,
    detect_hand_regions,
    foreground_background_colour_evidence,
    is_plain_empty_surface,
    locate_foreground_object_box,
    select_held_object_candidates,
)
from .image_quality import assess_image_quality
from .spatial_reasoning import (
    analyze_spatial_layout,
    count_objects_from_detections,
    extract_spatial_side,
    format_spatial_context_for_vlm,
    spatial_band_box,
)
from .visual_intelligence import assess_object_certainty, describe_scene_evidence
from .visual_memory import EvidenceSource, VisualMemory
from .visual_query import (
    VisualQueryCategory,
    VisualQueryIntent,
    classify_visual_query,
    multilingual_visual_gloss,
)
from .vlm_provider import ContextualVisualProvider, load_vlm_provider

_POS_EN = {"left": "on your left", "center": "in the center", "right": "on your right"}

_CHROMATIC_MENTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("red", re.compile(r"\bred\b|लाल|சிவப்பு", re.I)),
    ("orange", re.compile(r"\borange\b|नारंगी|ऑरेंज|ஆரஞ்சு", re.I)),
    ("yellow", re.compile(r"\byellow\b|पीला|पीले|पीली|மஞ்சள்", re.I)),
    ("green", re.compile(r"\bgreen\b|हरा|हरे|हरी|பச்சை", re.I)),
    ("blue", re.compile(r"\bblue\b|नीला|नीले|नीली|நீல", re.I)),
    ("purple", re.compile(r"\b(?:purple|violet)\b|बैंगनी|ஊதா", re.I)),
    ("pink", re.compile(r"\bpink\b|गुलाबी|இளஞ்சிவப்பு", re.I)),
)

_ADJACENT_HUES: dict[str, frozenset[str]] = {
    "red": frozenset({"red", "orange", "pink"}),
    "orange": frozenset({"orange", "red", "yellow"}),
    "yellow": frozenset({"yellow", "orange", "green"}),
    "green": frozenset({"green", "yellow", "blue"}),
    "blue": frozenset({"blue", "green", "purple"}),
    "purple": frozenset({"purple", "blue", "pink"}),
    "pink": frozenset({"pink", "red", "purple"}),
}


_NEUTRAL_WHITE_GRAY_RE = re.compile(
    r"\b(?:white|gray|grey)\b|வெள்ளை|சாம்பல்|सफ़ेद|सफेद|धूसर",
    re.I,
)


def _has_background_colour_contamination(
    vlm_text: str,
    image: Image.Image,
    region: BoundingBox | None,
    *,
    requested_side: str | None,
    fg_ev: ForegroundColourEvidence | None = None,
) -> bool:
    """Return True when the VLM reports a neutral background colour (white/gray) while the
    foreground object inside `region` is clearly a distinct chromatic colour.

    Strictly preserves genuinely white objects (e.g. white shirt on dark wood, white cup on
    blue cloth, or white shirt with a small logo).
    """
    if not _NEUTRAL_WHITE_GRAY_RE.search(vlm_text):
        return False
    # If the VLM already named a chromatic colour alongside white/gray (e.g., "blue and white"), keep it.
    if any(pat.search(vlm_text) for _, pat in _CHROMATIC_MENTION_PATTERNS):
        return False

    if requested_side is not None:
        chrom_col, chrom_ratio = chromatic_foreground_stats(image, region)
        return chrom_col is not None and chrom_ratio >= 0.15

    ev = fg_ev if fg_ev is not None else foreground_background_colour_evidence(image, region)
    if not ev.fg_chromatic_dist or not ev.box_chromatic_dist:
        return False
    fg_dom_col, fg_dom_frac = max(ev.fg_chromatic_dist.items(), key=lambda kv: kv[1])
    box_dom_frac = ev.box_chromatic_dist.get(fg_dom_col, 0.0)
    fg_white_gray = ev.fg_colour_dist.get("white", 0.0) + ev.fg_colour_dist.get("gray", 0.0)

    # Neutral table/wall background with a strongly chromatic foreground object:
    if (
        ev.bg_white_gray_ratio >= 0.50
        and fg_dom_frac >= 0.45
        and box_dom_frac >= 0.18
        and fg_white_gray < 0.25
    ):
        return True
    # Even on non-uniform backgrounds, if the focused foreground is overwhelmingly chromatic
    # (>= 35% of the entire box and >= 65% of foreground pixels, with < 15% white/gray foreground):
    if fg_dom_frac >= 0.65 and box_dom_frac >= 0.35 and fg_white_gray < 0.15:
        return True
    return False


_INTERMEDIATE_HUE_PAIRS: dict[frozenset[str], str] = {
    frozenset({"red", "yellow"}): "orange",
    frozenset({"red", "blue"}): "purple",
    frozenset({"blue", "yellow"}): "green",
}

_ANY_COLOUR_WORD_RE = re.compile(
    r"(?:\b(?:red|orange|yellow|green|blue|purple|violet|pink|brown|black|white|gr[ae]y|"
    r"silver|gold|golden|beige|cream|navy|maroon|teal|cyan|turquoise|magenta|indigo|tan|"
    r"multicolou?r(?:ed)?|dark|light|laal|lal|neela|nila|hara|peela|pila|kala|kaala|safed|"
    r"bhoora|bhura|narangi|gulabi|baingani|sivappu|neelam|pachai|manjal|karuppu|vellai|oodha|pazhuppu)\b|"
    r"लाल|नारंगी|संतरी|केसरिया|पीला|पीले|पीली|हरा|हरे|हरी|नीला|नीले|नीली|बैंगनी|जामुनी|"
    r"गुलाबी|भूरा|भूरे|भूरी|काला|काले|काली|सफ़ेद|सफेद|धूसर|स्लेटी|"
    r"சிவப்பு|ஆரஞ்சு|மஞ்சள்|பச்சை|நீல|நீலம்|ஊதா|இளஞ்சிவப்பு|பழுப்பு|கருப்பு|வெள்ளை|சாம்பல்)",
    re.I,
)

_COLOR_MATCH_QUERY_RE = re.compile(r"\b(?:do these match|do they match|match each other)\b", re.I)


def _has_clear_colour_contradiction(
    vlm_text: str,
    image: Image.Image,
    region: BoundingBox | None,
    *,
    fg_ev: ForegroundColourEvidence | None = None,
) -> bool:
    """Return True when the VLM's chromatic colour claim clearly contradicts measured pixel evidence:

    1) Single chromatic colour claim with <2% pixel support (incl. adjacent hues) while an
       unrelated chromatic colour strongly dominates (>=22%) the focused region.
    2) Two-primary compound claim (e.g. Hindi 'लाल-पीले' / 'red-yellow') where NEITHER claimed
       primary has >=5% pixel support while their exact intermediate hue (e.g. orange) strongly
       dominates (>=30% of focus box and >=55% of foreground pixels). Preserves genuinely
       multi-coloured objects where both claimed hues are actually present.
    """
    claimed = [name for name, pat in _CHROMATIC_MENTION_PATTERNS if pat.search(vlm_text)]
    if not claimed:
        return False
    dist = chromatic_colour_distribution(image, region)
    if not dist:
        return False

    if len(claimed) == 1:
        dom_col, dom_frac = max(dist.items(), key=lambda kv: kv[1])
        if dom_frac < 0.22:
            return False
        neighbors = _ADJACENT_HUES.get(claimed[0], frozenset({claimed[0]}))
        if dom_col in neighbors:
            return False
        claimed_support = sum(dist.get(c, 0.0) for c in neighbors)
        return claimed_support < 0.02

    if len(claimed) == 2:
        intermediate = _INTERMEDIATE_HUE_PAIRS.get(frozenset(claimed))
        if intermediate is None:
            return False
        if dist.get(claimed[0], 0.0) >= 0.05 or dist.get(claimed[1], 0.0) >= 0.05:
            return False
        ev = fg_ev if fg_ev is not None else foreground_background_colour_evidence(image, region)
        return dist.get(intermediate, 0.0) >= 0.30 and ev.fg_chromatic_dist.get(intermediate, 0.0) >= 0.55

    return False


def _is_malformed_colour_reply(vlm_text: str, query: str, *, is_uncertain: bool) -> bool:
    """Return True when a colour query gets a non-uncertain reply with zero recognized colour words
    (e.g., corrupted Tamil/Hindi non-colour tokens from a 3B VLM)."""
    if is_uncertain or _COLOR_MATCH_QUERY_RE.search(query or ""):
        return False
    return not bool(_ANY_COLOUR_WORD_RE.search(vlm_text or ""))


def _vlm_colour_matches_strong_evidence(vlm_text: str, fg_ev: ForegroundColourEvidence) -> bool:
    """Return True when the VLM named a chromatic colour strongly supported by foreground pixels."""
    claimed = [name for name, pat in _CHROMATIC_MENTION_PATTERNS if pat.search(vlm_text)]
    if not claimed or not fg_ev.fg_chromatic_dist:
        return False
    for col in claimed:
        neighbors = _ADJACENT_HUES.get(col, frozenset({col}))
        fg_support = sum(fg_ev.fg_chromatic_dist.get(c, 0.0) for c in neighbors)
        box_support = sum(fg_ev.box_chromatic_dist.get(c, 0.0) for c in neighbors)
        if fg_support >= 0.45 and box_support >= 0.20:
            return True
    return False


@dataclass(frozen=True)
class HybridVisualOutcome:
    spoken_text: str
    query_category: VisualQueryCategory
    model_used: str
    focus_region: BoundingBox | None
    hand_regions: tuple[BoundingBox, ...]
    uncertain: bool = False
    evidence_source: EvidenceSource = "vlm_description"
    camera_guidance: str | None = None
    needs_clarification: bool = False
    recapture_reason: Literal["blurry", "too_dark", "too_bright"] | None = None


def _article_en(label: str) -> str:
    return f"{'an' if label[0].lower() in 'aeiou' else 'a'} {label}"


def _localized_label(label: str, lang: Language) -> str:
    return COCO_LABELS.get(label, {}).get(lang, label)


def _mean_brightness(image: Image.Image) -> float:
    gray = image.convert("L")
    hist = gray.histogram()
    total = max(1, sum(hist))
    return sum(i * c for i, c in enumerate(hist)) / total


def _dark_image_message(lang: Language, *, held: bool = False) -> str:
    if held:
        if lang == "hi":
            return "तस्वीर बहुत अंधेरी है, इसलिए मैं आपके हाथ की वस्तु नहीं पहचान पा रहा हूँ। कृपया बेहतर रोशनी में आकर दोबारा पूछें।"
        if lang == "ta":
            return "படம் மிகவும் இருட்டாக இருப்பதால் உங்கள் கையில் உள்ள பொருளை அடையாளம் காண முடியவில்லை. தயவுசெய்து வெளிச்சமான இடத்தில் மீண்டும் முயற்சிக்கவும்."
        return "The image is too dark to identify what is in your hand. Please move towards better lighting and try again."
    if lang == "hi":
        return "तस्वीर बहुत अंधेरी है, इसलिए मैं स्पष्ट रूप से नहीं देख पा रहा हूँ। कृपया बेहतर रोशनी में आकर दोबारा प्रयास करें।"
    if lang == "ta":
        return "படம் மிகவும் இருட்டாக இருப்பதால் தெளிவாகப் பார்க்க முடியவில்லை. தயவுசெய்து வெளிச்சமான இடத்தில் மீண்டும் முயற்சிக்கவும்."
    return "The image is too dark to see clearly. Please move towards better lighting and try again."


def _overexposed_image_message(lang: Language) -> str:
    if lang == "hi":
        return "तस्वीर बहुत अधिक उजली या ओवरएक्सपोज़्ड है, इसलिए कुछ स्पष्ट दिखाई नहीं दे रहा है। कृपया सीधी रोशनी से दूर हटकर दोबारा कोशिश करें।"
    if lang == "ta":
        return "படம் மிகவும் பிரகாசமாக இருப்பதால் எதையும் தெளிவாகப் பார்க்க முடியவில்லை. தயவுசெய்து நேரடி வெளிச்சத்திலிருந்து விலகி மீண்டும் முயற்சிக்கவும்."
    return "The image is too bright or overexposed to see clearly. Please move away from direct light and try again."


def _empty_surface_held_message(lang: Language) -> str:
    if lang == "hi":
        return "मुझे तस्वीर में कोई हाथ या हाथ में पकड़ी गई वस्तु दिखाई नहीं दे रही है—केवल एक खाली सतह दिख रही है। कृपया वस्तु को कैमरे के सामने बीच में लाएँ।"
    if lang == "ta":
        return "படத்தில் கையோ கையில் பிடித்த பொருளோ தெரியவில்லை—வெற்று மேற்பரப்பு மட்டுமே தெரிகிறது. தயவுசெய்து பொருளை கேமராவிற்கு முன் நடுவில் காட்டுங்கள்."
    return "I cannot see a hand or a held object in view—only a plain empty surface is visible. Please hold the item centered and slightly closer to the camera."


def _summarize_detections(detections: list[DetectedObject], *, min_conf: float = 0.45) -> str | None:
    confident = [obj for obj in detections if obj.confidence >= min_conf]
    if not confident:
        return None
    parts = [f"{obj.label} ({obj.position}, {obj.confidence:.2f})" for obj in confident[:6]]
    return ", ".join(parts)


def _select_vlm_crop(
    image: Image.Image,
    focus_region: BoundingBox | None,
    *,
    prefer_crop: bool,
) -> tuple[Image.Image, bool]:
    if not prefer_crop or focus_region is None:
        return image, False
    w, h = image.size
    box_w = focus_region.x_max - focus_region.x_min
    box_h = focus_region.y_max - focus_region.y_min
    area_ratio = (box_w * box_h) / max(1.0, float(w * h))
    # Only crop when the focus box is meaningfully localized (15%..80% of frame)
    # so we never cut off wide objects or degenerate tiny slivers.
    if area_ratio < 0.15 or area_ratio > 0.80:
        return image, False
    pad_x = box_w * 0.12
    pad_y = box_h * 0.12
    x1 = max(0, int(focus_region.x_min - pad_x))
    y1 = max(0, int(focus_region.y_min - pad_y))
    x2 = min(w, max(x1 + 2, int(focus_region.x_max + pad_x)))
    y2 = min(h, max(y1 + 2, int(focus_region.y_max + pad_y)))
    return image.crop((x1, y1, x2, y2)), True


def _compose_held_object_response(
    analysis,
    lang: Language,
    vlm_description: str | None = None,
    *,
    image: Image.Image | None = None,
) -> tuple[str, bool]:
    if vlm_description:
        return vlm_description, False

    if analysis.held_candidates:
        top = analysis.held_candidates[0]
        tier = assess_object_certainty(top.label, top.confidence)
        local_label = _localized_label(top.label, lang)
        where = _POS_EN[top.position] if lang == "en" else message(lang, top.position)
        if tier == "confident":
            if lang == "hi":
                return f"आपके हाथ के पास {where} {local_label} दिखाई दे रहा है।", False
            if lang == "ta":
                return f"உங்கள் கை அருகே {where} {local_label} தெரிகிறது.", False
            return f"It looks like you are holding {_article_en(top.label)} {where}.", False
        if lang == "hi":
            return (
                f"आपके हाथ में मौजूद वस्तु की पहचान पूरी तरह निश्चित नहीं है। यह शायद {local_label} हो सकता है, "
                "या यह मेरी पहचान सूची से बाहर की कोई सामान्य वस्तु हो सकती है। कृपया इसे थोड़ा पास लाएँ।"
            ), True
        if lang == "ta":
            return (
                f"உங்கள் கையில் உள்ள பொருளை என்னால் உறுதியாக அடையாளம் காண முடியவில்லை. இது ஒருவேளை {local_label} ஆக இருக்கலாம், "
                "அல்லது என் அடையாளப் பட்டியலுக்கு அப்பாற்பட்ட அன்றாடப் பொருளாகவும் இருக்கலாம். சற்று அருகில் கொண்டு வாருங்கள்."
            ), True
        return (
            f"I cannot confidently identify the object in your hand. It might be {_article_en(top.label)}, "
            "or it could be an everyday item outside my local object list. Please bring it slightly closer to the camera."
        ), True

    if image is not None and _mean_brightness(image) < 35.0:
        return _dark_image_message(lang, held=True), True

    # Never report the user (`person`) as the held object!
    if analysis.person_visible:
        if lang == "hi":
            return (
                "मैं आपको देख सकता हूँ, लेकिन आपके हाथ में मौजूद वस्तु की पक्की पहचान नहीं कर पा रहा हूँ। "
                "कृपया इसे कैमरे के थोड़ा पास और साफ़ पृष्ठभूमि के सामने लाएँ।"
            ), True
        if lang == "ta":
            return (
                "உங்களைப் பார்க்க முடிகிறது, ஆனால் உங்கள் கையில் உள்ள பொருளை என்னால் உறுதியாக அடையாளம் காண முடியவில்லை. "
                "தயவுசெய்து அதை கேமராவிற்கு சற்று அருகில் கொண்டு வாருங்கள்."
            ), True
        return (
            "I can see you, but I cannot confidently identify the object in your hand. "
            "Please bring it slightly closer to the camera."
        ), True

    if lang == "hi":
        return "मुझे आपके हाथ में कोई पहचाने जाने योग्य वस्तु स्पष्ट रूप से दिखाई नहीं दे रही है। कृपया वस्तु को कैमरे के सामने थोड़ा पास लाएँ।", True
    if lang == "ta":
        return "உங்கள் கையில் அடையாளம் காணக்கூடிய பொருள் எதுவும் தெளிவாகத் தெரியவில்லை. தயவுசெய்து பொருளை கேமராவிற்கு முன் சற்று அருகில் காட்டுங்கள்.", True
    return "I cannot clearly see an identifiable object in your hand. Please hold it centered and slightly closer to the camera.", True


def _compose_object_location_response(
    intent: VisualQueryIntent,
    detections: list[DetectedObject],
    lang: Language,
) -> tuple[str, bool]:
    target = intent.target_object
    if not target:
        return describe_scene_evidence(detections, lang), False

    matches = [obj for obj in detections if obj.label == target]
    local_target = _localized_label(target, lang)
    if matches:
        top = matches[0]
        where = _POS_EN[top.position] if lang == "en" else message(lang, top.position)
        tier = assess_object_certainty(top.label, top.confidence)
        if tier == "confident":
            if lang == "hi":
                return f"{local_target} {where} दिखाई दे रहा है।", False
            if lang == "ta":
                return f"{local_target} {where} தெரிகிறது.", False
            return f"I can see a {target} {where}.", False
        if lang == "hi":
            return f"{where} शायद {local_target} है, लेकिन मैं पूरी तरह निश्चित नहीं हूँ।", True
        if lang == "ta":
            return f"{where} ஒருவேளை {local_target} இருக்கலாம், ஆனால் உறுதியாகத் தெரியவில்லை.", True
        return f"There might be a {target} {where}, though I am not completely sure.", True

    if intent.target_in_coco is False:
        if lang == "hi":
            return f"मैं अभी अपने स्थानीय मॉडल से {local_target} को विश्वसनीय रूप से नहीं पहचान सकता। कृपया स्थानीय विज़न-लैंग्वेज मॉडल सक्षम करें या इसे थोड़ा पास दिखाएँ।", True
        if lang == "ta":
            return f"எனது தற்போதைய உள்ளூர் மாதிரியால் {local_target} பொருளை நம்பகமாகக் கண்டறிய முடியாது.", True
        return f"I cannot reliably search for {target} because it is outside my current local object vocabulary.", True

    if lang == "hi":
        return f"मुझे वर्तमान कैमरा दृश्य में {local_target} दिखाई नहीं दे रहा है। कृपया कैमरा धीरे-धीरे घुमाएँ।", False
    if lang == "ta":
        return f"தற்போதைய கேமரா காட்சியில் {local_target} தெரியவில்லை. கேமராவை மெதுவாகத் திருப்பிப் பாருங்கள்.", False
    return f"I cannot see a {target} in the current camera view. Try panning the camera slowly.", False


def _compose_temporal_response(
    current: list[DetectedObject],
    previous: list[DetectedObject],
    lang: Language,
) -> tuple[str, bool]:
    curr_non_person = [o.label for o in current if o.label != "person" and assess_object_certainty(o.label, o.confidence) == "confident"]
    prev_non_person = [o.label for o in previous if o.label != "person" and assess_object_certainty(o.label, o.confidence) == "confident"]

    if not curr_non_person:
        if any(o.label == "person" for o in current):
            if lang == "hi":
                return "मैं आपको देख सकता हूँ, लेकिन वह वस्तु अभी स्पष्ट रूप से दिखाई नहीं दे रही है। कृपया इसे थोड़ा पास लाएँ।", True
            if lang == "ta":
                return "உங்களைப் பார்க்க முடிகிறது, ஆனால் அந்தப் பொருள் இன்னும் தெளிவாகத் தெரியவில்லை. சற்று அருகில் காட்டுங்கள்.", True
            return "I can see you, but I still cannot clearly identify the object. Please hold it slightly closer to the camera.", True
        return message(lang, "objects_empty"), True

    if prev_non_person and (set(curr_non_person) == set(prev_non_person) or prev_non_person[0] in curr_non_person):
        matched_label = prev_non_person[0]
        label = _localized_label(matched_label, lang)
        if lang == "hi":
            return f"हाँ, वही {label} अभी भी दिखाई दे रहा है।", False
        if lang == "ta":
            return f"ஆம், அதே {label} இப்போதும் தெரிகிறது.", False
        return f"Yes, I can still see the same {matched_label}.", False

    label = _localized_label(curr_non_person[0], lang)
    if prev_non_person:
        prev_label = _localized_label(prev_non_person[0], lang)
        if lang == "hi":
            return f"नहीं, अब यह बदला हुआ लगता है। पहले {prev_label} था, और अब {label} दिखाई दे रहा है।", False
        if lang == "ta":
            return f"இல்லை, இப்போது மாறியுள்ளது. முன்பு {prev_label} தெரிந்தது, இப்போது {label} தெரிகிறது.", False
        return f"No, it looks different now. Earlier I saw a {prev_non_person[0]}, and now I can see {_article_en(curr_non_person[0])}.", False

    if lang == "hi":
        return f"हाँ, अब मुझे {label} दिखाई दे रहा है।", False
    if lang == "ta":
        return f"ஆம், இப்போது {label} தெரிகிறது.", False
    return f"Yes, I can now see {_article_en(curr_non_person[0])}.", False


def _mirror_position(pos: str, mirrored: bool) -> str:
    if not mirrored:
        return pos
    return {"left": "right", "right": "left"}.get(pos, pos)


def evaluate_contextual_scene(
    query: str,
    detection_result: DetectionResult,
    language: Language,
    *,
    image: Image.Image | None = None,
    previous_objects: list[DetectedObject] | None = None,
    conversation_history: tuple[tuple[str, str], ...] = (),
    visual_memory: VisualMemory | None = None,
    ocr_text: str | None = None,
    quality_notes: tuple[str, ...] = (),
    mirrored: bool = False,
    vlm_provider: ContextualVisualProvider | None = None,
    vlm_timeout_seconds: float = 18.0,
) -> HybridVisualOutcome | None:
    """Orchestrate YOLO, OpenCV hand/colour/quality analysis, visual memory, and local VLM reasoning."""
    intent = classify_visual_query(query)
    if intent.category in {"ocr_text", "product_identification", "followup_clarification"}:
        return None

    # Phase A37 & A45.1: Evidence-aware scene-epoch context isolation prevents stale visual
    # observations from pre-scene-switch turns from leaking into new-scene follow-ups or
    # immediate post-switch temporal confirmation queries, while preserving legitimate
    # current-scene context and explicit historical lookups.
    frame_dhash = compute_dhash(image) if image is not None else None
    dhash_dist = (
        visual_memory.dhash_distance(frame_dhash)
        if (visual_memory is not None and frame_dhash is not None)
        else None
    )
    scene_switched = bool(
        visual_memory is not None
        and frame_dhash is not None
        and visual_memory.is_context_switched(frame_dhash)
    )
    if visual_memory is not None and frame_dhash is not None:
        visual_memory.current_frame_dhash = frame_dhash
    if intent.frame_policy == "earlier_image" and visual_memory is not None:
        effective_history = visual_memory.historical_pairs()
    elif scene_switched and intent.category != "temporal_comparison":
        effective_history = ()
    elif visual_memory is not None and visual_memory.turns:
        effective_history = visual_memory.as_pairs(current_scene_only=True)
    else:
        effective_history = conversation_history

    # Phase L3.5: Conservative multi-object reference clarification when genuinely ambiguous.
    if visual_memory is not None and intent.refers_to_active_subject and not scene_switched:
        ref = visual_memory.resolve_reference(query)
        if ref.needs_clarification and ref.clarification_prompt:
            return HybridVisualOutcome(
                spoken_text=ref.clarification_prompt.get(language, ref.clarification_prompt["en"]),
                query_category=intent.category,
                model_used="Conversational Reference Resolver",
                focus_region=None,
                hand_regions=(),
                uncertain=True,
                evidence_source="uncertain",
                needs_clarification=True,
            )

    provider = vlm_provider if vlm_provider is not None else load_vlm_provider()

    # Keep fast YOLO scene_description path untouched when local VLM is disabled.
    if intent.category == "scene_description" and not (provider.enabled and image is not None):
        return None

    detections = [
        obj.model_copy(update={"position": _mirror_position(obj.position, mirrored)})
        if mirrored else obj
        for obj in detection_result.objects
    ]
    # Phase A14 optimization: only run OpenCV HSV skin-mask hand localization when the
    # question actually involves held/referenced objects, colours, or general foreground focus.
    needs_hands = intent.category in {"held_object", "referenced_object", "color_appearance", "general_visual_qa"}
    person_boxes = [obj.bounding_box for obj in detections if obj.label == "person"]
    hand_regions = detect_hand_regions(image, person_boxes=person_boxes) if (image is not None and needs_hands) else []
    hand_boxes = tuple(r.hand_box for r in hand_regions)
    det_summary = _summarize_detections(detections)

    # Phase A2 & A3: 2D camera-relative spatial layout (never claims metric depth).
    spatial_summaries, spatial_relations = analyze_spatial_layout(
        detections, detection_result.image_size, mirrored=mirrored
    )
    spatial_hint = format_spatial_context_for_vlm(spatial_summaries, spatial_relations)

    # Phase L5.1, L23 & A6: Measurable image-quality & camera-positioning assessment (mirrored-aware).
    q_report = assess_image_quality(image, detections, mirrored=mirrored) if image is not None else None
    camera_guidance = q_report.guidance(language) if q_report is not None else None
    merged_quality = tuple(dict.fromkeys((*quality_notes, *(q_report.warnings if q_report else ()))))

    def _guard_vlm(
        raw_desc: str,
        default_uncertain: bool,
        *,
        fallback_text: str | None = None,
    ) -> tuple[str, bool]:
        g = validate_vlm_answer(
            raw_desc,
            query,
            language,
            mean_brightness=q_report.mean_brightness if q_report else None,
            laplacian_variance=q_report.laplacian_variance if q_report else None,
            memory=visual_memory,
            detected_objects=tuple(o.label for o in detections),
            fallback_text=fallback_text,
        )
        return g.text, (default_uncertain or g.uncertain)

    # Phase L8.2 & A22: Multilingual visual-grounding anchor + high-confidence localized labels only.
    lang_gloss = multilingual_visual_gloss(query, language)
    confident_dets = [o for o in detections if o.confidence >= 0.48]
    if lang_gloss and confident_dets and language in {"hi", "ta"} and intent.category != "color_appearance":
        localized_hints = ", ".join(
            f"{o.label}={_localized_label(o.label, language)} ({o.position})"
            for o in confident_dets[:4]
        )
        lang_gloss = f"{lang_gloss} Verified localized terms: {localized_hints}."

    def _with_gloss(base_hint: str) -> str:
        parts = [base_hint]
        if scene_switched and intent.category != "temporal_comparison":
            parts.append("New camera view detected: answer strictly from the CURRENT image without reusing attributes from earlier objects")
        if re.search(r"\b(?:cap|lid|open|closed|uncapped|empty|full)\b|ढक्कन|खुला|बंद|மூடி|திறந்து", query, re.I):
            parts.append("Inspect the top opening/cap or interior closely; state clearly if a solid cap is closed on top or if the opening is visibly open, or say honestly if unclear")
        if re.search(r"\b(?:real or|illustration|drawing|picture of|printed|screen)\b", query, re.I):
            parts.append("Distinguish clearly between a physical 3D object and a printed picture, drawing, or screen image")
        if spatial_hint and intent.category in {"spatial_relation", "object_location", "counting", "general_visual_qa"}:
            parts.append(spatial_hint)
        if lang_gloss:
            parts.append(lang_gloss)
        return ". ".join(parts)

    # Immediate honest quality short-circuits so we never waste VLM inference or hallucinate
    # on pitch-dark/covered-lens or severely overexposed clipped-white frames.
    if image is not None and (
        (q_report is not None and q_report.severely_underexposed)
        or (_mean_brightness(image) < 22.0 and (q_report is None or q_report.laplacian_variance < 150.0))
    ):
        is_held = intent.category in {"held_object", "referenced_object"}
        return HybridVisualOutcome(
            spoken_text=_dark_image_message(language, held=is_held),
            query_category=intent.category,
            model_used="Image Quality Guard (Low Lighting)",
            focus_region=default_center_focus_region(detection_result.image_size.width, detection_result.image_size.height),
            hand_regions=hand_boxes,
            uncertain=True,
            evidence_source="uncertain",
            camera_guidance=camera_guidance,
            recapture_reason="too_dark",
        )

    if image is not None and q_report is not None and q_report.severely_overexposed:
        return HybridVisualOutcome(
            spoken_text=_overexposed_image_message(language),
            query_category=intent.category,
            model_used="Image Quality Guard (Overexposed)",
            focus_region=default_center_focus_region(detection_result.image_size.width, detection_result.image_size.height),
            hand_regions=hand_boxes,
            uncertain=True,
            evidence_source="uncertain",
            camera_guidance=camera_guidance,
            recapture_reason="too_bright",
        )

    # Phase A2: Dedicated evidence-based object counting (YOLO + VLM verification when non-COCO or uncertain).
    if intent.category == "counting":
        cnt = count_objects_from_detections(query, detections, language)
        if (cnt.needs_vlm_verification or not detections) and provider.enabled and image is not None:
            vlm_res = provider.answer_visual_question(
                image,
                query,
                language=language,
                focus_hint=_with_gloss("Count ONLY clearly visible items matching the user's question; never guess occluded items"),
                used_crop=False,
                conversation_history=effective_history,
                detected_summary=det_summary,
                ocr_text=ocr_text,
                quality_notes=merged_quality,
                detailed=intent.detailed,
                timeout_seconds=vlm_timeout_seconds,
            )
            if vlm_res is not None:
                safe_text, is_unc = _guard_vlm(vlm_res.description, vlm_res.confidence_band == "uncertain")
                return HybridVisualOutcome(
                    spoken_text=safe_text,
                    query_category="counting",
                    model_used=f"YOLO11n + {vlm_res.model} (Counting)",
                    focus_region=None,
                    hand_regions=(),
                    uncertain=is_unc,
                    evidence_source="uncertain" if is_unc else "vlm_description",
                    camera_guidance=camera_guidance,
                )
        return HybridVisualOutcome(
            spoken_text=cnt.spoken_text or message(language, "objects_empty"),
            query_category="counting",
            model_used="YOLO11n Object Counter",
            focus_region=None,
            hand_regions=(),
            uncertain=cnt.needs_vlm_verification,
            evidence_source="uncertain" if cnt.needs_vlm_verification else "object_detector",
            camera_guidance=camera_guidance,
        )

    # Phase A3: 2D camera-relative spatial relationships (left/right/above/below/behind/beside).
    if intent.category == "spatial_relation":
        if provider.enabled and image is not None:
            vlm_res = provider.answer_visual_question(
                image,
                query,
                language=language,
                focus_hint=_with_gloss("Answer strictly using 2D camera-relative positions (left, right, center, above, below, beside); never invent metric distances"),
                used_crop=False,
                conversation_history=effective_history,
                detected_summary=det_summary,
                ocr_text=ocr_text,
                quality_notes=merged_quality,
                detailed=intent.detailed,
                timeout_seconds=vlm_timeout_seconds,
            )
            if vlm_res is not None:
                safe_text, is_unc = _guard_vlm(vlm_res.description, vlm_res.confidence_band == "uncertain")
                return HybridVisualOutcome(
                    spoken_text=safe_text,
                    query_category="spatial_relation",
                    model_used=f"YOLO11n + {vlm_res.model} (Spatial Reasoning)",
                    focus_region=spatial_summaries[0].bounding_box if spatial_summaries else None,
                    hand_regions=(),
                    uncertain=is_unc,
                    evidence_source="uncertain" if is_unc else "vlm_description",
                    camera_guidance=camera_guidance,
                )
        if spatial_summaries:
            top = spatial_summaries[0]
            fallback_txt = describe_scene_evidence(detections, language)
            return HybridVisualOutcome(
                spoken_text=fallback_txt,
                query_category="spatial_relation",
                model_used="YOLO11n 2D Spatial Layout",
                focus_region=top.bounding_box,
                hand_regions=(),
                uncertain=False,
                evidence_source="object_detector",
                camera_guidance=camera_guidance,
            )

    if intent.category == "color_appearance" and image is not None:
        analysis = select_held_object_candidates(detections, hand_regions, detection_result.image_size)
        requested_side = extract_spatial_side(query, mirrored=mirrored)
        if requested_side is not None:
            focus = spatial_band_box(requested_side, detection_result.image_size.width, detection_result.image_size.height)
            # Keep full frame for left/middle/right spatial comparison so the VLM sees relative
            # positions cleanly and reuses Ollama's vision KV-cache across follow-up turns.
            vlm_img, used_crop = image, False
        else:
            if analysis.held_candidates:
                focus = analysis.held_candidates[0].bounding_box
            elif hand_regions:
                focus = analysis.focus_region
            else:
                focus = locate_foreground_object_box(image) or analysis.focus_region
            vlm_img, used_crop = _select_vlm_crop(
                image, focus, prefer_crop=bool(hand_regions or analysis.held_candidates)
            )
        fg_ev = foreground_background_colour_evidence(image, focus)
        colour = analyze_dominant_colour(image, focus)
        if provider.enabled:
            vlm_res = provider.answer_visual_question(
                vlm_img,
                query,
                language=language,
                focus_hint=_with_gloss(
                    "Look directly at the attached photo and identify ONLY the visible colour of the main foreground object (ignoring any white, gray, or wooden table or wall background); mention distinct frame vs lens colours if relevant; if no distinct object is visible, say so honestly"
                ),
                used_crop=used_crop,
                conversation_history=effective_history,
                detected_summary=None if requested_side is not None else det_summary,
                quality_notes=merged_quality,
                detailed=intent.detailed,
                timeout_seconds=vlm_timeout_seconds,
            )
            if vlm_res is not None:
                safe_text, is_unc = _guard_vlm(
                    vlm_res.description,
                    vlm_res.confidence_band == "uncertain",
                    fallback_text=colour.localized[language] if fg_ev.has_distinct_foreground else None,
                )
                # Phase A36/A41/A44.1: Foreground-vs-background & pixel-contradiction colour cross-checks:
                # 1) If VLM reports a neutral wall/table colour (white/gray) while the focused
                #    foreground object is strongly chromatic (works for both spatial & non-spatial queries),
                #    reconcile to the foreground HSV colour without touching genuinely white objects.
                # 2) If VLM claims a single chromatic colour that has <2% pixel support (incl. adjacent
                #    hues) while an unrelated chromatic colour dominates (>=22%) the focused region,
                #    reconcile to the measured HSV colour with its lighting caveat.
                if _has_background_colour_contamination(
                    safe_text, image, focus, requested_side=requested_side, fg_ev=fg_ev
                ):
                    safe_text = colour.localized[language]
                    is_unc = False
                elif _has_clear_colour_contradiction(safe_text, image, focus, fg_ev=fg_ev):
                    safe_text = colour.localized[language]
                    is_unc = False
                elif _is_malformed_colour_reply(safe_text, query, is_uncertain=is_unc):
                    # Phase A45.2: Reject corrupted/non-colour VLM responses. Reconcile to grounded
                    # HSV colour ONLY when foreground colour evidence is strong; otherwise abstain honestly.
                    top_fg_share = max(fg_ev.fg_colour_dist.values(), default=0.0)
                    if fg_ev.has_distinct_foreground and top_fg_share >= 0.35:
                        safe_text = colour.localized[language]
                        is_unc = False
                    else:
                        safe_text = {
                            "en": "I could not reliably confirm the object's colour from this view. Please hold it centered in good lighting.",
                            "hi": "इस तस्वीर से मैं वस्तु के रंग की पक्की पुष्टि नहीं कर सका। कृपया इसे अच्छी रोशनी में बीच में रखें।",
                            "ta": "இந்தப் படத்திலிருந்து பொருளின் நிறத்தை உறுதியாகக் கூற முடியவில்லை. நல்ல வெளிச்சத்தில் நடுவில் காட்டுங்கள்.",
                        }[language]
                        is_unc = True
                elif is_unc and _vlm_colour_matches_strong_evidence(safe_text, fg_ev) and not re.search(
                    r"\b(?:blurry|too dark|cannot see clearly|not clearly visible|hard to tell|no object)\b|"
                    r"धुंधली|स्पष्ट नहीं|மங்கலாக|தெளிவாகத் தெரியவில்லை",
                    safe_text,
                    re.I,
                ):
                    # VLM directly named the pixel-confirmed foreground colour with only generic
                    # conversational hedging rather than genuine visual uncertainty.
                    is_unc = False
                return HybridVisualOutcome(
                    spoken_text=safe_text,
                    query_category="color_appearance",
                    model_used=f"YOLO11n + {vlm_res.model} (Local VLM)",
                    focus_region=focus,
                    hand_regions=hand_boxes,
                    uncertain=is_unc,
                    evidence_source="uncertain" if is_unc else "vlm_description",
                    camera_guidance=camera_guidance,
                )
        if not fg_ev.has_distinct_foreground and not detections and not hand_regions:
            uncertain_col = {
                "en": "I cannot clearly localize an object in view to confirm its colour. Please hold the item centered in good lighting.",
                "hi": "रंग की पुष्टि के लिए मुझे तस्वीर में कोई स्पष्ट वस्तु दिखाई नहीं दे रही है। कृपया वस्तु को अच्छी रोशनी में बीच में रखें।",
                "ta": "நிறத்தை உறுதிப்படுத்த தெளிவான பொருள் எதுவும் தெரியவில்லை. நல்ல வெளிச்சத்தில் பொருளை நடுவில் காட்டுங்கள்.",
            }[language]
            return HybridVisualOutcome(
                spoken_text=uncertain_col,
                query_category="color_appearance",
                model_used="YOLO11n + Foreground Localization Guard",
                focus_region=focus,
                hand_regions=hand_boxes,
                uncertain=True,
                evidence_source="uncertain",
                camera_guidance=camera_guidance,
            )
        return HybridVisualOutcome(
            spoken_text=colour.localized[language],
            query_category="color_appearance",
            model_used="YOLO11n + HSV Colour Analysis",
            focus_region=focus,
            hand_regions=hand_boxes,
            uncertain=False,
            evidence_source="estimated_attribute",
            camera_guidance=camera_guidance,
        )

    if intent.category == "object_location":
        target = intent.target_object
        confident_match = next(
            (
                obj for obj in detections
                if target and obj.label == target and assess_object_certainty(obj.label, obj.confidence) == "confident"
            ),
            None,
        )
        if confident_match is None and provider.enabled and image is not None:
            vlm_res = provider.answer_visual_question(
                image,
                query,
                language=language,
                focus_hint=_with_gloss("State clearly if the requested item is visible and whether it is on the left, center, or right, or say if it is not visible"),
                used_crop=False,
                conversation_history=effective_history,
                detected_summary=det_summary,
                ocr_text=ocr_text,
                quality_notes=merged_quality,
                detailed=intent.detailed,
                timeout_seconds=vlm_timeout_seconds,
            )
            if vlm_res is not None:
                safe_text, is_unc = _guard_vlm(vlm_res.description, vlm_res.confidence_band == "uncertain")
                return HybridVisualOutcome(
                    spoken_text=safe_text,
                    query_category="object_location",
                    model_used=f"YOLO11n + {vlm_res.model} (Local VLM)",
                    focus_region=None,
                    hand_regions=hand_boxes,
                    uncertain=is_unc,
                    evidence_source="uncertain" if is_unc else "vlm_description",
                    camera_guidance=camera_guidance,
                )
        text, uncertain = _compose_object_location_response(intent, detections, language)
        focus = next((o.bounding_box for o in detections if target and o.label == target), None)
        return HybridVisualOutcome(
            spoken_text=text,
            query_category="object_location",
            model_used="YOLO11n Object Localization",
            focus_region=focus,
            hand_regions=hand_boxes,
            uncertain=uncertain,
            evidence_source="uncertain" if uncertain else "object_detector",
            camera_guidance=camera_guidance,
        )

    if intent.category == "temporal_comparison":
        has_prior_context = bool(
            (visual_memory is not None and visual_memory.turns)
            or previous_objects
            or conversation_history
        )
        if not has_prior_context and re.search(
            r"\b(?:same|changed?|different|still there)\b|wahi|वही|அதே",
            query,
            re.I,
        ):
            no_prior_msg = {
                "en": "I don't have an earlier photo in this session to compare against. Please show the item again after taking an initial view.",
                "hi": "तुलना करने के लिए इस सत्र में मेरे पास कोई पिछली तस्वीर नहीं है। कृपया पहले एक तस्वीर दिखाएँ और फिर तुलना पूछें।",
                "ta": "ஒப்பிடுவதற்கு இந்த அமர்வில் முந்தைய படம் எதுவும் இல்லை. முதலில் ஒரு படத்தைக் காட்டி பின்னர் ஒப்பிடக் கேளுங்கள்.",
            }[language]
            return HybridVisualOutcome(
                spoken_text=no_prior_msg,
                query_category="temporal_comparison",
                model_used="Temporal Context Resolver",
                focus_region=None,
                hand_regions=hand_boxes,
                uncertain=True,
                evidence_source="uncertain",
                camera_guidance=camera_guidance,
            )

        if provider.enabled and image is not None:
            if dhash_dist is not None and dhash_dist <= 6:
                temp_history = (
                    visual_memory.as_pairs(current_scene_only=True)
                    if (visual_memory is not None and visual_memory.turns)
                    else effective_history
                )
                temp_hint = (
                    "Visual continuity evidence: the current camera view closely matches the immediately preceding frame in this scene (no scene change since the last turn). "
                    "Confirm briefly that it is the same object/view and describe what is currently visible"
                )
            elif scene_switched and visual_memory is not None and visual_memory.turns:
                last_t = visual_memory.turns[-1]
                temp_history = ((f"[PREVIOUS VIEW {last_t.frame_id}] {last_t.query}", last_t.response_summary),)
                temp_hint = (
                    "Visual continuity evidence: a major scene change occurred compared to the immediately preceding view. "
                    "State clearly that it is a different object/scene now and describe what is currently visible"
                )
            else:
                temp_history = (
                    visual_memory.as_pairs(current_scene_only=True)
                    if (visual_memory is not None and visual_memory.turns)
                    else effective_history
                )
                temp_hint = (
                    "Compare the current camera view carefully with the immediately preceding turn in this scene; "
                    "state honestly if the object is clearer, changed, or if you cannot be certain whether it is the same object"
                )
            vlm_res = provider.answer_visual_question(
                image,
                query,
                language=language,
                focus_hint=_with_gloss(temp_hint),
                used_crop=False,
                conversation_history=temp_history,
                detected_summary=det_summary,
                ocr_text=ocr_text,
                quality_notes=merged_quality,
                detailed=intent.detailed,
                timeout_seconds=vlm_timeout_seconds,
            )
            if vlm_res is not None:
                safe_text, is_unc = _guard_vlm(vlm_res.description, vlm_res.confidence_band == "uncertain")
                return HybridVisualOutcome(
                    spoken_text=safe_text,
                    query_category="temporal_comparison",
                    model_used=f"YOLO11n + {vlm_res.model} (Temporal Context)",
                    focus_region=detections[0].bounding_box if detections else None,
                    hand_regions=hand_boxes,
                    uncertain=is_unc,
                    evidence_source="uncertain" if is_unc else "vlm_description",
                    camera_guidance=camera_guidance,
                )
        text, uncertain = _compose_temporal_response(detections, previous_objects or [], language)
        return HybridVisualOutcome(
            spoken_text=text,
            query_category="temporal_comparison",
            model_used="YOLO11n + Session Temporal Comparison",
            focus_region=detections[0].bounding_box if detections else None,
            hand_regions=hand_boxes,
            uncertain=uncertain,
            evidence_source="uncertain" if uncertain else "object_detector",
            camera_guidance=camera_guidance,
        )

    if intent.category in {"held_object", "referenced_object"}:
        analysis = select_held_object_candidates(detections, hand_regions, detection_result.image_size)
        # Phase A44.3: When asking what is in the user's hand on a visually plain/empty surface
        # (e.g. empty wooden desk or blank wall) with zero hands and zero detected objects,
        # avoid VLM hallucination (such as mistaking wood grain for palm lines).
        if (
            intent.category == "held_object"
            and not hand_regions
            and not detections
            and image is not None
            and is_plain_empty_surface(image)
        ):
            return HybridVisualOutcome(
                spoken_text=_empty_surface_held_message(language),
                query_category=intent.category,
                model_used="Foreground Surface Guard",
                focus_region=analysis.focus_region,
                hand_regions=(),
                uncertain=True,
                evidence_source="uncertain",
                camera_guidance=camera_guidance,
            )

        vlm_text = None
        vlm_uncertain = False
        model_used = "YOLO11n + Hand-Aware Focus" if hand_regions else "YOLO11n + Foreground Focus"

        needs_vlm = (not analysis.held_candidates) or assess_object_certainty(
            analysis.held_candidates[0].label, analysis.held_candidates[0].confidence
        ) != "confident"
        if provider.enabled and image is not None and (needs_vlm or intent.category == "held_object"):
            fg_box = None if (hand_regions or analysis.held_candidates) else locate_foreground_object_box(image)
            crop_target = analysis.focus_region if (hand_regions or analysis.held_candidates) else fg_box
            vlm_img, used_crop = _select_vlm_crop(image, crop_target, prefer_crop=bool(hand_regions or fg_box))
            # Filter background furniture/screens out of held hints unless explicitly held.
            _bg_noise = {"laptop", "tv", "keyboard", "dining table", "chair", "couch", "bed"}
            held_filtered = [c for c in analysis.held_candidates if c.label not in _bg_noise or hand_regions]
            held_hint = _summarize_detections(list(held_filtered))
            held_prompt = (
                "Focus strictly on the foreground object held in the hand; ignore any person, laptop, screen, monitor, keyboard, desk, or background text behind the hand. Identify the held object and its visible colour concisely (e.g. 'It appears to be a blue pen.'), or if the hand is empty or unclear state honestly that you cannot identify it clearly without guessing"
                if hand_regions
                else "First check whether a hand or a clear foreground object (such as a pen, bottle, phone, keys, or packet) is actually visible (do NOT invent a hand or palm on a wooden desk, table, wall, or empty surface) — ignore background laptops, screens, monitors, desks, or background text. If only an empty surface is visible, state that no hand or object is visible. If a foreground object is visible, identify it and its visible colour concisely or state honestly if unsure"
            )
            # Do not pass background OCR text into held-object queries unless the user asked to read text.
            held_ocr = ocr_text if re.search(r"\b(?:read|text|label|written|brand|name)\b", query, re.I) else None
            vlm_res = provider.answer_visual_question(
                vlm_img,
                query,
                language=language,
                focus_hint=_with_gloss(held_prompt),
                used_crop=used_crop,
                conversation_history=effective_history,
                detected_summary=held_hint,
                ocr_text=held_ocr,
                quality_notes=merged_quality,
                detailed=intent.detailed,
                timeout_seconds=vlm_timeout_seconds,
            )
            if vlm_res is not None:
                vlm_text, vlm_uncertain = _guard_vlm(vlm_res.description, vlm_res.confidence_band == "uncertain")
                model_used = f"YOLO11n + Hand-Aware Focus + {vlm_res.provider}:{vlm_res.model}"

        text, fallback_uncertain = _compose_held_object_response(analysis, language, vlm_description=vlm_text, image=image)
        is_uncertain = vlm_uncertain if vlm_text is not None else fallback_uncertain
        src: EvidenceSource = "uncertain" if is_uncertain else ("vlm_description" if vlm_text is not None else "object_detector")
        return HybridVisualOutcome(
            spoken_text=text,
            query_category=intent.category,
            model_used=model_used,
            focus_region=analysis.focus_region,
            hand_regions=hand_boxes,
            uncertain=is_uncertain,
            evidence_source=src,
            camera_guidance=camera_guidance,
        )

    if intent.category in {"general_visual_qa", "scene_description"}:
        analysis = select_held_object_candidates(detections, hand_regions, detection_result.image_size)
        use_hand_focus = bool(intent.refers_to_active_subject and hand_regions)
        fg_box = None if (use_hand_focus or detections or image is None) else locate_foreground_object_box(image)
        focus = analysis.focus_region if use_hand_focus else fg_box
        if provider.enabled and image is not None:
            vlm_img, used_crop = _select_vlm_crop(image, focus, prefer_crop=use_hand_focus)
            if intent.refers_to_active_subject:
                focus_hint = "Answer the user's question directly about the subject from the recent conversation or foreground"
            elif fg_box is not None:
                focus_hint = (
                    "Describe the main visible foreground object(s), shape, and colour clearly based on visible evidence; "
                    "if the exact item type is uncertain, describe its visible shape and colour honestly rather than saying nothing"
                )
            else:
                focus_hint = "Answer the user's visual question directly and concisely based only on visible evidence"
            vlm_res = provider.answer_visual_question(
                vlm_img,
                query,
                language=language,
                focus_hint=_with_gloss(focus_hint),
                used_crop=used_crop,
                conversation_history=effective_history,
                detected_summary=det_summary,
                ocr_text=ocr_text,
                quality_notes=merged_quality,
                detailed=intent.detailed,
                timeout_seconds=vlm_timeout_seconds,
            )
            if vlm_res is not None:
                safe_desc, is_unc = _guard_vlm(vlm_res.description, vlm_res.confidence_band == "uncertain")
                # Phase A45.3: If a clear high-contrast foreground object was localized but the
                # 3B VLM collapsed to a bare dismissive "nothing"/"none", surface honest uncertainty
                # rather than falsely claiming the surface is empty.
                if fg_box is not None and re.fullmatch(r"(?:nothing|none|empty|कुछ नहीं|எதுவும் இல்லை)\.?", safe_desc.strip(), re.I):
                    fg_col = analyze_dominant_colour(image, fg_box)
                    safe_desc = {
                        "en": f"There appears to be a small {fg_col.primary} object in view, though I cannot identify it clearly. Please bring the camera slightly closer.",
                        "hi": f"दृश्य में एक छोटी वस्तु दिखाई दे रही है, लेकिन मैं इसकी पक्की पहचान नहीं कर पा रहा हूँ। कृपया कैमरा थोड़ा पास लाएँ।",
                        "ta": "காட்சியில் ஒரு சிறிய பொருள் தெரிகிறது, ஆனால் அதை உறுதியாக அடையாளம் காண முடியவில்லை. கேமராவைச் சற்று அருகில் கொண்டு வாருங்கள்.",
                    }[language]
                    is_unc = True
                return HybridVisualOutcome(
                    spoken_text=safe_desc,
                    query_category=intent.category,
                    model_used=f"{vlm_res.model} (Local VLM)" + (" + YOLO11n" if detections else ""),
                    focus_region=focus,
                    hand_regions=hand_boxes,
                    uncertain=is_unc,
                    evidence_source="uncertain" if is_unc else "vlm_description",
                    camera_guidance=camera_guidance,
                )
        if intent.category == "general_visual_qa":
            scene = describe_scene_evidence(detections, language) if detections else message(language, "objects_empty")
            if language == "hi":
                note = f"{scene} इस विवरण के लिए स्थानीय विज़न-लैंग्वेज मॉडल आवश्यक है।"
            elif language == "ta":
                note = f"{scene} இந்த நுணுக்கமான கேள்விக்கு உள்ளூர் விஷன்-மொழி மாதிரி தேவை."
            else:
                note = f"{scene} Detailed visual inspection requires the local vision-language model to be active."
            return HybridVisualOutcome(
                spoken_text=note,
                query_category="general_visual_qa",
                model_used="YOLO11n (Offline Fallback)",
                focus_region=focus,
                hand_regions=hand_boxes,
                uncertain=True,
                evidence_source="uncertain",
                camera_guidance=camera_guidance,
            )

    return None
