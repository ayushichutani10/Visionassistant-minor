"""Hybrid visual intelligence orchestrator (Phases L1.2, L1.4, L1.5, L1.6).

Combines fast YOLO detections, OpenCV/MediaPipe hand-aware localization,
foreground dominant-colour analysis, temporal scene comparison, and an optional
local VLM provider into honest, evidence-grounded EN/HI/TA spoken responses.
Never mistakes a detected `person` for the object held in the user's hand.
"""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from ..coco_labels import COCO_LABELS
from ..language import Language, message
from ..schemas import BoundingBox, DetectedObject, DetectionResult, ImageDimensions
from .hand_localization import (
    analyze_dominant_colour,
    default_center_focus_region,
    detect_hand_regions,
    select_held_object_candidates,
)
from .visual_intelligence import assess_object_certainty, describe_scene_evidence
from .visual_query import VisualQueryCategory, VisualQueryIntent, classify_visual_query
from .vlm_provider import ContextualVisualProvider, load_vlm_provider

_POS_EN = {"left": "on your left", "center": "in the center", "right": "on your right"}


@dataclass(frozen=True)
class HybridVisualOutcome:
    spoken_text: str
    query_category: VisualQueryCategory
    model_used: str
    focus_region: BoundingBox | None
    hand_regions: tuple[BoundingBox, ...]
    uncertain: bool = False


def _article_en(label: str) -> str:
    return f"{'an' if label[0].lower() in 'aeiou' else 'a'} {label}"


def _localized_label(label: str, lang: Language) -> str:
    return COCO_LABELS.get(label, {}).get(lang, label)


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

    if image is not None:
        gray = image.convert("L")
        hist = gray.histogram()
        total = max(1, sum(hist))
        mean_luma = sum(i * c for i, c in enumerate(hist)) / total
        if mean_luma < 35.0:
            if lang == "hi":
                return "तस्वीर बहुत अंधेरी है, इसलिए मैं आपके हाथ की वस्तु नहीं पहचान पा रहा हूँ। कृपया बेहतर रोशनी में आकर दोबारा पूछें।", True
            if lang == "ta":
                return "படம் மிகவும் இருட்டாக இருப்பதால் உங்கள் கையில் உள்ள பொருளை அடையாளம் காண முடியவில்லை. தயவுசெய்து வெளிச்சமான இடத்தில் மீண்டும் முயற்சிக்கவும்.", True
            return "The image is too dark to identify what is in your hand. Please move towards better lighting and try again.", True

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


def evaluate_contextual_scene(
    query: str,
    detection_result: DetectionResult,
    language: Language,
    *,
    image: Image.Image | None = None,
    previous_objects: list[DetectedObject] | None = None,
    vlm_provider: ContextualVisualProvider | None = None,
) -> HybridVisualOutcome | None:
    """Apply contextual visual reasoning when the user asks a targeted visual question."""
    intent = classify_visual_query(query)
    if intent.category in {"scene_description", "ocr_text", "product_identification", "followup_clarification"}:
        return None

    detections = list(detection_result.objects)
    person_boxes = [obj.bounding_box for obj in detections if obj.label == "person"]
    hand_regions = detect_hand_regions(image, person_boxes=person_boxes) if image is not None else []
    hand_boxes = tuple(r.hand_box for r in hand_regions)
    provider = vlm_provider if vlm_provider is not None else load_vlm_provider()

    if intent.category == "color_appearance" and image is not None:
        held = select_held_object_candidates(detections, hand_regions, detection_result.image_size)
        focus = held.held_candidates[0].bounding_box if held.held_candidates else (
            held.focus_region or default_center_focus_region(detection_result.image_size.width, detection_result.image_size.height)
        )
        colour = analyze_dominant_colour(image, region=focus)
        return HybridVisualOutcome(
            spoken_text=colour.localized[language],
            query_category="color_appearance",
            model_used="YOLO11n + HSV Colour Analysis",
            focus_region=colour.region,
            hand_regions=hand_boxes,
            uncertain=False,
        )

    if intent.category == "object_location":
        text, uncertain = _compose_object_location_response(intent, detections, language)
        matches = [o for o in detections if o.label == intent.target_object]
        return HybridVisualOutcome(
            spoken_text=text,
            query_category="object_location",
            model_used="YOLO11n Object Localization",
            focus_region=matches[0].bounding_box if matches else None,
            hand_regions=hand_boxes,
            uncertain=uncertain,
        )

    if intent.category == "temporal_comparison":
        text, uncertain = _compose_temporal_response(detections, previous_objects or [], language)
        return HybridVisualOutcome(
            spoken_text=text,
            query_category="temporal_comparison",
            model_used="YOLO11n + Session Temporal Comparison",
            focus_region=detections[0].bounding_box if detections else None,
            hand_regions=hand_boxes,
            uncertain=uncertain,
        )

    if intent.category in {"held_object", "referenced_object"}:
        analysis = select_held_object_candidates(detections, hand_regions, detection_result.image_size)
        vlm_text = None
        model_used = "YOLO11n + Hand-Aware Focus" if hand_regions else "YOLO11n + Foreground Focus"

        # If a local VLM provider is opted-in and YOLO has no confident held object, query VLM on the focused crop!
        needs_vlm = (not analysis.held_candidates) or assess_object_certainty(
            analysis.held_candidates[0].label, analysis.held_candidates[0].confidence
        ) != "confident"
        if needs_vlm and provider.enabled and image is not None:
            crop_img = image
            used_crop = False
            if analysis.focus_region is not None:
                b = analysis.focus_region
                crop_img = image.crop((int(b.x_min), int(b.y_min), max(int(b.x_min) + 1, int(b.x_max)), max(int(b.y_min) + 1, int(b.y_max))))
                used_crop = True
            vlm_res = provider.answer_visual_question(
                crop_img,
                query,
                focus_hint="the object being held or shown close to the camera (ignore the person in the background)",
                used_crop=used_crop,
            )
            if vlm_res is not None:
                vlm_text = vlm_res.description
                model_used = f"YOLO11n + Hand-Aware Focus + {vlm_res.provider}:{vlm_res.model}"

        text, uncertain = _compose_held_object_response(analysis, language, vlm_description=vlm_text, image=image)
        return HybridVisualOutcome(
            spoken_text=text,
            query_category=intent.category,
            model_used=model_used,
            focus_region=analysis.focus_region,
            hand_regions=hand_boxes,
            uncertain=uncertain,
        )

    return None
