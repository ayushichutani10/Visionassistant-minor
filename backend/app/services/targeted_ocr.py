"""Phase L24 — Advanced Targeted OCR & Label Reading Assistant (with OCR + Local VLM Fusion).

Solves the real-world physical failure where asking "Read the bottle" or "What is written on it?"
failed on curved, glossy, or angled bottles/packets when full-frame Tesseract OCR ran on a wide
webcam frame.

Design invariants:
- Never invents unreadable text, dates, or dosage instructions.
- Strictly separates directly observed verbatim OCR text (`evidence_source="ocr_text"`) from
  VLM-assisted label reading (`evidence_source="vlm_label_reading"`).
- Preserves deterministic expiry validation and medical/safety restrictions.
- Provides localized EN/HI/TA guidance (rotate bottle, move closer, hold steady, reduce glare)
  when text remains unreadable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from PIL import Image

from ..language import Language
from ..schemas import BoundingBox, DetectedObject, ImageDimensions, ImageQuality
from . import ocr
from .document_understanding import (
    classify_reading_mode,
    extract_structured_document,
    format_structured_reading_reply,
    preprocess_document_crop,
    preprocess_inverted_document,
)
from .grounding_guard import validate_vlm_answer
from .hand_localization import detect_hand_regions, select_held_object_candidates
from .image_quality import assess_image_quality
from .preprocessing import PreprocessedImage
from .product_ocr import enhance_for_ocr, extract_product_section, requested_product_section
from .visual_query import multilingual_visual_gloss
from .vlm_provider import load_vlm_provider

ReadingEvidenceSource = Literal["ocr_text", "vlm_label_reading", "uncertain"]

_TARGETED_LABEL_RE = (
    "bottle", "label", "smaller text", "small text", "back", "side", "shampoo",
    "packet", "package", "box", "medicine", "ingredients", "directions", "instructions",
    "mrp", "price", "brand", "heading", "menu", "receipt", "sign", "screen",
    "बोतल", "पैकेट", "लिखा", "पढ़", "பாட்டில்", "எழுத", "படி",
)

_ROTATION_GUIDANCE: dict[Language, str] = {
    "en": "I cannot read the label clearly. Please turn the printed side toward the camera, rotate the bottle slightly, or bring it a bit closer.",
    "hi": "लेबल साफ़ नहीं पढ़ा जा सका। कृपया लिखा हुआ हिस्सा कैमरे की ओर घुमाएँ, बोतल थोड़ा मोड़ें या थोड़ा पास लाएँ।",
    "ta": "லேபிள் தெளிவாகப் படிக்க முடியவில்லை. எழுத்து உள்ள பக்கத்தை கேமரா பக்கம் திருப்பி, பாட்டிலைச் சற்று அருகில் கொண்டு வாருங்கள்.",
}

_SECTION_MISSING: dict[Language, dict[str, str]] = {
    "en": {
        "ingredients": "I could not see an ingredients section on this side. Try rotating the package or bottle.",
        "instructions": "I could not find usage instructions on this side. Try turning the label slightly.",
        "price": "I could not see a price or MRP on this side. Try rotating the label toward the camera.",
        "product_name": "I could not clearly read the product name. Try bringing the front label slightly closer.",
        "important": "I could not read clear key details from this side. Try moving slightly closer in steady light.",
    },
    "hi": {
        "ingredients": "इस हिस्से पर सामग्री की सूची दिखाई नहीं दी। कृपया पैकेट या बोतल थोड़ा घुमाएँ।",
        "instructions": "इस तरफ़ उपयोग के निर्देश नहीं मिले। कृपया लेबल को थोड़ा घुमाएँ।",
        "price": "इस हिस्से पर कीमत या एमआरपी दिखाई नहीं दी। कृपया बोतल या पैकेट घुमाएँ।",
        "product_name": "उत्पाद का नाम स्पष्ट नहीं पढ़ा जा सका। कृपया सामने का लेबल थोड़ा पास लाएँ।",
        "important": "इस हिस्से से मुख्य जानकारी साफ़ नहीं मिली। कृपया स्थिर रोशनी में थोड़ा पास लाएँ।",
    },
    "ta": {
        "ingredients": "இந்தப் பக்கத்தில் உள்ளடக்கப் பட்டியல் தெரியவில்லை. பாட்டில் அல்லது பாக்கெட்டைச் சற்று திருப்புங்கள்.",
        "instructions": "இந்தப் பக்கத்தில் பயன்படுத்தும் வழிமுறைகள் தெரியவில்லை. லேபிளைச் சற்று திருப்புங்கள்.",
        "price": "இந்தப் பக்கத்தில் விலை அல்லது MRP தெரியவில்லை. லேபிளை கேமரா பக்கம் திருப்புங்கள்.",
        "product_name": "பொருளின் பெயரைத் தெளிவாகப் படிக்க முடியவில்லை. முன் லேபிளைச் சற்று அருகில் கொண்டு வாருங்கள்.",
        "important": "இந்தப் பக்கத்தில் முக்கிய விவரங்கள் தெளிவாகத் தெரியவில்லை. சற்று அருகில் நிலையாகப் பிடிக்கவும்.",
    },
}


@dataclass(frozen=True)
class TargetedReadingOutcome:
    spoken_text: str
    verbatim_ocr_text: str | None
    evidence_source: ReadingEvidenceSource
    model_used: str
    focus_region: BoundingBox | None
    used_crop: bool
    guidance: str | None
    uncertain: bool


def _crop_box(image: Image.Image, box: BoundingBox, pad_frac: float = 0.16) -> Image.Image:
    w, h = image.size
    bw = max(1.0, box.x_max - box.x_min)
    bh = max(1.0, box.y_max - box.y_min)
    x1 = max(0, int(box.x_min - bw * pad_frac))
    y1 = max(0, int(box.y_min - bh * pad_frac))
    x2 = min(w, max(x1 + 2, int(box.x_max + bw * pad_frac)))
    y2 = min(h, max(y1 + 2, int(box.y_max + bh * pad_frac)))
    crop = image.crop((x1, y1, x2, y2))
    # Upscale small bottle/packet crops so Tesseract can resolve small label text.
    if max(crop.size) < 720:
        scale = min(2.0, 720.0 / max(1, max(crop.size)))
        crop = crop.resize((max(2, int(crop.width * scale)), max(2, int(crop.height * scale))), Image.Resampling.LANCZOS)
    return crop


def _run_ocr_on_pil(pil_img: Image.Image, languages: tuple[Language, ...]) -> tuple[str, float]:
    dummy_quality = ImageQuality(
        mean_brightness=128.0,
        laplacian_variance=100.0,
        blurry=False,
        too_dark=False,
        too_bright=False,
        warnings=[],
    )
    prep = PreprocessedImage(
        original=pil_img,
        resized=pil_img,
        quality=dummy_quality,
    )
    res = ocr.recognize_text(prep, languages=languages)
    if not res.text:
        return "", 0.0
    confs = [r.confidence for r in res.regions] or [0.0]
    return res.text.strip(), sum(confs) / len(confs)


def _select_target_box(
    image: Image.Image,
    detections: list[DetectedObject] | None,
) -> tuple[BoundingBox | None, list[BoundingBox]]:
    w, h = image.size
    img_dims = ImageDimensions(width=w, height=h)
    hand_regions = detect_hand_regions(image)
    hand_boxes = [hr.hand_box for hr in hand_regions]
    if detections:
        analysis = select_held_object_candidates(detections, hand_regions, img_dims)
        if analysis.focus_region is not None:
            return analysis.focus_region, hand_boxes
        for obj in detections:
            if obj.label != "person" and obj.bounding_box is not None:
                return obj.bounding_box, hand_boxes
    if hand_boxes:
        return hand_boxes[0], hand_boxes
    return None, hand_boxes


def should_enhance_reading(
    query: str,
    base_ocr_text: str,
    ocr_confidence: float,
) -> bool:
    """Return True when targeted crop/enhanced OCR or VLM label fusion should assist reading."""
    clean_text = (base_ocr_text or "").strip()
    if not clean_text or len(clean_text) < 6 or ocr_confidence < 0.58:
        return True
    if requested_product_section(query) is not None or classify_reading_mode(query) != "read_all":
        return True
    q_low = (query or "").lower()
    return any(tok in q_low for tok in _TARGETED_LABEL_RE) and len(clean_text) < 25


def read_targeted_label(
    image: Image.Image,
    query: str,
    language: Language,
    *,
    base_ocr_text: str = "",
    ocr_confidence: float = 0.0,
    ocr_languages: tuple[Language, ...] = ("en",),
    detections: list[DetectedObject] | None = None,
    quality_notes: tuple[str, ...] = (),
    conversation_history: tuple[tuple[str, str], ...] = (),
    mirrored: bool = False,
    vlm_timeout_seconds: float = 14.0,
) -> TargetedReadingOutcome | None:
    """Enhance bottle/product/document reading via targeted cropping, rotation retry, section extraction, and VLM fusion."""
    if not should_enhance_reading(query, base_ocr_text, ocr_confidence):
        return None

    best_text = (base_ocr_text or "").strip()
    best_conf = float(ocr_confidence or 0.0)
    used_crop = False
    focus_box, _ = _select_target_box(image, detections)
    model_used = "Tesseract OCR"

    # 1. If user asked for a specific product section or structured summary/total/mfg and base OCR succeeded, return verbatim!
    if best_text and best_conf >= 0.55:
        doc_info = extract_structured_document(best_text, query, ocr_confidence=best_conf)
        structured_reply = format_structured_reading_reply(doc_info, query, language)
        if structured_reply is not None:
            return TargetedReadingOutcome(
                spoken_text=structured_reply,
                verbatim_ocr_text=best_text,
                evidence_source="ocr_text",
                model_used=f"Tesseract OCR ({doc_info.document_kind})",
                focus_region=focus_box,
                used_crop=False,
                guidance=None,
                uncertain=False,
            )
        sec = extract_product_section(best_text, query)
        if sec is not None and sec.found:
            return TargetedReadingOutcome(
                spoken_text=sec.extracted_text,
                verbatim_ocr_text=sec.extracted_text,
                evidence_source="ocr_text",
                model_used="Tesseract OCR (Targeted Section)",
                focus_region=focus_box,
                used_crop=False,
                guidance=None,
                uncertain=False,
            )

    # 2. Targeted foreground/hand crop + adaptive deskew/threshold + inverted + 90°/180°/270° rotated OCR retry.
    crop_img = _crop_box(image, focus_box) if focus_box is not None else None
    if len(best_text) < 8 or best_conf < 0.58:
        candidates: list[tuple[Image.Image, bool, str]] = []
        if crop_img is not None:
            candidates.append((enhance_for_ocr(crop_img), True, "Tesseract OCR (Targeted Crop)"))
            candidates.append((preprocess_document_crop(crop_img), True, "Tesseract OCR (Adaptive Deskew Crop)"))
            candidates.append((preprocess_inverted_document(crop_img), True, "Tesseract OCR (Inverted Contrast Crop)"))
            candidates.append((enhance_for_ocr(crop_img.rotate(90, expand=True)), True, "Tesseract OCR (Rotated Crop)"))
            candidates.append((enhance_for_ocr(crop_img.rotate(180, expand=True)), True, "Tesseract OCR (Rotated Crop)"))
            candidates.append((enhance_for_ocr(crop_img.rotate(270, expand=True)), True, "Tesseract OCR (Rotated Crop)"))
        else:
            candidates.append((enhance_for_ocr(image), False, "Tesseract OCR (Enhanced)"))
            candidates.append((preprocess_document_crop(image), False, "Tesseract OCR (Adaptive Deskew)"))
            candidates.append((preprocess_inverted_document(image), False, "Tesseract OCR (Inverted Contrast)"))
            candidates.append((enhance_for_ocr(image.rotate(90, expand=True)), False, "Tesseract OCR (Rotated)"))
            candidates.append((enhance_for_ocr(image.rotate(180, expand=True)), False, "Tesseract OCR (Rotated)"))
            candidates.append((enhance_for_ocr(image.rotate(270, expand=True)), False, "Tesseract OCR (Rotated)"))

        for cand_img, is_crop, label in candidates:
            try:
                cand_text, cand_conf = _run_ocr_on_pil(cand_img, ocr_languages)
            except Exception:
                continue
            if len(cand_text) > len(best_text) and cand_conf >= max(0.35, best_conf - 0.1):
                best_text = cand_text
                best_conf = cand_conf
                used_crop = is_crop
                model_used = label
                if len(best_text) >= 18 and best_conf >= 0.65:
                    break

    # If enhanced/cropped/rotated OCR extracted strong readable text, check structured document & product section first.
    if len(best_text) >= 6 and best_conf >= 0.50:
        doc_info = extract_structured_document(best_text, query, ocr_confidence=best_conf)
        structured_reply = format_structured_reading_reply(doc_info, query, language)
        if structured_reply is not None:
            return TargetedReadingOutcome(
                spoken_text=structured_reply,
                verbatim_ocr_text=best_text,
                evidence_source="ocr_text",
                model_used=f"{model_used} ({doc_info.document_kind})",
                focus_region=focus_box,
                used_crop=used_crop,
                guidance=None,
                uncertain=best_conf < 0.65,
            )
        sec = extract_product_section(best_text, query)
        if sec is not None:
            if sec.found:
                return TargetedReadingOutcome(
                    spoken_text=sec.extracted_text,
                    verbatim_ocr_text=sec.extracted_text,
                    evidence_source="ocr_text",
                    model_used=f"{model_used} (Section)",
                    focus_region=focus_box,
                    used_crop=used_crop,
                    guidance=None,
                    uncertain=False,
                )
            # Section not found by OCR -> let VLM inspect the targeted crop if available, else explain clearly.
        else:
            return TargetedReadingOutcome(
                spoken_text=best_text,
                verbatim_ocr_text=best_text,
                evidence_source="ocr_text",
                model_used=model_used,
                focus_region=focus_box,
                used_crop=used_crop,
                guidance=None,
                uncertain=best_conf < 0.65,
            )

    # 3. Quality check before VLM: never hallucinate text on severely blurred/unreadable labels.
    iq = assess_image_quality(image, detections or [], mirrored=mirrored)
    guidance = iq.guidance(language)
    merged_notes = tuple(dict.fromkeys((*quality_notes, *iq.warnings)))

    if not best_text and 0.0 < iq.laplacian_variance < 8.0 and iq.mean_brightness >= 22.0:
        blur_msg = {
            "hi": "लेबल बहुत धुंधला है, इसलिए इसे स्पष्ट पढ़ा नहीं जा सकता। कृपया कैमरा स्थिर रखें और थोड़ा पास लाएँ।",
            "ta": "லேபிள் மிகவும் மங்கலாக இருப்பதால் தெளிவாகப் படிக்க முடியவில்லை. கேமராவை நிலையாகப் பிடித்து சற்று அருகில் கொண்டு வாருங்கள்.",
            "en": "The label is too blurry to read clearly. Please hold the camera steady and bring it slightly closer.",
        }[language]
        return TargetedReadingOutcome(
            spoken_text=blur_msg,
            verbatim_ocr_text=None,
            evidence_source="uncertain",
            model_used="Image Quality Guard (Blur)",
            focus_region=focus_box,
            used_crop=used_crop,
            guidance=guidance or blur_msg,
            uncertain=True,
        )

    # 4. OCR + Local VLM Evidence Fusion for curved/glossy/small-font labels when Tesseract alone struggles.
    provider = load_vlm_provider()
    if provider.enabled:
        vlm_img = crop_img if crop_img is not None else image
        gloss = multilingual_visual_gloss(query, language)
        focus_hint = (
            "Read ONLY clearly visible printed text on the bottle, package, sign, or label to answer the user's question. "
            "Never invent unreadable text, ingredients, prices, or expiry dates. "
            "If the text is turned away, blurred, glaring, or too small to read reliably, say so honestly and advise how to rotate or move it closer."
        )
        if gloss:
            focus_hint = f"{focus_hint} {gloss}"
        vlm_res = provider.answer_visual_question(
            vlm_img,
            query,
            language=language,
            focus_hint=focus_hint,
            used_crop=crop_img is not None,
            conversation_history=conversation_history,
            ocr_text=best_text or None,
            quality_notes=merged_notes,
            timeout_seconds=vlm_timeout_seconds,
            high_detail_ocr=True,
        )
        if vlm_res is not None and vlm_res.description.strip():
            guarded = validate_vlm_answer(
                vlm_res.description.strip(),
                query,
                language,
                mean_brightness=iq.mean_brightness,
                laplacian_variance=iq.laplacian_variance,
                fallback_text=best_text or None,
            )
            is_unc = (vlm_res.confidence_band == "uncertain") or guarded.uncertain
            return TargetedReadingOutcome(
                spoken_text=guarded.text,
                verbatim_ocr_text=best_text or None,
                evidence_source="uncertain" if is_unc else "vlm_label_reading",
                model_used=f"Tesseract OCR + {vlm_res.model} (Label Fusion)",
                focus_region=focus_box,
                used_crop=crop_img is not None,
                guidance=guidance,
                uncertain=is_unc,
            )

    # 4. Actionable, honest guidance when neither OCR nor VLM can read the label clearly.
    sec_kind = requested_product_section(query)
    if sec_kind is not None and best_text:
        msg = _SECTION_MISSING.get(language, _SECTION_MISSING["en"])[sec_kind]
        return TargetedReadingOutcome(
            spoken_text=msg,
            verbatim_ocr_text=None,
            evidence_source="uncertain",
            model_used=model_used,
            focus_region=focus_box,
            used_crop=used_crop,
            guidance=guidance or msg,
            uncertain=True,
        )

    advice = guidance or _ROTATION_GUIDANCE.get(language, _ROTATION_GUIDANCE["en"])
    return TargetedReadingOutcome(
        spoken_text=advice,
        verbatim_ocr_text=None,
        evidence_source="uncertain",
        model_used=model_used,
        focus_region=focus_box,
        used_crop=used_crop,
        guidance=advice,
        uncertain=True,
    )
