"""Phase A4 — Intelligent OCR, Adaptive Document Enhancement & Structured Extraction.

Distinguishes reading intents (`read_all`, `identify_product`, `summarize`, `extract_specific`),
applies fast reversible OpenCV adaptive thresholding & deskew cleanup for receipts, bills,
medicine packaging, menus, and signs, and extracts strictly verbatim structured fields
without ever inventing unreadable text, dates, prices, or medicine dosages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from ..language import Language

ReadingMode = Literal["read_all", "identify_product", "summarize", "extract_specific"]
DocumentKind = Literal["receipt", "medicine", "food_package", "menu", "sign", "document"]

_SUMMARIZE_RE = re.compile(
    r"\b(?:summarize|summary|key points|main points|briefly|tldr|short version|what is this document about)\b|"
    r"सारांश|संक्षेप में|मुख्य बात|சுருக்கம்|சுருக்கமாக",
    re.I,
)
_IDENTIFY_PRODUCT_RE = re.compile(
    r"\b(?:what product|which product|identify (?:this )?(?:product|bottle|medicine|packet)|what brand|product name)\b|"
    r"कौन सा उत्पाद|ब्रांड क्या|எந்த பொருள்|பிராண்ட் என்ன",
    re.I,
)
_EXTRACT_SPECIFIC_RE = re.compile(
    r"\b(?:total|amount|bill|price|mrp|cost|ingredients?|directions?|instructions?|dosage|medicine name|what medicine|"
    r"mfg|manufactured|manufacturing date|packed on|expir|best before|use by|phone|email|heading|title)\b|"
    r"कुल|राशि|कीमत|एमआरपी|सामग्री|निर्देश|तारीख|दवाई का नाम|दवा का नाम|மொத்த|தொகை|விலை|உள்ளடக்கம்|பயன்படுத்தும்|மருந்தின் பெயர்",
    re.I,
)

_MFG_RE = re.compile(r"(?:mfg|mfd|manufactured|pkd|packed)\s*(?:date|on)?\s*[:.\-]?\s*([0-9]{1,2}[/\-.][0-9]{2,4}|[A-Za-z]{3,9}\s+[0-9]{2,4})", re.I)
_EXP_RE = re.compile(r"(?:exp|expiry|best before|use by)\s*(?:date)?\s*[:.\-]?\s*([0-9]{1,2}[/\-.][0-9]{2,4}|[A-Za-z]{3,9}\s+[0-9]{2,4})", re.I)
_PRICE_RE = re.compile(r"(?:mrp|m\.r\.p\.?|price|rs\.?|inr|₹|\$)\s*[:.\-]?\s*(?:rs\.?|inr|₹|\$)?\s*([0-9]+(?:[.,][0-9]{1,2})?)", re.I)
_TOTAL_RE = re.compile(r"\b(?:grand\s+total|net\s+total|net\s+amount|bill\s+total|(?<!sub )total(?:\s*(?:amount|due|payable))?)\s*[:.\-]?\s*(?:rs\.?|inr|₹|\$)?\s*([0-9]+(?:[.,][0-9]{1,2})?)", re.I)
_SUBTOTAL_RE = re.compile(r"(?:sub\s*total|subtotal)\s*[:.\-]?\s*(?:rs\.?|inr|₹|\$)?\s*([0-9]+(?:[.,][0-9]{1,2})?)", re.I)
_TAX_RE = re.compile(r"(?:gst|cgst|sgst|vat|tax)(?:\s*[0-9.]+%)?\s*[:.\-]?\s*(?:rs\.?|inr|₹|\$)?\s*([0-9]+(?:[.,][0-9]{1,2})?)", re.I)
_LINE_ITEM_RE = re.compile(
    r"^(?:(?P<qty>\d+)\s*[xX×]\s+)?(?P<name>[A-Za-z0-9][A-Za-z0-9 &./\-]{1,36}?)\s+"
    r"(?P<price>(?:rs\.?|inr|₹|\$)\s*[0-9]+(?:[.,][0-9]{1,2})?)$",
    re.I,
)


@dataclass(frozen=True)
class StructuredDocumentInfo:
    reading_mode: ReadingMode
    document_kind: DocumentKind
    headings: tuple[str, ...]
    manufacturing_date: str | None
    expiry_date: str | None
    prices: tuple[str, ...]
    total_amount: str | None
    summary_lines: tuple[str, ...]
    verbatim_text: str
    uncertainty_notes: tuple[str, ...]
    medicine_name: str | None = None
    subtotal_amount: str | None = None
    tax_amount: str | None = None
    line_items: tuple[dict[str, str], ...] = ()

    def to_metadata(self) -> dict:
        return {
            "reading_mode": self.reading_mode,
            "document_kind": self.document_kind,
            "headings": list(self.headings),
            "medicine_name": self.medicine_name,
            "manufacturing_date": self.manufacturing_date,
            "expiry_date": self.expiry_date,
            "prices": list(self.prices),
            "subtotal_amount": self.subtotal_amount,
            "tax_amount": self.tax_amount,
            "total_amount": self.total_amount,
            "line_items": list(self.line_items),
            "summary_lines": list(self.summary_lines),
            "uncertainty_notes": list(self.uncertainty_notes),
        }


def classify_reading_mode(query: str | None) -> ReadingMode:
    q = (query or "").strip()
    if not q:
        return "read_all"
    if _SUMMARIZE_RE.search(q):
        return "summarize"
    if _IDENTIFY_PRODUCT_RE.search(q):
        return "identify_product"
    if _EXTRACT_SPECIFIC_RE.search(q):
        return "extract_specific"
    return "read_all"


def preprocess_document_crop(image: Image.Image) -> Image.Image:
    """Fast reversible OpenCV adaptive thresholding + light deskew for receipts, bills, and labels."""
    rgb = image.convert("RGB")
    arr = np.asarray(rgb)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # Light deskew only when a clear small tilt (1.5°–12°) is detected on dark ink pixels.
    inv = cv2.bitwise_not(gray)
    _, thresh = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if 80 < len(coords) < 250_000:
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        if 1.5 <= abs(angle) <= 12.0:
            h, w = gray.shape[:2]
            rot_m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            gray = cv2.warpAffine(gray, rot_m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    adaptive = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21,
        10,
    )
    # Blend 50/50 with CLAHE grayscale so thin fonts don't break apart under uneven lighting.
    blended = cv2.addWeighted(enhanced, 0.55, adaptive, 0.45, 0)
    return Image.fromarray(blended).convert("RGB")


def preprocess_inverted_document(image: Image.Image) -> Image.Image:
    """Invert and enhance contrast for light-on-dark signs, screens, and dark-theme menus."""
    arr = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    inv = cv2.bitwise_not(gray)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(inv)
    return Image.fromarray(enhanced).convert("RGB")


def _extract_medicine_name(lines: list[str], doc_kind: DocumentKind) -> str | None:
    if doc_kind != "medicine":
        return None
    skip_prefixes = ("ingredients", "directions", "dosage", "mrp", "mfg", "exp", "best before", "batch", "store ")
    for ln in lines[:4]:
        low = ln.lower()
        if any(low.startswith(p) for p in skip_prefixes):
            continue
        if len(ln) >= 3:
            return ln
    return lines[0] if lines else None


def _detect_document_kind(text: str) -> DocumentKind:
    low = text.lower()
    if any(k in low for k in ("total", "subtotal", "tax", "gst", "invoice", "receipt", "bill")):
        return "receipt"
    if any(k in low for k in ("mg", "tablet", "capsule", "syrup", "dosage", "rx", "pharma", "paracetamol", "vitamin")):
        return "medicine"
    if any(k in low for k in ("ingredients", "nutrition", "best before", "net wt", "fssai", "allergen")):
        return "food_package"
    if any(k in low for k in ("menu", "starters", "beverages", "mains", "desserts")):
        return "menu"
    if len(text.splitlines()) <= 4 and len(text) <= 120:
        return "sign"
    return "document"


def extract_structured_document(
    ocr_text: str,
    query: str | None,
    *,
    ocr_confidence: float = 1.0,
) -> StructuredDocumentInfo:
    """Extract strictly verbatim structured fields from OCR text without inventing missing data."""
    mode = classify_reading_mode(query)
    lines = [ln.strip() for ln in (ocr_text or "").splitlines() if ln.strip()]
    joined = "\n".join(lines)
    doc_kind = _detect_document_kind(joined)

    mfg_m = _MFG_RE.search(joined)
    exp_m = _EXP_RE.search(joined)
    total_m = _TOTAL_RE.search(joined)
    sub_m = _SUBTOTAL_RE.search(joined)
    tax_m = _TAX_RE.search(joined)
    prices = tuple(dict.fromkeys(m.group(0).strip() for m in _PRICE_RE.finditer(joined)))[:6]

    line_items: list[dict[str, str]] = []
    for ln in lines:
        if _TOTAL_RE.search(ln) or _SUBTOTAL_RE.search(ln) or _TAX_RE.search(ln) or _MFG_RE.search(ln) or _EXP_RE.search(ln):
            continue
        im = _LINE_ITEM_RE.match(ln)
        if im:
            entry = {"name": im.group("name").strip(), "price": im.group("price").strip()}
            if im.group("qty"):
                entry["quantity"] = im.group("qty")
            line_items.append(entry)

    headings = tuple(lines[:2])
    key_lines: list[str] = []
    if lines:
        key_lines.append(lines[0])
    for ln in lines[1:]:
        if (
            _TOTAL_RE.search(ln)
            or _EXP_RE.search(ln)
            or _MFG_RE.search(ln)
            or _PRICE_RE.search(ln)
            or re.search(r"allergen|warning|danger|ingredients|directions|dosage", ln, re.I)
        ):
            if ln not in key_lines:
                key_lines.append(ln)
    summary_lines = tuple(key_lines[:5])

    notes: list[str] = []
    if ocr_confidence < 0.65:
        notes.append("Some characters had low OCR confidence and may need a closer photo.")
    if doc_kind == "medicine":
        notes.append("Verify medicine names and dosages independently with a pharmacist or clinician.")

    med_name = _extract_medicine_name(lines, doc_kind)
    return StructuredDocumentInfo(
        reading_mode=mode,
        document_kind=doc_kind,
        headings=headings,
        manufacturing_date=mfg_m.group(1).strip() if mfg_m else None,
        expiry_date=exp_m.group(1).strip() if exp_m else None,
        prices=prices,
        total_amount=total_m.group(1).strip() if total_m else None,
        summary_lines=summary_lines,
        verbatim_text=joined,
        uncertainty_notes=tuple(notes),
        medicine_name=med_name,
        subtotal_amount=sub_m.group(1).strip() if sub_m else None,
        tax_amount=tax_m.group(1).strip() if tax_m else None,
        line_items=tuple(line_items[:12]),
    )


def format_structured_reading_reply(info: StructuredDocumentInfo, query: str | None, language: Language = "en") -> str | None:
    """Format concise, strictly verbatim answers for summarize/total/price/mfg/medicine/product reading queries."""
    q = (query or "").lower()
    if not info.verbatim_text:
        return None

    if info.reading_mode == "summarize" and info.summary_lines:
        body = " | ".join(info.summary_lines[:4])
        if language == "hi":
            reply = f"मुख्य जानकारी ({info.document_kind}): {body}"
        elif language == "ta":
            reply = f"முக்கிய விவரங்கள் ({info.document_kind}): {body}"
        else:
            reply = f"Key details from this {info.document_kind.replace('_', ' ')}: {body}"
        if info.document_kind == "medicine":
            caveat = {
                "hi": " कृपया दवा और खुराक की पुष्टि डॉक्टर या फार्मासिस्ट से करें।",
                "ta": " மருந்து மற்றும் அளவை மருத்துவர் அல்லது மருந்தாளரிடம் உறுதிப்படுத்தவும்.",
                "en": " Please verify medicine details and dosage with a pharmacist or doctor.",
            }[language]
            reply += caveat
        return reply

    if re.search(r"\b(?:total|bill amount|amount due|bill total|grand total)\b|कुल|राशि|टोटल|மொத்த|தொகை", q):
        if info.total_amount:
            if language == "hi":
                return f"रसीद पर कुल राशि {info.total_amount} लिखी है।"
            if language == "ta":
                return f"ரசீதில் மொத்தத் தொகை {info.total_amount} என எழுதப்பட்டுள்ளது."
            return f"The printed total amount reads {info.total_amount}."
        if language == "hi":
            return "इस तस्वीर में कुल राशि स्पष्ट दिखाई नहीं दी। कृपया बिल का निचला हिस्सा दिखाएँ।"
        if language == "ta":
            return "மொத்தத் தொகை தெளிவாகத் தெரியவில்லை. ரசீதின் கீழ்பகுதியைக் காட்டுங்கள்."
        return "I could not clearly read a total amount on this view. Please show the bottom section of the receipt."

    if re.search(r"\b(?:medicine name|what medicine|which medicine)\b|दवाई का नाम|दवा का नाम|மருந்தின் பெயர்", q):
        if info.medicine_name:
            if language == "hi":
                return f"पैकेट पर दवा का नाम {info.medicine_name} लिखा है। कृपया खुराक और उपयोग की पुष्टि डॉक्टर या फार्मासिस्ट से करें।"
            if language == "ta":
                return f"பாக்கெட்டில் மருந்தின் பெயர் {info.medicine_name} என உள்ளது. அளவு மற்றும் பயன்பாட்டை மருத்துவர் அல்லது மருந்தாளரிடம் உறுதிப்படுத்தவும்."
            return f"The printed medicine label reads {info.medicine_name}. Please verify the medicine and dosage with a pharmacist or doctor."
        return None

    if re.search(r"\b(?:read only the price|only the price|mrp|price)\b|कीमत|एमआरपी|விலை", q):
        if info.prices:
            joined_prices = ", ".join(info.prices[:3])
            if language == "hi":
                return f"पैकेट पर लिखी कीमत {joined_prices} है।"
            if language == "ta":
                return f"எழுதப்பட்டுள்ள விலை {joined_prices} ஆகும்."
            return f"The printed price reads {joined_prices}."
        return None

    if re.search(r"\b(?:mfg|manufactur|packed date)\b|निर्माण|தயாரிப்பு", q):
        if info.manufacturing_date:
            if language == "hi":
                return f"निर्माण तिथि {info.manufacturing_date} लिखी है।"
            if language == "ta":
                return f"தயாரிப்பு தேதி {info.manufacturing_date} என உள்ளது."
            return f"The printed manufacturing date reads {info.manufacturing_date}."
        return "I could not find a clear manufacturing date on this side. Try rotating the package slightly."

    if info.reading_mode == "identify_product" and info.headings:
        head = info.headings[0]
        if language == "hi":
            return f"लेबल पर मुख्य नाम {head} लिखा है।"
        if language == "ta":
            return f"லேபிளில் முக்கிய பெயர் {head} என எழுதப்பட்டுள்ளது."
        return f"The main printed product title reads {head}."

    return None
