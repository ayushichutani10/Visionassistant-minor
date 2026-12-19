"""Lightweight OCR preprocessing enhancement and evidence-grounded product label extraction (Phase K8).

All extracted product sections are taken verbatim from OCR output; missing
sections are explicitly reported as not found rather than fabricated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from PIL import Image, ImageFilter, ImageOps

SectionKind = Literal["ingredients", "instructions", "price", "product_name", "important"]

_SECTION_QUERIES: tuple[tuple[SectionKind, re.Pattern[str]], ...] = (
    ("ingredients", re.compile(r"\b(?:ingredients?|contents?|composition|सामग्री|உள்ளடக்கம்)\b", re.I)),
    ("instructions", re.compile(r"\b(?:instructions?|directions?|how to use|usage|dosage|निर्देश|பயன்படுத்தும் முறை)\b", re.I)),
    ("price", re.compile(r"\b(?:price|mrp|cost|कितने का|कीमत|விலை)\b", re.I)),
    ("product_name", re.compile(r"\b(?:product name|brand|what product|what item is this|नाम क्या है|பெயர் என்ன)\b", re.I)),
    ("important", re.compile(r"\b(?:important information|key details|only the important|मुख्य जानकारी)\b", re.I)),
)

_INGREDIENT_LINE = re.compile(r"(?:ingredients?|contains|composition|सामग्री)\s*[:\-]?", re.I)
_INSTRUCTION_LINE = re.compile(r"(?:directions?|instructions?|how to use|usage|dosage|store in|keep away|निर्देश)", re.I)
_PRICE_LINE = re.compile(r"(?:mrp|m\.r\.p\.?|price|rs\.?|₹|inr)\s*[:\-]?\s*\d", re.I)
_EXPIRY_LINE = re.compile(r"(?:exp|expiry|best before|use by|mfg|pkd|packed|batch)", re.I)


@dataclass(frozen=True)
class ProductSection:
    kind: SectionKind
    found: bool
    extracted_text: str


def enhance_for_ocr(image: Image.Image) -> Image.Image:
    """Apply fast, reversible grayscale autocontrast + light sharpening for low-contrast labels."""
    gray = ImageOps.grayscale(image)
    contrasted = ImageOps.autocontrast(gray, cutoff=2)
    sharpened = contrasted.filter(ImageFilter.SHARPEN)
    return sharpened.convert("RGB")


def requested_product_section(query: str | None) -> SectionKind | None:
    if not query or not isinstance(query, str):
        return None
    for kind, pattern in _SECTION_QUERIES:
        if pattern.search(query):
            return kind
    return None


def extract_product_section(ocr_text: str, query: str | None) -> ProductSection | None:
    """Extract only verbatim matching lines from OCR text for a targeted product query."""
    kind = requested_product_section(query)
    if kind is None:
        return None

    lines = [line.strip() for line in (ocr_text or "").splitlines() if line.strip()]
    if not lines:
        return ProductSection(kind=kind, found=False, extracted_text="")

    if kind == "product_name":
        # Prefer the first non-metadata line (skip pure MRP/EXP/Batch headers).
        candidates = [
            line for line in lines[:4]
            if not _PRICE_LINE.search(line) and not _EXPIRY_LINE.search(line) and len(line) >= 2
        ]
        chosen = candidates[0] if candidates else lines[0]
        return ProductSection(kind=kind, found=True, extracted_text=chosen)

    if kind == "ingredients":
        for idx, line in enumerate(lines):
            if _INGREDIENT_LINE.search(line):
                block = lines[idx : min(len(lines), idx + 3)]
                return ProductSection(kind=kind, found=True, extracted_text="\n".join(block))
        return ProductSection(kind=kind, found=False, extracted_text="")

    if kind == "instructions":
        matched = [line for line in lines if _INSTRUCTION_LINE.search(line)]
        if matched:
            return ProductSection(kind=kind, found=True, extracted_text="\n".join(matched[:4]))
        return ProductSection(kind=kind, found=False, extracted_text="")

    if kind == "price":
        matched = [line for line in lines if _PRICE_LINE.search(line)]
        if matched:
            return ProductSection(kind=kind, found=True, extracted_text="\n".join(matched[:2]))
        return ProductSection(kind=kind, found=False, extracted_text="")

    if kind == "important":
        important = [lines[0]]
        for line in lines[1:]:
            if _EXPIRY_LINE.search(line) or _PRICE_LINE.search(line) or _INSTRUCTION_LINE.search(line):
                if line not in important:
                    important.append(line)
        return ProductSection(kind=kind, found=True, extracted_text="\n".join(important[:5]))

    return None
