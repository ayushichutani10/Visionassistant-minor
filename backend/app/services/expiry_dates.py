"""Conservative extraction and resolution of printed product dates."""

import calendar
import re
import unicodedata
from datetime import date, timedelta

from ..config import ExpirySettings
from ..language import MONTH_NAMES
from ..schemas import DateCandidate, DateClassification, ExpiryResult, OCRResult, TextRegion

_LABELS = {
    "manufacturing": r"mfg(?:[.]?\s*(?:date|dt[.]?))?|mfd(?:[.]?\s*(?:date|dt[.]?))?|manufactur(?:ed|ing(?:\s+(?:date|dt[.]?))?)(?:\s+on)?|(?:निर्माण|उत्पादन)(?:\s+(?:तिथि|तारीख|दिनांक))?|(?:தயாரிப்பு|உற்பத்தி)(?:\s+தேதி)?",
    "packaging": r"pkd(?:[.]?\s*(?:date|dt[.]?))?|pkg(?:[.]?\s*(?:date|dt[.]?))?|packed(?:\s+(?:on|date))?|पैकिंग(?:\s+(?:तिथि|तारीख|दिनांक))?|(?:பொதி செய்த|பொதியிட்ட)(?:\s+தேதி)?",
    "best_before": r"best[\s-]+before(?:\s+end)?|b\.?b\.?|इससे\s+पहले\s+बेहतर|सर्वोत्तम\s+उपयोग(?:\s+तिथि)?|சிறந்த\s+பயன்பாட்டு(?:\s+தேதி)?",
    "use_by": r"use[\s-]+by(?:\s+date)?|use\s+within|u\.?b\.?|उपयोग\s+की\s+अंतिम(?:\s+(?:तिथि|तारीख|दिनांक))?|பயன்படுத்த\s+வேண்டிய(?:\s+(?:கடைசி\s+)?)?தேதி",
    "expiry": r"exp(?:[.]?\s*(?:date|dt[.]?))?|expiry(?:\s+(?:date|dt[.]?))?|expires?(?:\s+on)?|expiration(?:\s+date)?|समाप्ति(?:\s+(?:तिथि|तारीख|दिनांक))?|காலாவதி(?:\s+தேதி)?",
}
_LABEL = re.compile(r"(?<!\w)(?:" + "|".join(f"(?P<{name}>{pattern})" for name, pattern in _LABELS.items())
                    + r")(?!\w)", re.IGNORECASE)
_EXPIRY_KINDS = {"expiry", "use_by", "best_before"}
_MONTH_NAMES = [month.lower() for month in MONTH_NAMES["en"]]
_MONTHS = {alias: i for i, month in enumerate(_MONTH_NAMES, 1) for alias in (month, month[:3])}
for language in ("hi", "ta"):
    _MONTHS.update({name: index for index, name in enumerate(MONTH_NAMES[language], 1)})
_MONTHS.update({"sept": 9, "फरवरी": 2, "सितम्बर": 9, "नवम्बर": 11, "दिसम्बर": 12})
_MONTH = "(?:" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + ")(?:[.](?=\\s))?"
_YEAR = r"[\dOIlLSB]{4}|[\dOIlLSB]{2}"
_PART = r"[\dOIlLSB]{1,2}"
_SEP = r"[ \t]*[/\.\-–][ \t]*"
_WORD_SEP = r"(?:\s*[-–./,]\s*|\s+)"
_DATES = re.compile(
    rf"(?<![\w/.])(?:"
    rf"(?P<iso>[\dOIlLSB]{{4}}{_SEP}{_PART}{_SEP}{_PART})|"
    rf"(?P<numeric>{_PART}{_SEP}{_PART}{_SEP}(?:{_YEAR}))|"
    rf"(?P<textual>{_PART}{_WORD_SEP}{_MONTH}{_WORD_SEP}(?:{_YEAR}))|"
    rf"(?P<textual_month>{_MONTH}{_WORD_SEP}(?:{_YEAR}))|"
    rf"(?P<numeric_month>{_PART}{_SEP}(?:{_YEAR}))"
    rf")(?!\w|[ \t]*[/\.\-–][ \t]*\d)", re.IGNORECASE,
)
_RELATIVE = re.compile(
    r"^[\s:.,-]*(?:within\s+)?(?P<amount>\d{1,5})\s*"
    r"(?P<unit>days?|weeks?|months?|years?)\s+(?:from|of|after)\s+"
    r"(?:the\s+)?(?:date\s+of\s+)?(?P<reference>manufactur(?:e|ing|ed)|mfg|mfd|pack(?:aging|ing|ed)|pkd|pkg)(?!\w)",
    re.IGNORECASE,
)
_RELATIVE_INDIC = re.compile(
    r"(?:(?P<ref_hi>निर्माण|उत्पादन|पैकिंग)(?:\s+(?:तिथि|तारीख))?\s+से\s+(?P<amt_hi>\d{1,4})\s*(?P<unit_hi>दिन|सप्ताह|हफ्ते|महीने|माह|वर्ष|साल))|"
    r"(?:(?P<ref_ta>தயாரிப்பு|உற்பத்தி|பொதியிட்ட|பொதி செய்த)(?:\s+தேதி)?(?:யிலிருந்து|யில் இருந்து)?\s+(?P<amt_ta>\d{1,4})\s*(?P<unit_ta>நாட்கள்|நாள்|வாரங்கள்|மாதங்கள்|மாதம்|ஆண்டுகள்|வருடம்))",
    re.IGNORECASE,
)
_GAP = re.compile(r"^[\s:;,\.=-]*$")
_DATE_LIST_GAP = re.compile(r"^[\s:;,\.=&-]*(?:(?:or|and)[\s:;,\.=&-]*)?$", re.IGNORECASE)
_RELATIVE_HINT = re.compile(r"\b(?:days?|weeks?|months?|years?|within)\b|महीने|माह|साल|दिन|மாதங்கள்|நாட்கள்|ஆண்டுகள்", re.IGNORECASE)


def _parts(text: str) -> list[str]:
    return [part for part in re.split(r"[\s/.,\-–]+", text.lower()) if part]


def _make_date(year: int, month: int, day: int = 1) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _normalize(match: re.Match[str]) -> dict:
    parts = _parts(match.group())
    if any(not part.isdecimal() and part not in _MONTHS for part in parts):
        return {"issue": "uncertain_characters"}
    kind = match.lastgroup
    raw_year = parts[0] if kind == "iso" else parts[-1]
    year = int(raw_year) + (2000 if len(raw_year) == 2 else 0)
    note = "Two-digit year interpreted as 2000–2099." if len(raw_year) == 2 else None
    if kind == "iso":
        output = _make_date(year, int(parts[1]), int(parts[2]))
    elif kind == "numeric":
        day, month = map(int, parts[:2])
        output = _make_date(year, month, day)
        if output and day != month and 1 <= day <= 12 and 1 <= month <= 12:
            alternate = date(year, day, month)
            return {"issue": "ambiguous_format", "possible_dates": [output.isoformat(), alternate.isoformat()]}
    elif kind == "textual":
        output = _make_date(year, _MONTHS[parts[1]], int(parts[0]))
    else:
        month = _MONTHS[parts[0]] if kind == "textual_month" else int(parts[0])
        if kind == "numeric_month" and len(raw_year) == 2 and 1 <= int(raw_year) <= 12 and 1 <= month <= 31:
            return {"issue": "ambiguous_format"} if month <= 12 else {"issue": "partial_date"}
        output = _make_date(year, month)
    if output is None:
        return {"issue": "invalid_date"}
    month_only = kind in {"textual_month", "numeric_month"}
    return {
        "normalized_date": output.isoformat()[:7] if month_only else output.isoformat(),
        "precision": "month" if month_only else "day",
        "calculation_assumption": note,
    }


def _adjacent(first: TextRegion, second: TextRegion) -> bool:
    a, b = first.bounding_box, second.bounding_box
    height = max(a.y_max - a.y_min, b.y_max - b.y_min)
    same_row = min(a.y_max, b.y_max) > max(a.y_min, b.y_min)
    if same_row:
        return 0 <= b.x_min - a.x_max <= 2 * height
    return (0 <= b.y_min - a.y_max <= 1.5 * height
            and min(a.x_max, b.x_max) + height * 0.5 >= max(a.x_min, b.x_min))


def _extract(regions: list[TextRegion], floor: float):
    candidates = []
    instructions = []
    texts = [unicodedata.normalize("NFC", region.text.translate({0x200C: None, 0x200D: None}))
             for region in regions]
    for index, region in enumerate(regions):
        text = texts[index]
        labels = list(_LABEL.finditer(text))
        date_matches = [m for m in _DATES.finditer(text) if any(char.isdecimal() for char in m.group())]
        previous = regions[index - 1] if index else None
        previous_text = texts[index - 1] if previous else ""
        preceding_labels = list(_LABEL.finditer(previous_text))
        continued_label = None
        if previous and len(preceding_labels) == 1 and _adjacent(previous, region):
            preceding = preceding_labels[0]
            if _GAP.fullmatch(previous_text[preceding.end():]):
                continued_label = preceding

        for label_index, label in enumerate(labels):
            end = labels[label_index + 1].start() if label_index + 1 < len(labels) else len(text)
            classification = label.lastgroup
            if classification not in _EXPIRY_KINDS:
                continue
            tail = text[label.end():end]
            next_region = regions[index + 1] if index + 1 < len(regions) and end == len(text) else None
            next_text = texts[index + 1] if next_region else ""
            joined = tail
            score = region.confidence
            relative = _RELATIVE.match(text[label.end():])
            if relative:
                joined = text[label.end():]
            if relative is None:
                indic_rel = _RELATIVE_INDIC.search(text[label.end():])
                if indic_rel:
                    relative = indic_rel
                    joined = text[label.end():]
            if relative is None and next_region and _adjacent(region, next_region):
                combined = tail + " " + next_text
                relative = _RELATIVE.match(combined) or _RELATIVE_INDIC.search(combined)
                if relative:
                    joined, score = combined, min(score, next_region.confidence)
            if relative and re.match(r"^\s*(?:or\b|and\b|/|\d)", joined[relative.end():], re.IGNORECASE):
                relative = None
            if relative or _RELATIVE_HINT.search(tail) or "within" in label.group().lower():
                instructions.append((classification, label.group() + joined[:relative.end()] if relative
                                     else label.group() + tail, relative, score))
            elif not any(label.end() <= m.start() < end for m in date_matches):
                linked_next = bool(
                    next_region and len(labels) == 1 and _GAP.fullmatch(tail)
                    and _adjacent(region, next_region)
                    and (next_match := _DATES.search(next_text))
                    and _GAP.fullmatch(next_text[:next_match.start()])
                )
                suffix_date = bool(
                    len(labels) == len(date_matches) == 1
                    and _GAP.fullmatch(text[date_matches[0].end():label.start()])
                    and date_matches[0].end() <= label.start() and _GAP.fullmatch(tail)
                )
                if not linked_next and not suffix_date:
                    candidates.append(DateCandidate(text=text[label.start():end].strip(), classification=classification,
                                                    ocr_confidence=score, issue="unreadable_date"))

        last_match = None
        for match in date_matches:
            earlier = [label for label in labels if label.end() <= match.start()]
            label = earlier[-1] if earlier else None
            classification = "unclassified"
            score = region.confidence
            if label is not None:
                start = max(label.end(), last_match.end()) if last_match else label.end()
                continued = last_match is not None and last_match.end() > label.end()
                if ((not continued and _GAP.fullmatch(text[start:match.start()])) or (
                    continued and candidates[-1].classification == label.lastgroup
                    and _DATE_LIST_GAP.fullmatch(text[start:match.start()])
                )):
                    classification = label.lastgroup
            elif continued_label and (_GAP.fullmatch(text[:match.start()]) or (
                last_match and candidates[-1].classification == continued_label.lastgroup
                and _DATE_LIST_GAP.fullmatch(text[last_match.end():match.start()])
            )):
                classification = continued_label.lastgroup
                score = min(score, previous.confidence)
            elif len(labels) == len(date_matches) == 1 and (
                match.end() <= labels[0].start() and _GAP.fullmatch(text[match.end():labels[0].start()])
                and _GAP.fullmatch(text[labels[0].end():])
            ):
                classification = labels[0].lastgroup

            details = _normalize(match)
            if score < floor:
                details = {"issue": "low_ocr_confidence"}
            candidates.append(DateCandidate(text=match.group(), classification=classification,
                                            ocr_confidence=score, **details))
            last_match = match
    return candidates, instructions


def _relative_candidate(classification, text, match, score, candidates, floor) -> DateCandidate:
    def result(**fields):
        return DateCandidate(text=text, classification=classification, ocr_confidence=score, **fields)

    if score < floor:
        return result(issue="low_ocr_confidence")
    if match is None:
        return result(issue="unreadable_duration")
    gd = match.groupdict()
    if gd.get("amount"):
        raw_amount, raw_unit, raw_ref = gd["amount"], gd["unit"].lower(), gd["reference"].lower()
        kind = "packaging" if raw_ref.startswith(("pack", "pkd", "pkg")) else "manufacturing"
    elif gd.get("amt_hi"):
        raw_amount, raw_ref = gd["amt_hi"], gd["ref_hi"]
        unit_map_hi = {"दिन": "day", "सप्ताह": "week", "हफ्ते": "week", "महीने": "month", "माह": "month", "वर्ष": "year", "साल": "year"}
        raw_unit = unit_map_hi.get(gd["unit_hi"], "month")
        kind = "packaging" if "पैकिंग" in raw_ref else "manufacturing"
    elif gd.get("amt_ta"):
        raw_amount, raw_ref = gd["amt_ta"], gd["ref_ta"]
        unit_map_ta = {"நாட்கள்": "day", "நாள்": "day", "வாரங்கள்": "week", "மாதங்கள்": "month", "மாதம்": "month", "ஆண்டுகள்": "year", "வருடம்": "year"}
        raw_unit = unit_map_ta.get(gd["unit_ta"], "month")
        kind = "packaging" if "பொதி" in raw_ref else "manufacturing"
    else:
        return result(issue="unreadable_duration")
    if int(raw_amount) < 1:
        return result(issue="unreadable_duration")
    references = [candidate for candidate in candidates if candidate.classification == kind]
    distinct = {candidate.normalized_date for candidate in references if not candidate.issue}
    if len(distinct) > 1:
        return result(issue="conflicting_reference_dates")
    if not references or len(distinct) != 1 or any(candidate.issue for candidate in references):
        return result(issue="uncertain_reference_date" if references else "missing_reference_date")
    reference = references[0]
    score = min(score, reference.ocr_confidence)
    month_only = reference.precision == "month"
    start = date.fromisoformat(reference.normalized_date + ("-01" if month_only else ""))
    amount, unit = int(raw_amount), raw_unit
    assumption = f"Calculated from the printed {kind} date using calendar arithmetic."
    if reference.calculation_assumption:
        assumption += " " + reference.calculation_assumption
    try:
        if unit.startswith(("day", "week")):
            if month_only:
                return result(issue="reference_requires_day")
            end = start + timedelta(days=amount * (7 if unit.startswith("week") else 1))
        else:
            year, month = divmod(start.year * 12 + start.month - 1 + amount * (
                12 if unit.startswith("year") else 1
            ), 12)
            last_day = calendar.monthrange(year, month + 1)[1]
            end = date(year, month + 1, min(start.day, last_day))
            if end.day != start.day:
                assumption += " The target month has fewer days, so the calculation uses its last day."
    except (OverflowError, ValueError):
        return result(issue="invalid_calculated_date")
    return result(normalized_date=end.isoformat()[:7] if month_only else end.isoformat(),
                  precision=reference.precision, calculation_assumption=assumption)


def resolve_expiry(recognized: OCRResult, today: date, settings: ExpirySettings) -> ExpiryResult:
    candidates, instructions = _extract(recognized.regions, settings.minimum_ocr_confidence)
    candidates.extend(_relative_candidate(*instruction, candidates, settings.minimum_ocr_confidence)
                      for instruction in instructions)
    base = {"recognized_text": recognized.text, "candidates": candidates}
    relevant = [candidate for candidate in candidates if candidate.classification in _EXPIRY_KINDS]
    valid = [candidate for candidate in relevant if not candidate.issue]
    unique = {(candidate.classification, candidate.normalized_date) for candidate in valid}
    references = [{candidate.normalized_date for candidate in candidates if candidate.classification == kind
                   and not candidate.issue} for kind in ("manufacturing", "packaging")]
    if len(unique) > 1 or (valid and any(len(values) > 1 for values in references)):
        return ExpiryResult(**base, status="ambiguous", reason="conflicting_dates")
    if issues := [candidate.issue for candidate in relevant if candidate.issue]:
        ambiguous = {"ambiguous_format", "conflicting_reference_dates"}
        reason = next((issue for issue in issues if issue in ambiguous), issues[0])
        return ExpiryResult(**base, status="ambiguous" if reason in ambiguous else "unknown", reason=reason)
    if not valid:
        reason = "missing_expiry_label" if candidates else (
            "no_readable_text" if not recognized.text.strip() else "no_date_found"
        )
        return ExpiryResult(**base, status="not_found", reason=reason)

    selected = valid[0]
    month_only = selected.precision == "month"
    first = date.fromisoformat(selected.normalized_date + ("-01" if month_only else ""))
    last = first.replace(day=calendar.monthrange(first.year, first.month)[1]) if month_only else first
    if any(date.fromisoformat(value + ("-01" if len(value) == 7 else "")) > last
           for values in references for value in values):
        return ExpiryResult(**base, status="ambiguous", reason="reference_after_expiry")
    remaining = (first - today).days if not month_only else None
    reason = None
    if today > last:
        status = "expired"
    elif month_only and first <= today:
        status, reason = "unknown", "month_precision"
    elif today == first:
        status = "expires_today"
    elif (last - today).days <= settings.soon_days:
        status = "expiring_soon"
    else:
        status = "not_expired"
    return ExpiryResult(**base, status=status, reason=reason, days_remaining=remaining,
                        classification=selected.classification, normalized_date=selected.normalized_date,
                        precision=selected.precision, calculation_assumption=selected.calculation_assumption)
