from datetime import date, datetime
from time import perf_counter
from typing import Literal

from ..config import load_expiry_settings
from ..schemas import ExpiryResult, ServiceResult, ServiceWarning
from . import ocr
from .expiry_dates import resolve_expiry
from .preprocessing import PreprocessedImage

Language = Literal["en", "hi", "ta"]

_LABEL_NAMES = {
    "en": {"expiry": "expiry", "use_by": "use-by", "best_before": "best-before"},
    "hi": {"expiry": "समाप्ति", "use_by": "उपयोग की अंतिम", "best_before": "सर्वोत्तम गुणवत्ता की"},
    "ta": {"expiry": "காலாவதி", "use_by": "பயன்படுத்த வேண்டிய கடைசி", "best_before": "சிறந்த தரத்திற்கான"},
}
_MESSAGES = {
    "en": {
        "known": "The {label} date on the label is {date}.",
        "expired": "That date has passed.",
        "not_expired": "That date has not passed.",
        "expires_today": "That date is today.",
        "expiring_soon": "That date is coming up soon.",
        "unknown": "The label gives only the month. I couldn't determine the exact day.",
        "ambiguous": "I couldn't tell which date applies. Show the date and its label on one product.",
        "unreadable": "I couldn't confirm the date. Try a clearer photo of the date and its label.",
        "not_found": "I couldn't find an expiry, use-by, or best-before date. Try showing the full date label.",
        "quality": "A best-before date refers to quality.",
        "calculated": "This date was calculated from the label.",
        "safety": "The printed date alone cannot establish product safety.",
    },
    "hi": {
        "known": "लेबल पर {label} तारीख {date} है।",
        "expired": "यह तारीख बीत चुकी है।",
        "not_expired": "यह तारीख अभी नहीं बीती है।",
        "expires_today": "यह तारीख आज है।",
        "expiring_soon": "यह तारीख जल्द आने वाली है।",
        "unknown": "लेबल पर केवल महीना है। सटीक दिन पता नहीं चला।",
        "ambiguous": "यह स्पष्ट नहीं है कि कौन सी तारीख लागू है। एक उत्पाद का पूरा लेबल दिखाएँ।",
        "unreadable": "तारीख की पुष्टि नहीं हो सकी। तारीख और लेबल की साफ़ तस्वीर लें।",
        "not_found": "समाप्ति या उपयोग की अंतिम तारीख नहीं मिली। पूरा लेबल दिखाएँ।",
        "quality": "सर्वोत्तम गुणवत्ता की तारीख उत्पाद की गुणवत्ता से संबंधित है।",
        "calculated": "इस तारीख की गणना लेबल की जानकारी से की गई है।",
        "safety": "सिर्फ़ छपी तारीख से उत्पाद की सुरक्षा तय नहीं होती।",
    },
    "ta": {
        "known": "லேபிளில் {label} தேதி {date} என உள்ளது.",
        "expired": "அந்தத் தேதி கடந்துவிட்டது.",
        "not_expired": "அந்தத் தேதி இன்னும் கடக்கவில்லை.",
        "expires_today": "அந்தத் தேதி இன்று.",
        "expiring_soon": "அந்தத் தேதி விரைவில் வருகிறது.",
        "unknown": "லேபிளில் மாதம் மட்டுமே உள்ளது. சரியான நாள் தெரியவில்லை.",
        "ambiguous": "எந்தத் தேதி பொருந்தும் எனத் தெரியவில்லை. ஒரு பொருளின் முழு லேபிளையும் காட்டுங்கள்.",
        "unreadable": "தேதியை உறுதிப்படுத்த முடியவில்லை. தேதி மற்றும் லேபிளைத் தெளிவாகப் படம் எடுங்கள்.",
        "not_found": "காலாவதி அல்லது பயன்பாட்டுத் தேதி கிடைக்கவில்லை. முழு லேபிளையும் காட்டுங்கள்.",
        "quality": "சிறந்த பயன்பாட்டுத் தேதி பொருளின் தரத்தைக் குறிக்கிறது.",
        "calculated": "இந்தத் தேதி லேபிளில் உள்ள தகவலிலிருந்து கணக்கிடப்பட்டது.",
        "safety": "அச்சிடப்பட்ட தேதி மட்டும் பொருளின் பாதுகாப்பை உறுதிப்படுத்தாது.",
    },
}


def spoken_expiry(result: ExpiryResult, language: Language = "en") -> str:
    messages = _MESSAGES[language]
    if result.normalized_date is None:
        key = "unreadable" if result.status == "unknown" else result.status
        return messages[key]

    written_date = result.normalized_date
    if language == "en":
        parsed = date.fromisoformat(written_date + ("-01" if result.precision == "month" else ""))
        written_date = (f"{parsed.strftime('%B')} {parsed.year}" if result.precision == "month"
                        else f"{parsed.day} {parsed.strftime('%B')} {parsed.year}")
    response = [messages["known"].format(label=_LABEL_NAMES[language][result.classification], date=written_date),
                messages[result.status]]
    if (result.calculation_assumption or "").startswith("Calculated"):
        response.append(messages["calculated"])
    if result.classification == "best_before":
        response.append(messages["quality"])
    response.append(messages["safety"])
    return " ".join(response)


def analyze(image: PreprocessedImage, query: str | None = None, *, today: date | None = None) -> ServiceResult:
    started = perf_counter()
    if not isinstance(image, PreprocessedImage) or (query is not None and not isinstance(query, str)):
        return ServiceResult(
            service_name="expiry", status="error",
            warnings=[ServiceWarning(code="invalid_input", message="Expected a preprocessed image and optional text query.")],
            spoken_response="Please provide an image and, if needed, a text question.",
            processing_time_ms=(perf_counter() - started) * 1000,
        )
    settings = load_expiry_settings()
    recognized = ocr.recognize_text(image)
    result = resolve_expiry(recognized, today if today is not None else datetime.now(settings.timezone).date(), settings)
    warnings = list(image.quality.warnings)
    if result.reason == "low_ocr_confidence":
        warnings.append(ServiceWarning(code="low_text_confidence", message=ocr.UNCERTAIN_RESPONSE))
    return ServiceResult(
        service_name="expiry", status="ok", result=result.model_dump(mode="json"), warnings=warnings,
        spoken_response=spoken_expiry(result), processing_time_ms=(perf_counter() - started) * 1000,
    )
