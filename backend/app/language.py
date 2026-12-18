"""Language policy and localized backend messages."""

from datetime import date
from typing import Literal

Language = Literal["en", "hi", "ta"]
LANGUAGE_CODES = {"en": "eng", "hi": "hin", "ta": "tam"}
_ALIASES: dict[str, Language] = {
    "en": "en", "en-in": "en", "hi": "hi", "hi-in": "hi", "ta": "ta", "ta-in": "ta",
}


def normalize_language(value: str) -> Language:
    key = value.strip().casefold().replace("_", "-")
    if key not in _ALIASES:
        raise ValueError("Unsupported language. Use en, hi, or ta, optionally with -IN.")
    return _ALIASES[key]


def normalize_ocr_languages(value: str) -> tuple[Language, ...]:
    return tuple(dict.fromkeys(normalize_language(item) for item in value.split(",")))


def inferred_language(detected: str) -> Language:
    if detected in {"hi", "hinglish"}:
        return "hi"
    if detected in {"ta", "tanglish"}:
        return "ta"
    return "en"


MONTH_NAMES = {
    "en": "January February March April May June July August September October November December".split(),
    "hi": "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर".split(),
    "ta": "ஜனவரி பிப்ரவரி மார்ச் ஏப்ரல் மே ஜூன் ஜூலை ஆகஸ்ட் செப்டம்பர் அக்டோபர் நவம்பர் டிசம்பர்".split(),
}


def format_date(value: str, language: Language, *, month_only: bool) -> str:
    parsed = date.fromisoformat(value + ("-01" if month_only else ""))
    month = MONTH_NAMES[language][parsed.month - 1]
    return f"{month} {parsed.year}" if month_only else f"{parsed.day} {month} {parsed.year}"


CURRENCY_MESSAGES = {
    "en": {
        "recognized": "This appears to be a {denomination} rupee note.",
        "background": "I couldn't find an Indian banknote in the image.",
        "low_confidence": "I couldn't read the denomination confidently. Try showing one whole note in better light.",
        "ambiguous": "I couldn't distinguish the denomination. Try a clearer photo of one whole note.",
    },
    "hi": {
        "recognized": "यह {denomination} रुपये का नोट लगता है।",
        "background": "तस्वीर में मुझे कोई भारतीय नोट नहीं मिला।",
        "low_confidence": "मैं नोट का मूल्य पक्के तौर पर नहीं पढ़ सका। बेहतर रोशनी में एक पूरा नोट दिखाएँ।",
        "ambiguous": "मैं नोट का मूल्य तय नहीं कर सका। एक पूरे नोट की साफ़ तस्वीर लें।",
    },
    "ta": {
        "recognized": "இது {denomination} ரூபாய் நோட்டு போலத் தெரிகிறது.",
        "background": "படத்தில் இந்திய ரூபாய் நோட்டு எதுவும் தெரியவில்லை.",
        "low_confidence": "நோட்டின் மதிப்பை உறுதியாகப் படிக்க முடியவில்லை. நல்ல வெளிச்சத்தில் ஒரு முழு நோட்டைக் காட்டுங்கள்.",
        "ambiguous": "நோட்டின் மதிப்பைத் தீர்மானிக்க முடியவில்லை. ஒரு முழு நோட்டைத் தெளிவாகப் படம் எடுங்கள்.",
    },
}


EXPIRY_LABEL_NAMES = {
    "en": {"expiry": "expiry", "use_by": "use-by", "best_before": "best-before"},
    "hi": {"expiry": "समाप्ति", "use_by": "उपयोग की अंतिम", "best_before": "सर्वोत्तम गुणवत्ता की"},
    "ta": {"expiry": "காலாவதி", "use_by": "பயன்படுத்த வேண்டிய கடைசி", "best_before": "சிறந்த தரத்திற்கான"},
}
EXPIRY_MESSAGES = {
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


ROUTER_GUIDANCE = {
    "en": {
        "options": "Please choose one task. I can read text, identify currency, check an expiry date, or identify objects.",
        "conflicting_intents": "I heard more than one task.",
        "unclear_query": "I could not tell what you want me to do.",
        "negated_request": "I heard what to skip. Tell me which task to perform.",
        "unsupported_request": "I cannot perform that task.",
        "unsupported_language": "I could not understand that language. Try English, Hindi, or Tamil.",
    },
    "hi": {
        "options": "कृपया एक काम चुनें। मैं लिखावट पढ़ सकता हूँ, मुद्रा पहचान सकता हूँ, समाप्ति की तारीख देख सकता हूँ या वस्तुएँ पहचान सकता हूँ।",
        "conflicting_intents": "मुझे एक से अधिक काम सुनाई दिए।",
        "unclear_query": "मुझे समझ नहीं आया कि आप कौन सा काम चाहते हैं।",
        "negated_request": "मुझे समझ आया कि क्या नहीं करना है। बताइए कौन सा काम करूँ।",
        "unsupported_request": "मैं यह काम नहीं कर सकता।",
    },
    "ta": {
        "options": "ஒரு பணியைத் தேர்ந்தெடுக்கவும். என்னால் உரையைப் படிக்கவும், பணத்தை அடையாளம் காணவும், காலாவதித் தேதியைச் சரிபார்க்கவும், பொருட்களை அடையாளம் காணவும் முடியும்.",
        "conflicting_intents": "ஒன்றுக்கு மேற்பட்ட பணிகளைக் கேட்டேன்.",
        "unclear_query": "எந்தப் பணியைச் செய்ய வேண்டும் என்று புரியவில்லை.",
        "negated_request": "எதைச் செய்ய வேண்டாம் என்று புரிந்தது. செய்ய வேண்டிய பணியைச் சொல்லுங்கள்.",
        "unsupported_request": "இந்தப் பணியை என்னால் செய்ய முடியாது.",
    },
}


COMMON_MESSAGES = {
    "en": {
        "missing_image": "image: Field required",
        "invalid_request": "The request contains invalid fields.",
        "invalid_image": "Image content is invalid or corrupted",
        "empty_image": "Image is empty",
        "unsupported_image": "Supported image formats are JPEG, PNG, and WEBP",
        "image_dimensions": "Image dimensions must be between 1 and 4096 pixels per side",
        "too_large": "Image exceeds the upload size limit",
        "invalid_language": "Unsupported response language. Use en, hi, or ta, optionally with -IN.",
        "invalid_ocr_languages": "Use a comma-separated list of en, hi, or ta for OCR.",
        "unsupported_ocr_selection": "OCR language selection is available for text and expiry recognition.",
        "blurry": "The image is blurry. Please hold your camera steady.",
        "too_dark": "The image is too dark. Please move towards better lighting.",
        "too_bright": "The image is too bright. Please move away from direct light.",
        "low_text_confidence": "Some text may be missing or inaccurate.",
        "ocr_empty": "No readable text was detected. Try moving closer or improving the lighting.",
        "ocr_weights_unavailable": "The selected OCR language data is not installed.",
        "service_busy": "The service is busy. Try again later.",
        "service_error": "Recognition could not be completed.",
        "recognition_failed": "I couldn't analyze the image right now. Please try again.",
        "currency_disabled": "Currency recognition is not available yet.",
        "currency_model_unavailable": "Currency recognition is temporarily unavailable.",
        "objects_empty": "No recognizable objects were detected.",
        "objects_uncertain": "The object identifications are uncertain.",
    },
    "hi": {
        "missing_image": "कृपया एक तस्वीर भेजें।",
        "invalid_request": "अनुरोध में कुछ जानकारी अमान्य है।",
        "invalid_image": "तस्वीर की फ़ाइल पढ़ी नहीं जा सकी।",
        "empty_image": "तस्वीर की फ़ाइल खाली है।",
        "unsupported_image": "JPEG, PNG या WebP तस्वीर भेजें।",
        "image_dimensions": "तस्वीर की हर भुजा 1 से 4096 पिक्सेल की होनी चाहिए।",
        "too_large": "तस्वीर या अनुरोध अपलोड सीमा से बड़ा है।",
        "invalid_language": "जवाब की भाषा के लिए en, hi या ta चुनें।",
        "invalid_ocr_languages": "लिखावट पढ़ने के लिए en, hi या ta को अल्पविराम से अलग करके दें।",
        "unsupported_ocr_selection": "लिखावट की भाषा केवल पाठ और समाप्ति तारीख पहचानने के लिए चुनी जा सकती है।",
        "blurry": "तस्वीर धुंधली है। कृपया कैमरा स्थिर रखें।",
        "too_dark": "तस्वीर बहुत अँधेरी है। बेहतर रोशनी में जाएँ।",
        "too_bright": "तस्वीर बहुत उजली है। सीधी रोशनी से दूर जाएँ।",
        "low_text_confidence": "कुछ लिखावट छूट गई हो या गलत पढ़ी गई हो सकती है।",
        "ocr_empty": "पढ़ने योग्य लिखावट नहीं मिली। पास से या बेहतर रोशनी में तस्वीर लें।",
        "ocr_weights_unavailable": "चुनी गई भाषा की लिखावट पढ़ने की फ़ाइल उपलब्ध नहीं है।",
        "service_busy": "सेवा व्यस्त है। बाद में प्रयास करें।",
        "service_error": "पहचान पूरी नहीं हो सकी।",
        "recognition_failed": "अभी तस्वीर का विश्लेषण नहीं हो सका। फिर से कोशिश करें।",
        "currency_disabled": "मुद्रा पहचान अभी उपलब्ध नहीं है।",
        "currency_model_unavailable": "मुद्रा पहचान अस्थायी रूप से उपलब्ध नहीं है।",
        "objects_empty": "पहचानने योग्य कोई वस्तु नहीं मिली।",
        "objects_uncertain": "वस्तुओं की पहचान पक्की नहीं है।",
        "objects_more": "कुछ और वस्तुएँ भी दिखाई दे रही हैं।",
        "object_group": "{position} {count} {label} दिखाई दे रहे हैं।",
        "left": "बाईं ओर", "center": "बीच में", "right": "दाईं ओर",
    },
    "ta": {
        "missing_image": "ஒரு படத்தை அனுப்புங்கள்.",
        "invalid_request": "கோரிக்கையில் உள்ள சில தகவல்கள் செல்லுபடியாகவில்லை.",
        "invalid_image": "படக் கோப்பைப் படிக்க முடியவில்லை.",
        "empty_image": "படக் கோப்பு காலியாக உள்ளது.",
        "unsupported_image": "JPEG, PNG அல்லது WebP வடிவில் படத்தை அனுப்புங்கள்.",
        "image_dimensions": "படத்தின் ஒவ்வொரு பக்கமும் 1 முதல் 4096 பிக்சல்கள் வரை இருக்க வேண்டும்.",
        "too_large": "படம் அல்லது கோரிக்கை பதிவேற்ற வரம்பை மீறுகிறது.",
        "invalid_language": "பதில் மொழிக்கு en, hi அல்லது ta என்பதைத் தேர்ந்தெடுக்கவும்.",
        "invalid_ocr_languages": "உரையைப் படிக்க en, hi அல்லது ta மொழிக் குறியீடுகளை காற்புள்ளியால் பிரித்துக் கொடுக்கவும்.",
        "unsupported_ocr_selection": "உரை அல்லது காலாவதித் தேதி கண்டறிதலுக்கு மட்டுமே உரை மொழியைத் தேர்ந்தெடுக்க முடியும்.",
        "blurry": "படம் மங்கலாக உள்ளது. கேமராவை அசைக்காமல் பிடியுங்கள்.",
        "too_dark": "படம் மிகவும் இருட்டாக உள்ளது. நல்ல வெளிச்சத்திற்குச் செல்லுங்கள்.",
        "too_bright": "படம் மிகவும் பிரகாசமாக உள்ளது. நேரடி வெளிச்சத்திலிருந்து விலகுங்கள்.",
        "low_text_confidence": "சில எழுத்துகள் விடுபட்டிருக்கலாம் அல்லது தவறாகப் படிக்கப்பட்டிருக்கலாம்.",
        "ocr_empty": "படிக்கக்கூடிய உரை கிடைக்கவில்லை. அருகில் சென்று அல்லது நல்ல வெளிச்சத்தில் படம் எடுங்கள்.",
        "ocr_weights_unavailable": "தேர்ந்தெடுத்த மொழிக்கான உரை அங்கீகாரக் கோப்பு நிறுவப்படவில்லை.",
        "service_busy": "சேவை தற்போது பிஸியாக உள்ளது. பின்னர் முயலுங்கள்.",
        "service_error": "அடையாளம் காணும் பணியை முடிக்க முடியவில்லை.",
        "recognition_failed": "இப்போது படத்தைப் பகுப்பாய்வு செய்ய முடியவில்லை. மீண்டும் முயலுங்கள்.",
        "currency_disabled": "பணத்தை அடையாளம் காணும் வசதி தற்போது கிடைக்கவில்லை.",
        "currency_model_unavailable": "பணத்தை அடையாளம் காணும் வசதி தற்காலிகமாகக் கிடைக்கவில்லை.",
        "objects_empty": "அடையாளம் காணக்கூடிய பொருட்கள் எதுவும் தென்படவில்லை.",
        "objects_uncertain": "பொருட்களின் அடையாளம் உறுதியாகத் தெரியவில்லை.",
        "objects_more": "மேலும் சில பொருட்களும் தென்படுகின்றன.",
        "object_group": "{position} {count} {label} தென்படுகிறது.",
        "left": "இடப்புறத்தில்", "center": "நடுவில்", "right": "வலப்புறத்தில்",
    },
}
COUNT_WORDS = {
    "hi": "शून्य एक दो तीन चार पाँच छह सात आठ नौ दस".split(),
    "ta": "பூஜ்யம் ஒரு இரண்டு மூன்று நான்கு ஐந்து ஆறு ஏழு எட்டு ஒன்பது பத்து".split(),
}


def message(language: Language, key: str, **values: str) -> str:
    return COMMON_MESSAGES[language][key].format(**values)
