"""Closed, local references. Only user queries enter this resolver."""

from unicodedata import normalize

from ..language import inferred_language
from ..services.query_intents import plan_route
from .schemas import PlannerContext

CLEAR = {"forget the previous image", "forget this image", "पिछली तस्वीर भूल जाओ", "முந்தைய படத்தை மறந்துவிடு"}
RESET = {"start a new conversation", "नई बातचीत शुरू करो", "புதிய உரையாடலைத் தொடங்கு"}
REPEAT = {"tell me again", "repeat", "say that again", "repeat that", "again", "फिर से बताओ",
          "दोबारा बताओ", "மீண்டும் சொல்லுங்கள்", "மீண்டும் சொல்"}
LANGUAGES = {"say it in hindi": "hi", "tell me in hindi": "hi", "हिंदी में बताओ": "hi", "हिन्दी में बताओ": "hi",
             "say it in tamil": "ta", "tell me in tamil": "ta", "தமிழில் சொல்லுங்கள்": "ta", "தமிழில் சொல்": "ta",
             "say it in english": "en", "tell me in english": "en", "in english": "en"}
READ = {"read it again", "read that again", "read the label again", "can you read the label again",
        "what does it say", "read this label", "read it", "read this",
        "read this sign", "read the text", "read that", "read text", "what does this say",
        "what does that say", "क्या लिखा है", "लेबल फिर से पढ़ो", "தமிழ் எழுத்தைப் படி",
        "read the previous image", "what does the previous image say", "फिर से पढ़ो", "इसे पढ़ो",
        "इस पर क्या लिखा है", "மீண்டும் படி", "லேபிளை மீண்டும் படி", "இதில் என்ன எழுதியிருக்கிறது"}
DATE = {"when does it expire", "when does this expire", "when does that expire",
        "check expiry", "check expiry date", "check the expiry date", "what is the expiry date",
        "expiry date", "इसकी एक्सपायरी डेट क्या है", "காலாவதி தேதி என்ன",
        "when does the previous product expire", "expiry", "यह कब समाप्त होगा", "यह कब एक्सपायर होगा",
        "இதன் காலாவதி தேதி என்ன", "இது எப்போது காலாவதியாகும்"}
NEW = {"what about this one", "और यह", "இது எப்படி"}
SCENE = {"describe the previous image", "what was in the previous image"}
GOALS = {"read_text": "Read this sign", "describe_scene": "Identify objects",
         "check_expiry": "Check the expiry date",
         "read_text_and_check_expiry": "Read this label and check the expiry date",
         "read_text_and_describe_scene": "Read this sign and identify the objects"}


def resolve(req: PlannerContext, preference, previous, fresh: bool, replaced: bool, pending=None):
    text = normalize("NFKC", req.query).casefold().strip().rstrip("?.!।").strip()
    # Inspect the words independently. An explicit mode otherwise masks
    # currency, privacy commands and questions about the current scene.
    route = plan_route("auto", req.query, rule_version="a22")
    inferred = inferred_language(route.language) if route.language in {"en", "hi", "ta", "hinglish", "tanglish"} else None
    language = req.language or (inferred if fresh and inferred is not None else None) or preference or inferred_language(route.language)
    language = req.language or LANGUAGES.get(text) or language
    action = None
    query = req.query
    if text in CLEAR | RESET:
        action = "reset" if text in RESET else "clear"
    elif any(f" {command} " in f" {text} " for command in CLEAR | RESET):
        action = "clarify"
    elif req.mode == "currency" or route.selected_service == "currency" or route.intent == "unsupported":
        mode = "currency" if req.mode == "currency" else "auto"
        return req.model_copy(update={"mode": mode, "language": language}), None
    elif fresh and (text in LANGUAGES or text in REPEAT):
        action = "clarify"
    elif "previous" in text.split() and (replaced or fresh or text not in READ | DATE | SCENE):
        action = "clarify"
    elif req.mode != "auto":
        if not fresh:
            if (req.mode == "object" or route.selected_service == "detection") and text not in SCENE:
                action = "missing"
            elif text and text not in {"ocr": READ, "expiry": DATE, "object": SCENE}[req.mode]:
                action = "clarify"
    elif fresh and not text and pending in GOALS:
        query = GOALS[pending]
    elif text in LANGUAGES or text in REPEAT or text in NEW:
        if text in NEW and not fresh:
            action = "retake"
        elif previous in GOALS:
            query = GOALS[previous]
        else:
            action = "clarify" if fresh else "missing"
    elif text in READ and not route.preferred_ocr_language:
        query = GOALS["read_text"]
    elif text in DATE:
        query = GOALS["check_expiry"]
    elif not fresh and text in SCENE:
        query = GOALS["describe_scene"]
    elif not fresh and route.selected_service == "detection":
        # A question about the current surroundings requires a fresh capture.
        action = "missing"
    elif not fresh and (
        route.reason == "conflicting_intents"
        or (previous is not None and route.selected_service in {"ocr", "expiry"} and text not in READ)
    ):
        action = "clarify"
    return req.model_copy(update={"language": language, "query": query}), action
