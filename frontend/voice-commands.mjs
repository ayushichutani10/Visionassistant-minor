const entries = [
  ["start", "Start camera|Open camera|Turn on camera|Activate camera|Enable camera|Turn the camera on",
    "कैमरा चालू करो|कैमरा खोलो|कैमरा शुरू करो|कैमरा ऑन करो",
    "Camera chalu karo|Camera kholo|Camera on karo|Camera start kar do|Camera start karo|Camera chaloo karo|कैमरा start करो|Camera चालू कर दो"],
  ["stop", "Stop camera|Close camera|Turn off camera|Disable camera|Turn the camera off",
    "कैमरा बंद करो|कैमरा रोक दो|कैमरा ऑफ करो|कैमरा बन्द करो",
    "Camera band karo|Camera off karo|Camera stop kar do|Camera stop karo|Camera bandh karo|कैमरा off करो|Camera बंद कर दो"],
  ["switch", "Switch camera|Flip camera|Change camera|Use the other camera",
    "कैमरा बदलो|दूसरा कैमरा खोलो|कैमरा बदल दो",
    "Camera change karo|Camera switch karo|Dusra camera kholo|कैमरा switch करो|Camera बदलो"],
  ["front", "Use front camera|Switch to front camera|Open selfie camera",
    "सामने वाला कैमरा खोलो|सामने का कैमरा चलाओ",
    "Front camera kholo|Selfie camera chalu karo|फ्रंट camera खोलो|Front कैमरा चालू करो"],
  ["back", "Use back camera|Switch to rear camera|Open back camera",
    "पीछे वाला कैमरा खोलो|पीछे का कैमरा चलाओ",
    "Back camera chalu karo|Rear camera kholo|बैक camera खोलो|Back कैमरा चालू करो"],
  ["capture", "Capture image|Capture photo|Take a photo|Take a picture|Click a picture|Click photo|Take a snapshot|Capture now|Take a photograph|Capture|Take photo|Capture picture|Click a photo",
    "फोटो खींचो|फोटो लो|तस्वीर लो|तस्वीर खींचो|फोटो खींच दो|एक फोटो लो|फोटो कैप्चर करो",
    "Photo kheecho|Photo khicho|Photo lo|Photo le lo|Picture lo|Photo click karo|Image capture karo|Ek photo le lo|Photo kheench do|Photo khincho|फोटो capture करो|Photo खींच दो|Photo खींचो|फोटो kheecho|Photo लो|फोटो click करो"],
  ["retake", "Retake image|Take another photo|Capture again|Retake picture|Take another picture|Take a new photo|Take a new picture|Retake photo",
    "दोबारा फोटो लो|फिर से फोटो खींचो|नई तस्वीर लो|फिर से फोटो लो|फिर से तस्वीर लो|फिर से तस्वीर खींचो",
    "Dobara photo lo|Phir se photo kheecho|Nayi photo lo|Photo retake karo|Dobaara photo lo|दोबारा photo लो|Photo फिर से लो|Dobara फोटो लो|फिर से photo kheecho"],
  ["object", "Detect objects|Identify objects|What is this|What is in front of me|Describe my surroundings|Tell me what you see|Object detection|Find objects|What objects are here|Detect object|Identify object",
    "यह क्या है|मेरे सामने क्या है|आसपास क्या है|मुझे बताओ यह क्या है|सामने की चीज पहचानो|वस्तु पहचानो|चीज़ पहचानो|वस्तुएँ पहचानो|ऑब्जेक्ट पहचानो",
    "Ye kya hai|Mere saamne kya hai|Aas paas kya hai|Object detect karo|Mujhe batao ye kya hai|Yeh kya hai|Mere samne kya hai|ऑब्जेक्ट detect करो|Object पहचानो"],
  ["ocr", "Read text|Read this|Read this document|Scan text|Read this label|Tell me what is written|OCR|Read this aloud|Read text aloud|Read it|Read it aloud",
    "यह पढ़ो|यह पढ़कर बताओ|क्या लिखा है|इस दस्तावेज को पढ़ो|टेक्स्ट पढ़ो|इस दस्तावेज़ को पढ़ो|लिखा हुआ पढ़ो|इसे पढ़ो|टेक्स्ट पढ़कर सुनाओ",
    "Ye padho|Ye padh ke batao|Kya likha hai|Text read karo|Document padh do|Yeh parho|Text padho|टेक्स्ट read करो|Document पढ़ दो|Text पढ़ो|टेक्स्ट padho"],
  ["currency", "Recognize currency|Identify this note|How much money is this|What denomination is this|Check currency|Recognise currency|Currency recognition|Identify money|Detect currency|Recognize money|Identify banknote",
    "यह कितने का नोट है|यह कौन सा नोट है|नोट पहचानो|यह कितने रुपये हैं|मुद्रा पहचानो|यह कितने रुपए हैं",
    "Ye kitne ka note hai|Note pehchano|Currency check karo|Ye kitne rupaye hain|Note pahchano|Currency पहचानो|नोट identify करो|Note पहचानो"],
  ["expiry", "Check expiry date|Find expiry date|Is this expired|When does this expire|Read expiration date|Check expiry|Check expiration date|Expiry date detection|Read expiry date|Detect expiry date|Find expiration date|Check use by date|Expiry date",
    "एक्सपायरी डेट बताओ|समाप्ति की तारीख बताओ|यह कब तक इस्तेमाल कर सकते हैं|क्या इसकी तारीख निकल गई है|एक्सपायरी डेट देखो|समाप्ति तिथि जाँचो",
    "Expiry date batao|Expiry check karo|Ye kab expire hoga|Kya ye expired hai|Expiry date btao|Expiry डेट बताओ|एक्सपायरी date check करो|Expiry बताओ"],
  ["repeat", "Repeat result|Say that again|Repeat last answer|Read result again|Repeat|Repeat the result|Read result|Say it again|Repeat results",
    "फिर से बताओ|दोबारा बोलो|एक बार और बताओ|परिणाम दोहराओ|फिर से सुनाओ|दोहराओ",
    "Phir se batao|Dobara bolo|Result repeat karo|Fir se batao|Result दोहराओ|दोबारा result बोलो"],
  ["quiet", "Stop speaking|Stop talking|Be quiet|Stop audio|Stop reading|Silence",
    "बोलना बंद करो|चुप हो जाओ|आवाज बंद करो|आवाज़ बंद करो",
    "Bolna band karo|Chup ho jao|Audio band karo|Bolna bandh karo|Audio बंद करो|आवाज off करो"],
  ["help", "Help|Show commands|What can you do|How do I use this|What can I say|Help me|List voice commands|Read the commands",
    "मदद करो|तुम क्या कर सकते हो|इसे कैसे इस्तेमाल करें|मदद|कमांड बताओ",
    "Help karo|Tum kya kar sakte ho|Commands batao|Kaise use karu|Kaise use karoon|Help करो|कमांड show करो"]
];

export const commandRegistry = entries.map(([intent, en, hi, mixed]) => ({
  intent, en: en.split("|"), hi: hi.split("|"), mixed: mixed.split("|")
}));

export function normalizeTranscript(transcript) {
  return transcript.normalize("NFKC").toLowerCase()
    .replace(/[\u200c\u200d]/gu, "")
    .replace(/[^\p{L}\p{M}\p{N}\s]/gu, " ")
    .replace(/\s+/gu, " ").trim();
}

const aliases = new Map();
for (const { intent, en, hi, mixed } of commandRegistry) {
  for (const phrase of [...en, ...hi, ...mixed]) {
    const key = normalizeTranscript(phrase);
    if (aliases.has(key)) {
      throw new Error(`Duplicate voice alias: ${phrase}`);
    }
    aliases.set(key, intent);
  }
}
export const commandAliasCount = aliases.size;

const leading = /^(?:please |(?:can|could|would|will) you |i (?:want|need) you to |hey (?:assistant|visionassistant) |कृपया |ज़रा |जरा |(?:(?:kya )?aap|kripya|zara) )+/u;
const trailing = /(?: (?:please|कृपया|for me|अगर हो सके|ji|जी|na|ना|sakte ho|सकते हो|kar dijiye|kar dijie|कर दीजिए))+$/u;
const connectors = / (?:and then|and|then|aur phir|aur|phir|और फिर|और|फिर|उसके बाद) /gu;
const analyses = new Set(["object", "ocr", "currency", "expiry"]);
const opening = new Set(["start", "front", "back", "switch"]);

function interpretPhrase(phrase) {
  const clean = phrase.replace(leading, "").replace(trailing, "").trim();
  const exact = aliases.get(phrase) ?? aliases.get(clean);
  if (exact) {
    return exact;
  }
  const variants = [
    clean.replace(/\b(?:the|my) (?=camera\b|text\b|image\b|photo\b|picture\b|currency\b|expiry\b|expiration\b|result\b|objects?\b)/gu, ""),
    clean.replace(/(?: kar (?:do|dena|dijiye|dijie)| kardo| kijiye)$/u, " karo"),
    clean.replace(/(?: कर (?:दो|दो ना|दीजिए)| कीजिए)$/u, " करो"),
    clean.replace(/(?: karo| kar do| करो| कर दो)$/u, ""),
    clean.replace(/फ\u093Cोटो|फ़ोटो/gu, "फोटो")
  ];
  return variants.map(variant => aliases.get(variant)).find(Boolean) ?? null;
}

// Prefer complete aliases, then accept only ordered camera and analysis workflows.
export function interpretCommand(transcript) {
  const normalized = normalizeTranscript(transcript);
  const exact = interpretPhrase(normalized);
  if (exact) {
    return { normalized, intents: [exact] };
  }
  const parts = normalized.split(connectors);
  const intents = parts.map(interpretPhrase);
  const [first, second, third] = intents;
  const capturing = first === "capture" || first === "retake";
  const valid = (parts.length === 2 && (
    ((opening.has(first) || capturing) && analyses.has(second)) ||
    (opening.has(first) && second === "capture")
  )) || (parts.length === 3 && opening.has(first) && second === "capture" && analyses.has(third));
  return { normalized, intents: valid ? intents : [] };
}
