const locales = { en: "en-IN", hi: "hi-IN", ta: "ta-IN" };
const summaries = {
  "en-IN": "Recognized text is ready in the results.",
  "hi-IN": "पहचाना गया टेक्स्ट परिणामों में उपलब्ध है।",
  "ta-IN": "அடையாளம் காணப்பட்ட உரை முடிவுகளில் உள்ளது."
};

// Script guides pronunciation for the three supported profiles. Preserve all
// original characters, including joiners and line breaks, in document order.
export function documentSpeech(text, languages) {
  const runs = [];
  let pending = "";
  for (const char of text) {
    const lang = /\p{Script=Tamil}/u.test(char) ? "ta-IN"
      : /\p{Script=Devanagari}/u.test(char) ? "hi-IN"
      : /\p{Script=Latin}/u.test(char) ? "en-IN" : null;
    const previous = runs.at(-1);
    if (!lang && !previous) {
      pending += char;
    } else if (!lang || previous?.lang === lang) {
      previous.text += char;
    } else {
      runs.push({ text: pending + char, lang, document: true });
      pending = "";
    }
  }
  if (!runs.length && pending) {
    runs.push({ text: pending, lang: languages.length === 1 ? locales[languages[0]] : null, document: true });
  }
  return runs;
}

export function ocrResult({ body, speechLocale }) {
  const service = body.service_result;
  const result = service?.result;
  if (service?.service_name !== "ocr" || typeof result?.text !== "string" ||
      !Array.isArray(result.languages) || !result.languages.every(lang => Object.hasOwn(locales, lang))) {
    return { state: "unavailable", text: "The backend returned unexpected text data. Try Retry Analysis." };
  }
  const quality = body.quality.warnings;
  const uncertainty = service.warnings.find(warning => warning.code === "low_text_confidence");
  const warnings = uncertainty ? [uncertainty, ...quality] : quality;
  if (!result.text.trim()) {
    return { state: "noResult", text: body.spoken_response, speechLocale, warnings };
  }

  const documentSegments = documentSpeech(result.text, result.languages);
  const spoken = body.spoken_response;
  // Match the backend's newline-delimited document block, even if a short
  // document also appears as a substring inside a localized warning.
  const offset = `\n${spoken}\n`.indexOf(`\n${result.text}\n`);
  const assistant = offset >= 0
    ? [spoken.slice(0, offset), spoken.slice(offset + result.text.length)] : ["", ""];
  const speechSegments = [
    { text: assistant[0], lang: speechLocale },
    ...documentSegments,
    { text: assistant[1], lang: speechLocale },
    ...warnings.filter(warning => !assistant.some(part => part.includes(warning.message)))
      .map(warning => ({ text: warning.message, lang: speechLocale }))
  ];
  return {
    state: uncertainty ? "lowConfidence" : "success",
    text: summaries[speechLocale] ?? summaries["en-IN"],
    speechLocale, documentText: result.text, documentSegments, speechSegments,
    confidence: service.confidence, warnings
  };
}
