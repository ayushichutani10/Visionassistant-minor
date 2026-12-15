const denominations = new Set([10, 20, 50, 100, 200, 500, 2000]);
const rejectionReasons = new Set(["background", "low_confidence", "ambiguous"]);
const retakeGuidance = {
  "en-IN": "If needed, retake the photo with one complete note in view.",
  "hi-IN": "ज़रूरत हो तो एक पूरा नोट दिखाकर दोबारा फ़ोटो लें।",
  "ta-IN": "தேவைப்பட்டால், ஒரு முழு நோட்டு தெரியும்படி மீண்டும் படம் எடுக்கவும்."
};

export function currencyResult({ body, speechLocale }) {
  const service = body.service_result;
  const result = service?.result;
  const recognized = result?.recognition_status === "recognized" &&
    result.rejection_reason === null && denominations.has(result.denomination);
  const rejected = result?.recognition_status === "rejected" &&
    result.denomination === null && rejectionReasons.has(result.rejection_reason);

  if (service?.service_name !== "currency" || result?.currency !== "INR" || (!recognized && !rejected)) {
    return {
      state: "unavailable",
      text: "The backend returned an unexpected currency result. Try Retry Analysis."
    };
  }

  const text = body.spoken_response;
  const warnings = body.quality.warnings;
  if (rejected) {
    return {
      state: result.rejection_reason === "background" ? "noResult" : "lowConfidence",
      text: [text, retakeGuidance[speechLocale] ?? retakeGuidance["en-IN"]].filter(Boolean).join(" "),
      speechLocale, warnings
    };
  }

  return {
    state: "success", text, speechLocale, warnings,
    currency: { denomination: result.denomination, confidence: service.confidence }
  };
}
