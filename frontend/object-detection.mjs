// Matches the backend's uncertainty threshold for the highest detection score.
const LOW_CONFIDENCE = 0.5;
const positions = new Set(["left", "center", "right"]);

export function detectionResult({ body, speechLocale }) {
  const service = body.service_result;
  const result = service?.result;
  if (service?.service_name !== "detection" || !Array.isArray(result?.objects) ||
      result.count !== result.objects.length || !result.objects.every(object =>
        typeof object?.label === "string" && object.label.trim() && positions.has(object.position) &&
        Number.isFinite(object.confidence) && object.confidence >= 0 && object.confidence <= 1)) {
    return {
      state: "unavailable",
      text: "The backend returned unexpected object data. Try Retry Analysis."
    };
  }
  return {
    state: result.count === 0 ? "noResult"
      : service.confidence != null && service.confidence < LOW_CONFIDENCE ? "lowConfidence" : "success",
    text: body.spoken_response,
    spokenText: body.spoken_response,
    speechLocale,
    detections: result,
    warnings: body.quality.warnings
  };
}
