import { documentSpeech } from "./ocr.mjs";

const labels = {
  expiry: "Expiry", manufacturing: "Manufacturing", best_before: "Best before",
  use_by: "Use by", packaging: "Packaging", unclassified: "Unclassified"
};
const statuses = {
  expired: "Printed date has passed",
  not_expired: "Printed date has not passed",
  expires_today: "Printed date is today",
  expiring_soon: "Printed date is approaching",
  unknown: "Date status could not be determined",
  ambiguous: "Date is ambiguous",
  not_found: "No expiry date identified"
};
const reasonLabels = {
  conflicting_dates: "Conflicting dates were found.",
  ambiguous_format: "The numeric date has more than one possible interpretation.",
  missing_expiry_label: "The detected dates did not establish an expiry date.",
  no_readable_text: "No readable label text was found.",
  no_date_found: "No date was found in the recognized text.",
  unreadable_date: "The printed date could not be read as a valid date.",
  invalid_date: "The printed date is not valid on the calendar.",
  reference_after_expiry: "A reference date is later than the apparent expiry date.",
  low_ocr_confidence: "The date text was read with low confidence.",
  month_precision: "The label provides a month without a day."
};

export function expiryResult({ body, speechLocale }) {
  const text = body.spoken_response;
  const warnings = body.quality?.warnings ?? [];
  if (body.status === "clarification_required") {
    return { state: "clarification", text, speechLocale, warnings };
  }

  const service = body.service_result;
  const result = service?.result;
  if (service?.service_name !== "expiry" || !Object.hasOwn(statuses, result?.status) ||
      typeof result.recognized_text !== "string" || !Array.isArray(result.candidates) ||
      !result.candidates.every(candidate => typeof candidate?.text === "string" &&
        Object.hasOwn(labels, candidate.classification) && Array.isArray(candidate.possible_dates) &&
        candidate.possible_dates.every(value => typeof value === "string"))) {
    return { state: "unavailable", text: "The backend returned unexpected expiry data. Try Retry Analysis." };
  }

  const states = { ambiguous: "clarification", unknown: "uncertain", not_found: "noResult" };
  const unselected = ["ambiguous", "not_found"].includes(result.status);
  const date = !unselected && ["expiry", "best_before", "use_by"].includes(result.classification) &&
    typeof result.normalized_date === "string" ? result.normalized_date : null;
  const uncertainty = service.warnings.find(warning => warning.code === "low_text_confidence");
  return {
    state: Object.hasOwn(states, result.status) ? states[result.status] : "success",
    text, speechLocale, warnings: uncertainty ? [uncertainty, ...warnings] : warnings,
    documentText: result.recognized_text,
    documentSegments: documentSpeech(result.recognized_text, body.language?.ocr_languages ?? []),
    expiry: {
      status: statuses[result.status],
      reason: Object.hasOwn(reasonLabels, result.reason) ? reasonLabels[result.reason] : "",
      date, label: date ? labels[result.classification] : null,
      assumption: date && typeof result.calculation_assumption === "string" ? result.calculation_assumption : "",
      candidates: result.candidates.map(candidate => ({
        text: candidate.text, label: labels[candidate.classification],
        normalized: typeof candidate.normalized_date === "string" ? candidate.normalized_date : null,
        alternatives: candidate.possible_dates,
        issue: Object.hasOwn(reasonLabels, candidate.issue) ? reasonLabels[candidate.issue] : "",
        confidence: Number.isFinite(candidate.ocr_confidence) && candidate.ocr_confidence >= 0 &&
          candidate.ocr_confidence <= 1 ? candidate.ocr_confidence : null
      }))
    }
  };
}
