const localHost = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
const enabled = localHost && new URLSearchParams(location.search).get("voiceDebug") === "1";

// Opt-in developer console only. Transcripts are neither stored nor sent by this logger.
export function voiceDiagnostic(event, details) {
  if (enabled) {
    console.debug(`[VisionAssistant] ${event}`, details);
  }
}
