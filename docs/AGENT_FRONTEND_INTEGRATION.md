# B6 mobile integration guide for Vedant

Use the [agent contract](AGENT_API_CONTRACT.md#b6-public-agent-endpoints) and [examples and measured results](AGENT_API_EXAMPLES.md). This is a backend handover. The camera, microphone, PWA and client implementation remain on the frontend branch. The earlier [single-image handover](FRONTEND_INTEGRATION.md) still applies to `/api/v1/analyze`.

## Local development

Use an approved B6/E2 checkout. Run these commands from the repository root on an Apple Silicon Mac with native Python 3.11. The reference run used Python 3.11.18. Create the dedicated environment once. The agent specification includes the backend requirements and adds the pinned agent packages; pass the verified macOS arm64 constraints file for reproducible versions. Installation requires package access. Keep the original project environment separate.

```sh
python3.11 --version
python3.11 -m venv "$HOME/.venvs/visionassistant-agent"
source "$HOME/.venvs/visionassistant-agent/bin/activate"
python -m pip install -r backend/requirements-agent.txt -c backend/constraints-macos-arm64-py311.txt
python -m pip check
```

Obtain the approved local models using the [model setup instructions](FRONTEND_INTEGRATION.md#install-model-files). The weights and traineddata are outside Git. Use the activated agent Python for the binding check. The following example uses the default model paths. For custom paths adjust the checks and set `OCR_MODEL_DIR` and `YOLO_MODEL_PATH` accordingly. Keep keys and private configuration out of Git.

```sh
source "$HOME/.venvs/visionassistant-agent/bin/activate"
python -c 'from tesserocr import tesseract_version; print(tesseract_version())'
test -s ml/models/yolo11n.pt && test -s ml/models/ocr/eng.traineddata && \
test -s ml/models/ocr/hin.traineddata && test -s ml/models/ocr/tam.traineddata
```

Confirm those checks succeed. In the same shell start one backend worker.

```sh
MODEL_WARMUP=true AGENT_ENABLED=true AGENT_PLANNER_PROVIDER=deterministic \
AGENT_CLOUD_ALLOWED=false CURRENCY_ENABLED=false \
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5500 \
LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false \
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

Wait for `GET /health/ready` to return HTTP `200` (`"ready": true`) before sending detection requests. See [B7 Frontend Integration Contract and Handover](B7_FRONTEND_INTEGRATION_HANDOVER.md) for the updated contract comparison against `origin/feat/frontend-development@faf38a4`.

Restart after changing configuration. No Gemini key is required. Open `http://127.0.0.1:8000/docs` when enabled. Try session creation first. Paste only the returned token in Swagger's **Authorize** box and supply the session ID and revision in their own fields. Log out and close Swagger after testing. Avoid screenshots, shared sessions and browser extensions that record API traffic. The default disabled configuration keeps the legacy OpenAPI paths. Agent actions then return 503. The capabilities URL remains callable.

On a laptop point the client at `http://127.0.0.1:8000`. Match the **page origin** exactly in CORS, including the port. Loopback on a phone refers to the phone. Use a trusted HTTPS development origin reachable by the phone with a same-origin reverse proxy forwarding the API to loopback. For separate origins use HTTPS for both and allow the exact frontend origin. Never send bearer credentials over untrusted LAN HTTP. Camera and microphone testing require a secure browser context and user permission. Test denial, loss of focus and a file-picker alternative.

## JavaScript client example

Use a module per tab. Supply an existing status region, result container and cancel button. The client keeps only the active session in memory. Use a new operation for a new query, image, revision or language. For a lost response the same operation can be submitted again within the retry window. After a cancellation or uncertain update, reconcile the revision before taking another action. Never retry automatically.

```js
const base = "http://127.0.0.1:8000/api/v1/agent"
const statusNode = document.getElementById("agent-status") // role="status"
const resultNode = document.getElementById("agent-result")
let session = null
let active = null

async function request(path, method, body, extra = {}) {
  if (active) throw new Error("Finish or cancel the current request first.")
  const controller = new AbortController()
  active = controller
  const timer = setTimeout(() => controller.abort(), 50000)
  const headers = new Headers(extra)
  if (path !== "/sessions" && path !== "/capabilities") {
    if (!session) {
      clearTimeout(timer)
      active = null
      throw new Error("Start a session first.")
    }
    headers.set("Authorization", "Bearer " + session.token)
  }
  statusNode.textContent = "Processing…"
  resultNode.setAttribute("aria-busy", "true")
  try {
    const response = await fetch(base + path, {
      method, headers, body, signal: controller.signal,
      cache: "no-store", credentials: "omit", redirect: "error"
    })
    const data = response.status === 204 ? null : await response.json()
    if (response.status === 401) {
      session = null
      resultNode.textContent = ""
      window.speechSynthesis?.cancel()
    }
    if (session && data?.session_id === session.session_id &&
        Number.isSafeInteger(data.revision)) {
      session.revision = Math.max(session.revision, data.revision)
    }
    if (!response.ok) {
      if (response.status === 409 && Number.isSafeInteger(data.revision) && session) {
        session.revision = Math.max(session.revision, data.revision)
      }
      throw new Error(data?.response_text || data?.message || "Request failed.")
    }
    statusNode.textContent = ""
    return data
  } catch (error) {
    statusNode.textContent = controller.signal.aborted
      ? "Request cancelled. The server may still finish."
      : error.message || "Check your connection and try again."
    throw error
  } finally {
    clearTimeout(timer)
    resultNode.setAttribute("aria-busy", "false")
    active = null
  }
}

async function start() {
  const capabilities = await request("/capabilities", "GET")
  if (!capabilities.enabled) {
    statusNode.textContent = "The agent is unavailable."
    return false
  }
  session = await request("/sessions", "POST")
  return true
}

function operation(query, photo, language, ocrProfile) {
  if (!session) throw new Error("Start a session first.")
  const fields = {
    session_id: session.session_id, expected_revision: session.revision,
    request_id: crypto.randomUUID(), query, mode: "auto"
  }
  if (language) fields.language = language
  if (ocrProfile) fields.ocr_languages = ocrProfile
  return async () => {
    if (fields.session_id !== session?.session_id) throw new Error("Session changed.")
    let data
    if (photo) {
      const form = new FormData()
      for (const [name, value] of Object.entries(fields)) form.append(name, String(value))
      form.append("image", photo, "capture.jpg")
      data = await request("/analyze", "POST", form)
    } else {
      data = await request("/followup", "POST", JSON.stringify(fields),
                           {"Content-Type": "application/json"})
    }
    resultNode.textContent = data.response_text
    return data
  }
}

async function forget(remove = false) {
  const path = "/sessions/" + encodeURIComponent(session.session_id)
  await request(path + (remove ? "" : "/clear"), remove ? "DELETE" : "POST",
                undefined, {"X-Expected-Revision": String(session.revision)})
  if (remove) session = null
  window.speechSynthesis?.cancel()
  resultNode.textContent = ""
  statusNode.textContent = remove ? "Session deleted." : "Context cleared."
}

document.getElementById("agent-cancel").onclick = () => {
  active?.abort()
  window.speechSynthesis?.cancel()
}
```

Take the photo from a camera canvas with `toBlob` or a file picker. Example use inside a user action follows.

```js
async function readLabel(photo) {
  if (!session && !await start()) return
  const read = operation("Read this label", photo, "en", "en")
  const result = await read()
  if (result.status === "completed") return result
  // Let the user choose clarification, retake or a new task.
}

// Call on a separate user action after reading the label.
async function askExpiry() {
  return operation("When does it expire?", null)()
}
```

Omit the language on a spoken language-change command so the command can set it. Explicit language takes precedence. The OCR profile describes the text on the document. Leave it out of a follow-up unless the same profile is required. The browser supplies the multipart boundary. Do not set Content-Type on FormData.

## Speech and accessible interaction

Use one polite live region for progress and actionable errors. Keep visible text, focus and a keyboard-accessible typed alternative. Do not echo the same answer through both application speech and the screen reader. Use final recognition transcripts only and pause listening during playback. Distinguish capturing, uploading, processing and recapture. Localize these client-owned messages. The server returns guidance in the response language, with Accept-Language for early errors.

```js
function play(result, knownSourceLocale) {
  const engine = window.speechSynthesis
  if (!engine) return
  engine.cancel()
  const voices = engine.getVoices()
  const locales = {en: "en-IN", hi: "hi-IN", ta: "ta-IN"}
  for (const segment of result.speech_segments) {
    const locale = locales[segment.language] || knownSourceLocale
    if (!locale) {
      statusNode.textContent = "Choose a voice for the original text."
      continue
    }
    const voice = voices.find(v => v.lang === locale) ||
      voices.find(v => v.lang.split("-")[0] === locale.split("-")[0])
    if (!voice) {
      statusNode.textContent = "Voice unavailable. The text is on screen."
      continue
    }
    const part = new SpeechSynthesisUtterance(segment.text)
    part.lang = locale
    part.voice = voice
    engine.speak(part)
  }
}
```

Refresh voice choices on `voiceschanged`. Unknown source language is intentional. Use a verified source locale or a user choice. Never translate implicitly or interpret text as HTML, SSML or a tool command. Browser speech recognition and voices may use vendor services. Obtain permission and explain the privacy implications. Keep previous-photo disclosures and uncertainty warnings audible. A detection gives no safe-path guarantee. A date does not establish consumption safety.

## Recovering a lost response

An abort stops the browser wait. The server may have committed the turn. Keep the operation closure in memory while the result is uncertain. For an explicit user retry invoke the same closure with its original UUID, revision, photo and fields. Only the most recent eligible result within 30 seconds can replay. A replayed upload still needs validation. Do not start another turn first.

A 409 may supply the server revision. It cannot recover lost speech or establish which photo was processed. A busy response can omit the revision. Wait for the first request to finish before trying the unchanged operation again. If a retry is unavailable or context is uncertain, offer to clear with the confirmed revision or start a fresh session and recapture. Do not silently resubmit using a new revision. There is no history or session-read endpoint.

Creation, clear and delete have no replay key. A lost creation token cannot be retrieved. Let that session expire. A repeated clear with the original revision may return 409 after success. Confirm before clearing again. A repeated delete can return 401 after success. Discard local credentials on 401. Never treat a transport failure as proof of deletion.

## Recovery and B7 handover

- Use the latest returned revision, including on 500, 503 or 504 turn results. A 409 without revision can mean a turn is still active. Wait for completion. A stale revision requires reviewing the current context before creating a new operation. Never change a retry's fields or ID.
- On 401 discard the session and old operations. Start a new session and request a fresh capture. Never attach an old request to a new owner. On 429 wait for capacity. On 503 check capabilities and offer the existing single-image route as a separate user choice. On 504 explain that inference may continue and offer retry when ready.
- Show the server's clarification or recapture text. Ask for a fresh photo when requested. After replacement, clearing or deletion, discard obsolete results, speech, image previews and retry closures. Stop camera tracks when leaving capture. Use `forget(false)` for clear and `forget(true)` for delete.
- Never put credentials in URLs, analytics, localStorage, IndexedDB, console output, error reports or service-worker caches. Exclude all agent traffic from PWA caching. No offline queue of images. Discard the retry closure and Blob on success or after 30 seconds.
- B7 requires joint contract confirmation, real camera and microphone testing, voice selection, screen readers, keyboard focus, installation, retakes, cancellation and recovery. The client examples are documentation only.
