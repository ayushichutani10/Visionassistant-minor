# B6 agent API examples and verification

See the [contract](AGENT_API_CONTRACT.md#b6-public-agent-endpoints) for schemas and [mobile guide](AGENT_FRONTEND_INTEGRATION.md) for setup, FormData, cancellation and speech. The [legacy examples](FRONTEND_API_EXAMPLES.md) continue to cover the separate single-image service.

## Local walkthrough

Use the enabled local server and the existing approved English label fixture. This Python example keeps the bearer credential in process memory. The image is supplied as the first command-line argument. It creates a session, submits a label, checks its date, clears evidence and deletes the session. Use synthetic data while testing. Avoid recording request bodies and responses.

```python
from pathlib import Path
from sys import argv
from uuid import uuid4
import httpx

with httpx.Client(base_url="http://127.0.0.1:8000/api/v1/agent/",
                  timeout=50, trust_env=False) as client:
    assert client.get("capabilities").raise_for_status().json()["enabled"]
    state = client.post("sessions").raise_for_status().json()
    sid = state["session_id"]
    client.headers["Authorization"] = "Bearer " + state.pop("token")
    fields = dict(session_id=sid, expected_revision=state["revision"],
                  request_id=str(uuid4()), query="Read this label",
                  language="en", ocr_languages="en")
    with Path(argv[1]).open("rb") as image:
        read = client.post("analyze", data=fields, files={"image": image})
    state = read.raise_for_status().json()
    follow = dict(session_id=sid, expected_revision=state["revision"],
                  request_id=str(uuid4()), query="When does it expire?")
    state = client.post("followup", json=follow).raise_for_status().json()
    print(state["status"], state["earlier_photo"])
    path = "sessions/" + sid
    revision = {"X-Expected-Revision": str(state["revision"])}
    state = client.post(path + "/clear", headers=revision).raise_for_status().json()
    revision["X-Expected-Revision"] = str(state["revision"])
    assert client.delete(path, headers=revision).status_code == 204
```

A successful date follow-up on the synthetic label has the following relevant fields. This illustrative excerpt omits private identifiers and speech. The date status depends on the configured local day.

```json
{
  "schema_version": "1",
  "revision": 2,
  "image_revision": 1,
  "status": "completed",
  "language": "en",
  "earlier_photo": true,
  "replayed": false,
  "observations": [
    {"tool": "read_text"},
    {"tool": "check_expiry", "date": "2030-12-31", "precision": "day"}
  ]
}
```

An invalid bearer, an inaccessible session and a deleted session share HTTP 401.

```json
{"status":"error","code":"inaccessible","message":"Start a new session.","language":"en","revision":null}
```

## Offline HTTP verification

On 14 December 2026 the isolated Python 3.11.18 environment ran `python -m backend.smoke_agent_api /private/tmp/vision-b3-fixtures` using the [existing fixture preparation](AGENT_TOOL_EXECUTION.md#real-service-verification-and-measurements). HTTPX ASGITransport exercised FastAPI lifespan, routing, authentication, body parsing, inference, serialization and HTTP statuses in process. No TCP server was opened. The harness denied network and DNS access. It measured elapsed time around each request, body parsing and reading, validation plus preprocessing and fingerprinting, and the actual local OCR reader, prediction or date resolver call. These components exclude other work such as graph execution and reader initialization and do not sum to total HTTP time.

All ten workflows passed. Explicit CPU YOLO warmup took **14,950.89 ms** before HTTP timing. Session creation returned 201 in 12.90, 0.47, 0.49 and 0.52 ms. Each row below is one local sample in milliseconds. No network transit, mobile browser, physical camera, TLS or proxy latency was measured.

| Workflow and operation | HTTP | Total | Body | Prepare | Native or date call |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 English product label | 200 | 213.80 | 0.94 | 13.90 | OCR 75.46 |
| 1 Date from earlier OCR | 200 | 6.77 | 0.06 | 0 | Date 0.41 |
| 2 Hindi source preserved | 200 | 77.88 | 0.46 | 9.86 | OCR 50.81 |
| 3 Tamil source preserved | 200 | 66.38 | 0.41 | 7.88 | OCR 38.82 |
| 4 Bus detection | 200 | 68.67 | 0.43 | 12.84 | YOLO 49.10 |
| 4 Hindi description | 200 | 4.76 | 0.05 | 0 | None |
| 5 Replace label with English fixture | 200 | 134.48 | 0.39 | 6.76 | OCR 50.68 |
| 5 Repeat replacement text | 200 | 5.09 | 0.05 | 0 | None |
| 6 Clear | 200 | 0.81 | 0 | 0 | None |
| 6 Request fresh image | 200 | 3.72 | 0.04 | 0 | None |
| 7 Cross-session upload rejected | 401 | 0.85 | 0.39 | 0 | None |
| 8 Currency unsupported | 200 | 2.50 | 0.03 | 0 | None |
| 9 Original upload | 200 | 83.37 | 0.36 | 12.30 | OCR 65.46 |
| 9 Identical retry | 200 | 13.42 | 0.38 | 12.17 | None |
| 10 Delete | 204 | 0.74 | 0 | 0 | None |
| 10 Deleted credential rejected | 401 | 0.34 | 0 | 0 | None |

The 21 requests used five OCR calls, one detection prediction and one date resolution. Three evidence-based follow-ups required no new ML inference. The matched retry still validated and fingerprinted the upload. Cross-session misuse was rejected before decoding. There were zero outbound connection or DNS attempts. The local fixtures do not establish population accuracy, tail latency, accessibility or deployment readiness.

## B6 final review rerun

After the review corrections on 14 December 2026, the same offline HTTP harness passed **10 of 10 workflows**. The earlier measurements above remain the original implementation run. The review sample used 21 requests. Four session creations returned 201 in 14.67, 0.77, 0.65 and 0.81 ms. Explicit CPU YOLO warmup took **15,834.87 ms** before the requests. All timings below are milliseconds.

| Operation | HTTP | Total | Body | Prepare | Native or date call |
| --- | ---: | ---: | ---: | ---: | --- |
| English product label | 200 | 213.90 | 1.09 | 14.22 | OCR 76.56 |
| Date from earlier OCR | 200 | 8.24 | 0.08 | 0.00 | Date 0.58 |
| Hindi source preserved | 200 | 79.70 | 0.50 | 10.11 | OCR 51.48 |
| Tamil source preserved | 200 | 68.79 | 0.48 | 7.51 | OCR 39.08 |
| Bus detection | 200 | 78.60 | 0.52 | 13.11 | YOLO 57.50 |
| Hindi description | 200 | 5.53 | 0.06 | 0.00 | None |
| Replacement label | 200 | 141.00 | 0.44 | 7.82 | OCR 52.54 |
| Repeat replacement text | 200 | 5.67 | 0.08 | 0.00 | None |
| Clear | 200 | 1.14 | 0.00 | 0.00 | None |
| Request fresh image | 200 | 4.14 | 0.05 | 0.00 | None |
| Cross-session upload rejected | 401 | 1.15 | 0.48 | 0.00 | None |
| Currency unsupported | 200 | 3.23 | 0.03 | 0.00 | None |
| Original upload | 200 | 90.78 | 0.42 | 14.91 | OCR 68.68 |
| Identical retry | 200 | 16.14 | 0.60 | 14.19 | None |
| Delete | 204 | 1.21 | 0.00 | 0.00 | None |
| Deleted credential rejected | 401 | 0.73 | 0.00 | 0.00 | None |

The requests produced five OCR calls, one detection prediction and one date resolution. Three follow-ups reused earlier evidence with no new ML inference. The retry prepared the upload again and replayed the result. Cross-session access stopped before preparation. The harness recorded zero network or DNS attempts.

Separate walkthrough checks ran the documented Python and JavaScript examples through in-process FastAPI with a synthetic label and local OCR. The JavaScript check used Node FormData, a transport bridge and simulated browser controls and speech. Both illustrative JSON examples matched the corresponding API fields. These checks do not establish physical device accessibility or confirm installation on another Mac.
