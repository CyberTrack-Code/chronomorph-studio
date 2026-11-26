# ChronoMorph Studio architecture and security review

## Round 1 · Architecture

The agent-link MCP could not start the Gemini executable (`spawn gemini ENOENT`). Codex sent the same prompt through `agy -p` with `gemini-4-hydrogen-xhigh` at `xhigh`. The CLI returned the partial transcript below at its 100-second deadline.

### Codex prompt

```text
Read-only architecture review, no tool use, no edits. ChronoMorph Studio is a self-hosted single-operator Next.js app protected by a loopback host or authenticated TLS proxy, server credentials and origin checks. React manages 1–3 consented photos and a MediaPipe Face Landmarker overlay (468 mesh points, omit iris). Server streams bounded multipart, validates signatures, uses Sharp with fixed pixel limits, auto orientation and metadata-free JPEG rewrite. A bounded single-worker queue holds photo buffers in RAM only, with short TTL for results and session-bound opaque job IDs. SQLite reserves a configurable ceiling per Replicate request under a hard $500 app cap before a single dispatch, with spent/reserved/unknown exposure conservatively retained on timeouts and crashes; no automatic dispatch retries. Local mode posts to a typed Python Diffusers endpoint using ControlNet landmark maps and IP-Adapter FaceID. Cloud mode posts to the pinned Replicate version of the same custom model contract and polls; allowlist replicate.delivery output, local server performs independent licensing-configured InsightFace embedding comparison, checks all reference angles, discards failing outputs. Typed contract POST /api/jobs multipart parameters (age 18-80, fullness -30..30, definition/hydration/hair length/lighting 0..100, hair style/lens enums), returns id, status, cost estimate; GET job returns queued/running/completed/rejected/failed, similarity and JPEG URL; DELETE removes view and aborts work. SQLite retains only monetary ledger with no photo data, and process start never resumes dispatch. Identify at least 3 concrete security flaws, races or edge cases, review key handling, upload and cleanup, and suggest amendments. Do not provide exploit code.
```

### Hydrogen response and CLI status

```text
No tools were invoked and no workspace files were read or modified. This is a read-only architectural review derived solely from the ChronoMorph Studio specification provided.

---

# ChronoMorph Studio — Read-Only Architecture & Security Review

## 1. Executive Summary

The proposed architecture makes several sound baseline decisions: single-operator scoping, polling Replicate instead of exposing inbound webhooks, pinning a specific Replicate model version, decoupling the local monetary ledger from photo data, disabling automatic dispatch retries and crash-time dispatch resumption, and validating outputs independently via InsightFace.

However, the current design contains **critical gaps across trust boundaries, financial ledger/cancellation races, upload/RAM-only guarantees, and client-vs-server geometry consistency** that can lead to unauthorized job execution, budget exhaustion up to the $500 cap, unintended persistence of operator photos on disk, or wasted Replicate spend.

---

## 2. Concrete Security Flaws, Race Conditions & Edge Cases

### 1. [High] Origin-Check CSRF, DNS Rebinding, Proxy Header Spoofing & Cookie Port-Sharing
The specification relies on *"a loopback host or authenticated TLS proxy, server credentials and origin checks"* with *"session-bound opaque job IDs"*. Several concrete failure modes exist depending on how these pieces interact:
- **Simple-Request CSRF on `POST /api/jobs`:** `POST` with `multipart/form-data` is a CORS simple request and does not trigger a browser preflight. If the Origin check fails open when `Origin` is omitted, accepts `Origin: null`, performs substring/prefix matching, or compares `Origin` dynamically against the incoming `Host` / `X-Forwarded-Host` header, any site visited by the operator can trigger `POST /api/jobs` and drain the $500 Replicate budget.
- **DNS Rebinding Against Loopback:** If Next.js binds to loopback without requiring a verified operator credential on every request (relying on loopback reachability as implicit trust) and compares `Origin` against the request's `Host` header, DNS rebinding causes both headers to match the attacker's hostname while resolving to `127.0.0.1`, bypassing origin checks and granting full access to `POST`, `GET` (photo exfiltration), and `DELETE`.
- **Loopback HTTP Cookie Port-Sharing:** Browser cookies are scoped by hostname, **not port**. If the app runs on plain `http://127.0.0.1:<port>` or `http://localhost:<port>`, any other local service running on a different port shares the same cookie jar (and `__Host-` cookie prefixes require HTTPS/TLS).
- **Proxy Identity & `X-Forwarded-*` Spoofing:** Behind an authenticated TLS proxy, if Next.js listens on TCP without verifying a shared proxy secret or mTLS (or trusts `X-Forwarded-Host`, `X-Forwarded-Proto`, or identity headers unconditionally), any local process reaching the upstream port can forge origin/auth context. Additionally, enforcing auth solely in Next.js Middleware without per-route checks risks route-matcher gaps.

### 2. [High] `DELETE` vs. In-Flight Dispatch & Ledger Settlement Race (plus Ceiling Overrun)
Combining a single-worker queue, Replicate polling, `DELETE` abort semantics, and conservative SQLite budget accounting introduces two severe races:
- **Orphaned / Under-Counted Exposure on `DELETE`:** Suppose a Cloud job has already sent `POST` to Replicate (or the request is mid-flight) when the user calls `DELETE /api/jobs/:id` (*"removes view and aborts work"*). Simply aborting the local HTTP stream or dropping the in-memory job entry **does not stop Replicate billing**. If `DELETE` releases the SQLite reservation or deletes the tracking record before Replicate confirms cancellation/terminal state, the local ledger under-reports actual spend and allows further dispatches past $500. Conversely, if it holds `reserved` forever without resolving, the $500 cap permanently leaks.
- **Actual Cost Exceeding the Configurable Request Ceiling:** Replicate generally bills by actual GPU execution seconds. If a prediction experiences a cold start or slow inference and its final cost exceeds the reserved per-request ceiling, capping the settled `spent` amount at the ceiling causes ledger drift, while omitting a hard wall-clock cancellation timeout derived from the ceiling lets a single hung prediction burn far past its budget.

### 3. [High] SQLite Budget Cap TOCTOU & Float/Numeric Edge Cases
- **Concurrent Reservation Race:** Even with a *single-worker* execution queue, multiple `POST /api/jobs` HTTP requests arrive concurrently. If budget reservation checks `SUM(spent + reserved + unknown)` and inserts a new reservation in separate queries—or uses default SQLite `DEFERRED` transactions rather than `BEGIN IMMEDIATE`—concurrent requests can both pass the ceiling check and breach the $500 hard cap.
- **Floating-Point & `NaN` Validation Traps:** Storing currency as floating-point (`REAL`) introduces rounding drift. Worse, if per-request ceilings or slider values are parsed loosely in JavaScript (`Number("") === 0`, `parseInt("18abc") === 18`, or `NaN` passing negated range checks), invalid inputs can slip through.
- **Stale `reserved` Rows After Crash:** Because process start never resumes dispatch, any row still marked `reserved` from a previous process PID/boot ID will never complete in RAM. Without explicit startup reconciliation from `reserved` (old boot) to `unknown`, operational accounting mixes active queue reservations with orphaned crash exposure.

### 4. [High] Result JPEG URL Auth, Session Binding & Disk-Cache Bypass
`GET /api/jobs/:id` returns a *"JPEG URL"*. Three concrete flaws commonly occur here:
- **Unauthenticated / Unbound Image Endpoint:** If the JPEG URL points to an unauthenticated tokenized endpoint (or static path) rather than enforcing the exact same operator auth, session binding, origin/Fetch-Metadata checks, and TTL as `GET /api/jobs/:id`, possessing the URL leaks the generated photo across sessions.
- **Disk Persistence via Browser/Proxy Caching:** Without explicit `Cache-Control: no-store, no-cache, must-revalidate, private` on both `GET /api/jobs/:id` and the JPEG response, the TLS reverse proxy or browser HTTP cache silently writes sensitive photos to disk, breaking the RAM-only guarantee.
- **Content-Type / Sniffing Risk:** Serving image bytes without `X-Content-Type-Options: nosniff` and a strict CSP (`default-src 'none'`) risks browser content sniffing if non-JPEG bytes ever reach the response path.

### 5. [High] Silent Disk Spill in Upload/Inference Stacks & `libvips` Memory/Bomb Traps
Several framework defaults silently violate *"holds photo buffers in RAM only"* and *"fixed pixel limits"*:
- **Next.js `request.formData()` / Reverse-Proxy Buffering:** Calling `request.formData()` buffers the full multipart body before route logic enforces streaming byte limits. Likewise, Nginx/reverse proxies default to buffering large multipart bodies to `/tmp` (`proxy_request_buffering on`) before forwarding to Next.js.
- **Python `UploadFile` / `SpooledTemporaryFile` Disk Spill:** Standard FastAPI/Starlette `UploadFile` spills multipart uploads to `/tmp` on disk automatically once payloads exceed 1 MB—meaning local-mode photos silently hit disk.
- **Sharp / `libvips` Decompression Bombs & Internal Pixel Cache:** Checking `sharp(buf).metadata()` or resizing *output* dimensions does **not** protect against header-declared 16k×16k+ decompression bombs unless `limitInputPixels` and `pages: 1` (rejecting multi-frame/animated inputs) are passed at Sharp instantiation. Moreover, `sharp.cache()` is enabled by default in `libvips`, retaining decoded pixel buffers in C++ memory across jobs even after JS references are dropped.
- **Color Profile Stripping Corrupting Skin Tones:** Rewriting metadata-free JPEGs in Sharp strips embedded ICC profiles (e.g., iPhone Display P3) unless pixels are explicitly converted to `sRGB` *before* stripping metadata—otherwise skin tones desaturate/shift, degrading both visual fidelity and InsightFace embedding similarity.

### 6. [Medium-High] `replicate.delivery` Allowlist Bypass, Redirect SSRF & Untrusted Output
- **Hostname & URL-Parser Bypasses:** Naive checks (`.includes('replicate.delivery')`, `.endsWith('replicate.delivery')` without a leading dot, or missing `protocol === 'https:'` / port / userinfo checks) allow attacker-controlled domains or non-HTTPS URLs.
- **Redirect SSRF:** Default `fetch(..., { redirect: 'follow' })` permits an allowed domain returning a 3xx redirect to pivot the Next.js server toward loopback services, LAN targets, or cloud metadata endpoints (`169.254.169.254`).
- **Untrusted Output Rendering:** Even from `replicate.delivery`, downloaded bytes must be treated as untrusted: bounded streaming download, magic-byte check, and Sharp `limitInputPixels` + metadata-free JPEG re-encode *before* InsightFace evaluation or client delivery.

### 7. [Medium] MediaPipe Client Overlay vs. Sharp Orientation/Resize Desync & Wasted Cloud Spend
- **Coordinate Desync:** React runs MediaPipe Face Landmarker (`468 mesh points, omit iris`) client-side, while the server runs Sharp auto-orientation and fixed pixel limits. If the client sends landmark maps or normalized coordinates directly, browser EXIF handling or server resizing can misalign ControlNet landmark maps relative to IP-Adapter FaceID inputs—or expose an unvalidated secondary image/JSON injection path. Conversely, if the server/Python worker re-extracts landmarks from the Sharp-normalized JPEG, that separation must be explicit in the contract.
- **Pre-Dispatch Face & Multi-Reference Consistency:** If a user uploads an occluded face, multiple faces in one frame, or photos of different individuals across the 1–3 slots, dispatching straight to Replicate wastes money on a job guaranteed to fail the final InsightFace check against *"all reference angles"*.
- **Multi-Face & Profile-Threshold Edge Case in InsightFace:** If the output check only takes `faces[0]` without asserting `faceCount === 1`, minimum bounding box, and alignment score, a collage/artifact with a stray face could pass. Conversely, demanding a single strict cosine threshold uniformly against an extreme profile reference photo and a frontal generation can cause frequent false rejections.

### 8. [Medium] Single-Worker Head-of-Line Deadlock & TTL-vs-Queue Race
- **Worker Hang:** Because the queue has a single worker, one Replicate call, `replicate.delivery` download, or Local Python request missing a strict `AbortSignal.timeout` / socket timeout permanently stalls all queued jobs.
- **TTL Measurement Ambiguity:** If the short result TTL starts at *job creation*, jobs waiting behind a slow Cloud prediction can expire before or immediately after finishing. If TTL only starts at *completion*, a stalled job holds input photo buffers in RAM indefinitely. Input buffers and completed output buffers need distinct lifecycles.

---

## 3. Review of Key & Secret Handling

| Secret / Credential | Risks Identified | Required Controls |
| :--- | :--- | :--- |
| **Replicate API Token** | Accidental exposure in `NEXT_PUBLIC_*`, client responses, or thrown `fetch`/HTTP client error stacks containing request `Authorization` headers; token compromise bypasses the software-only $500 SQLite cap. | Keep strictly server-side; strip/redact headers from all caught errors and logs; never pass to Python local worker or browser; set an independent **$500 hard billing limit directly in the Replicate account dashboard** as defense-in-depth. |
| **Operator / Proxy Credentials** | Loopback-only trust collapses under DNS rebinding or other local processes; unauthenticated proxy-forwarded headers can be spoofed; fallback session secrets (`\|\| 'dev-secret'`) permit forgery. | Require strong session/operator auth on every API route (not middleware alone); reject startup if secrets are missing/under 32 bytes (or generate ephemeral per-boot CSPRNG signing key since restarts wipe RAM jobs anyway); require a shared proxy secret or Unix socket / mTLS between TLS proxy and Next.js. |
| **Local Python Endpoint Auth** | Unauthenticated `127.0.0.1` Python endpoint allows any local process or SSRF vector to invoke GPU Diffusers / InsightFace directly, bypassing quotas and Sharp sanitization. | Authenticate every Next.js $\leftrightarrow$ Python call with a per-boot or configured high-entropy bearer token (constant-time check) over TLS or `0600` Unix domain socket. |
| **Pinned Replicate Version & InsightFace Weights** | Mutable model tags allow silent upstream model swaps; InsightFace default models (`buffalo_l`, etc.) carry **non-commercial / research-only licenses**; unsafe weight serialization (e.g., pickle) risks RCE. | Pin exact 64-char Replicate version hash and assert response `version` matches; use `.onnx` / `safetensors` only with SHA-256 checksum verification; require explicit startup config (`INSIGHTFACE_LICENSE_MODE`) matching verified model metadata before enabling commercial vs. research use. |

---

## 4. Review of Upload & Cleanup Pipeline

1. **Streaming Admission Order (Fail-Fast Before Buffering):**
   - Reject unauthenticated, bad-Origin/Fetch-Metadata, full-queue, or insufficient-budget requests **before** reading the multipart stream.
   - Stream `request.body` directly through a strict streaming parser (`busboy` or equivalent)—never `request.formData()`. Enforce: max parts (`<= 3` files + exact known form fields), max per-file bytes, max scalar field size (e.g., 256 bytes), and total request byte limit, immediately destroying/canceling the stream on violation or duplicate/unknown fields.
   - Configure any upstream TLS proxy with disk request/response buffering disabled (`proxy_request_buffering off`, `proxy_buffering off`).
2. **Input Signature & Sharp Hardening:**
   - Validate magic bytes on initial stream chunks against an explicit **static raster allowlist** (JPEG, PNG, static WebP only; explicitly reject SVG, HTML, XML, PDF, TIFF, GIF, animated WebP/APNG).
   - Instantiate Sharp with strict bounds (`limitInputPixels`, `pages: 1`, `failOn: 'error'`), call `sharp.cache(false)` globally at boot, apply `.rotate()` (EXIF auto-orientation), convert `.toColorspace('srgb')`, strip all metadata (do **not** call `.withMetadata()`), and re-encode to JPEG.
3. **Buffer Zeroization & Runtime Memory Caveats:**
   - Zero raw upload chunk buffers immediately once Sharp produces the normalized JPEG, zero normalized input buffers immediately after dispatch + reference-embedding extraction (holding only in-memory InsightFace `Float32Array` vectors for verification, zeroing those on completion/abort), and zero output JPEG buffers on `DELETE`, rejection, or TTL expiry.
   - **V8 / Cloud Transfer Caveat:** Node.js `Buffer.fill(0)` clears raw byte slabs, but converting images into JS `string`s (e.g., `data:image/jpeg;base64,...` inside a serialized JSON payload for Replicate) creates immutable strings in V8's GC heap that cannot be deterministically wiped. Prefer binary/multipart upload to Replicate's Files API (and explicitly delete uploaded files/predictions afterward where API-supported) or keep explicit awareness of V8 heap retention and disable OS core dumps/unencrypted swap.
   - **React Client Cleanup:** Revoke all `URL.createObjectURL(...)` handles on photo removal, `DELETE`, or unmount, and clear `<canvas>` contexts used for MediaPipe overlays.
4. **Replicate Cloud Retention Boundary:**
   - Explicitly document to the operator that **Cloud mode transfers photos off-host to Replicate** (and outputs onto `replicate.delivery`), subject to Replicate's retention window until deleted/expired, even though the local Next.js server stays RAM-only.

---

## 5. Recommended Amendments

### A. Boundary, Auth & CSRF Hardening
1. **Enforce Dual Auth + Strict Origin + Fetch Metadata on Every `/api/*` Route:**
   - Require `Sec-Fetch-Site` in `{'same-origin', 'none'}` (reject `cross-site` / `same-site` unless explicitly configured for the exact TLS proxy origin).
   - Compare `Origin` (required on all `POST`/`DELETE` requests; reject `Origin: null` and missing `Origin`) strictly against a **static server-configured allowlist** (`APP_ORIGIN`), never against request `Host` or `X-Forwarded-Host`.
   - When running behind a TLS proxy, require a verified proxy secret header (or Unix socket) before trusting proxy-forwarded proto/auth, and issue session cookies with `HttpOnly; SameSite=Strict; Path=/` plus `Secure` (and `__Host-` prefix) whenever HTTPS is active. Note in deployment docs that raw non-TLS loopback shares cookies across ports and should require explicit operator bearer/session login rather than portless cookie trust.

### B. Typed API & Validation Amendments
2. **Strict Parameter Parsing & Canonical Naming:**
   - Normalize `"hair length"` / `"hair style"` to canonical keys (`hair_length`, `hair_style`) across React, Next.js, Python, and Replicate schemas.
   - Reject missing, empty-string, non-finite (`NaN`, `Infinity`), or trailing-character numeric strings; validate exact integer/float bounds (`age` 18..80, `fullness` -30..30, `definition`/`hydration`/`hair_length`/`lighting` 0..100) and `Object.hasOwn` enum membership for `hair_style` and `lens`.
3. **Auth-Gated Result Image Endpoint (`JPEG URL`):**
   - Serve result JPEGs via `/api/jobs/[id]/result` (not an unauthenticated random URL) enforcing the exact same session validation, `Cache-Control: no-store, private`, `X-Content-Type-Options: nosniff`, and `Content-Security-Policy: default-src 'none'`.
   - Return `JPEG URL: null` and `similarity: null` (or scalar failure scores on `rejected`) for non-comple[agy] print timeout after 1m40s with turn in progress; returning partial output
error: print timeout after 1m40s with the turn still in progress; the response is partial
AGY_ERROR: {"short_error":"print timeout after 1m40s with the turn still in progress; the response is partial","status":"DEADLINE_EXCEEDED","retryable":false,"reason":"print_timeout"}
```

## Round 2 · Revised architecture

Codex submitted the revised contract through `agy -p` with `gemini-4-hydrogen-xhigh` at `xhigh`. This was the second and final architecture round.

### Codex prompt

```text
Round 2 consensus review for ChronoMorph Studio. Read only. Use no tools and write no files. Respond in at most 350 words. Round 1 flagged origin/rebinding, loopback port sharing, unsafe forwarding, cancellation/ledger races, unbounded uploads, redirects, cache, metadata, and unvalidated geometry. Revised design: one long-lived Next Node listener pinned to loopback; every API checks configured exact host, Fetch Metadata and exact configured Origin on writes. High-entropy operator token login issues boot-signed HttpOnly SameSite=Strict cookie (Secure host-only HTTPS), required by all job handlers. Remote use additionally requires shared TLS-proxy header and disabled proxy disk buffering, no trust of X-Forwarded headers. Bound ingress before read by slots/time/total/files/field sizes, image magic and Sharp decode/pixels/frame count/re-orient/sRGB/rewrite, discard owned buffers, no cache; note GC and cloud copies. Job ownership, private no-store JPEG output, absolute queue/input lifetime and separate result TTL, bounded queue, abort/deadline checks, no redispatch. Python loopback bearer, bounded in-memory JSON, semaphore, pinned operator-supplied licensed checkpoints. Independent server preflight extracts/validates all references and compares them before any paid work, ControlNet conditioning derived from canonical pixels/ratios, compare every source to candidate with minimum cosine/fail closed. Late atomic BEGIN IMMEDIATE SQLite integer-microdollar admission before one dispatch; keep all debits permanently including cancellation/ambiguity, computed provider Cancel-After, fetch window and best-effort cancellation; disclose estimator vs billing and require explicit priced ceiling acknowledgement. Exact HTTPS replicate.delivery allowlist, reject redirect/userinfo/ports, stream output limit and re-encode. Document calibration and licensing limits. Typed multipart settings plus photos, signed session, job status/read/delete/result, no photo persistence in app storage. State whether this architecture qualifies for 10/10 within stated deployment scope, and give only outstanding material amendments.
```

### Hydrogen response

**Verdict: Not yet 10/10 (9/10).** The revised architecture resolves Round 1's primary vectors within a single-operator loopback or authenticated TLS-proxy scope. It qualifies for **10/10** once these material amendments are locked in:

1. **Request Guards & Session Lifecycle:** Enforce exact `Host` across all routes (blocking DNS rebinding on page routes too), `Sec-Fetch-Site: same-origin` on `/api/*`, exact `Origin` on writes, and the proxy secret header in the Node entrypoint or shared route wrapper—never relying solely on `middleware.ts`. Disable `/_next/image` and unused Server Actions. Compare secrets with `timingSafeEqual` on fixed digests, rate-limit login, and include `exp` plus an in-memory `jti` revocation check on the boot-signed cookie so logout revokes active tokens.
2. **True Streaming & Raster Allowlist:** Never call `request.formData()`; stream-parse multipart bodies directly after slot acquisition and count actual streamed bytes rather than trusting `Content-Length`. Enforce magic bytes plus Sharp `metadata().format` against `jpeg`, `png`, and `webp` only (rejecting SVG, TIFF, PDF) with `pages: 1`, `limitInputPixels`, `failOn: 'error'`, post-orientation dimension bounds, and `.fill(0)` on owned buffers across completion, TTL expiry, and deletion.
3. **Ceiling Binding, Durability & Math Guards:** Require client-submitted integer `acceptedCeilingMicrodollars` rather than a boolean acknowledgment, failing closed if server-computed worst-case job spend exceeds it. Pin Replicate model version hashes, configure SQLite with `WAL` and `synchronous=FULL`, and debit the entire job ceiling atomically before dispatch. Fail closed on `faceCount !== 1`, zero-norm embeddings, and `NaN` (`Number.isFinite(score) && score >= minCosine`).
4. **CDN Fetch & Sidecar Isolation:** Verify whether pinned Replicate models emit `replicate.delivery` or `pbxt.replicate.delivery` (exact host list), reject non-public resolved IPs on connect, and enforce connect and total fetch timeouts. On Python, reject requests carrying `Origin`, verify `Host`, use `hmac.compare_digest`, and prefer a parent-managed Unix socket or ephemeral loopback port to prevent local port squatting.

### Codex implementation decisions

- Pin the public Host at the Next entrypoint and exact write Origin in API handlers. Require boot-signed, revocable sessions and secret-injecting TLS proxy for remote access.
- Validate bounded streaming inputs, raster structure, frame and pixel limits. Use independent verifier checks to block paid work for mismatched reference angles and prevent publishing low-similarity results.
- Keep paid dispatch holds durably in an integer SQLite ledger. Bind consent to the configured ceiling, close network deadlines, and keep uncertainty charged against the app cap.
- Pin provider versions, restrict CDN output transport, and authenticate a loopback sidecar. Document the local port trust boundary as well as billing, licensing, calibration, and cloud retention limits.

## Final targeted audit

### Hydrogen XHigh

The review timed out at 200 seconds without a model response. The recorded prompt includes the complete staged core server diff.

<details>
<summary>Codex prompt and source excerpts</summary>

```text
FINAL TARGETED AUDIT for ChronoMorph Studio, read-only. Do not run commands, visit URLs, or edit files. Review the attached staged security-critical diffs defensively. Stay under 350 words. Report concrete production-blocking defects only, with file and function, severity and a safe corrective design; do not provide exploit steps. Pay attention to request guards, EXIF removal, cleanup, async cancellation/queue, file bounds, credentials and spend. Previous architecture review was 9/10 pending conditions; state whether you can actually sign off now, and call out anything unverified. Checks at hand: ESLint and TypeScript/Next optimized production build passed; seven Node suites passed (raster, strict contract, ledger cap/restart, output allowlist, cosine and ambiguous billing); production HTTP smoke passed using deterministic local model double (real server, session isolation and revocation, valid/spoofed upload, cleared result, rejected low score and cross-reference mismatch, queue cancellation); browser Chromium checked responsive canvas and actual MediaPipe WASM 468-point overlay; Ruff and two Python contract tests passed; npm audit reported 0 vulnerabilities. Licensed generator checkpoints and a live paid provider job were unavailable. Scope: single operator at a trusted loopback machine or authenticated TLS proxy, privacy starts at app boundary, cloud cap covers conservative app dispatch debits only.

Staged security-critical diffs:

diff --git a/lib/server/config.ts b/lib/server/config.ts
new file mode 100644
index 0000000..03889d5
--- /dev/null
+++ b/lib/server/config.ts
@@ -0,0 +1,43 @@
+import {z} from "zod";
+import {estimateDefault} from "@/lib/contract";
+
+const money = (name: string, fallback: number, min = 1) => {
+  const raw = process.env[name];
+  const value = raw === undefined ? fallback : /^\d+$/.test(raw) ? Number(raw) : NaN;
+  return z.number().int().min(min).max(500_000_000).parse(value);
+};
+const operator = process.env.STUDIO_OPERATOR_TOKEN || "";
+const engineSecret = process.env.STUDIO_ENGINE_TOKEN || "";
+const proxySecret = process.env.STUDIO_PROXY_TOKEN || "";
+const origin = new URL(process.env.STUDIO_ORIGIN || "http://127.0.0.1:3000");
+const engine = process.env.STUDIO_ENGINE_URL ? new URL(process.env.STUDIO_ENGINE_URL) : null;
+if (origin.href !== origin.origin + "/" ||
+    (origin.protocol !== "https:" && !(origin.protocol === "http:" && origin.hostname === "127.0.0.1"))) {
+  throw new Error("STUDIO_ORIGIN must be the exact loopback HTTP or authenticated HTTPS origin.");
+}
+if (engine && (engine.protocol !== "http:" || engine.hostname !== "127.0.0.1" ||
+    engine.href !== engine.origin + "/")) {
+  throw new Error("STUDIO_ENGINE_URL must be a loopback HTTP origin.");
+}
+const version = process.env.REPLICATE_VERSION || "";
+const token = process.env.REPLICATE_API_TOKEN || "";
+const estimate = money("STUDIO_ESTIMATE_MICROS", estimateDefault);
+const ceiling = money("STUDIO_CEILING_MICROS", 0, 0);
+const rate = money("STUDIO_PROVIDER_MICROS_PER_SECOND", 0, 0);
+const cap = money("STUDIO_BUDGET_MICROS", 500_000_000);
+const deadline = Number(process.env.STUDIO_CLOUD_DEADLINE_SECONDS ?? 60);
+const threshold = z.number().min(0.5).max(0.99).parse(Number(process.env.STUDIO_IDENTITY_THRESHOLD ?? 0.8));
+
+export const config = {
+  origin, operator, proxySecret, engine, engineSecret, version, token, estimate, ceiling,
+  cap, deadline, threshold,
+  ledger: process.env.STUDIO_LEDGER_PATH || ".data/spend.sqlite",
+  get authConfigured() {return operator.length >= 32 && (origin.protocol !== "https:" || proxySecret.length >= 32);},
+  get local() {return this.authConfigured && !!engine && engineSecret.length >= 32 && process.env.STUDIO_LOCAL_RENDER !== "0";},
+  get cloud() {
+    return this.authConfigured && !!engine && engineSecret.length >= 32 &&
+      /^[a-f0-9]{64}$/.test(version) && !!token && Number.isInteger(deadline) &&
+      deadline >= 5 && deadline <= 180 && rate > 0 &&
+      ceiling >= Math.max(estimate, rate * deadline) && ceiling <= cap;
+  },
+};
diff --git a/lib/server/images.ts b/lib/server/images.ts
new file mode 100644
index 0000000..4da0bd4
--- /dev/null
+++ b/lib/server/images.ts
@@ -0,0 +1,118 @@
+import Busboy from "busboy";
+import sharp from "sharp";
+import {Readable, Transform} from "node:stream";
+import {pipeline} from "node:stream/promises";
+import type {ReadableStream as NodeStream} from "node:stream/web";
+import {maxPhotoBytes, maxPhotos, submissionSchema} from "@/lib/contract";
+import {StudioError} from "./security";
+
+sharp.cache(false);
+export const totalUpload = maxPhotoBytes * maxPhotos + 16_384;
+const pixelLimit = 20_000_000;
+
+function signature(bytes: Buffer) {
+  if (bytes.subarray(0, 3).equals(Buffer.from([255, 216, 255]))) return "jpeg";
+  if (bytes.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]))) return "png";
+  if (bytes.toString("ascii", 0, 4) === "RIFF" && bytes.toString("ascii", 8, 12) === "WEBP") return "webp";
+  return null;
+}
+export function animatedPng(bytes: Buffer) {
+  for (let offset = 8; offset + 12 <= bytes.length;) {
+    const length = bytes.readUInt32BE(offset);
+    if (offset + length + 12 > bytes.length) break;
+    const chunk = bytes.toString("ascii", offset + 4, offset + 8);
+    if (chunk === "acTL") return true;
+    if (chunk === "IEND") break;
+    offset += length + 12;
+  }
+  return false;
+}
+export async function normalizeImage(bytes: Buffer, declared?: string) {
+  const format = signature(bytes);
+  if (!format || (declared !== undefined && declared !== "image/" + format)) {
+    throw new StudioError(415, "Use a valid JPEG, PNG, or WebP image.");
+  }
+  try {
+    const input = sharp(bytes, {limitInputPixels: pixelLimit, pages: 1, failOn: "warning"});
+    const meta = await input.metadata();
+    if (meta.format !== format || !meta.width || !meta.height ||
+        meta.width * meta.height > pixelLimit || (meta.pages ?? 1) > 1 ||
+        (format === "png" && animatedPng(bytes))) {
+      throw new Error("Invalid raster.");
+    }
+    return await input.rotate().toColorspace("srgb")
+      .resize(1024, 1024, {fit: "inside", withoutEnlargement: true})
+      .flatten({background: "#202020"}).jpeg({quality: 86}).toBuffer();
+  } catch { throw new StudioError(422, "Image could not be decoded or exceeds the still-image limits."); }
+}
+export async function upload(request: Request) {
+  const type = request.headers.get("content-type") || "";
+  const length = request.headers.get("content-length");
+  if (!request.body || !/^multipart\/form-data\s*;/i.test(type)) throw new StudioError(415, "Use a multipart photo upload.");
+  if (length !== null && (!/^\d+$/.test(length) || Number(length) > totalUpload)) throw new StudioError(413, "Upload is too large.");
+  const photos: Buffer[] = [];
+  const files: {mime: string; chunks: Buffer[]}[] = [];
+  let rawPayload: string | undefined;
+  let problem: StudioError | undefined;
+  let seen = 0;
+  let parser: ReturnType<typeof Busboy>;
+  try {
+    parser = Busboy({headers: {"content-type": type}, limits: {
+      files: maxPhotos + 1, fileSize: maxPhotoBytes + 1, fields: 2, fieldSize: 2048, parts: 5, headerPairs: 16,
+    }});
+  } catch { throw new StudioError(400, "Invalid multipart boundary."); }
+
+  const limit = new Transform({
+    transform(chunk: Buffer, _encoding, done) {
+      seen += chunk.length;
+      if (seen > totalUpload) done(new StudioError(413, "Upload is too large."));
+      else done(null, chunk);
+    },
+  });
+  function stop(status: number, message: string) {
+    problem ??= new StudioError(status, message);
+    limit.destroy(problem);
+  }
+  parser.on("file", (name, file, info) => {
+    // Busboy can propagate a parser failure to a file stream during teardown.
+    file.on("error", () => {});
+    if (name !== "photos" || files.length >= maxPhotos) {
+      file.resume();
+      stop(400, "Upload one to three photos.");
+      return;
+    }
+    const chunks: Buffer[] = [];
+    files.push({mime: info.mimeType, chunks});
+    file.on("data", (chunk: Buffer) => chunks.push(Buffer.from(chunk)));
+    file.on("limit", () => stop(413, "Each photo must be 6 MB or smaller."));
+  });
+  parser.on("field", (name, value, info) => {
+    if (rawPayload !== undefined || name !== "payload" || info.valueTruncated || info.nameTruncated) {
+      stop(400, "Invalid render parameters.");
+    } else rawPayload = value;
+  });
+  for (const event of ["filesLimit", "fieldsLimit", "partsLimit"]) {
+    parser.on(event, () => stop(400, "Too many upload parts."));
+  }
+  try {
+    await pipeline(Readable.fromWeb(request.body as NodeStream), limit, parser, {
+      signal: AbortSignal.any([request.signal, AbortSignal.timeout(15_000)]),
+    });
+    let parsed: unknown;
+    try { parsed = JSON.parse(rawPayload ?? ""); } catch { throw new StudioError(400, "Invalid render parameters."); }
+    const payload = submissionSchema.safeParse(parsed);
+    if (!files.length || !payload.success) throw new StudioError(400, "Add photos and confirm consent before rendering.");
+    for (const file of files) {
+      const data = Buffer.concat(file.chunks);
+      try { photos.push(await normalizeImage(data, file.mime)); }
+      finally { data.fill(0); file.chunks.forEach(chunk => chunk.fill(0)); }
+    }
+    return {photos, payload: payload.data};
+  } catch (error) {
+    photos.forEach(photo => photo.fill(0));
+    throw problem ?? (error instanceof StudioError ? error :
+      new StudioError(400, "Upload was interrupted or invalid."));
+  } finally {
+    files.forEach(file => file.chunks.forEach(chunk => chunk.fill(0)));
+  }
+}
diff --git a/lib/server/jobs.ts b/lib/server/jobs.ts
new file mode 100644
index 0000000..03a40df
--- /dev/null
+++ b/lib/server/jobs.ts
@@ -0,0 +1,151 @@
+import {randomUUID} from "node:crypto";
+import type {PublicJob, StudioStatus, Submission} from "@/lib/contract";
+import {config} from "./config";
+import {normalizeImage} from "./images";
+import {Ledger} from "./ledger";
+import {cloudRender, cosine, embeddings, localRender} from "./providers";
+import {StudioError} from "./security";
+
+const queueTtl = 75_000;
+const resultTtl = 5 * 60_000;
+const maxActive = 3;
+const maxJobs = 24;
+type Job = PublicJob & {
+  owner: string; payload: Submission; photos: Buffer[]; image: Buffer | null;
+  expires: number; controller: AbortController;
+};
+
+class Jobs {
+  private jobs = new Map<string, Job>();
+  private active: Job | null = null;
+  private ingress = 0;
+  private db?: Ledger;
+
+  constructor() { setInterval(() => this.sweep(), 5000).unref(); }
+  private ledger() { return this.db ??= new Ledger(config.ledger); }
+  status(authenticated: boolean): StudioStatus {
+    return {
+      authenticated, authConfigured: config.authConfigured, local: config.local, cloud: config.cloud,
+      estimate: config.estimate, ceiling: config.ceiling, cap: config.cap, threshold: config.threshold,
+      encumbered: authenticated && config.cloud ? this.ledger().total() : 0,
+    };
+  }
+  private countActive() {
+    return Array.from(this.jobs.values()).filter(job => job.status === "queued" || job.status === "running").length +
+      (this.active && !this.jobs.has(this.active.id) ? 1 : 0);
+  }
+  admitUpload() {
+    this.sweep();
+    if (this.ingress >= 2 || this.jobs.size + this.ingress >= maxJobs ||
+        this.countActive() + this.ingress >= maxActive) {
+      throw new StudioError(429, "The render queue is full. Try again shortly.");
+    }
+    this.ingress++;
+    return () => { this.ingress--; };
+  }
+  submit(owner: string, payload: Submission, photos: Buffer[]) {
+    if (!config[payload.mode]) throw new StudioError(503, "This render mode is not configured.");
+    if (payload.mode === "cloud") {
+      if (!payload.cloudConsent || payload.approvedCeiling !== config.ceiling) {
+        throw new StudioError(400, "Confirm cloud processing and the current budget reserve.");
+      }
+      if (this.ledger().total() > config.cap - config.ceiling) throw new StudioError(409, "The app budget cap has been reached.");
+    }
+    const id = randomUUID();
+    const job: Job = {
+      id, owner, payload, photos, image: null, controller: new AbortController(), mode: payload.mode,
+      status: "queued", estimatedMicros: payload.mode === "cloud" ? config.estimate : 0, score: null,
+      result: null, message: null, expires: Date.now() + queueTtl,
+    };
+    this.jobs.set(id, job);
+    const snapshot = this.public(job);
+    void this.drain();
+    return snapshot;
+  }
+  public(job: Job): PublicJob {
+    return {
+      id: job.id, mode: job.mode, status: job.status, estimatedMicros: job.estimatedMicros,
+      score: job.score, result: job.result, message: job.message,
+    };
+  }
+  find(owner: string, id: string) {
+    this.sweep();
+    const job = this.jobs.get(id);
+    if (job?.owner !== owner) throw new StudioError(404, "Render expired or was not found.");
+    return job;
+  }
+  remove(job: Job) {
+    this.jobs.delete(job.id);
+    job.controller.abort();
+    if (job !== this.active) this.clearInput(job);
+    job.image?.fill(0);
+    job.image = null;
+  }
+  removeOwner(owner: string) {
+    for (const job of this.jobs.values()) if (job.owner === owner) this.remove(job);
+  }
+  private clearInput(job: Job) {
+    job.photos.forEach(photo => photo.fill(0));
+    job.photos.length = 0;
+  }
+  private sweep() {
+    const now = Date.now();
+    for (const job of this.jobs.values()) {
+      if (job.expires <= now && job.status !== "running") this.remove(job);
+    }
+  }
+  private async drain() {
+    if (this.active) return;
+    this.sweep();
+    const job = Array.from(this.jobs.values()).find(item => item.status === "queued");
+    if (!job) return;
+    this.active = job;
+    job.status = "running";
+    const signal = AbortSignal.any([job.controller.signal, AbortSignal.timeout(job.mode === "local" ? 180_000 : (config.deadline + 35) * 1000)]);
+    let refs: number[][] = [];
+    let candidate: Buffer | undefined;
+    let verified: number[] | undefined;
+    try {
+      refs = await embeddings(job.photos, AbortSignal.any([signal, AbortSignal.timeout(12_000)]));
+      for (let i = 0; i < refs.length; i++) {
+        for (let j = i + 1; j < refs.length; j++) {
+          if (cosine(refs[i], refs[j]) < config.threshold) throw new StudioError(422, "The reference angles are too dissimilar. Try clearer photos of one person.");
+        }
+      }
+      signal.throwIfAborted();
+      const raw = job.mode === "local" ? await localRender(job.photos, job.payload.settings, signal) :
+        await cloudRender(job.photos, job.payload.settings, signal, () => {
+          if (!this.ledger().reserve(job.id, config.ceiling, config.cap)) throw new StudioError(409, "The app budget cap has been reached.");
+        });
+      try { candidate = await normalizeImage(raw); }
+      finally { raw.fill(0); this.clearInput(job); }
+      [verified] = await embeddings([candidate], AbortSignal.any([signal, AbortSignal.timeout(12_000)]));
+      const score = Math.min(...refs.map(item => cosine(item, verified!)));
+      signal.throwIfAborted();
+      job.score = Math.round(Math.max(0, score) * 1000) / 10;
+      if (score < config.threshold) {
+        job.status = "rejected";
+        job.message = "The render fell below the identity threshold. Try smaller adjustments.";
+      } else {
+        job.status = "completed";
+        job.image = candidate;
+        job.result = "/api/jobs/" + job.id + "/result";
+        candidate = undefined;
+      }
+    } catch (error) {
+      job.status = error instanceof StudioError && error.status === 422 ? "rejected" : "failed";
+      job.message = error instanceof StudioError ? error.message :
+        signal.aborted ? "The render was canceled or exceeded its time limit." : "The render engine or identity verifier could not complete this request.";
+    } finally {
+      refs.forEach(item => item.fill(0));
+      verified?.fill(0);
+      candidate?.fill(0);
+      this.clearInput(job);
+      job.expires = Date.now() + resultTtl;
+      this.active = null;
+      void this.drain();
+    }
+  }
+}
+const globals = globalThis as typeof globalThis & {studioJobs?: Jobs};
+export const jobs = globals.studioJobs ??= new Jobs();
diff --git a/lib/server/ledger.ts b/lib/server/ledger.ts
new file mode 100644
index 0000000..ca061d5
--- /dev/null
+++ b/lib/server/ledger.ts
@@ -0,0 +1,32 @@
+import {mkdirSync} from "node:fs";
+import {dirname} from "node:path";
+import {DatabaseSync} from "node:sqlite";
+
+export class Ledger {
+  private db: DatabaseSync;
+  constructor(path: string) {
+    if (path !== ":memory:") mkdirSync(dirname(path), {recursive: true, mode: 0o700});
+    this.db = new DatabaseSync(path);
+    this.db.exec("PRAGMA busy_timeout=5000; PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;");
+    this.db.exec("CREATE TABLE IF NOT EXISTS exposure (dispatch TEXT PRIMARY KEY, micros INTEGER NOT NULL CHECK (micros > 0), created_at INTEGER NOT NULL) STRICT");
+  }
+  total() {
+    const row = this.db.prepare("SELECT COALESCE(SUM(micros), 0) AS amount FROM exposure").get();
+    return Number(row?.amount);
+  }
+  reserve(id: string, micros: number, cap: number) {
+    if (!Number.isSafeInteger(micros) || !Number.isSafeInteger(cap) ||
+        micros < 1 || cap < micros || cap > 500_000_000) return false;
+    this.db.exec("BEGIN IMMEDIATE");
+    try {
+      const accepted = this.total() <= cap - micros &&
+        this.db.prepare("INSERT OR IGNORE INTO exposure VALUES (?, ?, ?)").run(id, micros, Date.now()).changes === 1;
+      this.db.exec("COMMIT");
+      return accepted;
+    } catch (error) {
+      this.db.exec("ROLLBACK");
+      throw error;
+    }
+  }
+  close() { this.db.close(); }
+}
diff --git a/lib/server/providers.ts b/lib/server/providers.ts
new file mode 100644
index 0000000..4835e68
--- /dev/null
+++ b/lib/server/providers.ts
@@ -0,0 +1,159 @@
+import {setTimeout as delay} from "node:timers/promises";
+import {lookup} from "node:dns";
+import ipaddr from "ipaddr.js";
+import {Agent, fetch as directFetch} from "undici";
+import {z} from "zod";
+import type {Settings} from "@/lib/contract";
+import {config} from "./config";
+import {StudioError} from "./security";
+
+const prediction = z.object({
+  id: z.string().regex(/^[a-z0-9]{1,128}$/),
+  version: z.string(),
+  status: z.enum(["starting", "processing", "succeeded", "failed", "canceled", "aborted"]),
+  output: z.unknown(),
+});
+const vector = z.array(z.number().finite()).length(512);
+const vectors = z.object({embeddings: z.array(vector).min(1).max(3)});
+const jpgData = (photo: Buffer) => "data:image/jpeg;base64," + photo.toString("base64");
+const outputHosts = new Set(["replicate.delivery", "pbxt.replicate.delivery"]);
+const cdn = new Agent({connect: {
+  timeout: 5000,
+  lookup(host, options, callback) {
+    lookup(host, {all: true, family: options.family, hints: options.hints}, (error, addresses) => {
+      if (error) return callback(error, "", 0);
+      const publicAddresses = addresses.filter(item => ipaddr.process(item.address).range() === "unicast");
+      if (!publicAddresses.length) return callback(new Error("No public output address."), "", 0);
+      if (options.all) callback(null, publicAddresses);
+      else callback(null, publicAddresses[0].address, publicAddresses[0].family);
+    });
+  },
+}});
+
+type ByteResponse = {
+  ok: boolean;
+  headers: {get(name: string): string | null};
+  body: ReadableStream<Uint8Array> | import("node:stream/web").ReadableStream<Uint8Array> | null;
+};
+export async function boundedBytes(response: ByteResponse, maximum: number) {
+  if (!response.ok || !response.body) {
+    await response.body?.cancel();
+    throw new Error("Upstream response failed.");
+  }
+  if (Number(response.headers.get("content-length")) > maximum) {
+    await response.body.cancel();
+    throw new Error("Upstream body too large.");
+  }
+  const reader = response.body.getReader();
+  const chunks: Uint8Array[] = [];
+  let size = 0;
+  try {
+    for (;;) {
+      const {done, value} = await reader.read();
+      if (done) return Buffer.concat(chunks, size);
+      size += value.byteLength;
+      if (size > maximum) {
+        value.fill(0);
+        throw new Error("Upstream body too large.");
+      }
+      chunks.push(value);
+    }
+  } finally {
+    try { await reader.cancel(); } catch { /* Stream already closed or aborted. */ }
+    reader.releaseLock();
+    chunks.forEach(chunk => chunk.fill(0));
+  }
+}
+async function readJson(response: Response, limit: number) {
+  const bytes = await boundedBytes(response, limit);
+  try { return JSON.parse(bytes.toString("utf8")) as unknown; }
+  finally { bytes.fill(0); }
+}
+
+async function engine(path: "/v1/embeddings" | "/v1/render", photos: Buffer[], signal: AbortSignal, settings?: Settings) {
+  if (!config.engine) throw new Error("Engine unavailable.");
+  const response = await fetch(new URL(path, config.engine), {
+    method: "POST", redirect: "error", cache: "no-store", signal,
+    headers: {"Content-Type": "application/json", Authorization: "Bearer " + config.engineSecret},
+    body: JSON.stringify({photos: photos.map(jpgData), ...(settings ? {settings} : {})}),
+  });
+  if (response.status === 422) {
+    await response.body?.cancel();
+    throw new StudioError(422, "Each image needs one clear, well-lit face.");
+  }
+  return response;
+}
+export async function embeddings(photos: Buffer[], signal: AbortSignal) {
+  const result = vectors.parse(await readJson(await engine("/v1/embeddings", photos, signal), 65_536)).embeddings;
+  if (result.length !== photos.length) throw new Error("Verifier returned the wrong number of faces.");
+  return result;
+}
+export function cosine(a: number[], b: number[]) {
+  let dot = 0, normA = 0, normB = 0;
+  for (let i = 0; i < a.length; i++) {
+    dot += a[i] * b[i];
+    normA += a[i] ** 2;
+    normB += b[i] ** 2;
+  }
+  if (!normA || !normB) throw new Error("Invalid embedding norm.");
+  const score = dot / Math.sqrt(normA * normB);
+  if (!Number.isFinite(score)) throw new Error("Invalid cosine result.");
+  return Math.max(-1, Math.min(1, score));
+}
+
+export function allowedOutput(value: unknown) {
+  const url = typeof value === "string" ? new URL(value) : null;
+  if (!url || url.protocol !== "https:" || url.port || url.username || url.password || !outputHosts.has(url.hostname)) {
+    throw new Error("Provider output host is not allowed.");
+  }
+  return url;
+}
+
+export async function localRender(photos: Buffer[], settings: Settings, signal: AbortSignal) {
+  return boundedBytes(await engine("/v1/render", photos, signal, settings), 8 * 1024 * 1024);
+}
+
+export async function cloudRender(photos: Buffer[], settings: Settings, signal: AbortSignal, reserve: () => void) {
+  const api = "https://api.replicate.com/v1/predictions";
+  const headers = {Authorization: "Bearer " + config.token, "Content-Type": "application/json"};
+  const input = Object.fromEntries(photos.map((photo, index) => ["photo_" + (index + 1), jpgData(photo)]));
+  const body = JSON.stringify({version: config.version, input: {...input, settings_json: JSON.stringify(settings)}});
+  if (Buffer.byteLength(body) > 3_000_000) throw new StudioError(422, "Cloud inputs exceeded the provider upload limit.");
+  let id: string | undefined;
+  let terminal = false;
+  try {
+    signal.throwIfAborted();
+    reserve();
+    const created = await fetch(api, {
+      method: "POST", redirect: "error", cache: "no-store",
+      headers: {...headers, "Cancel-After": config.deadline + "s"},
+      // Keep this response window open on user cancellation so its prediction ID can be canceled.
+      signal: AbortSignal.timeout(15_000), body,
+    });
+    let current = prediction.parse(await readJson(created, 4_000_000));
+    id = current.id;
+    for (;;) {
+      signal.throwIfAborted();
+      if (current.id !== id || current.version !== config.version) throw new Error("Provider prediction mismatch.");
+      terminal = !["starting", "processing"].includes(current.status);
+      if (terminal) break;
+      await delay(850, undefined, {signal});
+      current = prediction.parse(await readJson(await fetch(api + "/" + id, {
+        headers, signal, redirect: "error", cache: "no-store",
+      }), 4_000_000));
+    }
+    if (current.status !== "succeeded") throw new Error("Provider render did not complete.");
+    return boundedBytes(await directFetch(allowedOutput(current.output), {
+      signal: AbortSignal.any([signal, AbortSignal.timeout(12_000)]), redirect: "error", dispatcher: cdn,
+    }), 8 * 1024 * 1024);
+  } finally {
+    if (id && !terminal) {
+      try {
+        const response = await fetch(api + "/" + id + "/cancel", {
+          method: "POST", headers, redirect: "error", cache: "no-store", signal: AbortSignal.timeout(2500),
+        });
+        await response.body?.cancel();
+      } catch { /* The ledger retains the full ceiling for an uncertain dispatch. */ }
+    }
+  }
+}
diff --git a/lib/server/security.ts b/lib/server/security.ts
new file mode 100644
index 0000000..bc3e5cf
--- /dev/null
+++ b/lib/server/security.ts
@@ -0,0 +1,63 @@
+import {createHash, createHmac, randomBytes, randomUUID, timingSafeEqual} from "node:crypto";
+import type {NextRequest} from "next/server";
+import {config} from "./config";
+
+export class StudioError extends Error {
+  constructor(public status: number, message: string) { super(message); }
+}
+const globals = globalThis as typeof globalThis & {studioSigningKey?: Buffer; studioSessions?: Map<string, number>};
+const secret = globals.studioSigningKey ??= randomBytes(32);
+const sessions = globals.studioSessions ??= new Map();
+export const privateHeaders = {"Cache-Control": "no-store, private", "Vary": "Cookie", "X-Content-Type-Options": "nosniff"};
+const secure = config.origin.protocol === "https:";
+const cookieName = secure ? "__Host-chronomorph" : "chronomorph_session";
+const sign = (value: string) => createHmac("sha256", secret).update(value).digest("hex");
+export function sameSecret(a: string, b: string) {
+  const hash = (s: string) => createHash("sha256").update(s).digest();
+  return timingSafeEqual(hash(a), hash(b));
+}
+export function boundary(request: NextRequest) {
+  const site = request.headers.get("sec-fetch-site");
+  if (request.headers.get("host") !== config.origin.host ||
+      (site !== null && site !== "same-origin" && site !== "none") ||
+      (secure && (config.proxySecret.length < 32 ||
+        !sameSecret(request.headers.get("x-chronomorph-proxy") || "", config.proxySecret))) ||
+      (request.method !== "GET" && request.headers.get("origin") !== config.origin.origin)) {
+    throw new StudioError(403, "Request origin is not permitted.");
+  }
+}
+export function session(request: NextRequest) {
+  const cookie = request.cookies.get(cookieName)?.value ?? "";
+  if (!/^[0-9a-f-]{36}\.\d{13}\.[0-9a-f]{64}$/.test(cookie)) return null;
+  const [id, expiry, signature] = cookie.split(".");
+  return Number(expiry) > Date.now() && sessions.get(id) === Number(expiry) &&
+    sameSecret(signature, sign(id + "." + expiry)) ? id : null;
+}
+export function requireSession(request: NextRequest) {
+  boundary(request);
+  const id = session(request);
+  if (!id || !config.authConfigured) throw new StudioError(401, "Unlock the studio to render.");
+  return id;
+}
+export function makeSession() {
+  const duration = 8 * 60 * 60;
+  const now = Date.now();
+  for (const [id, expiry] of sessions) if (expiry <= now) sessions.delete(id);
+  const id = randomUUID();
+  const expiry = now + duration * 1000;
+  sessions.set(id, expiry);
+  const value = id + "." + expiry;
+  return cookieName + "=" + value + "." + sign(value) + "; Path=/; HttpOnly; SameSite=Strict; Max-Age=" + duration +
+    (secure ? "; Secure" : "");
+}
+export function revokeSession(id: string | null) {
+  if (id) sessions.delete(id);
+  return cookieName + "=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0" + (secure ? "; Secure" : "");
+}
+export function json(data: unknown, status = 200, headers: Record<string, string> = {}) {
+  return Response.json(data, {status, headers: {...privateHeaders, ...headers}});
+}
+export function failure(error: unknown) {
+  if (error instanceof StudioError) return json({error: error.message}, error.status);
+  return json({error: "The studio could not complete this request."}, 500);
+}
diff --git a/proxy.ts b/proxy.ts
new file mode 100644
index 0000000..67a4200
--- /dev/null
+++ b/proxy.ts
@@ -0,0 +1,15 @@
+import {timingSafeEqual, createHash} from "node:crypto";
+import {NextResponse, type NextRequest} from "next/server";
+
+export function proxy(request: NextRequest) {
+  const expected = new URL(process.env.STUDIO_ORIGIN || "http://127.0.0.1:3000");
+  const token = process.env.STUDIO_PROXY_TOKEN || "";
+  const supplied = request.headers.get("x-chronomorph-proxy") || "";
+  const digest = (value: string) => createHash("sha256").update(value).digest();
+  if (request.headers.get("host") !== expected.host || request.headers.has("next-action") ||
+      (expected.protocol === "https:" && (token.length < 32 || !timingSafeEqual(digest(token), digest(supplied))))) {
+    return new NextResponse("Request origin is not permitted.", {status: 403, headers: {"Cache-Control":"no-store"}});
+  }
+  if (request.nextUrl.pathname === "/_next/image") return new NextResponse(null, {status: 404});
+  return NextResponse.next();
+}
```

</details>

#### Hydrogen response and CLI status

```text
[agy] print timeout after 3m20s with turn in progress; returning partial output
error: print timeout after 3m20s with the turn still in progress; the response is partial
AGY_ERROR: {"short_error":"print timeout after 3m20s with the turn still in progress; the response is partial","status":"DEADLINE_EXCEEDED","retryable":false,"reason":"print_timeout"}
```

### Hydrogen High retry

Codex retried the same final audit at high effort with narrower staged excerpts.

<details>
<summary>Codex prompt and source excerpts</summary>

```text
Final implementation audit (same Round 5, retry after xhigh deadline). READ ONLY, do not run tools or edit files. Answer in <=180 words. Review the staged code excerpts below, especially authorization, cancellation/cap, CDN and upload cleanup. Find implementation defects worth patching and give the actual sign-off status. Architecture Round 2 was 9/10 contingent on named controls. Evidence: production Next build and HTTP fixture E2E passed, 7 Node suites, 2 Python tests and Ruff passed; real browser and Python MediaPipe geometry passed; Python sidecar HTTP fixture passed; npm audit 0. Real Diffusers/ArcFace checkpoints and paid Replicate were not tested. The app cap is conservative reservations, distinct from provider billing.

Staged diff excerpts (selected lines in source order):

diff --git a/lib/server/security.ts b/lib/server/security.ts
+const globals = globalThis as typeof globalThis & {studioSigningKey?: Buffer; studioSessions?: Map<string, number>};
+const sessions = globals.studioSessions ??= new Map();
+const secure = config.origin.protocol === "https:";
+const cookieName = secure ? "__Host-chronomorph" : "chronomorph_session";
+export function sameSecret(a: string, b: string) {
+export function boundary(request: NextRequest) {
+  const site = request.headers.get("sec-fetch-site");
+  if (request.headers.get("host") !== config.origin.host ||
+        !sameSecret(request.headers.get("x-chronomorph-proxy") || "", config.proxySecret))) ||
+      (request.method !== "GET" && request.headers.get("origin") !== config.origin.origin)) {
+export function session(request: NextRequest) {
+  const cookie = request.cookies.get(cookieName)?.value ?? "";
+  if (!/^[0-9a-f-]{36}\.\d{13}\.[0-9a-f]{64}$/.test(cookie)) return null;
+  return Number(expiry) > Date.now() && sessions.get(id) === Number(expiry) &&
+    sameSecret(signature, sign(id + "." + expiry)) ? id : null;
+export function requireSession(request: NextRequest) {
+  boundary(request);
+  const id = session(request);
+  if (!id || !config.authConfigured) throw new StudioError(401, "Unlock the studio to render.");
+export function makeSession() {
+  for (const [id, expiry] of sessions) if (expiry <= now) sessions.delete(id);
+  sessions.set(id, expiry);
+export function revokeSession(id: string | null) {
+  if (id) sessions.delete(id);
+  if (error instanceof StudioError) return json({error: error.message}, error.status);
diff --git a/lib/server/images.ts b/lib/server/images.ts
+import {pipeline} from "node:stream/promises";
+import {maxPhotoBytes, maxPhotos, submissionSchema} from "@/lib/contract";
+export const totalUpload = maxPhotoBytes * maxPhotos + 16_384;
+const pixelLimit = 20_000_000;
+export function animatedPng(bytes: Buffer) {
+export async function normalizeImage(bytes: Buffer, declared?: string) {
+    const input = sharp(bytes, {limitInputPixels: pixelLimit, pages: 1, failOn: "warning"});
+    const meta = await input.metadata();
+        meta.width * meta.height > pixelLimit || (meta.pages ?? 1) > 1 ||
+    return await input.rotate().toColorspace("srgb")
+  } catch { throw new StudioError(422, "Image could not be decoded or exceeds the still-image limits."); }
+export async function upload(request: Request) {
+  const photos: Buffer[] = [];
+  const files: {mime: string; chunks: Buffer[]}[] = [];
+    parser = Busboy({headers: {"content-type": type}, limits: {
+      files: maxPhotos + 1, fileSize: maxPhotoBytes + 1, fields: 2, fieldSize: 2048, parts: 5, headerPairs: 16,
+  const limit = new Transform({
+    limit.destroy(problem);
+    if (name !== "photos" || files.length >= maxPhotos) {
+      stop(400, "Upload one to three photos.");
+    files.push({mime: info.mimeType, chunks});
+    file.on("limit", () => stop(413, "Each photo must be 6 MB or smaller."));
+  for (const event of ["filesLimit", "fieldsLimit", "partsLimit"]) {
+    await pipeline(Readable.fromWeb(request.body as NodeStream), limit, parser, {
+    if (!files.length || !payload.success) throw new StudioError(400, "Add photos and confirm consent before rendering.");
+    for (const file of files) {
+      try { photos.push(await normalizeImage(data, file.mime)); }
+      finally { data.fill(0); file.chunks.forEach(chunk => chunk.fill(0)); }
+    return {photos, payload: payload.data};
+    photos.forEach(photo => photo.fill(0));
+    files.forEach(file => file.chunks.forEach(chunk => chunk.fill(0)));
diff --git a/lib/server/jobs.ts b/lib/server/jobs.ts
+  expires: number; controller: AbortController;
+  constructor() { setInterval(() => this.sweep(), 5000).unref(); }
+  private countActive() {
+    this.sweep();
+        this.countActive() + this.ingress >= maxActive) {
+        throw new StudioError(400, "Confirm cloud processing and the current budget reserve.");
+      id, owner, payload, photos, image: null, controller: new AbortController(), mode: payload.mode,
+      result: null, message: null, expires: Date.now() + queueTtl,
+  find(owner: string, id: string) {
+    this.sweep();
+  remove(job: Job) {
+    job.controller.abort();
+    if (job !== this.active) this.clearInput(job);
+  removeOwner(owner: string) {
+    for (const job of this.jobs.values()) if (job.owner === owner) this.remove(job);
+  private clearInput(job: Job) {
+  private sweep() {
+      if (job.expires <= now && job.status !== "running") this.remove(job);
+    this.sweep();
+    const job = Array.from(this.jobs.values()).find(item => item.status === "queued");
+    job.status = "running";
+    const signal = AbortSignal.any([job.controller.signal, AbortSignal.timeout(job.mode === "local" ? 180_000 : (config.deadline + 35) * 1000)]);
+      refs = await embeddings(job.photos, AbortSignal.any([signal, AbortSignal.timeout(12_000)]));
+      signal.throwIfAborted();
+      const raw = job.mode === "local" ? await localRender(job.photos, job.payload.settings, signal) :
+        await cloudRender(job.photos, job.payload.settings, signal, () => {
+          if (!this.ledger().reserve(job.id, config.ceiling, config.cap)) throw new StudioError(409, "The app budget cap has been reached.");
+      try { candidate = await normalizeImage(raw); }
+      finally { raw.fill(0); this.clearInput(job); }
+      [verified] = await embeddings([candidate], AbortSignal.any([signal, AbortSignal.timeout(12_000)]));
+      signal.throwIfAborted();
+        job.status = "rejected";
+        job.status = "completed";
+      job.status = error instanceof StudioError && error.status === 422 ? "rejected" : "failed";
+        signal.aborted ? "The render was canceled or exceeded its time limit." : "The render engine or identity verifier could not complete this request.";
+      this.clearInput(job);
+      job.expires = Date.now() + resultTtl;
diff --git a/lib/server/providers.ts b/lib/server/providers.ts
+import {setTimeout as delay} from "node:timers/promises";
+import {lookup} from "node:dns";
+import {Agent, fetch as directFetch} from "undici";
+  timeout: 5000,
+  lookup(host, options, callback) {
+    lookup(host, {all: true, family: options.family, hints: options.hints}, (error, addresses) => {
+      const publicAddresses = addresses.filter(item => ipaddr.process(item.address).range() === "unicast");
+      if (!publicAddresses.length) return callback(new Error("No public output address."), "", 0);
+      if (options.all) callback(null, publicAddresses);
+      else callback(null, publicAddresses[0].address, publicAddresses[0].family);
+      size += value.byteLength;
+    chunks.forEach(chunk => chunk.fill(0));
+async function engine(path: "/v1/embeddings" | "/v1/render", photos: Buffer[], signal: AbortSignal, settings?: Settings) {
+    method: "POST", redirect: "error", cache: "no-store", signal,
+export async function embeddings(photos: Buffer[], signal: AbortSignal) {
+export function allowedOutput(value: unknown) {
+  if (!url || url.protocol !== "https:" || url.port || url.username || url.password || !outputHosts.has(url.hostname)) {
+export async function localRender(photos: Buffer[], settings: Settings, signal: AbortSignal) {
+export async function cloudRender(photos: Buffer[], settings: Settings, signal: AbortSignal, reserve: () => void) {
+  if (Buffer.byteLength(body) > 3_000_000) throw new StudioError(422, "Cloud inputs exceeded the provider upload limit.");
+  let terminal = false;
+    reserve();
+      method: "POST", redirect: "error", cache: "no-store",
+      headers: {...headers, "Cancel-After": config.deadline + "s"},
+      signal: AbortSignal.timeout(15_000), body,
+      terminal = !["starting", "processing"].includes(current.status);
+      if (terminal) break;
+        headers, signal, redirect: "error", cache: "no-store",
+    return boundedBytes(await directFetch(allowedOutput(current.output), {
+      signal: AbortSignal.any([signal, AbortSignal.timeout(12_000)]), redirect: "error", dispatcher: cdn,
+    if (id && !terminal) {
+          method: "POST", headers, redirect: "error", cache: "no-store", signal: AbortSignal.timeout(2500),
+      } catch { /* The ledger retains the full ceiling for an uncertain dispatch. */ }
diff --git a/lib/server/ledger.ts b/lib/server/ledger.ts
+    this.db.exec("PRAGMA busy_timeout=5000; PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;");
+    this.db.exec("CREATE TABLE IF NOT EXISTS exposure (dispatch TEXT PRIMARY KEY, micros INTEGER NOT NULL CHECK (micros > 0), created_at INTEGER NOT NULL) STRICT");
+  total() {
+    this.db.exec("BEGIN IMMEDIATE");
+      const accepted = this.total() <= cap - micros &&
+        this.db.prepare("INSERT OR IGNORE INTO exposure VALUES (?, ?, ?)").run(id, micros, Date.now()).changes === 1;
+      this.db.exec("COMMIT");
+      this.db.exec("ROLLBACK");
diff --git a/proxy.ts b/proxy.ts
+  const expected = new URL(process.env.STUDIO_ORIGIN || "http://127.0.0.1:3000");
+  const token = process.env.STUDIO_PROXY_TOKEN || "";
+  const supplied = request.headers.get("x-chronomorph-proxy") || "";
+  if (request.headers.get("host") !== expected.host || request.headers.has("next-action") ||
+      (expected.protocol === "https:" && (token.length < 32 || !timingSafeEqual(digest(token), digest(supplied))))) {
+    return new NextResponse("Request origin is not permitted.", {status: 403, headers: {"Cache-Control":"no-store"}});
+  if (request.nextUrl.pathname === "/_next/image") return new NextResponse(null, {status: 404});
+  return NextResponse.next();
```

</details>

#### Hydrogen response and CLI status

```text
**Sign-off Status: Hold (Changes Requested — 2 defects to patch before 10/10)**

Authorization, upload buffer zeroing, SQLite `BEGIN IMMEDIATE` reservations, and active-job abort deferral look solid in the excerpts. Two defects warrant patching:

1. **DNS failure crash in CDN lookup (`lib/server/providers.ts`):** The custom `lookup` callback runs `addresses.filter(...)` without checking `if (error)` first. On any DNS error, `addresses` is `undefined`, throwing an uncaught `TypeError` inside the async DNS callback and crashing the Node process. Guard with `if (error || !addresses?.length) return callback(error ?? new Error(...), "", 0);`.
2. **In-flight cloud `POST` ignores cancellation (`lib/server/providers.ts`):** `cloudRender` passes `AbortSignal.timeout(15_000)` instead of `AbortSignal.any([signal, AbortSignal.timeout(15_000)])` when creating the prediction. Aborting a job mid-dispatch will not cancel the `POST` request (risking an orphaned prediction). Note also `reserve()` runs pre-`POST`, so pre-dispatch network/4xx failures permanently consume cap.

**Minor notes:** `ipaddr` `"unicast"` can permit NAT64 (`64:ff9b::/96`), and `globalThis.studioSessions` assumes single-process deployment. Patch items 1–2 for final sign-off.
```

### Codex response and patches

- Added a missing/empty-DNS-results guard alongside the existing DNS-error check. Added explicit NAT64 range denial and coverage for non-public address classifications.
- Retained a bounded create handshake after local cancellation so a known Replicate prediction can be canceled at the provider. Extracted and validated the prediction ID before full response validation, check cancellation immediately thereafter, and keep the debit on ambiguous failure.
- Added a regression check for exactly one create and one provider cancel when the job is canceled during create, with exactly one retained debit. No paid network request was made.

### Final patch verification

<details>
<summary>Codex prompt and patch diff</summary>

```text
Final security audit patch verification, not another architecture round. Read only, no tools or edits. Reply in at most 100 words. Recheck the two findings against the actual patch. DNS now guards error/missing/empty results and rejects private, mapped and NAT64 addresses before dialing. For cancellation, aborting the create HTTP connection does not abort remote inference and loses the prediction ID. The bounded 15-second create handshake intentionally stays open, provider deadline is attached on creation, ID is extracted before full schema validation, the user abort is checked immediately, and finally the known ID is canceled on a separate 2.5s deadline. The durable debit stays on ambiguous outcomes. A new mocked cancellation test proves one create, one targeted cancel and one retained debit; all eight Node tests and TypeScript pass. State the actual verdict for implemented defensive controls. Separate that from licensed model accuracy and live provider billing, which remain unverified.

diff --git a/lib/server/providers.ts b/lib/server/providers.ts
index 4835e68..23f208e 100644
--- a/lib/server/providers.ts
+++ b/lib/server/providers.ts
@@ -7,22 +7,30 @@ import type {Settings} from "@/lib/contract";
 import {config} from "./config";
 import {StudioError} from "./security";

+const predictionId = z.string().regex(/^[a-z0-9]{1,128}$/);
 const prediction = z.object({
-  id: z.string().regex(/^[a-z0-9]{1,128}$/),
+  id: predictionId,
   version: z.string(),
   status: z.enum(["starting", "processing", "succeeded", "failed", "canceled", "aborted"]),
-  output: z.unknown(),
+  output: z.unknown().optional(),
 });
 const vector = z.array(z.number().finite()).length(512);
 const vectors = z.object({embeddings: z.array(vector).min(1).max(3)});
 const jpgData = (photo: Buffer) => "data:image/jpeg;base64," + photo.toString("base64");
 const outputHosts = new Set(["replicate.delivery", "pbxt.replicate.delivery"]);
+const nat64 = ["64:ff9b::/96", "64:ff9b:1::/48"].map(address => ipaddr.IPv6.parseCIDR(address));
+export function isPublicAddress(value: string) {
+  if (!ipaddr.isValid(value)) return false;
+  const address = ipaddr.process(value);
+  return address.range() === "unicast" &&
+    !(address instanceof ipaddr.IPv6 && nat64.some(range => address.match(range)));
+}
 const cdn = new Agent({connect: {
   timeout: 5000,
   lookup(host, options, callback) {
     lookup(host, {all: true, family: options.family, hints: options.hints}, (error, addresses) => {
-      if (error) return callback(error, "", 0);
-      const publicAddresses = addresses.filter(item => ipaddr.process(item.address).range() === "unicast");
+      if (error || !addresses?.length) return callback(error ?? new Error("Output host did not resolve."), "", 0);
+      const publicAddresses = addresses.filter(item => isPublicAddress(item.address));
       if (!publicAddresses.length) return callback(new Error("No public output address."), "", 0);
       if (options.all) callback(null, publicAddresses);
       else callback(null, publicAddresses[0].address, publicAddresses[0].family);
@@ -130,8 +138,10 @@ export async function cloudRender(photos: Buffer[], settings: Settings, signal:
       // Keep this response window open on user cancellation so its prediction ID can be canceled.
       signal: AbortSignal.timeout(15_000), body,
     });
-    let current = prediction.parse(await readJson(created, 4_000_000));
-    id = current.id;
+    const reply = await readJson(created, 4_000_000);
+    id = z.object({id: predictionId}).safeParse(reply).data?.id;
+    signal.throwIfAborted();
+    let current = prediction.parse(reply);
     for (;;) {
       signal.throwIfAborted();
       if (current.id !== id || current.version !== config.version) throw new Error("Provider prediction mismatch.");
diff --git a/tests/core.test.ts b/tests/core.test.ts
index fdd3e31..e07061d 100644
--- a/tests/core.test.ts
+++ b/tests/core.test.ts
@@ -7,7 +7,7 @@ import sharp from "sharp";
 import {defaults, settingsSchema, submissionSchema} from "../lib/contract";
 import {normalizeImage, upload} from "../lib/server/images";
 import {Ledger} from "../lib/server/ledger";
-import {allowedOutput, boundedBytes, cloudRender, cosine} from "../lib/server/providers";
+import {allowedOutput, boundedBytes, cloudRender, cosine, isPublicAddress} from "../lib/server/providers";

 test("settings reject coercion, unknown options, and out-of-range changes", () => {
   assert.deepEqual(settingsSchema.parse(defaults), defaults);
@@ -67,6 +67,10 @@ test("cloud result URLs and streamed responses are bounded", async () => {
   assert.throws(() => allowedOutput("http://replicate.delivery/a.jpg"));
   assert.throws(() => allowedOutput("https://cdn.replicate.delivery.example.org/a.jpg"));
   assert.throws(() => allowedOutput("https://user@replicate.delivery/a.jpg"));
+  assert.equal(isPublicAddress("2606:4700::1111"), true);
+  for (const address of ["127.0.0.1", "::ffff:127.0.0.1", "64:ff9b::1234", "64:ff9b:1::1234", "fe80::1"]) {
+    assert.equal(isPublicAddress(address), false);
+  }
   const tooLarge = new ReadableStream({start(controller) {controller.enqueue(new Uint8Array(33));controller.close();}});
   await assert.rejects(boundedBytes(new Response(tooLarge), 32), /too large/);
 });
@@ -90,3 +94,24 @@ test("an ambiguous provider create is debited exactly once and never re-dispatch
   assert.equal(upstream.mock.callCount(), 1);
   assert.equal(debit, 1);
 });
+
+test("cancel during create retains the debit and cancels the known remote prediction", async context => {
+  const controller = new AbortController();
+  const calls: string[] = [];
+  let debit = 0;
+  context.mock.method(globalThis, "fetch", async (url: RequestInfo | URL, options?: RequestInit) => {
+    calls.push(String(url));
+    if (calls.length === 1) {
+      controller.abort();
+      assert.equal(options?.signal?.aborted, false);
+      return Response.json({id:"prediction123", status:"starting", version:""});
+    }
+    return new Response(null, {status: 204});
+  });
+  await assert.rejects(cloudRender([Buffer.from("sample")], defaults, controller.signal, () => {debit++;}), {name:"AbortError"});
+  assert.equal(debit, 1);
+  assert.deepEqual(calls, [
+    "https://api.replicate.com/v1/predictions",
+    "https://api.replicate.com/v1/predictions/prediction123/cancel",
+  ]);
+});
```

</details>

#### Hydrogen response

**Verdict:** Defensive patch verified in the shown diff. [providers.ts](file:///C:/Users/offic/OneDrive/Desktop/my-new-app/lib/server/providers.ts) guards `lookup` against `error || !addresses?.length`, and `isPublicAddress` rejects non-unicast, IPv4-mapped, and NAT64 (`64:ff9b::/96`, `64:ff9b:1::/48`) addresses. `cloudRender` keeps the 15s create request un-aborted, extracting `id` before `signal.throwIfAborted()` and `prediction.parse(reply)`. [core.test.ts](file:///C:/Users/offic/OneDrive/Desktop/my-new-app/tests/core.test.ts) verifies those address checks and a mocked create-abort asserting one create, one cancel, and one debit.

**Unverified:** Code outside the diff hunks (`finally` 2.5s cancel handler, provider deadline, debit wiring), the reported eight Node tests and TypeScript check (not run here), licensed model accuracy, and live provider billing.

Hydrogen verified the shown patch. It did not give a numerical 10/10 or a full production sign-off. The address function unwraps IPv4-mapped addresses before classification and rejects mapped non-public addresses.

### Verification run by Codex

- ESLint, TypeScript, optimized Next.js build, eight Node tests and production HTTP smoke passed.
- Ruff, two Python contract tests, a sidecar HTTP smoke with test doubles and live MediaPipe geometry conditioning passed.
- Chromium verified desktop and mobile layout, the comparison slider, control reset, photo removal and the 468-point MediaPipe overlay.
- The actual model inference and provider billing remain unverified end to end. The project did not run paid predictions or establish a benchmarked identity accuracy.
