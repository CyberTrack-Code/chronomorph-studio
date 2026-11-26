# ChronoMorph Studio system blueprint and operations manual

## 1. Executive summary and release scope

ChronoMorph Studio is a private portrait workspace for exploring appearance. It combines a Next.js studio, browser face measurements, isolated image normalization, a durable SQLite render and currency ledger, and provisioned inference adapters. The current release runs a deterministic local lighting and color preview. It accepts an actual photo, canonicalizes it, applies an image transform, and returns a downloadable JPEG through the same job lifecycle used by the studio. The original and transformed photos can be compared with a keyboard-accessible split slider. A synthetic image pair illustrates the viewer before an upload. The application defaults to numeric loopback and incurs zero inference API charges in preview mode.

Architecture Round 1 set out the mathematical, privacy, and financial objections. Round 2 rated the design 8.0/10. Round 3 rated it 8.5/10. Round 4 rated it 9.3/10 and identified residual design and release issues. The final source audit approved operation only as a private, single-user, loopback preview. Two source audits led to changes in multipart parsing, buffer ownership, host and proof checks, SQLite transition journaling, and finite-number validation. The unedited questions and responses are available for review. [Debate and audits](./DEBATE_LOG.md) · [Architecture and source research](./ARCHITECTURE.md)

The proposed 80–90% identity retention figure is a validation target. It is a population statistic for the fraction of eligible requests that preserve identity under a fixed verifier while also achieving the specified edit. It requires a confidence interval and representative trials. A displayed cosine of 0.86 means the normalized verification vectors had a dot product of 0.86. It supplies no probability of identity or evidence of what the person will actually look like in the future. The preview leaves biometric and structural scores blank because the preview renderer has no verification stage.

The design addresses a difficult failure mode in image editing. A model can leave an image unchanged and score highly on identity. It can also make an obvious change while altering the person’s eye spacing, nose shape, or facial geometry. The intended live path requires every accepted output to pass identity, stable facial geometry, independent adult and content checks, and a separate measurement of whether the requested change occurred. These mechanisms make an identity retention benchmark meaningful. A licensed, independently calibrated model set and measured cross-age results are prerequisites for making the claim.

Today’s verified operation includes the Next.js app, preview image transformation, ledger transactions, mathematical and ingress tests, and mTLS transport tests. Cloud credentials, a signed calibration bundle, an approved AppContainer decoder launcher, paid renders, and a 50-render diffusion soak were unavailable. Features requiring this evidence remain gated.

## 2. End-to-end system and data flow

```mermaid
flowchart TD
  B[Browser portrait studio]
  V[Self-hosted MediaPipe task and WASM]
  N[Next.js loopback API]
  S[Bounded decoder subprocess]
  D[Deterministic Sharp preview]
  L[(SQLite job database and journal)]
  P[Optional mTLS FastAPI controller]
  G[Supervised AMD GPU child]
  R[Optional pinned Replicate prediction]
  T[Memory-only result store]

  B --> V
  B -->|Multipart and boot proof| N
  N -->|One owned bounded buffer| S
  S -->|Canonical JPEG| N
  N -->|Reservation and transitions| L
  N -->|Preview only| D
  D --> T
  N -. Approved live local .-> P
  P -. Bounded IPC .-> G
  N -. Approved cloud after local reference check .-> R
  G -. Independently gated response .-> T
  R -. Independently gated inline response .-> T
  T -->|No-store result| B
```

The browser handles selection, display, input ranges, upload state, and advisory geometry. It is untrusted for billing, final approval, model identity, and authoritative pose. The server accepts only the normalized contract. It builds its own fixed worker and provider destinations. Client data cannot select an upstream host, redirect destination, model identifier, or ComfyUI graph. The browser overlay uses self-hosted model and WASM assets, so it has no reason to transmit photos to the asset distributor.

The Next.js process owns request admission, controls, SQLite state, and transient artifacts. Credentials remain server-side. Canonicalization runs outside the API process. The demo subprocess uses the Node permission system and a narrow environment. The native sharp addon limits the protection that the Node permission flags can offer. Verified live operation additionally requires a hashed OS-sandbox launcher. The repository does not include an independently approved Windows AppContainer launcher. The release record must match the configured launcher hash before live ingress is enabled.

The default renderer makes no remote inference call. The local adapter reaches a dedicated FastAPI controller over TLS 1.3 on numeric loopback. The controller authenticates, admits, and delegates computational work to a supervised child. The cloud adapter requires approved local reference preflight before it reserves money or submits a prediction. It accepts only bounded inline results and checks the expected result profile before publishing a photo. There is no CDN image downloader in this adapter.

### Directory map

| Path | Responsibility |
|---|---|
| `app/studio.tsx`, `app/studio.css` | Workspace, controls, overlay, reference previews, comparison, and accessibility |
| `app/api/studio/route.ts` | Status, boot proof, multipart submission, and ingress |
| `app/api/studio/[id]/route.ts` | Render status, private JPEG, and artifact removal |
| `lib/http.ts`, `lib/multipart.ts`, `lib/photos.ts` | Limits, authentication, parser views, and decoder supervision |
| `lib/controls.ts`, `lib/pose.ts` | Slider normalization and advisory browser geometry |
| `lib/budget.ts`, `lib/jobs.ts` | Atomic admission, accounting, recovery, receipts, and transient artifacts |
| `lib/adapters.ts`, `lib/release.ts` | Fixed I/O destinations, signed configuration, and result checks |
| `scripts/decode.mjs`, `scripts/vision.mjs` | Demo decoding and pinned browser asset preparation |
| `renderer/service.py`, `renderer/predict.py` | FastAPI supervisor and private Replicate Cog entry point |
| `renderer/pipeline.py`, `renderer/math_core.py`, `renderer/release_profile.py` | Candidate generation, mathematics, and offline model validation |
| `tests/`, `renderer/test_*.py` | Race, HTTP, media, geometry, and worker transport tests |
| `public/demo/` | Synthetic reference and example projection |
| `.studio/`, `.venv/`, `public/vision/` | Git-ignored local state, Python dependencies, and staged vision assets |

### Request and response contracts

`GET /api/studio` returns `spent`, `held`, `cap`, pending and overrun counts, availability flags, and optional estimates and bounds. Amounts are integer micro-USD. An exact same-origin browser request with `X-Studio-Intent: boot` and same-origin fetch metadata receives the boot proof. A plain status request receives no proof. A configured operator token gates all API actions. The default preview assumes the local OS operator controls their workstation.

`POST /api/studio` requires the exact `Origin`, current `X-Studio-Proof`, and a UUID `Idempotency-Key`. Send multipart fields `mode`, `controls`, optional `consent`, and one to three `photos`, each with a supported image MIME declaration. The modes are `demo`, `local`, and `cloud`. A cloud call requires `consent=yes`. An exact replay returns the original job under the same fingerprint key. A changed canonical request with a reused key returns HTTP 409. A newly admitted job returns HTTP 202 and a server-issued UUID.

Controls use a JSON object. Age and fullness are integers in [18,80] and [−30,30]. Definition, hydration, and hair length are integers from 0 through 100. Hair style accepts Natural, Textured, and Sleek. Lighting accepts Soft studio, Daylight, and Dramatic. Lens accepts 35 mm, 50 mm, and 85 mm. Additional keys fail validation. Normalized age is (age−18)/62, fullness is fullness/30, and the three percentages divide by 100. The renderer receives validated style and lighting enums and a numeric lens setting. It treats the lens as virtual field of view.

`GET /api/studio/{id}` reads presentation state and transient metrics. `GET /api/studio/{id}?photo` returns a private no-store canonical JPEG only while the accepted result exists. `DELETE /api/studio/{id}` uses the same origin and proof rules as submission and clears a terminal artifact. The ledger survives deletion of a photo. Poll at a modest interval, stop after a terminal state, and keep the original idempotency key until the lifecycle ends. API errors include a short message and a structured code. Treat an unsuccessful network response as uncertain rather than a new render opportunity.

The worker’s bounded `POST /preflight` and `POST /predict` routes accept base64 canonical JPEGs and the normalized control object after mTLS and a dedicated header token. Preflight returns a release manifest hash with its decision. Prediction returns inline JPEG bytes, cosine, maximum ratio drift, and explicit identity-related geometry and fidelity gate results. Next.js verifies the expected profile before serving the result. The Cog predictor carries the same logical input in `request_id`, `photos_json`, and `controls_json`.

## 3. Using the studio

The sample viewport shows a synthetic adult in two appearances. Drag the divider or move its focused range control with the arrow keys. Face mesh switches to reference inspection. To generate a deterministic lighting preview, add one to three photos, choose a lighting profile, and select **Generate lighting preview**. The transform applies to the first photo. The remaining reference photos can be inspected independently and are available for live corroboration when licensed and calibrated processing is provisioned.

The overlay shows landmark count, estimated yaw, pitch and roll, and interpupillary distance in canonical pixel scale. Turn toward the lens, keep the head upright, and move closer if warned. Browser detection is advisory. The worker independently computes eligibility on the canonical image and adds neutral-expression checks. Lighting and color are the two appearance attributes modified by preview processing. Age, hair, skin, definition, fullness, and lens controls are represented in the live contract. The preview performs fixed brightness, contrast, and saturation operations for the chosen lighting profile. Its label and missing biometric metrics reflect that scope.

Download a result within five minutes. Removing the result or replacing references clears the active app artifact when possible. A file already downloaded to the computer remains under the operator’s own file lifecycle. Cloud mode shows committed budget as finalized spending plus unresolved holds. A held amount is unavailable to future jobs. A public price estimate is never an invoice. Confirm that you have permission to upload a portrait and understand the approved provider data terms before any live cloud submission.

## 4. Mathematics of Identity Lock

### Landmarks, pose and native scale

MediaPipe Face Landmarker produces 478 normalized points. The face surface mesh occupies indices 0–467. The subject-right iris center is 468, with ring 469–472. The subject-left iris center is 473, with ring 474–477. For canonical width $W$ and height $H$, convert point $i$ to $p_i=(Wx_i, Hy_i)$. The interpupillary distance is $d=\|p_{468}-p_{473}\|_2$. Browser feedback uses the downscale factor needed to keep the longest side within 1,280 pixels, with no upscaling. The worker requires 90 canonical pixels of IPD. A small eye baseline magnifies landmark error, even when the ratios happen to appear plausible.

The result array packs a 4×4 matrix in column-major layout with entry $T_{r,c}=a_{r+4c}$. It maps the canonical face into a fitted metric camera coordinate system. Positive X points right, positive Y points up, and the camera looks along negative Z. The Python gate requires negative Z translation, a finite transform, and a bottom row within $10^{-5}$ of $[0,0,0,1]$. Before orthogonal projection, require a positive determinant of the linear block $A$. A reflected matrix is rejected rather than changed into a proper rotation.

Decompose $A=U\Sigma V^\top$. Reject small singular values less than $10^{-6}$ and a condition ratio above 1.01. With positive orientation, $R=UV^\top$. For Z–Y–X order $R=R_z(roll)R_y(yaw)R_x(pitch)$:

```text
pitch = atan2(R[2,1], R[2,2])
yaw   = atan2(-R[2,0], hypot(R[2,1], R[2,2]))
roll  = atan2(R[1,0], R[0,0])
degrees = radians × 180 / π
```

The worker rejects absolute yaw beyond 15°, pitch beyond 12°, and roll beyond 10°, plus source/candidate yaw or pitch differences above 5°. The browser uses a near-orthogonal axis approximation. The signed worker profile additionally controls jaw opening, cheek puff, mouth pucker, blinks, smile magnitude, and asymmetry. Exactly one face is required. [MediaPipe task](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) · [Matrix serialization](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/framework/formats/matrix.cc)

### Multi-view corroboration and geometry

Choose the primary view by increasing absolute yaw, increasing absolute pitch, decreasing IPD, then original upload order. Compare all reference pairs using the configured verification threshold. Different angles corroborate identity; the system avoids arithmetic averaging of embeddings when incompatible views could create an impossible minimum-cosine condition. Every view must independently pass its configured quality checks.

Use anchors 33, 133, 362, 263, 168, 98, 327 and 2, divided by IPD and centered independently. Reject low spatial support with a floor on the smallest singular value. Fit a two-dimensional orientation-preserving similarity using SVD of the anchor cross-product. For reference anchor array $X$ and candidate $Y$, calculate $\sqrt{\operatorname{mean}_i\|X_i-cY_iR\|^2}$. Also compute $r_{ij}=\|p_i-p_j\|/d$ and compare the largest absolute change across the selected ratios. The RMS checks the collection, while the maximum ratio catches localized deformation concealed by an average. All scales and residuals must be finite.

Ordinary uploads are uncalibrated. Face Landmarker’s fitted virtual camera cannot serve as physical extrinsics. A future triangulation flow requires trusted $K_i,R_i,t_i$, synchronized neutral frames within 50 ms, two nondegenerate views, baseline divided by subject distance at least 0.08, and positive depths. The Sampson residual for homogeneous points $x,x'$ is $(x'^\top F x)^2 / ((Fx)_1^2+(Fx)_2^2+(F^\top x')_1^2+(F^\top x')_2^2)$. The proposed limit is 1.5 pixel squared, with held-out rigid-anchor reprojection RMS at most 2 px. Absolute metric scale would require the calibrated baseline. The initial worker uses ordinary 2D corroboration.

### ControlNet, verifier, and edit evidence

The candidate pipeline combines SDXL img2img, Canny ControlNet, and FaceID IP-Adapter with a matching LoRA. Fullness and definition control a signed soft-tissue displacement. A separately pinned visible-skin mask limits where it applies and the displacement goes to zero near stable face anchors. A numerical lens crop, Canny structural guidance, and FaceID vectors shape the model. A curated appearance prompt supports the learned prior for age, skin, hair, and lighting. Identity and shape acceptance never depend on prompt wording alone.

The first local candidate uses 30 diffusion steps, Canny strength 0.65, control cutoff 0.75, FaceID 0.85, img2img 0.55, and a fixed seed. A sole identity failure may raise FaceID to 0.95. A sole geometry failure may increase Canny to 0.75 and end at 0.85. A sole under-edit may increase img2img strength by 0.06, capped at 0.68. Over-edits, invalid evidence, copies, and combined failures reject. The second local candidate is the last allowed. Cog uses one candidate per call. The implemented cutoff enables a constant ControlNet strength until a specified step fraction.

Conditioning and verification use separate configured artifacts. The verifier aligns faces and emits 512 components. To stabilize the norm it scales a finite vector by its largest absolute component, then divides by its Euclidean norm. Cosine is the dot product of the unit vectors. The signed profile supplies acceptance interval $[\tau_{id},\tau_{copy}]$. The upper limit requires calibration against faithful high-similarity edits. The pipeline also rejects exact duplicate pixels and requires independent directional change. A close likeness by itself cannot establish that a render did the requested work.

For target $t$, baseline $b$, and observed candidate $a$, set $\Delta=t-b$. Below the calibrated minimum detectable effect, bound $|a-b|$ by the unchanged-feature drift. Above it, require signed movement $\operatorname{sign}(\Delta)(a-b)$ to clear the effect floor and $|a-t|$ to fall inside the profile tolerance. Non-finite estimates and invalid rule values fail closed. Adult eligibility uses a conservative lower age bound. A request at the UI age boundary can therefore be refused by a calibrated live worker.

Choose thresholds on disjoint identity partitions and test real and generated impostors. Repeated views of the same subject are dependent. Use independent identity sampling units for exact binomial one-sided false-accept bounds, or a pre-registered identity-clustered method. Apply multiplicity adjustment per frozen stratum and evaluate an upper false-accept bound of at most 0.001. Report true accept, edit fidelity, joint success, and coverage across all eligible attempts. A high identity threshold can improve accepted outputs and reduce coverage simultaneously. [Upstream InsightFace verification method](https://github.com/deepinsight/insightface/blob/master/recognition/arcface_torch/eval/verification.py)

## 5. Zero-trust security and the $500 budget

### Ingress and image parsing

The Next.js edge pins the numeric loopback host and configured port and blocks unused server-action and image-optimization entry points. The API validates the mutation Origin, rejects incompatible fetch metadata, and requires the current boot proof. It rejects malformed idempotency keys and multipart content types before acquiring upload capacity. The default ingress allows two concurrent uploads and 20 transport attempts per minute, with a 15-second deadline for reading each body. Each file is capped at 8 MiB, with a bounded aggregate body allowance for three photos and multipart framing. Hold transport and database logical quotas separately so an exact replay is not billed or counted as a second render.

The multipart parser returns views into one owned Buffer. It does not construct independent `File` copies. It limits parts, header length, text length, and accepted fields, rejects malformed UTF-8 and repeated fields, and checks the photo MIME declaration against the signature. The decoder enforces a still image, checks PNG and WebP animation markers, limits expansion to 16 million pixels, rejects extreme aspect ratios, and checks that neither canonical dimension is less than 128 pixels. It applies EXIF orientation, converts to sRGB and re-encodes a bounded JPEG with ancillary metadata stripped. The runtime skips GPS, EXIF, ICC, and other original metadata when sending normalized references. [sharp input limits](https://sharp.pixelplumbing.com/api-constructor/) · [sharp output metadata behavior](https://sharp.pixelplumbing.com/api-output/)

The usable demo containment is a restricted Node subprocess with no provider credentials. Native decoder code still executes in that process. Production media isolation needs an independently verified AppContainer or equivalent network-denied operating-system sandbox, clean environment, explicit handle allowlist, resource limits, and an external wall-clock watchdog capable of terminating the entire Windows Job Object. A Job Object by itself does not implement a wall-clock deadline or deny a network socket. The more restrictive audited design uses dimension-bounded binary pixels across any decoder trust boundary. The present interface uses canonical JPEG and requires separately established downstream isolation or equivalent proof before live release.

The local adapter accepts literal `https://127.0.0.1:<port>` and fixed paths. It excludes DNS names, path input, credentials embedded in URIs, alternative host spellings, proxy input, and redirects. A TLS client verifies a dedicated worker trust chain on the same connection before sensitive bytes can be transmitted. The controller requires that chain, a client certificate, the exact loopback Host and a fixed-length hashed token comparison before reading the body. Raw ASGI streaming applies cumulative limits and a deadline. The test suite uses actual certificates and a running controller to validate connection refusal without a certificate and HTTP denial when the application proof is wrong.

Files and embeddings are processed in memory. Explicit zeroing applies to application-owned arrays and Buffers at known lifecycle boundaries. The app does not persist original photos, normalized uploads, or embeddings in SQLite. Accepted result bytes have a five-minute retention period after completion and can be cleared earlier. Cached browser resources, extensions, paging, native codec copies, OS crash dumps, GPU allocations, and diagnostic facilities have their own retention properties. Memory cleanup is a lifecycle control and avoids a claim of cryptographic erasure. The user controls any JPEG already downloaded.

### Ledger schema, states and timeouts

One USD equals one million ledger units. The app cap is 500,000,000 units. The signed contract can lower it. The invariant for affirmative admission is $S+H+b\le B$ for finalized spend $S$, outstanding liability $H$, and a maximum new liability $b$. `BEGIN IMMEDIATE` serializes the write-side check, identity-key insert, and held amount. WAL supports separate readers, and synchronous FULL improves durability. Use local storage and preserve the database and both sidecar files during recovery. Journal rows use integer signed deltas for holds and charges. [SQLite transactions](https://www.sqlite.org/lang_transaction.html) · [WAL behavior](https://www.sqlite.org/wal.html)

`studio_jobs` stores a server UUID, principal, request key, versioned HMAC fingerprint, mode, billing phase, presentation status, held bound, charged amount, external provider ID, creation time, deadline and reconciliation time. Unique principal/request keys enforce logical idempotency. A partial unique index prevents one provider prediction from settling multiple jobs. `studio_events` records a sequence number, job ID, event, held delta, spent delta and creation time. The ledger has no image columns. Account summaries read charged totals and outstanding reservations. A default demo fingerprint key is process-scoped. A live installation configures a stable protected key for idempotency across restarts.

```mermaid
stateDiagram-v2
  [*] --> RESERVED
  RESERVED --> DISPATCHING: durable intent before egress
  RESERVED --> FINAL: confirmed zero before dispatch
  DISPATCHING --> DISPATCHED: correlated ID saved
  DISPATCHING --> UNKNOWN: uncertain remote acceptance
  DISPATCHING --> FINAL: local or demo
  DISPATCHED --> FINAL: signed final receipt
  UNKNOWN --> FINAL: signed attributable settlement
```

The presentation state follows RESERVED, DISPATCHED, VERIFYING, and ACCEPTED / REJECTED / FAILED. Presentation results and billing outcomes are independent. An output can fail verification and still incur provider costs. Record dispatch intent durably before opening a billable create. If the lease expires before intent was committed, zero settlement is safe. If the service crashes or times out after intent, retain the entire hold. Never replay a create to find out whether it happened. The reader periodically checks the configured receipt directory for evidence signed with the separate operations key. An accepted receipt binds the app job UUID to a distinct provider ID and its final charge. An unknown ID requires exact external proof of attribution. On a charge above the reservation, record the larger liability and freeze further cloud admissions.

The app’s concurrency invariant governs its own accepted jobs. The account-wide maximum requires a separately verified contract covering setup, idle time, storage, compute, retries, taxes, and rounding where applicable. A private model can incur costs outside active prediction time, and ordinary prepaid credit can be exceeded. Treat a prediction time metric as telemetry. For live use dedicate the cloud account to this operator and ensure all cost contributors fall inside the reviewed bound. Keep request fingerprints and billing state for replay protection and account recovery even after photo purge. If formal deletion rules apply to accounting metadata, apply them to protected archives separately. [Replicate private-model billing](https://replicate.com/docs/topics/billing) · [Prepaid overages](https://replicate.com/docs/topics/billing/prepaid-credit)

## 6. Installation and operations

### Start the verified preview

Use Node.js 24 or later, npm, and PowerShell. The sprint used Node.js 26.13.1 on Windows. Execute these commands from a directory where you keep repositories:

```powershell
gh repo clone CyberTrack-Code/ChronoMorph-Studio
Set-Location ChronoMorph-Studio
npm.cmd ci
npm.cmd run build
npm.cmd start
```

Open `http://127.0.0.1:3000`. For development use `npm.cmd run dev`. Both build and dev prepare and verify the pinned MediaPipe task. The first build downloads the public task model if absent and verifies its SHA-256. The browser WASM is copied from the npm dependency. Preview runtime requires no credentials, generative models, or third-party photo uploads. If the default port is in use, set `STUDIO_ORIGIN` to the exact new numeric origin and launch Next.js on the same port.

For a shared workstation, configure a long random `STUDIO_OPERATOR_TOKEN` through a protected environment and use operator authentication. Loopback traffic can originate from local processes. The browser boot proof is a CSRF control rather than network isolation between applications under one operating system identity. Keep the app on a private workstation. Avoid forwarding it through an unauthenticated proxy or exposing the process to a LAN.

### Prepare the RX 9070 XT worker

Install a supported AMD graphics driver and a matching Windows HIP/PyTorch runtime from AMD’s compatibility matrix. Use Python 3.12 and the gfx1201 architecture. The tested workstation reported PyTorch 2.13.0+rocm10.0.0, the Radeon RX 9070 XT, and 16,304 MiB of GPU memory. The worker canary performed a finite FP16 matrix operation. A vendor PyTorch package is separate from the Python requirements. Preserve the vendor build when installing the application dependencies. [AMD compatibility matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/windows/windows_compatibility.html)

```powershell
py -3.12 -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r renderer\requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'renderer'); from pipeline import gpu_health; gpu_health(); print('HIP canary passed')"
```

Provision an independently signed model directory with `sdxl/`, `controlnet-canny/`, `faceid/adapter.safetensors`, `faceid/lora.safetensors`, offline InsightFace packs for both conditioner and verifier, `face_landmarker.task`, `fidelity.onnx`, `skin.onnx` and signed `profile.json`. Every file must appear with its correct hash in the manifest. Stage assets outside tracked paths. The profile binds the eight control estimators and a separate calibrated content-quality output, adult uncertainty, neutral-expression thresholds, pairwise identity limits, acceptance interval, and geometric limits. The operational release file independently binds the model digest, licensing, calibration, sandbox application, and hardware soak records.

Use the pinned revisions in Architecture for SDXL, ControlNet and FaceID source assets. Retrieve authorized assets by exact revision into a private staging area. The required artifact directory is not a collection of arbitrary Hugging Face downloads. It also requires an independently calibrated fidelity ONNX model and skin mask model compatible with the implemented shapes, plus a disjoint verifier and detached Ed25519 signature. Review rights for each model and the intended use. Legacy checkpoint conversion, if authorized, belongs in a separately supervised offline build which records provenance and produces safetensors. The worker refuses runtime pickle inputs and implicit model downloads. FLUX PuLID and InstantID were evaluated as catalog options with different contracts. [SDXL ControlNet pipeline](https://huggingface.co/docs/diffusers/api/pipelines/controlnet_sdxl) · [FaceID model terms](https://huggingface.co/h94/IP-Adapter-FaceID) · [InsightFace weights](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md)

Use a dedicated worker certificate authority. Mint a leaf with IP SAN 127.0.0.1 for the worker, and another for the Next.js client. Protect private keys, verification keys, binaries, and evidence with filesystem ACLs. Set `STUDIO_WORKER_SERVER_CERT`, `STUDIO_WORKER_SERVER_KEY`, `STUDIO_WORKER_CA`, `STUDIO_WORKER_TOKEN`, `STUDIO_WORKER_PORT`, `CHRONOMORPH_MODELS`, `STUDIO_MODEL_VERIFY_KEY`, `STUDIO_MIN_RELEASE_EPOCH`, and the expected `STUDIO_GPU_UUID` in the worker’s private environment. Set the Next.js client certificate and key, operator secret, persistent fingerprint secret, and independent release policy as listed in the environment template. Provision the signed sandbox launcher before processing real photos on this path.

After provisioning, start the controller with `.\.venv\Scripts\python.exe renderer\service.py`. Keep one controller per GPU and one protected lock path. Node targets the equivalent numeric HTTPS origin. Verify peer identity, process isolation, and the loaded model digest before sending biometric data. Run a 50-render acceptance test on eligible independent consented fixtures and include the peak 14,500 MiB VRAM envelope, OOM status, watchdog behavior, device placement, invalid or non-finite results, and latency distribution. The watchdog stops the GPU child on timeout and a new child runs a canary before loading the profile again. After an actual device reset review the driver and repeated fault history rather than relying on immediate retries.

### Prepare paid cloud inference

Use a dedicated Replicate account. Obtain written custody, hard-liability, and durable correlation evidence for the approved configuration. Deploy the compatible private Cog version only in that account, use an approved NVIDIA CUDA environment, and verify its exact output profile. Its immutable 64-character version goes into the independently signed billing policy with maximum account liability, whole-request bound, expected model digest, estimate, deadline, and evidence references. A provider key alone cannot activate the adapter. Store the operations signing authority separately from the model release authority. Protect the Replicate credential and avoid embedding it in command arguments, operator prose, or logs.

The provider request receives the app UUID and the normalized data only after successful local preflight. The pinned inline path makes one create, validates provider ID, version and the echoed `request_id`, and polls the known provider job. The receipt directory holds individually signed final JSON statements named by the app job UUID, with adjacent binary `.json.sig` files. Operations must first prove exact attribution and final total charges. If a hold cannot be uniquely reconciled, leave it held, investigate account activity, and preserve records. This project has no approved live account or verified provider contract. Replicate’s roughly $0.0082 public PuLID estimate and fal’s $0.0333 per rounded megapixel PuLID rate are comparisons rather than quotes for this worker. [Replicate PuLID](https://replicate.com/bytedance/pulid) · [fal PuLID](https://fal.ai/models/fal-ai/flux-pulid)

### Troubleshooting

| Symptom | Check |
|---|---|
| Preview button disabled | Add an accepted photo, wait for same-origin status, and confirm the exact host and port. |
| Upload refused | Confirm MIME, still format, native dimensions, size, and viewport ratio. Convert to a fresh JPEG if metadata or a damaged container interferes. |
| Pose warning | Choose a tighter front-facing reference with level eyes and neutral expression. |
| Local stays in preview | Inspect provisioned site and worker secrets, signed profile, sandbox launcher digest, and certificate configuration. |
| Controller responds with 403 | Verify client mTLS identity, exact Host, token, request type, and port. |
| Candidate rejected | Check release gates and whether an actual requested effect exceeded the minimum detectable threshold. |
| Cloud spending remains held | Preserve the ledger and obtain signed final evidence. Do not repeat a create or clear the database. |
| Artifact disappeared | The artifact was cleared on explicit removal or after its five-minute retention period. |

## 7. Full verification and audit scorecard

```powershell
npm.cmd ci
npm.cmd run build
npm.cmd run typecheck
npm.cmd run lint
npm.cmd test
npm.cmd run test:integration
npm.cmd audit --audit-level=low
.\.venv\Scripts\python.exe -m unittest discover -s renderer -v
.\.venv\Scripts\python.exe -m compileall -q renderer
```

| Verification | Observed result |
|---|---|
| Production Next.js 16.4.6 build and strict TypeScript | Passed. The studio and both dynamic API routes build successfully. |
| ESLint and npm audit | Passed. npm reported zero advisories at the time of verification. |
| Node automated checks | 9 passed. The 12-process reservation race admitted 7 authorized reservations and finished at 498,000,000 micro-USD. |
| Production Next.js HTTP integration | 1 passed. Exercises actual upload validation, disabled cloud, invalid origin, photo processing, no-store response, idempotent replay and deletion. |
| Python automated checks | 6 passed, including running mTLS transport, pre-body ingress, reflected transforms, IPD, edit fidelity, finite math, and copy ceilings. |
| Python compile and dependency validation | Passed. The installed Diffusers SDXL entry point exposes the expected ControlNet and FaceID parameters. |
| Pinned MediaPipe on the synthetic portrait | One face, 478 landmarks, and about 161.1 pixels of IPD. The in-app browser host was unavailable for manual visual inspection. |
| Physical RX 9070 XT FP16 canary | Passed. |
| Complete diffusion render, 50-render AMD soak, independent retention evaluation | Pending a signed licensed model and calibration bundle. |
| Production decoder sandbox and paid provider release | Pending audited isolation and externally verified billing, covariance of release evidence, and custody terms. |

Round 1 exposed uncalibrated 3D geometry, forced identity thresholds, backend pricing differences, crash-unsafe holds, and unclear trust boundaries. Round 2 isolated reflection handling, minimum detectable edits, generated-domain evaluation, provider evidence, and Windows child isolation. Round 3 required kernel network isolation, ingress proof, expiry-safe reserves, supervised GPU recovery, neutral expressions, and separate trust anchors. Round 4 identified wall-clock enforcement, downstream decoder trust, separate browser and worker checks, pre-dispatch zero releases, single-face native IPD gates, and complete artifact/epoch anchoring. The last independent architecture score stayed at 9.3/10.

The main final audit found multipart bytes in parser-owned copies, generic boot proof disclosure, unknown hold recovery gaps, and inconsistent journal and validation behavior. The implemented changes use bounded owned views, restrict proof disclosure, fail on an invalid configured token, reconcile only signed attributable outcomes, journal verification and expiration, and check the idempotency header before body admission. The numerical follow-up identified name casing, header controls, unbounded searches, malformed UTF-8, NaN tolerance comparisons, invalid geometry inputs, and normalization overflow. The parser and gate arithmetic now reject these conditions with regression tests. [Complete debate and audit responses](./DEBATE_LOG.md)

The audited executable scope is a private preview and production-oriented adapter code with release gates. Record future evidence in signed, dated artifacts and update the status table only when its corresponding test runs. Keep an architecture opinion, an executable security verdict, observed hardware compatibility, and measured 80–90% biometric retention as distinct claims.

## Appendix. Synthetic example artwork

The built-in ImageGen tool generated a fictional portrait diptych. The halves were cropped and encoded as [reference.webp](./public/demo/reference.webp) and [projection.webp](./public/demo/projection.webp). The example exists to demonstrate the comparison control and is separate from the verified pipeline tests. The generation prompt was:

> A synthetic photographic studio diptych made as one landscape image, two equally sized portrait photos side by side with NO border or lettering. The left and right sides depict the exact same fictional adult man with strong angular cheekbones, black dark wavy swept back hair, medium warm olive skin, thick eyebrows, subtle stubble and dark gray crewneck, facing camera straight on with neutral confident expression, identical straight-on head and shoulders composition, same position and scale in each half, identical gray blue charcoal backdrop and soft cinematic sidelight, professional high-end fashion editorial photography, realistic skin, very sharp eyes, no jewelry. In the left half he is 32, dark hair, in right half the local appearance changes to age 58, same person with gray temples silver strands and realistic subtle wrinkles, still handsome and composed. Center of each face at x=25% and x=75% of full image and eyes around y=42%. Dark muted purple gray grade, faint soft rim light, dark background, full top of head and shoulders visible. No graphic elements, no split line, no words. Fill each half edge to edge. 3:2 landscape.
