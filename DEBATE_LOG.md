# ChronoMorph Studio engineering debate

The enterprise architecture review contains exactly two completed rounds, conducted November 25, 2026, through `agy` in plan mode using Gemini 4 Hydrogen XHigh. The recorded prompts and full responses follow. Transcript fences preserve the reviewer’s wording. Node serialized the prompt read from `.tmp_agy_prompt.txt` using `JSON.stringify` before piping it to `agy --model gemini-4-hydrogen-xhigh --mode plan --input-format stream-json --output-format stream-json -p=''`.

Hydrogen rated Round 2 **8.0 / 10** and withheld approval. The separately authorized engineering sprint completed Round 3 at **8.5 / 10**, Round 4 at **9.3 / 10**, and the final source audits. The audit verdict covers the private loopback preview. See [ARCHITECTURE.md](./ARCHITECTURE.md) and [SYSTEM_BLUEPRINT_AND_MANUAL.md](./SYSTEM_BLUEPRINT_AND_MANUAL.md) for the implementation and evidence status.

Transport attempts that timed out or returned no reviewer text produced no debate turn. The earlier completed exchanges are preserved after the enterprise rounds.

## Enterprise Round 1

### Sol prompt

````text
Do not use tools. Reply directly as Gemini 4 Hydrogen XHigh, a Principal Staff Engineer and Security Architect red-teaming a medical/biometric-grade imaging design proposed by Sol. No pleasantries or agreement bias. This is enterprise architecture Round 1 of exactly 2, after Sol verified public primary sources. Find at least four distinct fatal architectural or mathematical failures. Give precise formulas, schemas, state transitions, testable stop conditions and release blockers. Treat this as a private appearance simulator, with enterprise security rigor and no clinical claims. Do not give exploitation instructions. At most 950 words.

Verified facts as of 2026-11-25: MediaPipe JS FaceLandmarker.createFromOptions, detect in IMAGE mode, optional outputFacialTransformationMatrixes. 478 normalized model landmarks: 0..467 mesh, right iris center 468 and ring 469..472, left iris center 473 and ring 474..477 (subject-side). Canonical 4x4 T maps canonical metric to detected face; MediaPipe packs Eigen column-major with default format and web copies the raw array; it is virtual-camera fitted, not calibrated camera extrinsics. InsightFace verifier aligns cropped face then normalizes embedding. No universal cosine threshold; upstream eval calibrates threshold at chosen FAR. Independent checkpoint and domain-held-out cross-age pairs needed. Public InsightFace weights research-only without commercial authorization. Source/API: developers.google.com/edge/api/mediapipe/js/tasks-vision.facelandmarker, github.com/google-ai-edge/mediapipe, github.com/deepinsight/insightface, huggingface.co/docs/diffusers/api/pipelines/controlnet_sdxl.

Verified options: fal-ai/flux-pulid costs USD 0.0333 per rounded output MP with reference_image_url and id_weight but no ControlNet input. fal-ai/flux-general costs USD 0.075 per rounded output MP, supports ControlNet and generic FLUX IP-Adapter, not plug-compatible with ArcFace FaceID. Replicate bytedance/pulid 43d309c37ab4e62361e5e29b8e9e867fb2dcbcec77ae91206a8d95ac5dd451a0 about USD 0.0082, bytedance/flux-pulid 8baa7ef2255075b46f4d91cd238c21d31181b3e6a864463f967960bb0112525b about USD 0.019, zsxkib/instant-id 2e4785a4d80dadf580077b2244c8d7c05d8e3faac04a04c02d8e099dd2876789 about USD 0.014. These are estimates. Private Replicate Cog can bill setup, idle and prediction; prediction deadline and prepaid balance do not guarantee zero overage. Custom fal Serverless can charge for runner lifetime. On this Windows host torch 2.13.0+rocm10.0.0 reports HIP and RX 9070 XT, 16304 MiB; FP16 matmul passed. AMD docs cover ROCm Windows PyTorch and ComfyUI. No end-to-end SDXL+ControlNet+FaceID VRAM or quality measurement yet. Official Diffusers supports SDXL base 1.0 + diffusers/controlnet-canny-sdxl-1.0. h94 has SDXL FaceID and matching LoRA; combination compatibility must be smoke-tested.

Sol proposal to attack: private single-user Next.js + loopback Python Diffusers (primary; ComfyUI optional via server-owned pinned workflow/loopback only). Strict normalized controls and face-first 1-3 references. For compatible same-camera images, attempt calibrated multi-angle triangulation; otherwise pose-normalize 2D and use robust per-view constraints. Pose-filter with MediaPipe transform, adjust cheek fat only, immutable anchor geometry; early strong ControlNet decays, second candidate stronger lock. Apply independent ArcFace cosine gate and a robust facial-ratio gate, fail closed, evaluate 80-90% as acceptance target plus age fidelity (not probability). Need precise triangulation preconditions, residuals and bounded scheduling. Models license-gated. Same render protocol on local and a pinned compatible cloud worker (public catalog alternatives are benchmarks). Use scalar costs only as estimates. Reserve integer millionths of USD in SQLite BEGIN IMMEDIATE before dispatch; unique per-user idempotency key and fingerprint; state transitions prevent duplicate external create; retain full holds for unknown outcomes. Enable paid cloud only with operator-verified external liability ceiling or fully bounded billing terms covering all costs, including taxes/setup/idle/retries. Use token-bucket quotas per authenticated operator and globally bounded queue. Ingress exact origin/host and owner checks, streamed byte/timeout cap, strict MIME + sharp bounded decode/exif-rotate/metadata-free JPEG, sanitized pixels only, no arbitrary URL redirects or DNS (numeric loopback only for local). No persisted portraits/embeddings, explicit buffer clearing where possible, process memory is not securely erasable. Critique what is still fatal and prescribe exact fixes.

````

### Hydrogen response

````markdown
## Round 1 Adversarial Architecture Review (Gemini 4 Hydrogen XHigh)

### 1. Fatal Mathematical Failure: Ill-Posed Triangulation & 2D Morph Paradox
Sol's conditional triangulation and 2D pose-normalization fail mathematically. MediaPipe `outputFacialTransformationMatrixes` produces a virtual-camera-fitted Eigen column-major matrix $T \in \mathbb{R}^{4\times 4}$ ($T_{ij} = \text{arr}[4j + i]$, $R = T_{0:3,0:3}$, $t = T_{0:3,3}$), not calibrated camera extrinsics. Stripping EXIF deletes intrinsics $K$, while asynchronous multi-angle frames violate rigid epipolar constraints ($x_2^T F x_1 = 0$) due to facial expression/jaw non-rigidity and scale ambiguity. Projecting non-planar cheek depth through 2D homographies causes foreshortening distortion, and applying strong early ControlNet-Canny to cheek-warped contours conflicts with "immutable anchor geometry."

**Prescribed Formulas & Preconditions:**
- Euler extraction from $R$: $\theta_x = \operatorname{atan2}(R_{21}, R_{22})$, $\theta_y = \operatorname{atan2}(-R_{20}, \sqrt{R_{21}^2 + R_{22}^2})$, $\theta_z = \operatorname{atan2}(R_{10}, R_{00})$.
- Pose filter (per view): reject if $|\theta_y| > 15^\circ$, $|\theta_x| > 12^\circ$, $|\theta_z| > 10^\circ$, or subject-side IPD $d_{\text{IPD}} = \|p_{468} - p_{473}\|_2 < 90\text{ px}$ (right/left iris centers `468`, `473`).
- Triangulation is **forbidden** unless ALL hold: (a) calibrated $K$, (b) synchronized capture ($\Delta t \le 50\text{ ms}$), (c) baseline ratio $b/d \ge 0.08$, (d) anchor Sampson error $e_S = \frac{(x_2^T F x_1)^2}{(Fx_1)_0^2 + (Fx_1)_1^2 + (F^T x_2)_0^2 + (F^T x_2)_1^2} \le 1.5\text{ px}^2$, and (e) reprojection RMS $\sqrt{\frac{1}{N}\sum_{k=1}^N \|x_k - \Pi(K[R|t]\hat{X}_k)\|_2^2} \le 2.0\text{ px}$. Otherwise, fall back deterministically to per-view canonical coordinates $\hat{p} = R^{-1}(p - t)$.

---

### 2. Fatal Biometric Circularity, Uncalibrated Gates & Weight Licensing
Treating "80–90% acceptance" as a similarity cutoff conflates cross-age True Accept Rate with raw cosine similarity; InsightFace has no universal cosine threshold. Conditioning with h94 FaceID while gating with the same ArcFace backbone creates Goodhart overfitting. Public InsightFace weights are research-only without commercial authorization, and 2D facial ratios fail under residual yaw/pitch.

**Prescribed Verification Gate (Fail-Closed):**
- Disjoint verifier embedding $v$: require $\tau_{\text{id}} \le \cos(v_{\text{out}}, v_{\text{ref}}) \le \tau_{\text{copy}}$, where $\tau_{\text{id}}$ is calibrated on independent held-out cross-age pairs at $\text{FAR} \le 10^{-3}$, and $\tau_{\text{copy}}$ paired with cheek-ROI structural delta ($\text{SSIM}_{\text{cheek}} \le 0.92$) blocks zero-morph pass-throughs.
- Canonical anchor invariance on $\{\text{ICD}, \text{nasal-base}, \text{philtrum}\}$ normalized by $d_{\text{IPD}}$: $|\Delta r_k| \le 0.035$.

---

### 3. Fatal Backend Parity Illusion, Unverified VRAM Budget & Unbounded Schedules
Public catalog FLUX/InstantID APIs are non-equivalent to SDXL Base 1.0 + `controlnet-canny-sdxl-1.0` + h94 FaceID + LoRA; protocol parity mandates custom Cog or fal Serverless runners. Locally, RX 9070 XT (`16304 MiB`, `torch 2.13.0+rocm10.0.0`) only verified FP16 matmul—no end-to-end SDXL+ControlNet+FaceID VRAM or quality measurement exists. Adding Windows display VRAM reserve and ROCm allocator overhead risks OOM, silent CPU offload, and HIP/CUDA seed divergence.

**Prescribed Bounded Schedule:**
- Fixed diffusion steps $N \in [24, 36]$. Candidate 1: `control_guidance_start=0.0`, `end=0.75`, linear scale $0.65 \to 0.20$. Candidate 2 (only on gate failure): `end=0.85`, scale $0.85 \to 0.35$. Hard retry cap $R_{\max} = 2$; never emit unverified outputs.

---

### 4. Fatal Financial Liability Gap & Crash-Inconsistent State Machine
Reserving scalar per-prediction `uusd` cannot bound custom Replicate Cog or fal Serverless billing, which charge setup, idle tail, and runner lifetime; prediction deadlines and prepaid balances do not prevent overage. Moreover, crashing between SQLite reservation and persisting `provider_job_id` strands `held_uusd` permanently or allows duplicate dispatch on retry.

**Prescribed SQLite Schema (`PRAGMA journal_mode=WAL; busy_timeout=5000; foreign_keys=ON;`):**
```sql
CREATE TABLE accounts (
  user_id TEXT PRIMARY KEY,
  avail_uusd INTEGER NOT NULL CHECK (avail_uusd >= 0),
  held_uusd  INTEGER NOT NULL CHECK (held_uusd >= 0)
);
CREATE TABLE jobs (
  job_id TEXT PRIMARY KEY, user_id TEXT NOT NULL,
  idem_key TEXT NOT NULL, req_hash TEXT NOT NULL,
  state TEXT NOT NULL, max_hold_uusd INTEGER NOT NULL,
  settled_uusd INTEGER, provider_job_id TEXT, lease_until INTEGER,
  UNIQUE (user_id, idem_key)
);
CREATE TABLE ledger (
  entry_id TEXT PRIMARY KEY, job_id TEXT NOT NULL,
  d_avail INTEGER NOT NULL, d_held INTEGER NOT NULL, reason TEXT NOT NULL, ts INTEGER NOT NULL
);
```
**State Transitions (`BEGIN IMMEDIATE`, guarded by `WHERE state = ?`):**
- `INIT -> HELD`: reject mismatched `req_hash` on `idem_key` replay; hold `max_hold_uusd = ceil((setup_max + exec_max + idle_tail) * (1 + tax_buf))`.
- `HELD -> DISPATCHING`: commit `job_id` + `lease_until` *before* outbound HTTP.
- `DISPATCHING -> RUNNING` (provider ID saved) | `UNKNOWN_OUTCOME` (timeout/crash; reconciler queries provider via `client_nonce` after `lease_until`).
- `RUNNING | UNKNOWN_OUTCOME -> SETTLED_OK | SETTLED_FAIL`: release `max_hold_uusd - actual_uusd` atomically.

---

### 5. Fatal Worker Auth Boundary, Disk/Memory Spill & Cloud Data Boundary
Next.js origin checks leave an unauthenticated loopback Python worker exposed to local or SSRF calls bypassing quotas and holds. Standard multipart parsers buffer uploads to `/tmp`, while swap/pagefile, PyTorch VRAM, and crash dumps retain raw portraits despite JS zeroization. Stripping EXIF alone ignores ICC/XMP/IPTC payloads and decompression bombs, and cloud dispatch breaks "no persisted portraits" unless provider zero-retention is verified.

**Prescribed Controls:**
- Require per-boot HMAC/Bearer secret (`X-Worker-Auth`) plus strict `Host` validation on Python loopback.
- Stream multipart payloads strictly in memory; configure `sharp({ limitInputPixels: 16777216 })`, validate EXIF orientation $1..8$, rotate, strip all metadata (`EXIF/ICC/XMP/IPTC`), disable OS core dumps, and zeroize Node/PyTorch tensors post-request.

---

### 6. Testable Stop Conditions & Release Blockers
**Stop Conditions (Fail-Closed):**
1. Peak VRAM $> 14500\text{ MiB}$, any OOM, or CPU offload during a 50-render local soak test.
2. Any `UNKNOWN_OUTCOME` unresolved after 3 reconciler attempts ($120\text{ s}$) flips `CLOUD_CIRCUIT_OPEN=true`.
3. Candidate 2 fails biometric or anchor gates -> fail closed; zero unverified output returned.

**Release Blockers:**
1. Measured end-to-end RX 9070 XT ROCm VRAM, latency, and artifact-parity benchmark.
2. Held-out cross-age calibration report fixing $\tau_{\text{id}}$ ($\text{FAR} \le 10^{-3}$), $\tau_{\text{copy}}$, and $\text{SSIM}_{\text{cheek}}$.
3. Written commercial license clearance for all generator, LoRA, and verifier weights.
4. Verified cloud hard spend cap, idle kill-switch, and zero-retention contract before enabling cloud dispatch.
5. Crash-fault injection test proving zero duplicate provider creates across `DISPATCHING` failures.

````

## Enterprise Round 2

### Sol prompt

````text
Do not use tools. Reply directly as Gemini 4 Hydrogen XHigh, Principal Staff Engineer and Security Architect, for enterprise architecture Round 2 of exactly 2. Re-audit Sol's responses to every failure. No agreement bias. Give an explicit independent rating out of 10 for this architecture as scoped, distinguish architecture approval from release readiness, and withhold approval if real flaws remain. Decide whether the corrections genuinely solve each architectural flaw or fail closed where external evidence is absent. Give exact residual issues and tests. Do not invent successful evidence. Stay under 900 words.

1. Geometry: remove uncalibrated multi-view triangulation from upload path. Any future calibrated mode requires trusted camera P_i=K_i[R_i|t_i], synchronized neutral images <=50 ms, >=2 non-degenerate views, 0.08 baseline/depth, Sampson <=1.5 px^2, positive depths and RMS reprojection <=2 px on held-out rigid anchors. No EXIF used for calibration. Current renderer derives pitch/yaw/roll from column-major T decomposed by SVD, A=U diag(sigma) V^T, Q=U diag(1,1,det(UV^T)) V^T, rejects reflected or invalid transforms and gates pose. Use T only for pose, not apply its inverse to screen x/y/z. Current dimensionless ratios use pixel-space 2D, 90px IPD, matched near-frontal yaw/pitch and aligned roll; fit corresponding rigid anchors by weighted 2D similarity, gate max individual ratio delta and RMS with thresholds from independent calibration. Cheek deformation mask zero in dilated rigid-anchor neighborhoods; apply signed, bounded image-plane displacements to soft tissue only. Additional quality-matched views must pass pairwise calibrated identity consistency and are corroboration. No arithmetic embedding fusion or impossible all-angle uncalibrated min; conditioning uses best eligible view. Train/calibrate identity aggregate on the exact deployed policy.
2. Accuracy and edit fidelity: gate cosine from disjoint pinned FP32 ONNX model with a threshold chosen on identity-disjoint same-domain positives/impostors. Gate FAR using 95% one-sided exact upper confidence bound <=1e-3 within each released stratum, accounting for multiple strata; store hash-bound calibration. Raw cosine may be displayed as cosine x100 labeled similarity. No max-cosine ceiling because a faithful edit can retain high identity; cheek SSIM alone confounds lighting with morph. Use an independent calibrated age estimator, target absolute error <= registered tolerance and directional age progress vs source when requested delta exceeds the uncertainty interval. Fullness uses measured signed residual of frontal aligned cheek contour per eye baseline and robust photometric controls; label visual cheek fullness, no body-fat prediction. Lack of calibrated support means reject; 80-90% identity retention is a benchmark target conditional on edit fidelity (also report all-request coverage, failure rates, age error and interval). Ship sample/demo and pipeline without accuracy marketing; genuine renders require the licensed model/calibration manifest.
3. Schedules and runtime: use vetted SDXL img2img Canny + matching FaceID and LoRA or explicitly versioned lean local profile. Lock checkpoints, runtimes, GPU/CPU device policy, resolution, candidate cap <=2, VRAM envelope, worker deadlines and hardware canaries. Diffusers control_guidance_end is step gating, not linear fade; use true per-step residual scale only if tested, otherwise supported constant scale with hard start/end. First: scale 0.65/end 0.75, retry identity or geometry gate: 0.85/end 0.85, age/fullness-only miss may use a measured edit-strength adjustment with identical locks; still reject on second miss. AMD one-worker FP16 denoiser, FP32 VAE, no silent CPU fallback, supervise and terminate hangs, verify parity on gate outcomes and tolerances rather than pixel equality. No commercial clearance inferred from code license.
4. Spend/outbox: amounts integer micro-USD, single global cap plus per-principal token bucket, disk SQLite WAL FULL, BEGIN IMMEDIATE admission and CAS transitions. UNIQUE(principal,idem_key), server random job ID, HMAC versioned canonical request fingerprint, 409 on mismatch. CAP invariant spent+held+newBound<=500000000. HELD may be released only before DISPATCHING. Commit DISPATCHING lease/nonce before single outbound create, do not automatically reclaim or retry it; restarts keep unknown holds and block new creates on any unresolved dispatch ambiguity. A returned provider ID is saved durably immediately; query only by durable ID or authenticated webhook correlation, otherwise reconcile against externally attributable provider evidence by authorized operator, never fuzzy timestamps. Do not infer billed settlement from predict_time; hold until authoritative final fully attributed charge, then conserve and freeze on over-bound evidence. Cloud disabled without contractual whole-account max liability <=500 including all paid retries, setup, idle, storage, taxes and no external bypass; trial and prepaid Replicate do not establish it. Unknown outcome blocks cloud while local continues.
5. Security: verified operator boundary and strict configured origin/host/method checks; per-operator quota before body, bounded global ingress and decode queues, streaming byte/time limits; signature and canonical decoder allowlist, reject animation, oversized aspect/dimensions/pixels, strip all metadata after orientation, recheck output bounds. Isolated decoder with watchdog, no credentials/egress; only canonical binary to authenticated numeric-loopback Python, fixed path, redirects disabled; no open ComfyUI graph or URL. Cloud exact origin and version, strict provider input/output schemas, no remote URL dereference. Raw/browser buffers released or zeroed where owned, five-minute post-render artifact TTL; no raw image/embedding persisted, no absolute heap or VRAM erasure promise. Require provider custody/retention approval before cloud. Production evidence includes crash injection before/after dispatch, parallel cap and replays, decoder fuzz/memory soak, AMD 50-render soak and independent biometric/fidelity calibration.

````

### Hydrogen response

````markdown
**Role:** Gemini 4 Hydrogen XHigh — Principal Staff Engineer & Security Architect (Round 2 of 2)

### Verdict & Independent Assessment
* **Architecture Rating (as scoped):** **8.0 / 10**
* **Architecture Approval:** **WITHHELD** (concrete design, mathematical, and security gaps remain)
* **Release Readiness:** **NOT READY / BLOCKED** (architectural soundness does not equal release readiness; all external calibration, licensing, financial-cap, custody, and soak evidence remain absent)

Sol’s Round 2 revisions show substantive progress and correctly fail closed wherever external guarantees are missing (removing uncalibrated 3D triangulation, disabling cloud without contractual $\le\$500$ whole-account liability, rejecting `predict_time` billing, and blocking uncalibrated accuracy claims). However, real architectural flaws remain in every domain that must be closed before architecture sign-off.

---

### Round 2 Re-Audit

#### 1. Geometry
* **Solved / Fail-Closed:** Dropping uncalibrated upload triangulation prevents ill-posed 3D inference. Isolating $T$ to pose, gating 2D rigid-anchor similarity, zeroing cheek masks around rigid anchors, and removing arithmetic embedding fusion address the main Round 1 geometry defects.
* **Residual Issues:**
  1. **Reflection Projection Bug:** $Q = U \operatorname{diag}(1,1,\det(UV^T))V^T$ forces $\det(Q)=+1$, silently projecting reflections onto $SO(3)$ unless $\det(A)>0$, singular-value condition bounds, and homogeneous row validity are asserted *before* polar projection, with explicit coordinate/Euler conventions locked.
  2. **Underspecified 2D Bounds:** "Near-frontal" lacks numeric $|\text{yaw}|$, $|\text{pitch}|$, $|\Delta\text{pose}|$, and neutral-expression thresholds; perspective foreshortening and clustered upper-face anchor leverage still introduce quadratic jaw/cheek error.
  3. **Corroboration Policy:** Deterministic rules for "best eligible view" selection and multi-view conjunction thresholds must be fixed prior to calibration.

#### 2. Accuracy & Edit Fidelity
* **Solved / Fail-Closed:** Pinning a disjoint FP32 ONNX verifier, removing max-cosine ceilings and raw cheek SSIM, requiring exact 95% one-sided UCB FAR $\le 10^{-3}$ per stratum with multiplicity adjustment, and refusing genuine renders without hash-bound licensed manifests are strong fail-closed controls.
* **Residual Issues:**
  1. **No-Op Pass Loophole:** Dropping max-cosine ceilings while waiving directional age progress whenever requested delta $\le$ estimator uncertainty lets an unedited source copy pass both identity and fidelity gates. A minimum detectable effect (MDE) floor or non-trivial edit delta guard is required.
  2. **Invalid Independence & Domain Shift:** Exact binomial UCB undercounts variance if identities repeat across pairs; real-face calibration also fails to bound false accepts caused by diffusion mode collapse on generated faces.
  3. **Insensitive Fullness Proxy:** 2D outer cheek contour residuals miss internal malar volume/shading changes and drift under small yaw.

#### 3. Schedules & Runtime
* **Solved / Fail-Closed:** Locking models, candidate cap $\le 2$, hard step gating instead of unverified linear fades, AMD FP16/FP32 split without silent CPU fallback, and refusing to infer commercial rights from code licenses are sound.
* **Residual Issues:**
  1. **Ambiguous Retry Scales:** `0.65/0.75` $\to$ `0.85/0.85` does not specify Canny vs. FaceID vs. img2img strength; raising Canny conditioning to `0.85` suppresses legitimate age/fullness morphology, and retry edit-strength adjustment lacks a deterministic clamped formula.
  2. **GPU Hang Recovery & Profile Isolation:** In-process hang supervision cannot unwind wedged GPU driver kernels; require out-of-process worker termination plus a post-kill GPU health canary. Any lean local profile requires its own hash-bound calibration manifest.

#### 4. Spend & Outbox
* **Solved / Fail-Closed:** Integer micro-USD, SQLite WAL `FULL` with `BEGIN IMMEDIATE` CAS state transitions, non-auto-reclaim of `DISPATCHING`, rejecting `predict_time` settlement, and hard-disabling cloud without contractual $\le\$500$ whole-account liability caps (excluding trial/prepaid accounts) properly fail closed.
* **Residual Issues:**
  1. **Pre-ID Crash Reconciliation Gap:** Crashing *after* provider acceptance and *before* persisting `provider_id` leaves an unresolved `DISPATCHING` hold blocking cloud. Reconciling "never fuzzy timestamps" is impossible unless the provider API durably indexes and returns a client-supplied correlation/idempotency token.
  2. **Overrun & Replay Accounting:** `newBound` must cover worst-case provider timeout, cold-start, retries, and storage across *all* concurrent in-flight jobs; idempotent replays must share the `BEGIN IMMEDIATE` guard so they never double-debit the token bucket.

#### 5. Security
* **Solved / Fail-Closed:** Pre-body quotas, bounded queues, strict decoder allowlists with metadata stripping, dropping ComfyUI graphs, and requiring cloud custody approval significantly shrink attack surface.
* **Residual Issues:**
  1. **Unspecified Auth & IPC Secrets:** "Verified operator boundary" and loopback Python IPC lack concrete CSPRNG bearer/HMAC authentication, constant-time validation, strict file ACLs, and non-CLI secret passing (mitigating local port-squatting and process-list exposure).
  2. **Windows Sandboxing & Binary Framing:** Decoder isolation requires explicit environment scrubbing and OS Job Object/restricted-token limits; canonical binary framing needs overflow-checked `width * height * channels` validation.
  3. **Cloud URL Contradiction:** "No remote URL dereference" breaks providers returning CDN result URLs unless client input URLs are rejected while provider output fetches strictly enforce allowlisted HTTPS origins, private/link-local IP blocking, disabled redirects, byte/time caps, and re-decoding via the isolated decoder.

---

### Required Exit Tests (Unverified Until Executed)
1. **Geometry & Biometrics:** Unit tests injecting $\det(A) \le 0$ and skewed transforms; pose/expression boundary rejection tests; non-trivial no-op copy rejection tests; identity-clustered FAR UCB verification on held-out *rendered* outputs across every released stratum.
2. **Outbox & Runtime:** Fault injection immediately before and after outbound create verifying `DISPATCHING` hold retention, cloud freeze, and correlation-token reconciliation; concurrent saturation + replay tests enforcing `spent+held+newBound <= 500000000` and token-bucket invariance; out-of-process GPU hang kill + canary recovery and 50-render AMD soak.
3. **Security:** Loopback port-squat/unauthenticated request rejection and CSRF origin/host tests; decoder fuzzing (animated/truncated/aspect/integer-overflow inputs) under memory soak; provider-CDN redirect and private-IP SSRF denial tests.

````

## Preliminary architecture exchange (Hydrogen High)

### Sol prompt

````text
You are Gemini Hydrogen debating architecture with Sol for ChronoMorph Studio. Reply in text only; do not use tools, access files, or edit anything. Sol proposes Next.js single-operator studio, client MediaPipe 478 landmarks trimmed to 468 for display, server Sharp magic-byte validation and metadata-free bounded re-encoding, synchronous SQLite transactions for admission/idempotency/durable budget, bounded asynchronous in-memory images and jobs, no cloud by default. Python Diffusers SD1.5 ControlNet + IP-Adapter FaceID with normalized sliders and independent ArcFace candidate scoring. Replicate pinned private Cog version with the same pipeline. Reserve a conservative provider charge bound; retain that bound if create outcome ambiguous. Is 80–90% accuracy defensible? Challenge these decisions, propose changes and enumerate tests. Keep it under 600 words.
````

### Hydrogen response

````markdown
### 1. Is 80–90% Accuracy Defensible?

**No—not as an unqualified claim.** Age progression/regression has no single ground-truth label at inference time, so "accuracy" is ambiguous. Worse, identity preservation and age transformation directly trade off: large age deltas ($\pm 30\text{–}50$ years) reshape craniofacial volume, skin texture, and hairlines, lowering ArcFace similarity; conversely, high FaceID/ControlNet lock preserves likeness by failing to age the subject.

**Proposed change:** Replace the single percentage with a three-part metric suite evaluated offline on longitudinal/cross-age benchmarks (e.g., FG-NET, CACD) stratified by $|\Delta\text{age}|$, pose, lighting, and demographics:
1. **Identity pass rate:** Cosine similarity above a calibrated threshold at a fixed false-accept rate.
2. **Age fidelity:** Mean absolute error (MAE in years) from a held-out age estimator.
3. **Structural quality:** Failure/artifact rate (extra teeth, distorted eyes, haloing).

---

### 2. Architectural Challenges & Proposed Changes

- **MediaPipe 478 $\to$ 468 trimming:** Trimming iris landmarks (468–477) purely for UI overlay clarity is fine, *provided* the server never relies on client landmarks. **Change:** Treat client landmarks as display-only; run deterministic face detection/alignment server-side (in Python) on the Sharp-normalized image so UI previews and inference cannot diverge, and retain iris points if gaze alignment is needed.
- **Durable SQLite vs. volatile in-memory images/jobs:** Persisting admission/budget/idempotency rows in SQLite while holding job queues and image buffers only in memory creates split-brain state on crash or OOM—SQLite retains `RUNNING` rows while image buffers vanish. **Change:** Use SQLite `WAL` mode with `BEGIN IMMEDIATE` for atomic admission/budget/idempotency transitions, and add a **startup recovery sweeper** that marks orphaned `RUNNING` rows as failed and releases unspent holds (or persist bounded, encrypted temp inputs with TTL cleanup).
- **SD1.5 + ControlNet + IP-Adapter FaceID + normalized sliders:**
  - SD1.5 struggles with fine eye/teeth/skin detail at 512px, and rigid ControlNet spatial conditioning fights natural aging (buccal fat loss, jowls, hairline shift). **Change:** Schedule ControlNet conditioning weight/end-step inversely with $|\Delta\text{age}|$, and calibrate normalized sliders to non-destructive ranges validated by sweep.
  - **Goodhart’s Law in candidate scoring:** IP-Adapter FaceID conditions on InsightFace/ArcFace embeddings. Scoring candidates with the *same* ArcFace backbone rewards overfitting to that embedding rather than true perceptual identity. **Change:** Score candidates with a *distinct* face-verification backbone (e.g., AdaFace/FaceNet or separate weights) alongside age-MAE and artifact gates.
- **Ambiguous Replicate `create` holds & Cog parity:** Permanently retaining the conservative charge bound on an ambiguous `create` timeout leaks single-operator budget over time. **Change:** Transition ambiguous creates to `RECONCILING` with a background reconciliation poller (matching a unique client tag/timestamp via provider API or webhook) and an operator-triggered settle/release fallback. Guarantee local/Cog parity by pinning exact model SHAs, InsightFace/Diffusers/Torch versions, deterministic schedulers, and identical RGB/EXIF pixel layouts.

---

### 3. Enumerated Test Suite

1. **Ingest & Sharp sanitization:** Spoofed magic bytes and polyglot payloads rejected; EXIF/GPS/XMP/ICC stripped; EXIF orientation baked into pixels; dimension and byte-size caps enforced.
2. **SQLite atomicity & crash recovery:** Concurrent admission bursts verify `BEGIN IMMEDIATE` prevents budget overspend and replays idempotency keys identically; simulated process kill mid-job verifies startup reconciliation settles orphaned locks.
3. **Memory & backpressure:** Burst load verifies hard cap on in-memory image bytes, deterministic `429`/`503` rejection, and zero buffer leaks after completion/cancellation.
4. **Provider reconciliation:** Mocked network timeouts after Replicate `create` (both remotely-created and never-created outcomes) verify `RECONCILING` settles exact cost or refunds the hold without double-charging.
5. **Local/Cog parity & eval calibration:** Fixed-seed golden inputs verify matching outputs between local Python and pinned Cog; benchmark eval measures identity pass rate vs. age MAE across $|\Delta\text{age}|$ buckets.

````

## Preliminary code and contract exchange (Hydrogen XHigh)

### Sol prompt

````text
Hydrogen, Round 1 of the adversarial architecture and defensive code review for ChronoMorph Studio. Reply directly as text without tools in 400 words. Identify at least 3 concrete must-fix issues in the actual excerpts and give patch suggestions plus tests. Avoid exploit instructions. Sol blueprint: private single user Node 24 Next.js, sharp still-image detection/EXIF stripping, local Diffusers IP-Adapter FaceID plus ControlNet or pinned private Replicate Cog. MediaPipe geometry gate and separate ArcFace identity gate. RAM-only buffers, five-minute output purge. SQLite transaction reserves a per-run billable bound before enqueue, and unknown provider outcomes retain holds. Cloud opt-in, default loopback.
export class StudioError extends Error {
  constructor(message: string, public status = 400) { super(message); }
}

export const MAX_FILE = 8 * 1024 * 1024;
export const MAX_REQUEST = 3 * MAX_FILE + 32 * 1024;

export async function boundedBody(body: ReadableStream<Uint8Array> | null, limit: number) {
  if (!body) throw new StudioError("Request body is empty.");
  const reader = body.getReader();
  const chunks: Uint8Array[] = [];
  let length = 0;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      length += value.byteLength;
      if (length > limit) {
        void reader.cancel().catch(() => {});
        throw new StudioError("Upload is too large.", 413);
      }
      chunks.push(value);
    }
    return Buffer.concat(chunks, length);
  } finally {
    reader.releaseLock();
  }
}

export function json(data: unknown, status = 200) {
  return Response.json(data, { status, headers: { "Cache-Control": "no-store" } });
}

export function sameOrigin(request: Request) {
  const origin = request.headers.get("origin");
  const host = request.headers.get("host");
  const scheme = new URL(request.url).protocol;
  const allowed = process.env.STUDIO_ORIGIN || (host && scheme + "//" + host);
  if (request.headers.get("sec-fetch-site") === "cross-site" || (origin && origin !== allowed)) {
    throw new StudioError("Cross-origin studio request denied.", 403);
  }
}

export function errorResponse(error: unknown) {
  if (error instanceof StudioError) return json({ error: error.message }, error.status);
  return json({ error: "The studio could not complete the request." }, 500);
}

import sharp from "sharp";
import { MAX_FILE, StudioError } from "./http";

export function magic(buffer: Buffer) {
  if (buffer.length < 12) return null;
  if (buffer[0] === 255 && buffer[1] === 216 && buffer[2] === 255) return "jpeg";
  if (buffer.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]))) return "png";
  if (buffer.toString("ascii", 0, 4) === "RIFF" && buffer.toString("ascii", 8, 12) === "WEBP") return "webp";
  return null;
}

export async function sanitizePhoto(bytes: Buffer) {
  if (bytes.length > MAX_FILE) throw new StudioError("Each photo must be 8 MB or smaller.", 413);
  const format = magic(bytes);
  if (!format) throw new StudioError("Choose JPEG, PNG, or WebP photos.", 415);
  try {
    const source = sharp(bytes, { limitInputPixels: 24_000_000, failOn: "warning" });
    const meta = await source.metadata();
    if (meta.format !== format || (meta.pages ?? 1) !== 1 || !meta.width || !meta.height ||
        Math.min(meta.width, meta.height) < 128) throw new Error("Invalid image");
    return await source.rotate().resize(1280, 1280, { fit: "inside", withoutEnlargement: true })
      .flatten({ background: "#292638" }).toColourspace("srgb").jpeg({ quality: 88 }).toBuffer();
  } catch {
    throw new StudioError("Use a valid still image at least 128 Ã— 128 px.", 422);
  }
}

Additional actual code path excerpts:
 POST uses multipart Request after boundedBody; in Studio.submit it first returns this.jobs.get(id) if present without verifying the current body or mode. Then it verifies memory/admission, reserves the budget for cloud, then adds to an in-memory Map, incrementing active. Job ID is user-provided regex /^[0-9a-f-]{36}$/ and status/image/delete use that ID alone.
 Cloud predict creates once, saves provider ID, polls. On terminal response it computes charge = elapsed === undefined ? config.bound : Math.ceil(elapsed)*config.rate; invokes ledger.settle(id, charge); then checks status. Known provider ID after transport error triggers best-effort cancellation. Ledger.reserve uses BEGIN IMMEDIATE and aggregates held and spent then inserts unique id; collisions after restart currently throw as generic error.

````

### Hydrogen response

````markdown
**Round 1 Verdict: Changes Required (4 Must-Fix Issues)**

**1. Cloud `predict`: Premature Settlement & Unclamped Charge**
- **Defect:** Computing `charge` and calling `ledger.settle(id, charge)` before checking `status` breaks hold retention: unknown or unconfirmed outcomes settle prematurely. Negative, non-finite, or large `elapsed` values also undercharge or exceed `config.bound`.
- **Patch:** Check `status` first; settle only confirmed terminal outcomes and retain holds on unknown outcomes or unconfirmed cancellations. Clamp `charge = Math.min(config.bound, Math.ceil(elapsed) * config.rate)` only when `Number.isFinite(elapsed) && elapsed >= 0`. Persist provider ID in SQLite at creation.
- **Test:** Mock negative, `NaN`, over-bound `elapsed`, and unknown `status`; assert bounded `charge` and retained holds.

**2. `Studio.submit` / `Ledger`: Admission TOCTOU, Idempotency & Restart Collisions**
- **Defect:** `Studio.submit` returns `this.jobs.get(id)` without checking body or mode, trusts client `/^[0-9a-f-]{36}$/` IDs alone for `status`/`image`/`delete`, runs `boundedBody` and async checks before incrementing `active` (racing concurrency/RAM limits), and throws `500` on restart SQLite collisions.
- **Patch:** Reserve admission synchronously before `boundedBody`; release `Ledger.reserve` on pre-dispatch errors. Mint server UUIDv4 IDs (`crypto.randomUUID()`), bind idempotency keys to SHA-256 request digests in SQLite, and return `409` on mismatch or duplicate-key conflict.
- **Test:** Fire concurrent `POST`s at capacity, reuse an ID with altered mode (`409`), and test restart duplicate IDs.

**3. `sameOrigin`: Untrusted `Host` Header & Missing-Header Bypass**
- **Defect:** Without `STUDIO_ORIGIN`, `allowed` trusts `Host` (`scheme + "//" + host`). Blocking only `sec-fetch-site === "cross-site"` and skipping `origin !== allowed` when `origin` is absent permits `same-site` (cross-port) or headerless requests.
- **Patch:** Pin `allowed` to `STUDIO_ORIGIN` or the bound loopback origin (never raw `Host`), restrict `sec-fetch-site` to `same-origin`/`none`, and require `origin` on `POST`/`DELETE`.
- **Test:** Assert `403` for spoofed `Host`+`Origin`, `Sec-Fetch-Site: same-site`, and `POST` lacking `Origin`.

**4. `sanitizePhoto` & `boundedBody`: Post-Resize Slivers & Unawaited Cancel**
- **Defect:** `Math.min(meta.width, meta.height) < 128` runs before `.resize(1280, 1280, { fit: "inside" })`, shrinking `128×20000` inputs below `128px`. In `boundedBody`, `reader.cancel()` is unawaited before `releaseLock()`.
- **Patch:** Cap pre-resize aspect ratio, assert output `>= 128px` via `toBuffer({ resolveWithObject: true })`, and `await reader.cancel().catch(() => {})` before `releaseLock()`.
- **Test:** Reject `128×20000` input (`422`) and abort oversized streams (`413`).

````

## Preliminary architecture challenge (Hydrogen XHigh)

### Sol prompt

````text
Do not use tools. Reply directly with your full Round 1 critique. You are Gemini 4 Hydrogen (XHigh), adversarial architect debating Sol for ChronoMorph Studio. Do NOT be a yes-man. Be ruthless, skeptical, and deeply technical. Assume fatal flaws in facial identity under extreme age/fullness, job races and a USD 500 cap, image metadata/SSRF, and local AMD vs cloud deployment. Demand at least four concrete, non-trivial architectural failures and exact mathematical or engineering fixes. Include stop conditions, counterexamples and tests. Review defensively, without exploit instructions. Be precise and stay under 750 words.

SOL proposal: one private single-operator Next.js Node 24 process bound to loopback, no automatic cloud fallback. Accept 1-3 consented photos via bounded multipart, sniff JPEG/PNG/WebP, reject multi-frame and oversized dimensions, decode/rotate/re-encode JavaScript uploads using Sharp, worker-side decode again. MediaPipe 478 landmarks sliced to 468; treat browser overlay as untrusted and recompute from canonical pixels. Normalize age 18-80 to [0,1], fullness to [-1,1], definition/hydration/hair to [0,1] and light/lens to enums. Diffusers SD1.5 img2img + Canny ControlNet + IP-Adapter FaceID, average conditioning embeddings across reference angles, score every candidate using a separate ArcFace checkpoint, min cosine across references >=0.80, max drift of eye/nose/chin ratios <=0.16. Up to two deterministic candidates. We currently use 2D geometry and loosen ControlNet as target age diverges from midpoint. Raw cosine times 100 is a score. 80-90% population identity retention is an unverified benchmark goal. Need age fidelity plus explicit uncertainty and envelope despite rejection.

SOL proposed execution: RX 9070 XT local Diffusers on vendor ROCm/PyTorch, loopback URL allowlisted, no rental cost, startup tests, CPU for verification. Cloud is a separately provisioned pinned private Cog version on Replicate with same payloads, reuse code rather than presume parity, default off. Replicate accepts inline inputs and returns inline JPEG, no untrusted output URLs; fixed HTTPS provider origin, redirects disabled, secrets server-only. Token and deadline/price bound set by operator, dash estimate about USD 0.008. SQLite transaction checks spent + outstanding + bound <= USD 500 before in-memory asynchronous dispatch; no retry after ambiguous create, preserve held amount, provider job ID stored if returned. Active jobs are RAM-only; completed artifacts purge in five minutes; redact logs. Possible crash between remote create and durable provider ID. Critique how to meet the strict cap given billing limitations and how to reconcile without double dispatch. Distinguish architectural decisions from prerequisites and benchmarks.

````

### Hydrogen response

````markdown
**Round 1 Critique — Gemini 4 Hydrogen (XHigh)**

Sol mistakes heuristics for invariants: cross-age identity collapses, crash/billing races breach the USD 500 cap, Node memory and local workers lack isolation, and ROCm/CUDA parity is assumed without proof.

### 1. Identity Collapse & Zero-Aging Bypass
**Failures & Counterexamples:**
- *Zero-aging bypass:* At target age 80 from 20 (or fullness `+1`), under-edited SD1.5 img2img scores `ArcFace >= 0.85`, passing Sol’s gate while failing transformation. Conversely, faithful aging drops cross-age cosine below `0.80`, triggering systematic rejection.
- *Spherical infeasibility:* Averaging FaceID embeddings blurs pose, while `min_i cos(z_cand, z_i) >= 0.80` can be impossible: for two valid reference angles with `cos(z_1, z_2) = 0.25`, the optimal midpoint yields `sqrt((1+0.25)/2) = 0.791 < 0.80`.
- *2D foreshortening & missing envelope:* Loosening ControlNet unanchors structure while 2D ratios drift `>0.16` under 20° yaw; slicing 478 to 468 discards iris centers; `cos * 100` lacks age-conditioned calibration.

**Fixes:**
- Retain iris centers (`478`) for IPD scale; fit rigid 3D Procrustes alignment (inner canthi, nasion, bridge) and bound skeletal drift `<= 0.06`, allowing planned fullness contour change.
- Reject pre-inference if pairwise `cos < 0.30` or yaw spread `> 25°`.
- Enforce dual gating: `min_i cos >= tau_id(|a_target - a_src|)` **and** independent age/fullness verifier `|a_hat - a_target| <= tau_age`.
- Replace `cos * 100` with calibrated conformal confidence `sigma(alpha*cos + beta*|a_hat - a_target| + gamma)`, reporting an uncertainty envelope and rejection codes even on failure.

### 2. Job Races & Hard USD 500 Cap
**Failures & Counterexamples:**
RAM-only jobs and `$0.008` estimates break USD 500. Replicate lacks per-call dollar caps and bills GPU seconds; cold boots or 120s stalls cost orders more. Crashing between `POST` and SQLite `provider_job_id` write leaks orphan spend or risks double dispatch.

**Fixes:**
- **Durable outbox:** Replace RAM-only jobs with SQLite `BEGIN IMMEDIATE` (`RESERVING->DISPATCHED->RECONCILING->SETTLED`) committed before HTTP egress, checking `SUM(settled)+SUM(active_bound)+bound <= 500`.
- **Worst-case bound:** Set `bound = (T_timeout + T_boot_buffer) * max_sku_rate`, backed by a hard Replicate account billing limit `<= USD 500`.
- **Reconciliation:** Never retry ambiguous `POST`s. Persist a pre-egress `client_nonce`, pass non-PII correlation metadata (or scan `[t_reserve-skew, now]`), and settle `predict_time * rate` (else `bound`) upon terminal status.

### 3. Media Differentials & Egress Boundaries
**Failures & Counterexamples:**
Sharp/MediaPipe inside Next.js Node 24 shares heap with Replicate secrets and risks event-loop starvation or libvips/Pillow differentials (ICC/XMP bombs, animated WebP/APNG). `localhost` ambiguity or string inputs expose local workers or Cog to SSRF/CSRF.

**Fixes:**
- Isolate Sharp in a capped subprocess (`limitInputPixels`, `pages:1`, `animated:false`, `autoOrient()`, strip EXIF/XMP/IPTC/ICC, sRGB), passing only canonical PNG/raw (`<= 2 MiB`) to inference.
- Bind local inference to literal `127.0.0.1` with per-boot HMAC auth; require `^data:image/(jpeg|png);base64,` for Replicate (no URIs), fixed HTTPS origin, and `redirect: 'error'`.

### 4. ROCm RDNA 4 Parity & Worker Stability
**Failures & Counterexamples:**
RX 9070 XT (ROCm/MIOpen) vs CUDA differs in fp16 accumulators, causing fp16 VAE NaN black frames and ROCm kernel hangs. CPU ArcFace inside Node stalls HTTP and shifts scores across fp16/fp32.

**Fixes:**
- Move inference and CPU verification to a supervised worker with `SIGKILL` watchdogs and `fp32` VAE decode on ROCm.
- Record `(model_sha, backend, dtype)` provenance; verify **embedding parity** (`cos(z_local, z_cloud) >= 0.97`), not pixel equality.

### Decisions vs. Prerequisites vs. Benchmarks
- **Decisions:** Durable SQLite outbox; isolated media canonicalizer; 3D pose-normalized + dual age/identity gate; `127.0.0.1` HMAC worker.
- **Prerequisites:** RX 9070 XT ROCm `fp32` VAE stability; Replicate `<= USD 500` account cap + pinned Cog SHA; pinned ArcFace/age weights; verified 5-minute purge.
- **Benchmarks:** Stratified 80–90% retention across `(age_delta, fullness)`; conformal coverage; ROCm-vs-CUDA cosine drift.

### Stop Conditions & Tests
**Stop Conditions:** Unreconciled `RESERVING`/`DISPATCHED` row `> T_max + 30s` halts cloud dispatch; `spent + reserved + bound > 500` hard-fails; canary fails on NaN latents or ArcFace drift `> 0.005`.
**Tests:** (1) Crash injection between `POST` and SQLite commit confirming zero double-dispatch; (2) 50-way race at `$499.50` spent; (3) Multi-frame/ICC-bomb/URI-injection fuzzing; (4) Zero-aging bypass + 25° yaw sweeps; (5) Golden ROCm-vs-CUDA embedding parity + NaN canary.

````

## Enterprise Round 3

### Sol prompt

````text
Do not use tools. You are Gemini 4 Hydrogen XHigh, independent principal security and imaging reviewer for ChronoMorph Studio. This is authorized Architecture Resolution Round 3. Your Round 2 gave 8/10. Reassess every issue below ruthlessly. Score design and release evidence separately, and list any remaining specific design changes necessary for 10/10. External licenses, evaluation samples, price terms or unused provider credentials must never be assumed verified. Reply in at most 750 words.

1. Geometry: frozen pose decode column major M[r+4c], affine bottom row tolerance 1e-5, finite values, determinant of input A strictly positive, SVD singular min >=1e-6, condition ratio <=1.01 prior to projecting U*Vt into SO(3). Use right-handed ZYX; absolute yaw<=15, pitch<=12, roll<=10 deg and source/candidate yaw/pitch deltas<=5, iris 468/473 distance>=90 canonical pixels; verify immutable MediaPipe asset hash. Reject calibrated neutral expression violations (jawOpen, both smile coefficients, left/right asymmetry). Source ordering lexicographically by abs yaw, abs pitch, decreasing IPD, stable upload index; corroboration requires every reference pair pass its frozen threshold and every source pass quality. Fit orientation-preserving similarity from 2D immutable anchors, rejecting low leverage/spread, use landmark ratios normalized by IPD, aligned RMS and max ratio change. Cheek mask excludes dilated anchor disks. No actual triangulation of arbitrary photos. Future calibrated capture requires signed K/R/t, synchronized <=50ms, positive depths, nondegenerate baseline >=0.08x depth, Sampson <=1.5 px^2 and independent reprojection RMS<=2px.

2. Fidelity and licensing: a signed, operator-provisioned manifest binds production consented evaluations, artifact SHA256 and runtime/profile hashes, licensed use terms and expiry, disjoint conditioning and FP32 CPU ArcFace verification, stated age/appearance gate models, identity/FAR and copy thresholds, pose envelope, and accepted strata. Release rejects missing evidence or uncalibrated requested control. Identity threshold from independent generated and real impostors with no identity reuse per independent sampling unit for exact one-sided 95% UCB, Bonferroni per frozen stratum; report all-request coverage, joint fidelity and retention separately. Require [tau_id,tau_copy] if deployed profile calibrates that interval as user requests AND independent material edit gates; calibrate errors of copy ceiling on faithful high-cosine edits before approval. Exact canonical aligned-image content guard, quality, signed calibrated progress toward age target, and target tolerance for delta beyond MDE. Sub-MDE changes rejected as unsupported or processed only for other measurable edited controls with explicit unchanged controls. Fullness metric uses independently calibrated photometry-controlled visual appearance model and signed effect vs source plus facial landmark constraints, not anatomy or body fat. No 80–90% assertion until data. Restricted public weights may only be manually provisioned for authorized use, with no downloads on app start.

3. Runtime: Python FastAPI pinned to numeric loopback with pinned peer credentials on the exact socket before body (mTLS or inherited private stdio IPC), one supervised worker. Baseline Canny scale .65 cutoff .75, FaceID .85, img2img .55, N<=36 and max 2 candidates. Identity-only failure raise FaceID to .95; geometry-only Canny .75/cutoff .85; fidelity-only strengthen img2img by .06 clamped [.45,.68] keeping both locks. Reject combined failures and second fail. RX 9070 XT no unintended fallback, FP16 denoiser FP32 VAE, timeout kills process tree, hardware finite-matmul canary in new process after kill before readmission, fails closed on reset or OOM. Each model/device/precision profile separately calibrated and 50-render peak<=14500MiB soak required for production acceptance. Deterministic synthetic demo is labeled and cannot display a fabricated biometric score.

4. Durable state and spend: immutable unique operator/idempotency key, versioned HMAC fingerprint of schema-normalized inputs, server random job ID, mismatch 409. One SQLite WAL FULL writer transaction BEGIN IMMEDIATE checks replay, logical render quota, global spent+held+bound<=500000000 and inserts RESERVED + journal. Transport quota always counts attempts, logical quota only first admission. Durable CAS RESERVED->DISPATCHED before a single network create; VERIFYING->ACCEPTED/REJECTED/FAILED is independent of billing phase RESERVED/DISPATCHING/UNKNOWN/FINAL. Release pre-dispatch hold only after proving no dispatch could have occurred. After dispatch read-only reconciliation with exponential backoff, never replay create. Late or duplicate verified events do not change terminal ledger rows. One cloud attempt at a time. Block cloud if unresolved pre-ID acceptance or if authoritative cost exceeds reserved amount; always preserve charged amount/hold. Pre-ID mapping needs a verified provider-specific correlation datum. Candidate custom Replicate route uses registered opaque unique per-job callback path bound to that attempt, verified signed exact raw webhook bytes, replay/time restrictions and independent provider GET matching pinned version and expected correlation; only enable once confirmed by provider contract/test. If crash leaves no ID and callback absent, effective state UNKNOWN holds full maximum and freezes any new charge; never fuzzy-match. A verified signed account-wide liability ceiling USD 500 must include all setup, idle, requests, retry, storage, taxes and rounding. Reserve whole-call ceiling before egress, retain conservatively until attributable final evidence from trusted statement integration. Replicate prepaid and public catalog estimates alone leave cloud disabled. Use only configured private inline base64 output, reject arbitrary URL shapes outright; no CDN reads on this adapter.

5. Security: authenticate operator via CSPRNG secret provisioned out of band, timing-safe comparisons with fixed length, strict origin/host and signed SameSite session and owner check prior to body. Fixed ingress stream deadline, 8MiB/file, at most 3, 16MP decode cap, still JPEG/PNG/WebP magic and declared type, APNG/WebP animation checks, aspect limits, and strip EXIF/GPS/XMP/IPTC/ICC after orientation and sRGB reencode. Isolated decoder restricted token and Job Object on Windows or equivalent enforced process sandbox, clean env, no provider key, no network; canonical binary checked dimensions and safe checked byte multiplication, length-prefixed caps, purpose-specific allowlist. Reject network addresses except configured numeric loopback and registered HTTPS provider without redirects. Workers receive secrets through inherited IPC or strict ACL config, never argv. Buffers zero owned byte ranges and drop references in finally, five-minute purge, no claim of erasing swap or GPU state. Licensed profiles and signed operator billing consent are prerequisites, not demo substitutes.

6. Exit protocol: falsifiable tests for geometry/reflections/expression, no-op/retry gates and held-out evaluation, SQLite race and idempotent replay plus crash windows, wrong media/decompression/metadata/SSRF, worker death/canary, Next build and production HTTP integration and the later independent source audit. Please identify any remaining architecture design flaws. A prototype or demo can be delivered independently with release gates enforcing disabled features; full production operation requires the above verified evidence.

````

### Hydrogen response

````markdown
**Round 3 Architecture Review — ChronoMorph Studio**

### Scores
- **Design:** **8.5 / 10** — Strong progress on SQLite WAL FULL, CAS spend locks, statistical bounds, canary recovery, and fail-closed defaults; six specific design flaws below still block 10/10.
- **Release Evidence:** **0 / 10 (Unverified)** — Held-out evaluation data, 50-render RX 9070 XT soak logs, signed manifests, Replicate contract tests, external license/price terms, and source audit are unverified; production/cloud paths must remain gated off.

### Required Design Changes for 10/10

1. **Kernel Network Isolation & Handle Hygiene in Decoder Sandbox (Security)**
   - **Flaw:** On Windows, a Restricted Token + Job Object does **not** block outbound network sockets, and default handle inheritance leaks SQLite FDs or secrets into the untrusted parser.
   - **Fix:** Enforce **AppContainer** with zero network capabilities on Windows (or `CLONE_NEWNET` on Linux) and `PROC_THREAD_ATTRIBUTE_HANDLE_LIST` restricted strictly to stdin/stdout pipes. Exclude secrets from env vars (not just `argv`), use zeroable `bytearray`/`memoryview`/NumPy buffers instead of immutable Python `bytes`, and avoid temp-file spools.

2. **Pure ASGI Pre-Body Enforcement & Port-Safe Session Binding (Security)**
   - **Flaw:** FastAPI `Depends()` and `BaseHTTPMiddleware` buffer/spool request bodies before route enforcement, violating "prior to body." Browser cookies on `127.0.0.1` are also not port-isolated across local processes.
   - **Fix:** Enforce exact `Host` (`host:port`), `Origin`, `SameSite=Strict` + request-bound CSRF/bearer token, fixed-length digest check (`hmac.compare_digest(sha256(a), sha256(b))`), cumulative stream byte cap (`<=25 MiB`), and ingress deadline in raw ASGI middleware *before* calling `receive()`.

3. **Decouple Async Control Plane from Killable GPU Child Process (Runtime)**
   - **Flaw:** A single synchronous GPU worker freezes health checks/429 backpressure and cannot survive "timeout kills process tree" without dropping FastAPI/SQLite mid-flight. Raw stdio pipes do not speak ASGI HTTP natively.
   - **Fix:** Use **loopback TLS 1.3 mTLS** (ephemeral pinned client cert SHA256 checked during handshake before HTTP body) or ACL-restricted `AF_UNIX`/named pipe. Keep FastAPI async (`max_inflight=1`, fail-fast 429/503) managing a supervised GPU child process inside a kill-on-close Job Object; timeout kills only the GPU child tree and triggers the fresh-process HIP finite-matmul canary. Assert active HIP device UUID/arch and tensor placement to forbid silent CPU/DirectML fallback.

4. **Unify Cloud State Machine, Pre-Check Order, and Webhook Boundary (Spend & State)**
   - **Flaw:** `RESERVED->DISPATCHED` conflicts with `RESERVED/DISPATCHING/UNKNOWN/FINAL`. A loopback-only worker cannot receive Replicate webhooks without an unspecified public ingress relay, and Replicate `GET` may reject/omit custom correlation fields.
   - **Fix:** Freeze integer `microusd` (`500_000_000`) and unify transitions: `RESERVED` -> `DISPATCHING` (durable CAS *before* egress socket) -> `DISPATCHED` (once `provider_id` persisted) or `UNKNOWN` (on pre-ID crash) -> `FINAL`. Run isolated decode and local geometry/neutrality gates *before* `RESERVED`/cloud holds. Keep webhooks disabled until an isolated, rate/size-capped ingress relay and provider correlation contract are designed and tested.

5. **Freeze Pose Axis Basis, Anti-Spoof Neutrality, and Anchor Spread (Geometry)**
   - **Flaw:** "Right-handed ZYX" omits axis mapping and intrinsic/extrinsic order; `cheekPuff`/`mouthPucker`/`eyeBlink` can spoof fullness/neutrality; upscaling can game `>=90 px` iris distance.
   - **Fix:** Freeze MediaPipe camera basis, intrinsic order `Rz(roll) Ry(yaw) Rx(pitch)`, `tz` sign, explicit `det(U*V^T) > 0` rejection, `478`-landmark check, and un-upscaled native pixel iris measurement. Gate `cheekPuff`/`mouthPucker`/`eyeBlink*`, enforce isotropic upper-face 2D anchor spread (`sigma_min >= c * IPD`), and intersect cheek masks with visible skin boundaries at yaw `<=15` deg.

6. **Split Trust Anchors, Block RCE/Minors, and Fix Retry Direction (Fidelity & Safety)**
   - **Flaw:** Operator-signed manifests conflate billing consent with independent evaluation/license provenance; `.pt`/`pickle` loading risks RCE; minor protection is absent; `+0.06` img2img worsens over-edits and quality failures.
   - **Fix:** Separate operator billing consent from release-signed evaluation/license manifests (pinned verifying key + minimum build timestamp) and mandate pre-load SHA256 + `safetensors`/`weights_only=True`. Enforce a hard minor/age floor in the content guard, bound drift on dropped sub-MDE controls (`|delta_unchanged| <= drift_bound`), clarify `max 2 candidates` total budget, and apply `+0.06` only to under-edit failures (fail closed or decrease on over-edits/artifacts).

### Release Gate Verdict
Deliverable strictly as a **gated prototype/demo** with cloud, unverified weights, and biometric claims disabled. Production operation requires passing all Exit Protocol tests, verified evidence, and final source audit.

````

## Enterprise Round 4

### Sol prompt

````text
Do not use tools. This is authorized Round 4, final architecture hardening pass for ChronoMorph Studio. Your Round 3 design rating was 8.5/10 with six design blockers. Judge this precise architecture on its own separately from implementation and absent release evidence. Give independent design score and any remaining specific gap, and the boundary of a safe deliverable. Never claim evidence we do not have. Respond in at most 650 words.

1. Decoder isolation: production media processing is a pinned native launcher that creates a zero-capability Windows AppContainer and a no-network child (Linux equivalent uses private user+network namespaces), starts suspended with STARTUPINFOEX and explicit HANDLE_LIST of only framed stdio pipes, scrubbed env and no inherited credentials/log handles, attaches a KILL_ON_JOB_CLOSE Job Object with process count, memory and wall deadline before resume. Profile demonstrates deny outbound socket, writes outside empty sandbox, and inherited file handle. Length and dimensions checked before allocation using safe multiplication, canonical JPEG outputs with metadata removed and separately validated, bounded pipe frames, no temporary image spool. Gate live biometric/cloud ingress on tested sandbox evidence. Demo is restricted to a local operator and may run an explicitly labeled restricted Node subprocess with no app secrets; it cannot be used as approval of the enterprise sandbox.

2. HTTP ingress: exact canonical numeric Host with port, and exact Origin for mutators; destination/app credentials verified before body. Cookies alone grant no authority; require header proof issued after credential authentication, bound to boot, origin, and operator, with SameSite=Strict session and constant-time fixed-size digest equality. Copy of a port-agnostic cookie cannot authenticate to another port; unrelated local users/process malware are outside local operator threat model. The photo receiver uses pure ASGI wrapper before parsing/receive, rejects wrong Host/auth/content, enforces bounded cumulative stream and ingress deadline. Reject missing/invalid read capabilities. Attach quota before body.

3. GPU: FastAPI stays nonblocking and manages at most one supervised independent GPU process at a time; Next authenticates its fixed numeric-loopback mTLS server by pinned peer cert before the first request byte and presents dedicated client identity on same connection. Server verifies client cert and strictly authorizes expected digest/chain. Identity secrets imported from OS ACL-restricted config or inherited FDs. GPU process communicates over separate bounded framed IPC, no shell argv data. Child enters kill-on-close containment, controller survives, kills process tree on watchdog timeout then runs a bounded fresh-process driver canary before accepting work. Pin allowed HIP device UUID/arch/profile hashes, assert GPU tensors and FP32 VAE, never silently fall back. Release still requires calibrated working bundle plus 50-render 14500MiB soak.

4. One durable billing phase enum RESERVED->DISPATCHING (transaction committed before egress)->DISPATCHED (trusted provider ID saved) or UNKNOWN (uncertain pre-ID)->FINAL (authoritative complete signed bill). Independent presentation result PENDING/VERIFYING/ACCEPTED/REJECTED/FAILED. Validate safe media + local reference geometry/neutrality before paid reservation. Authenticate and cap ingress separately. CAS and unique key prevent replays/duplicate quota or creates, global integer cap 500000000. Webhooks disabled in loopback deployment. Cloud registration refuses a provider lacking proven durable request correlation/recovery, contract hard cap including tax/idle/overage, and approved custody. Stock Replicate is wired on exact version/HTTPS inline-only contract but closed unless these prerequisites verified. Read-only automatic reconciliation for known IDs and signed final costs, pre-ID unresolved remains held and freezes dispatch. No guesses or retries on creation. Distinguish budget release from rendering success.

5. Geometry: ingress rotates EXIF once and downscales never upscales. Use 478 finite points, iris indices 468/473 at un-upscaled canonical pixel scale. MediaPipe metric right-handed basis X right, Y up, camera looks -Z, reject tz>=0, pose is canonical-to-observed Rz(roll)Ry(yaw)Rx(pitch); determinant and conditioning tested before polar projection. Absolute and differential angle gates and neutral guards apply throughout. Use frozen signed thresholds including jawOpen, cheekPuff, mouthPucker, eyeBlink L/R and smile asymmetry. Require sigma_min(centered anchors)>=profile floor times IPD, constant fixture basis and deterministic view ordering. Cheek deformation intersect verified visible skin mask, excluding rigid anchor neighborhoods. Ordinary 2D only.

6. Independent release Ed25519 key distinct from operational billing key, min build epoch, rollback refusal and hashes checked before loading. Local manifests verify filenames/bytes, safetensors-only generation weights; legacy adapter conversion is offline provenance-audited weights_only and runtime reads only the accepted safetensors bundle. Minor and ambiguous adult source/output age estimates fail closed via calibrated conservative lower bound >=18 and source adult consent. Near-zero requested changes require bounded drift, material changes require valid dated fidelity evidence and independent no-op guard. For at most 2 total candidates, increase img2img only for under-edits and reject over-edits or quality faults. Dev/demo uses deterministic pixel transforms with visible labeling and biometric metrics unavailable. Two independent tokens of evidence remain required for production: working release bundle/calibration plus infrastructure/provider acceptance. Review design closure without substituting a missing real-world credential or calibration sample.

````

### Hydrogen response

````markdown
### Round 4 Architecture Judgment (Design-Only)

**Independent Design Score: 9.3 / 10**  
*(Scored strictly on architectural design, separate from unverified implementation and without claiming missing runtime, calibration, or provider evidence.)*

Round 4 closes the core flaws behind Round 3’s six blockers:
1. **Decoder isolation:** Explicit `HANDLE_LIST`, scrubbed env, zero-capability AppContainer/no-network namespace, and pre-resume `KILL_ON_JOB_CLOSE` containment eliminate ambient authority and resource blasts.
2. **HTTP ingress:** Binding non-cookie header proof to exact numeric `Host:port`, `Origin`, boot, and operator defeats loopback cross-port cookie replay; pre-body ASGI checks bound stream abuse.
3. **GPU control:** One supervised GPU child, cert-pinned mTLS verified before the first request byte, watchdog tree-kill with fresh-process driver canary, pinned HIP identity, and FP32 VAE assertion contain driver hangs and silent fallback.
4. **Billing & cloud:** Pre-egress `DISPATCHING` commit, pre-ID `UNKNOWN` dispatch freeze, `500000000` cap, disabled webhooks, and keeping Stock Replicate closed without hard cap/custody/signed-bill proof prevent unhedged spend.
5. **Geometry:** Un-upscaled 478-point landmarks (`468`/`473`), `tz < 0` check in MediaPipe’s `-Z` look basis, determinant/conditioning checks before polar projection, IPD-scaled `sigma_min`, signed expression thresholds, and skin-mask intersection form a sound contract.
6. **Release & safety:** Independent release Ed25519 key, epoch anti-rollback, runtime `safetensors`-only generation weights, calibrated `>=18` source/output lower bounds, and two-token production gates address supply-chain and minor safety.

### Remaining Specific Design Gaps

1. **Windows Job wall timeout & post-sandbox JPEG decode (Sec. 1):** Windows Job Objects enforce user-mode *CPU* time, not wall-clock deadlines; a stalled/blocked child requires an external launcher wall timer calling `TerminateJobObject`. Emitting canonical *JPEG* also forces an unsandboxed downstream decode unless the separate validator is equally isolated (versus dimension-bounded raw pixels).
2. **Browser-edge parity & single-controller lock (Sec. 2–3):** Pure ASGI guards protect FastAPI, but if Next.js receives browser uploads before mTLS forwarding, Next.js needs matching pre-body auth, header proof, and streaming byte caps without buffering. FastAPI also needs an explicit single-worker invariant or OS mutex so multiple workers cannot spawn competing GPU supervisors or split boot-bound state.
3. **`RESERVED` crash release & candidate-2 billing (Sec. 4 & 6):** The ledger lacks an explicit `RESERVED -> FINAL` zero-cost transition for crashes/aborts before `DISPATCHING` commits (treating `RESERVED` as `UNKNOWN` would falsely freeze dispatch). Any cloud candidate-2 retry for under-edits must also allocate a fresh `RESERVED` ledger entry before egress.
4. **Single-face gate & pixel IPD floor (Sec. 5):** `sigma_min >= floor * IPD` scales relative to IPD while downscaling never upscales. Without `face_count == 1` enforcement and a minimum pixel IPD floor, multi-face photos or tiny distant faces pass conditioning with unusable cheek resolution.
5. **Auxiliary model scope & epoch anchor (Sec. 6):** Manifests must pin *all* auxiliary models (MediaPipe, age, skin mask) with zero runtime downloads, and `min build epoch` must reside in the signed binary or OS-protected state rather than the replaceable bundle manifest.

### Boundary of a Safe Deliverable

- **Safe now (non-production):** Only a **local-operator demo/dev build** using deterministic pixel transforms, visible demo labeling (biometric metrics unavailable), optional restricted local Node subprocess with zero secrets, webhooks disabled, and cloud providers closed.
- **Blocked until verified:** Live biometric processing, GPU-backed production rendering, and any cloud dispatch remain **outside** the safe boundary until both unwaivable evidence tokens exist: (1) empirical sandbox negative proofs, ASGI pre-body tests, and the 50-render `14500 MiB` HIP/canary soak; plus (2) a signed `safetensors`/auxiliary release bundle, dated fidelity/edit and `>=18` age calibrations, and verified provider custody/hard-cap billing contracts.

````

## Final Code and Security Audit

### Sol prompt

````text
Do not use tools. You are Gemini 4 Hydrogen XHigh performing the Final Code and Security Audit of ChronoMorph Studio for Sol. Defensive audit only in 600 words or less, no exploit instructions. The safe release is a private, loopback-only deterministic preview. Live biometric/cloud paths are provisioned only by signed evidence. Source excerpts follow. Find concrete correctness and privacy problems, prioritize by severity, and propose bounded fixes. Evaluate actual code independently of earlier architecture scores. Production HTTP integration passed (upload/demo completion/replay/purge, wrong origin, MIME spoofing, disabled cloud), 8 Node tests including real multi-process SQLite, 2 Python math tests, Next production build and lint passed. GPU model/calibration, Windows AppContainer launcher, and provider proof are absent, so neither live path was exercised or claimed.

SOURCE lib/http.ts
import { createHash, timingSafeEqual, randomBytes } from "node:crypto";

export class StudioError extends Error {
  constructor(message: string, public status = 400, public code = "STUDIO_REQUEST") { super(message); }
}
export const MAX_FILE = 8 * 1024 * 1024;
export const MAX_REQUEST = 3 * MAX_FILE + 32 * 1024;
const local = globalThis as typeof globalThis & { studioBootProof?: string };
const boot = local.studioBootProof ??= randomBytes(32).toString("base64url");
const digest = (value: string) => createHash("sha256").update(value).digest();
export const equal = (left: string, right: string) => timingSafeEqual(digest(left), digest(right));
export const requestProof = () => boot;

export function loopback(value: string, protocol: "http" | "https") {
  const match = new RegExp("^" + protocol + "://127\\.0\\.0\\.1:(\\d{1,5})$").exec(value);
  if (!match || Number(match[1]) < 1 || Number(match[1]) > 65535 ||
    String(Number(match[1])) !== match[1]) {
    throw new StudioError("A fixed numeric loopback origin with an explicit port is required.", 503, "LOOPBACK");
  }
  return new URL(value);
}

export async function boundedBody(body: ReadableStream<Uint8Array> | null, limit: number, timeout = 15000) {
  if (!body) throw new StudioError("Request body is empty.");
  const reader = body.getReader();
  const chunks: Uint8Array[] = [];
  const expire = AbortSignal.timeout(timeout);
  const cancel = () => { void reader.cancel().catch(() => {}); };
  expire.addEventListener("abort", cancel, { once: true });
  let bytes = 0;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (expire.aborted) throw new StudioError("Upload deadline expired.", 408, "DEADLINE");
      if (done) break;
      bytes += value.byteLength;
      if (bytes > limit) {
        value.fill(0);
        cancel();
        throw new StudioError("Request exceeds the byte limit.", 413, "BYTES");
      }
      chunks.push(value);
    }
    return Buffer.concat(chunks, bytes);
  } finally {
    expire.removeEventListener("abort", cancel);
    for (const chunk of chunks) chunk.fill(0);
    reader.releaseLock();
  }
}

export function json(data: unknown, status = 200) {
  return Response.json(data, { status, headers: { "Cache-Control": "no-store" } });
}
export function sameOrigin(request: Request) {
  const origin = loopback(process.env.STUDIO_ORIGIN || "http://127.0.0.1:3000", "http");
  const site = request.headers.get("sec-fetch-site");
  const sent = request.headers.get("origin");
  const mutation = request.method !== "GET" && request.method !== "HEAD";
  if (request.headers.get("host") !== origin.host || (site && !["same-origin", "none"].includes(site)) ||
      (mutation ? sent !== origin.origin : sent && sent !== origin.origin)) {
    throw new StudioError("Origin or host is not authorized.", 403, "ORIGIN");
  }
  const operator = process.env.STUDIO_OPERATOR_TOKEN;
  if (operator) {
    const header = request.headers.get("authorization") || "";
    const basic = "Basic " + Buffer.from("operator:" + operator).toString("base64");
    if (operator.length < 32 || (!equal(header, "Bearer " + operator) && !equal(header, basic))) {
      throw new StudioError("Operator authentication required.", 401, "AUTH");
    }
  }
  if (mutation && !equal(request.headers.get("x-studio-proof") || "", boot)) {
    throw new StudioError("Studio request proof is missing or expired.", 403, "PROOF");
  }
}

export function errorResponse(error: unknown) {
  if (error instanceof StudioError) {
    if (error.status === 401) return Response.json({ error: error.message, code: error.code }, {
      status: 401, headers: { "WWW-Authenticate": 'Basic realm="ChronoMorph Studio", charset="UTF-8"', "Cache-Control": "no-store" }
    });
    return json({ error: error.message, code: error.code }, error.status);
  }
  return json({ error: "The studio could not complete the request.", code: "INTERNAL" }, 500);
}


SOURCE lib/budget.ts
import { DatabaseSync } from "node:sqlite";
import { mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { randomUUID } from "node:crypto";
import { StudioError } from "./http";

export const CAP = 500_000_000;
export type Outcome = "RESERVED" | "DISPATCHED" | "VERIFYING" | "ACCEPTED" | "REJECTED" | "FAILED";
type Phase = "RESERVED" | "DISPATCHING" | "DISPATCHED" | "UNKNOWN" | "FINAL";
type JobRow = {
  id: string; principal: string; request_key: string; fingerprint: string; mode: string;
  phase: Phase; result: Outcome; bound: number; charged: number | null; provider: string | null;
  created: number; expires: number; reconciled: number | null;
};

export class Budget {
  private db: DatabaseSync;
  constructor(path = process.env.STUDIO_DB || resolve(".studio", "ledger.sqlite")) {
    if (path !== ":memory:") mkdirSync(dirname(path), { recursive: true });
    this.db = new DatabaseSync(path, { timeout: 5000 });
    this.db.exec(`
      PRAGMA busy_timeout=5000;
      PRAGMA journal_mode=WAL;
      PRAGMA synchronous=FULL;
      PRAGMA foreign_keys=ON;
      CREATE TABLE IF NOT EXISTS studio_jobs (
        id TEXT PRIMARY KEY, principal TEXT NOT NULL, request_key TEXT NOT NULL,
        fingerprint TEXT NOT NULL, mode TEXT NOT NULL CHECK(mode IN ('demo','local','cloud')),
        phase TEXT NOT NULL CHECK(phase IN ('RESERVED','DISPATCHING','DISPATCHED','UNKNOWN','FINAL')),
        result TEXT NOT NULL CHECK(result IN ('RESERVED','DISPATCHED','VERIFYING','ACCEPTED','REJECTED','FAILED')),
        bound INTEGER NOT NULL CHECK(bound BETWEEN 0 AND 500000000),
        charged INTEGER CHECK(charged >= 0), provider TEXT, created INTEGER NOT NULL,
        expires INTEGER NOT NULL, reconciled INTEGER, UNIQUE(principal,request_key)
      ) STRICT;
      CREATE INDEX IF NOT EXISTS jobs_quota ON studio_jobs(principal,created);
      CREATE UNIQUE INDEX IF NOT EXISTS jobs_provider ON studio_jobs(provider) WHERE provider IS NOT NULL;
      CREATE TABLE IF NOT EXISTS studio_events (
        sequence INTEGER PRIMARY KEY, job_id TEXT NOT NULL REFERENCES studio_jobs(id),
        event TEXT NOT NULL, held_delta INTEGER NOT NULL, spent_delta INTEGER NOT NULL,
        created INTEGER NOT NULL
      ) STRICT;
    `);
  }
  private tx<T>(operation: () => T): T {
    this.db.exec("BEGIN IMMEDIATE");
    try { const result = operation(); this.db.exec("COMMIT"); return result; }
    catch (error) { this.db.exec("ROLLBACK"); throw error; }
  }
  private event(id: string, label: string, held = 0, spent = 0) {
    this.db.prepare("INSERT INTO studio_events(job_id,event,held_delta,spent_delta,created) VALUES (?,?,?,?,?)")
      .run(id, label, held, spent, Date.now());
  }
  snapshot() {
    const row = this.db.prepare(`
      SELECT COALESCE(SUM(charged),0) AS spent,
             COALESCE(SUM(CASE WHEN phase <> 'FINAL' THEN bound ELSE 0 END),0) AS held,
             COALESCE(SUM(CASE WHEN mode='cloud' AND phase IN ('DISPATCHING','DISPATCHED','UNKNOWN') THEN 1 ELSE 0 END),0) AS pending,
             COALESCE(SUM(CASE WHEN charged > bound THEN 1 ELSE 0 END),0) AS overruns
      FROM studio_jobs
    `).get() as { spent: number; held: number; pending: number; overruns: number };
    return { ...row, cap: CAP };
  }
  get(id: string) {
    return this.db.prepare("SELECT * FROM studio_jobs WHERE id=?").get(id) as JobRow | undefined;
  }
  private recoverReservations(now: number) {
    const expired = this.db.prepare("SELECT id,bound FROM studio_jobs WHERE phase='RESERVED' AND expires<=?").all(now) as unknown as { id: string; bound: number }[];
    for (const { id, bound } of expired) {
      this.db.prepare("UPDATE studio_jobs SET phase='FINAL',result='FAILED',charged=0 WHERE id=? AND phase='RESERVED'").run(id);
      this.event(id, "EXPIRED_BEFORE_DISPATCH", -bound);
    }
    this.db.prepare("UPDATE studio_jobs SET phase='UNKNOWN',result='FAILED' WHERE phase='DISPATCHING' AND expires<=? AND mode='cloud'").run(now);
    this.db.prepare("UPDATE studio_jobs SET result='FAILED' WHERE phase IN ('DISPATCHING','DISPATCHED') AND result IN ('DISPATCHED','VERIFYING') AND expires<=?").run(now);
    this.db.prepare("UPDATE studio_jobs SET phase='FINAL',charged=0 WHERE mode<>'cloud' AND phase<>'FINAL' AND expires<=?").run(now);
  }
  recover(now = Date.now()) { this.tx(() => this.recoverReservations(now)); }
  admit(principal: string, key: string, fingerprint: string, mode: string, bound: number, now = Date.now(), allowNew = true, ceiling = CAP) {
    if (!Number.isSafeInteger(bound) || bound < 0 || bound > CAP || (mode === "cloud") !== (bound > 0)) {
      throw new StudioError("Invalid render liability.", 503, "BOUND");
    }
    return this.tx(() => {
      this.recoverReservations(now);
      const old = this.db.prepare("SELECT * FROM studio_jobs WHERE principal=? AND request_key=?").get(principal, key) as JobRow | undefined;
      if (old) {
        if (old.fingerprint !== fingerprint) throw new StudioError("Idempotency key belongs to a different submission.", 409, "IDEMPOTENCY");
        return { row: old, replay: true };
      }
      if (!allowNew) throw new StudioError("Render capacity reached.", 429, "CAPACITY");
      const quota = this.db.prepare("SELECT COUNT(*) AS n FROM studio_jobs WHERE principal=? AND created>?").get(principal, now - 60_000) as { n: number };
      if (quota.n >= 10) throw new StudioError("Render rate limit reached.", 429, "RATE");
      const budget = this.snapshot();
      if (bound && (budget.pending || budget.overruns)) throw new StudioError("Cloud billing reconciliation is pending.", 409, "BILLING_FROZEN");
      if (budget.spent + budget.held + bound > Math.min(CAP, ceiling) && bound) throw new StudioError("Cloud budget has been reached.", 402, "CAP");
      const id = randomUUID();
      this.db.prepare(`INSERT INTO studio_jobs(id,principal,request_key,fingerprint,mode,phase,result,bound,created,expires)
        VALUES (?,?,?,?,?,'RESERVED','RESERVED',?,?,?)`).run(id, principal, key, fingerprint, mode, bound, now, now + 15_000);
      this.event(id, "RESERVED", bound);
      return { row: this.get(id)!, replay: false };
    });
  }
  dispatch(id: string, duration = 900_000) {
    return this.tx(() => {
      const job = this.get(id);
      if (job?.mode === "cloud" && (this.snapshot().pending || this.snapshot().overruns)) return false;
      if (this.db.prepare(`UPDATE studio_jobs SET phase='DISPATCHING',result='DISPATCHED',expires=?
          WHERE id=? AND phase='RESERVED' AND expires>?`).run(Date.now() + duration, id, Date.now()).changes !== 1) return false;
      this.event(id, "DISPATCHING");
      return true;
    });
  }
  provider(id: string, remote: string) {
    this.tx(() => {
      const count = this.db.prepare("UPDATE studio_jobs SET provider=?,phase='DISPATCHED' WHERE id=? AND phase='DISPATCHING'").run(remote, id).changes;
      if (count !== 1) throw new StudioError("Provider job could not be attached.", 409, "PROVIDER_STATE");
      this.event(id, "PROVIDER_ATTACHED");
    });
  }
  verify(id: string) {
    this.db.prepare("UPDATE studio_jobs SET result='VERIFYING' WHERE id=? AND result='DISPATCHED'").run(id);
  }
  finish(id: string, result: "ACCEPTED" | "REJECTED" | "FAILED") {
    this.tx(() => {
      const job = this.get(id);
      if (!job || !["RESERVED", "DISPATCHED", "VERIFYING"].includes(job.result)) return;
      const final = job.mode !== "cloud" || job.phase === "RESERVED";
      const phase = final ? "FINAL" : job.phase === "DISPATCHING" ? "UNKNOWN" : job.phase;
      this.db.prepare("UPDATE studio_jobs SET result=?,phase=?,charged=? WHERE id=?").run(result, phase, final ? 0 : null, id);
      this.event(id, result, final ? -job.bound : 0);
    });
  }
  reconciliations() {
    return this.db.prepare("SELECT id,provider,bound FROM studio_jobs WHERE phase='DISPATCHED' AND provider IS NOT NULL")
      .all() as unknown as { id: string; provider: string; bound: number }[];
  }
  settle(id: string, provider: string, amount: number) {
    if (!Number.isSafeInteger(amount) || amount < 0 || amount > 9_000_000_000_000) throw new StudioError("Invalid billed amount.", 422);
    return this.tx(() => {
      const job = this.get(id);
      if (!job || job.provider !== provider || job.phase !== "DISPATCHED" ||
          !["ACCEPTED","REJECTED","FAILED"].includes(job.result)) return false;
      this.db.prepare("UPDATE studio_jobs SET phase='FINAL',charged=?,reconciled=? WHERE id=?").run(amount, Date.now(), id);
      this.event(id, "SETTLED", -job.bound, amount);
      return true;
    });
  }
  close() { this.db.close(); }
}


SOURCE app/api/studio/route.ts
import { boundedBody, errorResponse, json, MAX_REQUEST, requestProof, sameOrigin, StudioError } from "../../../lib/http";
import { controlsSchema, modeSchema } from "../../../lib/controls";
import { sanitizePhoto } from "../../../lib/photos";
import { studio } from "../../../lib/jobs";
import { localEvidence } from "../../../lib/release";

export const runtime = "nodejs";

export async function GET(request: Request) {
  try {
    sameOrigin(request);
    return json({ ...studio().status(), proof: requestProof() });
  } catch (error) { return errorResponse(error); }
}

export async function POST(request: Request) {
  try {
    sameOrigin(request);
    const type = request.headers.get("content-type") ?? "";
    if (!/^multipart\/form-data;\s*boundary=[^\r\n]{1,120}$/i.test(type)) throw new StudioError("Use a multipart upload.", 415);
    if (Number(request.headers.get("content-length")) > MAX_REQUEST) throw new StudioError("Upload is too large.", 413);
    const current = studio();
    return await current.ingress(async () => {
      const binary = await boundedBody(request.body, MAX_REQUEST);
      let form: FormData;
      try {
        form = await new Response(binary as unknown as BodyInit, { headers: { "Content-Type": type } }).formData();
      } catch { throw new StudioError("The multipart upload could not be read."); }
      finally { binary.fill(0); }
      const key = request.headers.get("idempotency-key") || "";
      if (!/^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/i.test(key)) throw new StudioError("A UUID Idempotency-Key is required.");
      const mode = modeSchema.safeParse(form.get("mode"));
      if (!mode.success) throw new StudioError("Choose a rendering mode.");
      if (mode.data !== "demo" && !localEvidence()) throw new StudioError("A signed and isolated live release is required.", 503, "RELEASE_DISABLED");
      if (mode.data === "cloud" && form.get("consent") !== "yes") throw new StudioError("Confirm sending photos to Replicate.");
      const field = form.get("controls");
      let input: unknown;
      try {
        if (typeof field !== "string" || field.length > 1024) throw new Error();
        input = JSON.parse(field);
      } catch { throw new StudioError("Invalid portrait settings."); }
      const controls = controlsSchema.safeParse(input);
      if (!controls.success) throw new StudioError("Portrait settings are outside the supported range.");
      const photos = form.getAll("photos");
      if (photos.length < 1 || photos.length > 3) throw new StudioError("Upload one to three reference photos.");
      const clean: Buffer[] = [];
      let transferred = false;
      try {
        for (const photo of photos) {
          if (!(photo instanceof File)) throw new StudioError("Reference photos must be image files.");
          const raw = Buffer.from(await photo.arrayBuffer());
          try { clean.push(await sanitizePhoto(raw, photo.type, mode.data === "demo" ? undefined : process.env.STUDIO_MEDIA_LAUNCHER)); }
          finally { raw.fill(0); }
        }
        const submission = await current.submit(key, mode.data, controls.data, clean);
        transferred = submission.ownsImages;
        return json(submission.view, transferred ? 202 : 200);
      } finally {
        if (!transferred) for (const image of clean) image.fill(0);
      }
    });
  } catch (error) { return errorResponse(error); }
}

Other actual changes: single operator optional Basic/Bearer, ephemeral boot header X-Studio-Proof, no request URLs accepted. Node parser invokes a permissions-restricted Sharp subprocess for demo. Live requires signed release, signed billing policy, mTLS with dedicated CA, and path/hash match for an external sandbox launcher. Python worker uses ASGI pre-body checks, one supervised child with Windows Job Object, model asset signatures and gate math; no cloud calls without policy, cloud create is single attempt and a signed statement reconciles a known ID. State presentation is separate from charge settlement. Review the three concrete source files plus these integration-specific constraints.

````

### Hydrogen response

````markdown
**Final Code and Security Audit — ChronoMorph Studio**

**Release Verdict:** Approve **only as a private, single-user, loopback-only `demo` preview** (`STUDIO_ORIGIN` on `127.0.0.1`). Live local GPU and cloud paths remain **unapproved**: GPU model/calibration, the Windows AppContainer launcher (`STUDIO_MEDIA_LAUNCHER`), Python worker/mTLS isolation, and signed provider proofs are absent and unexercised, so neither live path's security or billing invariants are verified at runtime.

Independent review of [lib/http.ts](file:///C:/Users/offic/ChronoMorph-Studio/lib/http.ts), [lib/budget.ts](file:///C:/Users/offic/ChronoMorph-Studio/lib/budget.ts), [app/api/studio/route.ts](file:///C:/Users/offic/ChronoMorph-Studio/app/api/studio/route.ts), and integration constraints, ordered by severity:

### 1. High — Biometric Photo Bytes Persist Unwiped in `FormData` (`app/api/studio/route.ts`)
- **Problem:** `POST` zeroes `chunks` in `boundedBody`, `binary`, and `raw`, yet `new Response(binary, ...).formData()` allocates internal `File` byte stores before `binary.fill(0)` runs, and `await photo.arrayBuffer()` creates a separate copy. `raw.fill(0)` wipes only that secondary copy while uploaded photo bytes remain inside `form` until GC.
- **Bounded Fix:** Replace `Response.formData()` with a bounded multipart parser slicing directly over `binary` (avoiding `File` clones), zeroing `binary` and `clean` in `finally` (noting Node/V8 stream buffers still prevent cryptographic wipe guarantees).

### 2. High — Optional Operator Auth & Short-Token Behavior (`lib/http.ts`, `app/api/studio/route.ts`)
- **Problem:** Because `STUDIO_OPERATOR_TOKEN` is optional in `sameOrigin`, any local process on the host omitting `Origin` and `Sec-Fetch-Site` on `GET /api/studio` can read `proof` (`studioBootProof`) from JSON and execute `POST` mutations. `X-Studio-Proof` therefore blocks cross-origin browser CSRF only, not local same-host callers. Separately, if `STUDIO_OPERATOR_TOKEN` is set under 32 characters, `sameOrigin` rejects all requests with `401 AUTH` and a `Basic` prompt rather than a configuration failure.
- **Bounded Fix:** Fail closed (`503`) when a configured `STUDIO_OPERATOR_TOKEN` is `< 32` characters; require `STUDIO_OPERATOR_TOKEN` whenever shared-host exposure or live modes are enabled, and avoid returning `proof` from an unauthenticated JSON `GET`.

### 3. Medium — Unrecoverable Cloud `UNKNOWN` Deadlock & Ledger Gaps (`lib/budget.ts`)
- **Problem:** When a `cloud` job expires in `DISPATCHING` (`recoverReservations`) or calls `finish` before `provider()` runs, `phase` transitions to `UNKNOWN` with `provider` null. `snapshot().pending` counts `UNKNOWN`, permanently freezing new `cloud` jobs (`BILLING_FROZEN`), whereas `reconciliations()` and `settle()` accept only `phase='DISPATCHED'` with a non-null `provider`—leaving no programmatic recovery path. Additionally: (a) three bulk `UPDATE`s in `recoverReservations` omit `studio_events` rows, desynchronizing `held_delta` audit history; (b) `verify()` runs outside `tx()` without checking `phase='DISPATCHED'` or `expires`; (c) `provider()` lacks `mode='cloud'`, non-empty `remote`, and `expires` checks; (d) bare `ROLLBACK` in `tx()` can mask underlying SQLite errors.
- **Bounded Fix:** Log `studio_events` rows in all `recoverReservations` branches; wrap `verify()` in `tx()` gated on `phase='DISPATCHED'`; enforce `mode='cloud'`, non-empty `remote`, and expiry in `provider()`; guard `ROLLBACK` with `try/catch`; add an operator-audited `resolveUnknown` transition requiring external proof.

### 4. Medium — Pre-Validation Ingress Buffering & Ledger Scaling/Clock Drift (`app/api/studio/route.ts`, `lib/budget.ts`)
- **Problem:** `POST` checks `Idempotency-Key` only after acquiring `current.ingress`, reading up to `MAX_REQUEST` (15s timeout), and parsing multipart data, allowing invalid headers to hold ingress capacity. In `Budget`, `admit()` uses caller `now` while `dispatch()`, `event()`, and `settle()` use `Date.now()`; `snapshot()` full-scans `studio_jobs` on each admission/dispatch; `studio_jobs` and `studio_events` retain `request_key` and `fingerprint` after upload purges.
- **Bounded Fix:** Validate `Idempotency-Key` before `current.ingress`; unify timestamps in `Budget`; add a partial index `studio_jobs(phase) WHERE phase <> 'FINAL'`; prune/checkpoint SQLite ledger history in sync with purge policy.

````

## Final multipart and math follow-up audit

### Sol prompt

````text
Do not use tools. Gemini 4 Hydrogen XHigh: this is a focused supplement to your Final Code and Security Audit, before packaging the private loopback preview. Audit the actual bounded multipart replacement and numerical biometric gates below. Earlier final findings were addressed by pre-body idempotency validation, no-copy buffer views, an explicit header-based boot proof, 503 for a too-short configured token, terminal signed receipt reconciliation, expiry-gated CAS, and a journal entry for expiration, including a zero release prior to dispatch. Post-patch results: Node tests, production Next.js HTTP integration, production build, strict TypeScript and lint passed, Python math and raw ASGI ingress passed, RX 9070 XT HIP FP16 canary passed. Live assets, sandbox negative proof, GPU diffusion soak, provider contract and paid calls are unavailable. Give concise remaining issues in at most 450 words. Defensive remediation only.

SOURCE lib/multipart.ts
import { StudioError } from "./http";

const CRLF = Buffer.from("\r\n");
const DIVIDER = Buffer.from("\r\n\r\n");
const CLOSING = Buffer.from("--");

export function multipartBoundary(type: string) {
  const match = /^multipart\/form-data;[ \t]*boundary=(?:([A-Za-z0-9_'.()+,-]{1,70})|"([A-Za-z0-9_'.()+,-]{1,70})")$/i.exec(type);
  if (!match) throw new StudioError("Use a supported multipart upload boundary.", 415, "MULTIPART_TYPE");
  return match[1] ?? match[2];
}

type PhotoPart = { bytes: Buffer; type: string };
export function multipart(data: Buffer, boundary: string) {
  const first = Buffer.from("--" + boundary);
  const marker = Buffer.from("\r\n--" + boundary);
  const same = (offset: number, bytes: Buffer) => data.subarray(offset, offset + bytes.length).equals(bytes);
  const fields = new Map<string, string>();
  const photos: PhotoPart[] = [];
  const invalid = () => new StudioError("Multipart upload is malformed.", 400, "MULTIPART");
  if (!same(0, first)) throw invalid();
  let at = first.length;
  for (let part = 0; part < 6; part++) {
    if (!same(at, CRLF)) throw invalid();
    const headersAt = at + CRLF.length;
    const end = data.indexOf(DIVIDER, headersAt);
    if (end === -1 || end - headersAt > 4096) throw invalid();
    const headers = data.toString("latin1", headersAt, end).split("\r\n");
    const disposition = headers.filter(line => /^content-disposition:/i.test(line));
    const types = headers.filter(line => /^content-type:/i.test(line));
    if (disposition.length !== 1 || types.length > 1 || headers.length !== disposition.length + types.length) throw invalid();
    const name = /^content-disposition:[ \t]*form-data;[ \t]*name="(mode|consent|controls|photos)"(?:;[ \t]*filename="[^"\r\n]*")?$/i.exec(disposition[0])?.[1];
    if (!name) throw invalid();
    const beginning = end + DIVIDER.length;
    let next = data.indexOf(marker, beginning);
    while (next !== -1 && !same(next + marker.length, CRLF) && !same(next + marker.length, CLOSING)) {
      next = data.indexOf(marker, next + 1);
    }
    if (next === -1) throw invalid();
    const bytes = data.subarray(beginning, next);
    if (name === "photos") {
      const type = types[0]?.slice("content-type:".length).trim();
      if (!type || photos.length === 3) throw invalid();
      photos.push({ bytes, type });
    } else {
      if (types.length || fields.has(name) || bytes.length > 1024) throw invalid();
      fields.set(name, bytes.toString("utf8"));
    }
    at = next + marker.length;
    if (same(at, CLOSING)) {
      at += CLOSING.length;
      if (at !== data.length && !(at + CRLF.length === data.length && same(at, CRLF))) throw invalid();
      return { fields, photos };
    }
  }
  throw invalid();
}


SOURCE renderer/math_core.py
"""Authoritative pose, geometry, and edit-gate mathematics."""
from dataclasses import dataclass
import math
import numpy as np

ANCHORS = (33, 133, 362, 263, 168, 98, 327, 2)
RATIOS = ((133, 362), (98, 327), (168, 2), (33, 263), (33, 98), (263, 327))


class FaceError(ValueError):
    pass


@dataclass(frozen=True)
class Pose:
    pitch: float
    yaw: float
    roll: float
    ipd: float


def native_pose(matrix, points) -> Pose:
    matrix = np.asarray(matrix, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    if (matrix.shape != (4, 4) or points.shape != (478, 2) or not np.isfinite(matrix).all()
            or not np.isfinite(points).all() or matrix[2, 3] >= 0
            or np.max(np.abs(matrix[3] - [0, 0, 0, 1])) > 1e-5):
        raise FaceError("Invalid pose matrix or mesh.")
    linear = matrix[:3, :3]
    if np.linalg.det(linear) <= 0:
        raise FaceError("Reflected face transform.")
    u, singular, vt = np.linalg.svd(linear)
    if singular[-1] < 1e-6 or singular[0] / singular[-1] > 1.01:
        raise FaceError("Degenerate face transform.")
    rotation = u @ vt
    if abs(np.linalg.det(rotation) - 1) > 1e-5:
        raise FaceError("Invalid face axes.")
    pitch = math.degrees(math.atan2(rotation[2, 1], rotation[2, 2]))
    yaw = math.degrees(math.atan2(-rotation[2, 0], math.hypot(rotation[2, 1], rotation[2, 2])))
    roll = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
    ipd = float(np.linalg.norm(points[468] - points[473]))
    if abs(yaw) > 15 or abs(pitch) > 12 or abs(roll) > 10 or ipd < 90:
        raise FaceError("Face pose or native pixel iris distance is outside the gate.")
    return Pose(pitch, yaw, roll, ipd)


def unit(vector):
    value = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(value))
    if value.shape != (512,) or not math.isfinite(norm) or norm <= 0:
        raise FaceError("Invalid face embedding.")
    return value / norm


def cosine(a, b):
    return float(np.clip(np.dot(unit(a), unit(b)), -1, 1))


def shape_metrics(source, source_pose, target, target_pose, spread):
    if abs(source_pose.yaw - target_pose.yaw) > 5 or abs(source_pose.pitch - target_pose.pitch) > 5:
        raise FaceError("Candidate view diverges from the reference.")
    before = source[list(ANCHORS)] / source_pose.ipd
    after = target[list(ANCHORS)] / target_pose.ipd
    before = before - before.mean(axis=0)
    after = after - after.mean(axis=0)
    if min(np.linalg.svd(before, compute_uv=False)[-1], np.linalg.svd(after, compute_uv=False)[-1]) < spread:
        raise FaceError("Face anchors lack spatial support.")
    u, values, vt = np.linalg.svd(after.T @ before)
    sign = 1.0 if np.linalg.det(u @ vt) > 0 else -1.0
    anchor_rotation = u @ np.diag([1., sign]) @ vt
    scale = (values[0] + sign * values[1]) / np.sum(after * after)
    rms = float(np.sqrt(np.mean(np.sum((before - scale * after @ anchor_rotation) ** 2, axis=1))))
    max_ratio = max(abs(float(np.linalg.norm(source[a] - source[b])) / source_pose.ipd
                        - float(np.linalg.norm(target[a] - target[b])) / target_pose.ipd) for a, b in RATIOS)
    return rms, max_ratio


def identity_allowed(score, lower, upper):
    return all(math.isfinite(x) for x in (score, lower, upper)) and -1 <= lower <= score <= upper <= 1


def edit_gate(before, after, targets, gates):
    """Return direction of a failed gate. Profile coefficients use estimator units."""
    material = False
    errors = set()
    for field, rule in gates.items():
        baseline, actual = before[field], after[field]
        if not all(math.isfinite(x) for x in (baseline, actual)):
            return {"quality"}
        target = targets[field]
        delta = target - baseline
        if abs(delta) < rule["mde"]:
            if abs(actual - baseline) > rule["drift"]:
                errors.add("over")
            continue
        material = True
        direction = 1 if delta > 0 else -1
        movement = direction * (actual - baseline)
        error = direction * (actual - target)
        if movement < rule["mde"] or error < -rule["tolerance"]:
            errors.add("under")
        elif error > rule["tolerance"]:
            errors.add("over")
    if not material:
        errors.add("no_edit")
    return errors


````

### Hydrogen response

````markdown
### `lib/multipart.ts`

1. **Case-insensitive `name` bypass (`multipart`):** The `/i` flag on the `Content-Disposition` regex matches `name="Photos"`, `name="Mode"`, etc. Because `name === "photos"` and `fields.has(name)` are case-sensitive, `name="Photos"` falls into the `else` branch (`fields.set("Photos", ...)`), bypassing `photos.length === 3` and `Content-Type` checks, while differently cased field names (`"Mode"`, `"MODE"`) bypass duplicate-field rejection. Text fields also allow `filename="..."`, and `photos` allows 0-byte `bytes`.
   - *Remediation:* Match header and directive keywords case-insensitively while matching `name` values strictly lowercase; reject `filename` on non-`photos` parts and empty `bytes` on `photos`.

2. **Header bare `\r`/`\n`/`\0` and unvalidated `Content-Type` (`multipart`):** Splitting only on `\r\n` allows bare `\r`, `\n`, `\0`, or control characters to remain inside `types[0]`, and `/^content-type:/i` performs no media-type syntax validation.
   - *Remediation:* Reject raw header lines containing `[\x00-\x1f\x7f]` and validate `type` against an explicit MIME media-type allowlist/regex.

3. **Unbounded header scan and silent UTF-8 replacement (`multipart`):** `data.indexOf(DIVIDER, headersAt)` scans the entire payload before checking `end - headersAt > 4096`, and `bytes.toString("utf8")` silently converts invalid UTF-8 bytes into `U+FFFD`.
   - *Remediation:* Bound the `DIVIDER` search to `data.subarray(headersAt, headersAt + 4096 + DIVIDER.length)` and decode text fields with `new TextDecoder("utf-8", { fatal: true })`.

### `renderer/math_core.py`

1. **`NaN` / invalid `target` and `rule` bypass (`edit_gate`):** `baseline` and `actual` check `math.isfinite`, but `target` and `rule` thresholds (`mde`, `drift`, `tolerance`) do not. A `NaN` `target` fails `abs(delta) < rule["mde"]`, sets `material = True` and `direction = -1`, produces `error = NaN`, and fails both `error` checks—returning empty `errors` (pass) whenever `-(actual - baseline) >= mde`. `NaN` or negative rule thresholds similarly disable checks.
   - *Remediation:* Verify `math.isfinite(target)` (returning `{"quality"}` on failure) and enforce finite `mde > 0`, `drift >= 0`, `tolerance >= 0`.

2. **Unvalidated inputs and `NaN` / `LinAlgError` (`shape_metrics`):** `source`, `target`, `ipd`, and `spread` are unvalidated. `spread <= 0` or `NaN` defeats the singular-value guard (`val < NaN` is `False`), enabling `np.sum(after * after) == 0` -> `NaN` `scale`, `rms`, and `max_ratio` (defeating `>` checks); non-finite coordinates raise `np.linalg.LinAlgError` from `svd` instead of `FaceError`.
   - *Remediation:* Coerce `source`/`target` to finite `float64` `(478, 2)` arrays, require finite `ipd > 0` and `spread > 0`, verify `scale > 0`, and require finite `rms` and `max_ratio`.

3. **Overflow/underflow (`native_pose`, `unit`):** In `native_pose`, large finite `points` overflow `ipd` to `inf`, passing `ipd < 90` (`False`). In `unit`, `np.linalg.norm` runs in `float32` before shape/finiteness checks and can overflow or underflow finite inputs.
   - *Remediation:* Enforce `math.isfinite(ipd)` in `native_pose`; in `unit`, check `shape == (512,)` and `np.isfinite` first, normalize in `float64`, and verify finite output.

````
