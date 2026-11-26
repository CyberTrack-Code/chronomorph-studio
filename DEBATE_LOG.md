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

## Independent Signal Discovery & Consensus Scoring

26 November 2026. Sol’s prompts and Gemini 4 Hydrogen XHigh’s final assistant responses are reproduced verbatim. Each round used a JSON.stringify stdin payload named `.tmp_agy_prompt.txt` and Antigravity plan mode. The streams record user-input and assistant-response steps with no tool calls. Round 2’s prompt repeats the Round 1 response and the raw catalog exactly as sent.

### Round 1 · Sol prompt

~~~text
Do not use tools. Do not read or write any files, use a browser, invoke functions, or edit the workspace. All material needed is below. You are Gemini 4 Hydrogen XHigh, acting as a ruthless independent Principal Biometric Scientist and Statistical Modeler. This is Round 1 of a strictly two-round discovery debate. Respond in plain Markdown in a single answer, using complete rows. Sol generated this catalog independently without consulting repo input lists. In scope: forecast a consenting person's visible facial and clothed body appearance at a future age, separated into adolescent/young adult growth (skeletal plus soft tissue) and adult aging (shape, skin, hair, body). Forbidden shortcuts: no diagnosis, claim of calibrated product performance, new ionizing acquisition or invasive testing solely for appearance, scraping identifying data or imputing protected/medical traits from face. Have consent and rights for any actual later research dataset. All evidence supplied is publication-specific, no biometric or personal data. Audit true out-of-sample ADDITIONAL lift conditional on a baseline of dated neutral current RGB + chronological age and target horizon; anchors can survive distinctly. Derived features from the same pixels must not masquerade as independent inputs. Separate measurement/QC, developmental corpora, conditional scenarios, prediction features and evaluation only. Missing and future information cannot leak. The budget is a $0–$500 incremental system/capture envelope with existing phone/computer, bounded local study or pilot, not $500 per test or a claim of longitudinal dataset development affordability. Cost bands are planning assumptions, not vendor quotes. No actual model has been trained.

For every C001–C136 produce exactly one row Markdown table, ID | utility as integer 0–100 | G (growth) | A (aging) | cost per input/feasibility | privacy L/M/H/VH | concrete reason and, if survivor, distinct role. Write "0 / Eliminated" on all cuts. Keep rows compact enough to finish. Define scores as prioritization judgments, not percentages or empirical model weights. Evaluate causal and associative evidence, identifiability, redundancy, capture cost and clinical/biometric sensitivity. Unknown conditional incremental lift should be expressly discounted, not invented. You may allow high-priority anchors, narrowly gated research/conditional channels, and label-only corpora with scores appropriate to role. Challenge at least three concrete scientific or leakage failures and specify falsifiable fixes. Discuss numeric literature benchmarks only for matching endpoints and limitations; propose coverage/ablation without false individual accuracy ceiling. End with a compact survivor list ID=integer and any open issues for Sol to challenge. Do not omit rows. Do not simply adopt the catalog wording.

RAW CATALOG (unfiltered between discovery and review)
C001 | Dated standardized frontal neutral RGB portrait | Baseline surface texture, silhouette, landmarks and identity.
C002 | Same-session calibrated oblique and profile RGB views | Resolve profile and occluded contours; overlapping measurements.
C003 | Dated historical untreated/unretouched portraits | Repeated same-person observations for velocity if comparable.
C004 | Calibrated low-cost smartphone depth/photogrammetric face mesh | Metric external surface geometry and uncertainty by region.
C005 | Professional optical stereophotogrammetry or structured-light face scan | High-quality nonionizing surface observation.
C006 | Neutral-versus-standardized expression photo pair/short video | Separate dynamic from static lines; motion and habitual creasing.
C007 | High-resolution standardized color or cross-polarized skin close-up | Baseline wrinkle, pigment, redness, and reflectance phenotypes.
C008 | Dated standardized front/side full-body images in fitted everyday clothing | Body shape/silhouette, proportions, postural state.
C009 | Whole-body optical 3D scan | Surface girths and body-shape coefficients.
C010 | Camera intrinsics, camera-to-subject scale/known reference, capture distance | Projection and absolute metric scale.
C011 | Lighting, pose/expression, blur, device, lens and editing provenance | Measurement error, color and domain shift.
C012 | Derived 2D landmark distances, angles, ratios, asymmetry | Geometry from photos; possible correlated features.
C013 | Derived 3D regional surface shape PCs, physical landmarks and asymmetry | Compact geometry representation.
C014 | Identity embedding from recognition model | Latent shape and texture or identity evaluation.
C015 | Derived baseline regional wrinkle, spot, redness, sagging grades | Visible phenotype and region-specific future model state.
C016 | Baseline standardized hairline, density, gray fraction, shaft color and facial-hair grade | Appendage phenotype, age-dependent change.
C017 | Baseline visible iris color, freckles, birthmarks and scars | Stable or slowly changing baseline features.
C018 | Baseline visible smile/tooth, bite or missing-tooth phenotype from images | Oral-region anchor; expression bias.
C019 | Digital avatar, beauty-filtered selfie or edited portrait | Possible baseline with transformation bias.
C020 | Current chronological age at each observation and target age/horizon | Primary temporal alignment and forecast coordinate.
C021 | General population age/sex reference curves and age-period-cohort effects | Hierarchical prior, historical nutrition and secular trends.
C022 | Optional reported physiologic growth reference category for fitting skeletal timing | Population-level maturational differences; sensitive and non-deterministic, no inference from photos.
C023 | Repeated dated standing height and height velocity | Body length and developmental timing.
C024 | Current standing height | Metric anchor for stature/body imagery.
C025 | Sitting height, limb lengths, arm span and head circumference | Body segment allometry; also adult stature history.
C026 | Dated weight with measured baseline and slope | Body shape and possible facial volume covariate.
C027 | Current BMI or age-standardized BMI-for-age | Size-conditioned mass summary; derived from height and weight.
C028 | Repeated waist/hip and optional neck/circumference tape measures | Regional body shape and girth changes.
C029 | Skinfold calipers | Local subcutaneous thickness, operator-dependent.
C030 | Consumer bioelectrical impedance | Body water and composition proxy.
C031 | DXA total/regional fat, lean mass and bone density | Tissue composition; radiation, body versus face.
C032 | Air-displacement plethysmography or underwater weighing | Whole-body fat estimate without location.
C033 | Whole-body MRI/CT composition | Regional visceral and skeletal muscle/fat; different acquisition burdens.
C034 | Hand/wrist skeletal age from existing clinical radiograph | Skeletal maturity offset and growth remaining.
C035 | New hand/wrist radiograph for this product | Same potential maturity observation with radiation and expense.
C036 | Cervical vertebral maturation stage from existing lateral image | Skeletal maturity proxy and stage error.
C037 | Existing serial lateral cephalogram landmark summaries | True sagittal/vertical skeletal changes and soft profile.
C038 | Newly acquired lateral cephalograms for this product | True skeletal trajectory potential and radiation.
C039 | Existing CT/CBCT 3D face/skull landmark summaries | Jaw, midface, orbit, remodeling and deformity geometry.
C040 | New craniofacial CT/CBCT for this product | Same geometry with ionizing dose and cost.
C041 | Craniofacial MRI with soft-tissue/fat/muscle segmentation | Compartmental anatomy; clinical selection and cost.
C042 | High-frequency ultrasound facial skin/fat thickness | Local anatomy, pressure and site sensitivity.
C043 | Existing dentist/orthodontist summary of bite class, edentulism or occlusal support | Categorical region and mechanical support.
C044 | Intraoral dental 3D models and occlusal registration | Dental arch geometry, local support.
C045 | Panoramic dental radiograph and calcification/eruption age scores | Dental timing and anomalies.
C046 | Recorded past dated orthodontic, jaw surgery, tooth loss/prosthetic or facial procedure event | Observed change point and regime.
C047 | Hypothetical future documented or user-selected dental/cosmetic intervention | Explicit contingent scenario, uncertain timing/amplitude.
C048 | Dated major weight change or planned future weight trajectory | Observed change or separate scenario; avoid weight certainty.
C049 | Recorded major trauma, chronic condition, medications or treatment with visible effects | Potential regime change; minimize clinical detail.
C050 | Pubertal event timing, e.g., optional recalled menarche or voice change | Indirect maturity anchor with interval uncertainty and sparse applicability.
C051 | Clinician-assessed Tanner stage | Current maturation proxy with intimate data and collection burden.
C052 | Self-assessed Tanner stage or genital/body development imagery | Proxy for maturation, with greater error and sensitivity.
C053 | Serial IGF-1/GH axis measures or GH stimulation tests | Endocrine growth mechanism, diagnostic context.
C054 | Sex-steroid assays (estradiol/testosterone) | Pubertal, hormonal and body-composition dynamics.
C055 | LH/FSH/DHEA-S or sex-hormone binding globulin assays | Developmental or menopausal stage proxies.
C056 | Thyroid labs (TSH, free T4) | Disease-state effect on growth, skin, weight or hair.
C057 | Cortisol or salivary diurnal panel | Stress or endocrine disease state and fat distribution.
C058 | Menopause timing or perimenopause status, voluntarily reported | Potential soft tissue and hair regime shift.
C059 | Date-binned hormonal therapy or menopause/GAHT exposure | Affects soft tissue/hair, sensitive event with heterogeneity.
C060 | Pregnancy/postpartum timing or parity | Short-term body volume/pigment and longer-term effects; sensitive.
C061 | Prescription records for steroids, retinoids, antiandrogens, chemo, GLP-1 drugs | Drug-specific effects and confounding by indication.
C062 | Birth length/weight, gestation and early growth records | Developmental constraints and catch-up.
C063 | Parent stature or family timing of growth | Inherited body size or maturation prior.
C064 | Consented age-matched biological-relative images and family facial measurements | Family morphology and trajectories; third-party biometric risk.
C065 | Same-age identical twin or sibling trajectories | Shared genetic variance, distinct environmental effects.
C066 | Consumer genotyping array and facial shape polygenic scores | Static morphologic/appearance prior with ancestry dependence.
C067 | Whole-genome/exome sequencing or rare craniofacial variants | Large-effect syndromes or broad latent code, sensitive.
C068 | Pigment/hair GWAS variants such as MC1R, IRF4/EDAR | Specific pigmentation, gray/hair and apparent-age associations.
C069 | Polygenic scores for height, puberty, BMI, baldness or skin | Body or hair priors with cross-cohort limitations.
C070 | Genomic ancestry or self-reported race/ethnicity as phenotype predictor | Potential cohort correlation, sensitive proxy and equitable-validation issue.
C071 | DNA methylation clocks or estimated epigenetic pace | Systemic age and age acceleration surrogate.
C072 | Telomere length | Systemic aging/replicative marker with inter-tissue variability.
C073 | Transcriptomics, proteomics or age clocks from blood/skin | Systemic or local pathways and batch confounding.
C074 | Metabolomics/lipidomics/glycomics panels | Systemic age, metabolic status and skin-related substrates.
C075 | Standard CBC, metabolic panel, lipids, HbA1c and inflammatory markers | General health and metabolic/aging proxies.
C076 | Micronutrient assays (iron, ferritin, zinc, vitamin D etc.) | Deficiency can affect hair/skin/growth in clinical cases.
C077 | Skin/gut/oral microbiome sequencing | Aging signatures, inflammation and skin disease correlates.
C078 | Skin biopsy with collagen/elastin, senescence or histologic measures | Direct local tissue aging, invasive sampling.
C079 | Cutometry/elastic recoil testing | Site-specific elasticity and mechanical response.
C080 | Corneometry and transepidermal water loss | Hydration and barrier function; weather/acute effects.
C081 | Diffuse reflectance/skin colorimetry or melanin/erythema meter | Objective baseline color/response and photoaging.
C082 | 3D optical profilometry, fringe projection or silicone replica | Microtexture and wrinkle depth in a local patch.
C083 | Optical coherence tomography/confocal microscopy of skin | Subsurface texture and sun damage; expensive.
C084 | UV fluorescence or multispectral/hyperspectral imaging | Pigment and sun damage mapping; hardware/device variation.
C085 | Skin autofluorescence for advanced glycation products | Systemic/metabolic or local aging surrogate.
C086 | Thermal infrared facial imaging | Acute perfusion, inflammation, temperature; weak stable geometry.
C087 | Optional coarse lifetime and recent UV exposure/photoprotection | Potential region-specific pigment and wrinkle rates.
C088 | Regional UV index, latitude, altitude and residential history | Exposure proxy with behavioral error and location sensitivity.
C089 | Measured personal UV dosimetry | Objective short-window exposure and calibration limits.
C090 | Optional self-reported tobacco exposure, categorical or pack-year bins | Potential skin wrinkle/hair trajectory association.
C091 | Cotinine or personal smoke sensors | Objective acute smoking exposure with mislabeled cumulative dose.
C092 | Air pollution exposure estimates or personal particulate measurements | Skin spots/oxidative injury and confounding.
C093 | Diet, protein intake or food-frequency/nutrient diary | Growth, adiposity and skin, usually indirect.
C094 | Alcohol use | Skin vasculature, hydration, weight and long-term associations.
C095 | Sleep diary, actigraph, smartwatch sleep estimates | Acute visible fatigue and systemic aging proxies.
C096 | Psychosocial stress, adverse experience history or socioeconomic status | Exposure and resources correlated with aging/growth; strong proxy risks.
C097 | Activity, accelerometry, strength training or grip strength | Body composition, posture and skeletal loading.
C098 | Occupational/climate exposure, humidity, heat, wind and outdoor work | Cumulative skin effects and acute measurement effects.
C099 | Skincare practices and treatment history (e.g., retinoid, peels, lasers) | Exposure or change-point for skin outcomes.
C100 | Hair care, dye, styling, wigs/transplant choices | Appearance nuisance or explicit cosmetic scenario.
C101 | Handedness, side-sleeping, one-sided chewing/bruxism habit | Hypothesized mechanical influences and asymmetry.
C102 | Objective masticatory EMG or bite force | Functional loading and jaw muscle state.
C103 | Posture angle, spinal curvature, joint ROM or gait clip | Visible body carriage and age-related function.
C104 | Wearable heart rate/HRV, VO2max and fitness age | Systemic proxies rather than regional observations.
C105 | Eyes/periorbital findings, glaucoma meds and vision change | Local appearance changes; clinical context or visual observation.
C106 | Facial edema, time-of-day, hydration/salt, acute sunburn | Temporary visible variation and capture nuisance.
C107 | Detailed diagnosis/EHR and claims linkage | Broad disease/medication evidence but unrelated information and high privacy cost.
C108 | Composite clinician photoaging scales such as Glogau or photonumeric atlases | Derived ordinal labels; rater and ancestry transport.
C109 | Current perceived age assessed by human panel | Appearance endpoint and potential summary feature; bias and redundancy.
C110 | Current apparent age estimated by a trained age regressor | Potential latent summary, training bias and circularity.
C111 | Consented existing longitudinal 3D facial cohorts as model-development reference | Study priors and true follow-ups under permitted terms.
C112 | Historical longitudinal clinical cephalograms as reference labels | Skeletal prior and cohort shift; restricted access/uses.
C113 | Public cross-sectional population 3D anthropometry | Baseline morphology priors and measurement validation; age cohort confounding.
C114 | Public/celebrity scraped aging photos, archive IDs or social media | Apparent long follow-up; consent, identity duplication, editing and selection bias.
C115 | Synthetic age-progression/renders or model generated pairs | Simulate acquisition variation; pseudo labels reflect teacher assumptions.
C116 | Longitudinal consented adult skin or face/body cohorts as model-development reference | Regional transition labels and dropout/site bias.
C117 | Eye and lip movement/blink or speech articulation | Dynamic phenotype with weak long-term geometry and expression confounds.
C118 | Fingerprint, dental ID or iris recognition template | Identity linkability, biologic stability and irrelevance to changes.
C119 | Biometric age from retina, brain MRI or eye-lens proteins | Systemic age proxy with high burden; site unrelated target.
C120 | Inertial posture/time-sampled pose context | Distinguish repeat capture pose and physical-posture trajectories.
C121 | Current scalp trichoscopy, phototrichogram or hair-pull test | Baseline hair density and miniaturization; local field sampling.
C122 | Nails or hair mineral analysis and tooth enamel stress lines | Past nutrition/exposure markers of limited time resolution.
C123 | Tanning response/directly measured baseline phototype | Effect modification for pigment and UV, with potential tone/stereotype confounding.
C124 | Repeated patient-entered signs such as acne/scar, rosacea, or alopecia progression | Target-specific event/phenotype trajectories with reporting error.
C125 | Landmark palpation/calliper craniofacial anthropometry | Direct current facial linear distances and tissue pose artifacts.
C126 | Skin/body/body-fat distribution assessment from a photograph-only model | Model-derived adiposity and regional geometry proxies.
C127 | Head and neck radiology incidental findings or opportunistic ratios | Pathology/anatomy signal with indication bias.
C128 | Near-infrared veins or facial pulse imaging | Transient circulation rather than slow visible change.
C129 | Crude personal styling/occupational appearance at future age | Contingent cosmetic choices; uncertainty and stereotype bias.
C130 | Reference growth charts for height, weight and BMI by age, calibrated to cohort | Population body prior and growth standard.
C131 | Known future pregnancy, illness, trauma, or treatment as an oracle input | Can explain future variance but unavailable prospectively, apart from explicitly declared scenarios.
C132 | Electrical/laser skin conductance, pH and sebum measurements | Surface state and acne/shine variation, with acute confounds.
C133 | Standardized photographic scleral/iris/cornea color change | Local visible aging or disease; repeat setup and exposure sensitivity.
C134 | Orthodontic or craniofacial diagnosis/syndrome ICD category alone | Potential specialized branch, low prevalence and sensitive.
C135 | Raw EXIF geolocation/device serial or longitudinal identity account linkage | Could associate exposures or records, with excess linkage and surveillance risk.
C136 | Claimed horoscope, ABO type or broad pseudobiomarker relationships | Proposed correlations subject to confounding and falsification; no established trajectory mechanism.

PRIMARY EVIDENCE NOTES FOR REVIEW (bibliography supplied by Sol, no browsing or tools)
E01 Koudelová et al., longitudinal pediatric 3D surface age progression (https://doi.org/10.1371/journal.pone.0212618), reported mean observed/predicted surface error 1.70–2.00 mm at specific tested ages; inspect individual subset, target ages and scheme rather than treating as product guarantee.
E02 Koudelová et al., Czech ages 12–15, 180 scans/45 children (https://doi.org/10.1016/j.forsciint.2014.12.005), region- and sex-dependent behavior.
E03 Buschang et al., multilevel ages 10–15 selected cephalometric measurements (https://pubmed.ncbi.nlm.nih.gov/16027625/), historical metric and cohort transfer limits.
E04 Multivariate partial least squares skeletal/soft tissue childhood cephalometric prediction, 303 (https://pmc.ncbi.nlm.nih.gov/articles/PMC9598844/), regional/directional effects.
E05 Bayesian childhood serial cephalogram to adult 2D soft-tissue dimensions with fivefold validation and outcome-specific reductions (https://doi.org/10.1111/ocr.70186). Treat as protocol-specific, not general whole-face.
E06 Cole et al. SITAR and Harpenden/ALSPAC (https://pmc.ncbi.nlm.nih.gov/articles/PMC2992626/ and https://pmc.ncbi.nlm.nih.gov/articles/PMC7391859/), size, timing and velocity from serial stature; not direct facial map. Pubertal event study (https://pmc.ncbi.nlm.nih.gov/articles/PMC3877946/).
E07 Smartphone geometry vs stereophotogrammetry (https://pmc.ncbi.nlm.nih.gov/articles/PMC10172784/ and https://pmc.ncbi.nlm.nih.gov/articles/PMC9020391/); concurrent agreement, not forecast performance.
E08 Adult repeat CT (https://pmc.ncbi.nlm.nih.gov/articles/PMC5710626/ and https://pubmed.ncbi.nlm.nih.gov/33999176/); a follow-up CT happens to measure remodeling and cannot be a future covariate. New decade-scale cohort (https://doi.org/10.1093/asj/sjaf138).
E09 Hillebrand et al., 122 women and eight-year expression line tracking (https://pubmed.ncbi.nlm.nih.gov/20184587/); Akita 11-year adult female visible skin cohort (https://www.sciencedirect.com/science/article/abs/pii/S0923181111002842).
E10 Hughes et al. randomized sunscreen prevention (https://pubmed.ncbi.nlm.nih.gov/23732711/): skin microtopography on dorsal hand, ~24% relative odds reduction under studied protocol, not a face outcome or UV forecast performance.
E11 Identical-twin appearance and smoking (https://pubmed.ncbi.nlm.nih.gov/19337100/ and https://pubmed.ncbi.nlm.nih.gov/23924651/); discordant observational groups, causal attribution and out-of-sample lift distinct.
E12 Massive weight loss prospective perceived facial age (https://pubmed.ncbi.nlm.nih.gov/30252813/): 65 analyzed, large intervention-selected population, apparent-age change rather than geometry prediction.
E13 Cross-sectional body surface composition (https://pubmed.ncbi.nlm.nih.gov/31553429/) and serial adult stature (https://doi.org/10.1093/oxfordjournals.aje.a010106). Body geometry targets differ from visible face.
E14 Primary GWAS 946 static geometry traits (https://pmc.ncbi.nlm.nih.gov/articles/PMC12267858/) and replicated MC1R perceived-age association (https://pubmed.ncbi.nlm.nih.gov/27133870/); association with current appearance does not establish incremental longitudinal lift conditional on direct photos.
E15 Airborne particles and skin (https://pubmed.ncbi.nlm.nih.gov/20664556/), adult facial shape menopause cross-section (https://doi.org/10.1002/ajpa.23878), randomized KEEPS skin follow-up (https://pubmed.ncbi.nlm.nih.gov/27393520/).
E16 Prospective dental restoration pre/post face shape (https://pubmed.ncbi.nlm.nih.gov/35431030/ and https://pmc.ncbi.nlm.nih.gov/articles/PMC11870634/).
E17 A contemporary age estimator or face recognition comparison across elapsed time (https://pubmed.ncbi.nlm.nih.gov/28092523/) and 2D age progression examples (https://openaccess.thecvf.com/content_cvpr_2014/html/Kemelmacher-Shlizerman_Illumination-Aware_Age_Progression_2014_CVPR_paper.html) have different endpoints.
E18 Legacy clinical corpus (https://www.aaoflegacycollection.org/aaof_home.html), FDA clinical dental CBCT justification (https://www.fda.gov/radiation-emitting-products/medical-x-ray-imaging/dental-cone-beam-computed-tomography), GDPR official text (https://eur-lex.europa.eu/eli/reg/2016/679/), Illinois BIPA definition (https://www.ilga.gov/documents/legislation/ilcs/documents/074000140K10.htm).
E19 Dunedin systemic aging/current perceived age (https://pubmed.ncbi.nlm.nih.gov/26150497/) and methylation pace (https://pmc.ncbi.nlm.nih.gov/articles/PMC7282814/), indirect endpoints.
E20 Longitudinal Japanese adult male midsagittal 2D profile change (https://www.sciencedirect.com/science/article/abs/pii/S0379073819301379) and cross-sectional age-estimation morphology (https://pmc.ncbi.nlm.nih.gov/articles/PMC4423077/). Do not mistake published change or age regression for a forecast.
~~~

### Round 1 · Hydrogen response

~~~text
## Round 1 Biometric & Statistical Audit

### Evaluation Protocol & Scoring Semantics
- **Prioritization Scores, Not Empirical Weights:** Integer scores (`0–100`) are **ruthless prioritization judgments** reflecting expected *conditional incremental out-of-sample lift* above the conditioning baseline (`C001` dated neutral RGB + `C020` age/horizon), causal identifiability, non-redundancy, privacy/regulatory compliance (GDPR/BIPA, E18), and operational fit. They are **not** percentages, explained variance ($R^2$), or trained model weights. **No actual model has been trained.**
- **Role Taxonomy (Strict Separation):** Survivors are partitioned into non-overlapping system roles so measurement artifacts, training corpora, and future scenarios cannot masquerade as passive test-time predictors:
  1. **Baseline Anchor:** Defines the $t_0$ conditioning state and temporal coordinate (`C001`, `C020`).
  2. **Measurement / QC:** Metric scale, optical calibration, and transient-nuisance gating (`C010`, `C011`, `C106`).
  3. **Prediction Feature:** Causal/associative test-time covariate strictly bounded to $t \le t_0$ with plausible non-redundant incremental lift (split into **G** = adolescent/young-adult skeletal & soft-tissue growth vs. **A** = adult shape, skin, hair, & clothed body aging).
  4. **Conditional Scenario:** Hypothetical user-specified counterfactual (`do(intervention)`) isolated from passive forecast scoring (`C047`, split `C048`, optional regime `C059`/`C099`/`C100`).
  5. **Dev Corpus / Prior:** Longitudinal or population reference data used strictly during development/regularization—never as a test-time personal input (`C021`, `C111`, `C112`, `C113`, `C116`, `C130`).
  6. **Eval / Label-Only:** External endpoints for validation or cohort supervision—never model inputs (`C108`, `C109`).
- **Envelope & Guardrails:** Cost bands are **planning assumptions** (not vendor quotes) scoped to a **$0–$500 incremental capture/system hardware envelope** atop an existing phone/computer or bounded local pilot—**not** $500 per test and **not** claiming longitudinal cohort acquisition fits inside $500. Any input violating non-ionizing/non-invasive appearance capture, anti-scraping/consent rules, no-diagnosis boundaries, or same-pixel independence (`I(Y; f(X) \mid X) = 0`) is cut (`0 / Eliminated`).

---

### Full Catalog Audit (C001–C136)

| ID | Utility (0–100) | G (Growth) | A (Aging) | Cost per Input / Feasibility | Privacy | Concrete Reason & Distinct Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| C001 | 100 | High (Anchor) | High (Anchor) | $0 (existing phone) / High | H | **Baseline Anchor.** Mandatory $t_0$ frontal appearance state; all other inputs are audited for incremental lift conditional on C001 + C020. |
| C002 | 88 | High | High | $0 (guided phone capture) / High | H | **Prediction Feature.** Resolves 2D occlusion of jaw projection, chin, nose, neck laxity, and temple hollowing critical for sagittal growth (E03–E05) and profile aging (E20). |
| C003 | 84 | High | Med-High | $0 (user archive) / Med | H | **Prediction Feature.** Only zero-hardware source of individual trajectory velocity ($dx/dt$ for $t \le t_0$); valuable if strictly dated, unedited, and C011-normalized. |
| C004 | 74 | High | Med-High | $0–$50 (existing TrueDepth/LiDAR + scale) / Med | VH | **Prediction Feature (HW-Gated).** Adds metric 3D midface/jaw curvature beyond 2D multi-view (E07 concurrent agreement), discounted because longitudinal forecast lift over C002+C010 is unproved. |
| C005 | 0 / Eliminated | Med | Med | $15k–$80k rig / Very Low | VH | Eliminated: studio photogrammetry busts the $0–$500 envelope by >30x; covered in dev by C111 and at test time by C002+C004 (E07 shows static, not forecast, parity). |
| C006 | 68 | Low | Med-High | $0 (guided phone burst/clip) / High | H | **Prediction Feature.** Separates dynamic muscular folding from permanent elastosis to locate incipient static creases (E09 8-yr tracking); minimal skeletal growth lift. |
| C007 | 78 | Low | High | $15–$80 (clip-on polarizer + macro + card) / Med-High | M | **Prediction Feature.** Strips specular glare to reveal subsurface melanin, telangiectasia, and fine texture precursors invisible in C001 within <$100 incremental kit. |
| C008 | 82 | Med-High | High | $0 (phone timer, fitted clothes) / Med-High | H | **Prediction Feature (Body Baseline).** Required visible counterpart to facial C001; captures clothed trunk/limb ratios, sagittal posture, and body contour across growth and aging (E13). |
| C009 | 0 / Eliminated | Low-Med | Med | $3k–$30k scanner / Very Low | VH | Eliminated: commercial 3D body booths exceed budget; consumer mesh reconstruction has severe clothing noise vs. C008 + C024 + C028 at ~$10. |
| C010 | 92 | High | Med-High | $0–$5 (EXIF optics + print fiducial) / High | L | **Measurement / Calibration.** Inverts perspective lens distortion and anchors absolute millimeters needed for real growth/sag comparisons (E01–E05, E07). |
| C011 | 86 | Med-High | High | $0 (automated CV/EXIF QA) / High | L | **Measurement / QC Gate.** Flags illumination shifts, blur, focal drift, and beauty filters (C019) so historical C003 domain shift is never mistaken for biological change. |
| C012 | 0 / Eliminated | None | None | $0 / High | H | Eliminated: deterministic function of C001/C002 pixels; zero conditional lift ($I(Y; f(X) \mid X)=0$) and violates same-pixel independence. |
| C013 | 0 / Eliminated | None | None | $0 / Med | VH | Eliminated: deterministic compression of C004/C005 geometry; zero additional signal over raw calibrated mesh + C010. |
| C014 | 0 / Eliminated | None | None | $0 / High | VH | Eliminated: derived from C001 with zero added information, injects age-invariance bias fighting real change (E17), and creates persistent BIPA template liability (E18). |
| C015 | 0 / Eliminated | None | None | $0 / High | M-H | Eliminated: derived directly from C001/C007 pixels; adds zero conditional information while propagating upstream rater noise (target labels belong in C108/C116). |
| C016 | 64 | Low-Med | High | $0 (dedicated hair-back/vertex views) / Med-High | M-H | **Prediction Feature (Non-Frontal Capture).** Survives solely as standardized hairline-pulled-back + top/vertex scalp shots exposing thinning/graying occluded in C001. |
| C017 | 0 / Eliminated | None | None | $0 / High | H | Eliminated: directly visible in C001/C002/C007 pixels; redundant extraction yields zero lift while elevating re-identification risk. |
| C018 | 0 / Eliminated | Low | Low | $0 / Low-Med | H | Eliminated: neutral C001 hides teeth, casual photos miss posterior support and suffer smile confounding; use C043/C046 instead. |
| C019 | 0 / Eliminated | None | None | $0 / Low | H | Eliminated: retouching/filters corrupt ground-truth morphology and texture, causing catastrophic baseline drift (must be rejected via C011). |
| C020 | 100 | High (Anchor) | High (Anchor) | $0 (dates) / High | M | **Baseline Anchor.** Primary temporal alignment coordinate ($\Delta t = a_{\text{target}} - a_0$) and observation spacing; required to identify any velocity or horizon. |
| C021 | 75 | High | High | $0 (public epidemiological curves) / High | L | **Dev Prior.** Hierarchical age/sex mean trajectories and cohort-period regularizers separating biological change from secular nutrition/exposure trends. |
| C022 | 0 / Eliminated | Low (Confounded) | Very Low | $0 / Med | VH | Eliminated: within-group pubertal timing spread swamps between-group shifts once C023/C050/C063 are observed; sensitive ancestry/demographic tags restricted to fairness eval only. |
| C023 | 90 | High | Med | $0–$10 (home stadiometer/pediatric log) / High | L-M | **Prediction Feature.** Gold-standard non-invasive pubertal tempo & peak-velocity tracker via SITAR (E06) driving jaw/vertical growth; tracks adult spine shrinkage (E13). |
| C024 | 78 | Med-High | Med | $0–$5 (tape measure) / High | L | **Prediction Feature (Body Anchor).** Supplies metric scale for clothed body C008 and baseline stature when serial C023 history is absent. |
| C025 | 0 / Eliminated | Low-Med | Low | $0–$15 / Low-Med | L-M | Eliminated: self-measured sitting height/limb lengths have high error and replicate proportions already visible in calibrated C008 + C023 + C024. |
| C026 | 76 | Med | High | $0–$30 (home scale) / High | M | **Prediction Feature ($t \le t_0$ Only).** Captures baseline mass and prior weight velocity driving submental/buccal volume, post-loss laxity (E12), and clothed body contour. |
| C027 | 0 / Eliminated | None | None | $0 / High | M | Eliminated: deterministic algebraic ratio $W/H^2$ of C024 + C026; zero conditional incremental lift and conflates lean mass with fat. |
| C028 | 66 | Low-Med | High | $5 (cloth tape) / Med-High | M | **Prediction Feature.** Measures regional waist/hip/neck girths obscured by everyday clothing in C008, capturing central/neck fat redistribution beyond total weight C026. |
| C029 | 0 / Eliminated | Low | Low-Med | $15–$50 / Low | M | Eliminated: untrained skinfold caliper error is huge; offers no validated incremental lift for visible face or clothed body over C008 + C026 + C028. |
| C030 | 0 / Eliminated | Low | Low | $30–$100 / Med | M | Eliminated: hydration-sensitive consumer BIA lacks spatial localization and adds no validated appearance lift above C008 + C026 + C028. |
| C031 | 0 / Eliminated | Low-Med | Med | $100–$300+/scan + clinic / Low | H | Eliminated: violates no-new-ionizing-radiation constraint solely for appearance; regional DXA lacks facial resolution (E13) and existing scans suffer indication bias. |
| C032 | 0 / Eliminated | Low | Low | $75–$150+ lab / Very Low | M-H | Eliminated: clinic-bound whole-body density gives zero regional or facial shape signal; strictly dominated by C008 + C026 + C028. |
| C033 | 0 / Eliminated | Med | Med | $500–$3,000+ / Prohibitive | VH | Eliminated: CT violates radiation ban, MRI exceeds entire $500 envelope per scan, and clinical archives carry severe pathology confounding. |
| C034 | 42 | Med (Gated) | None | $0 (if pre-existing record) / Low | H | **Gated Growth Channel.** Existing clinical bone-age offset ($\text{BA}-\text{CA}$) gauges remaining skeletal growth, strictly isolated from MNAR missingness indicators and narrow (<5% subset). |
| C035 | 0 / Eliminated | High | None | $100+ clinic + X-ray / Barred | H | Eliminated: explicitly violates prohibition on new ionizing radiation acquisition solely for appearance forecasting. |
| C036 | 0 / Eliminated | Low-Med | None | $0 (existing ceph) / Low | H | Eliminated: cervical maturation staging has substantial inter-rater error and is superseded whenever C023 + C034 or C037 exist. |
| C037 | 38 | Med (Gated) | Low | $0 (if pre-existing ortho) / Low | H | **Gated Growth Channel.** Pre-existing serial cephalometric landmarks quantify sagittal/vertical growth (E03–E05), narrowly gated to orthodontic subsets without missingness leakage. |
| C038 | 0 / Eliminated | High | Low | $150+ clinic + X-ray / Barred | H | Eliminated: explicitly violates prohibition on new ionizing radiation acquisition solely for appearance. |
| C039 | 0 / Eliminated | Low-Med | Low | $0 (if pre-existing) / Very Low | VH | Eliminated: severe clinical indication bias (E18), high PHI burden, and zero proved forecast lift over surface C004 + C037 (E08 follow-up CT measured outcome, not prediction). |
| C040 | 0 / Eliminated | Med | Low | $300+ clinic + CBCT / Barred | VH | Eliminated: violates new ionizing radiation ban (FDA CBCT guidance E18) and budget constraints. |
| C041 | 0 / Eliminated | Med | Med | $500–$2,000+ / Prohibitive | VH | Eliminated: exceeds total budget envelope, clinical indication bias, and zero demonstrated out-of-sample lift over C004 surface geometry. |
| C042 | 0 / Eliminated | Low | Low-Med | $1.5k–$10k probe / Low | M | Eliminated: commercial HFUS hardware busts budget, suffers probe-compression artifact, and lacks longitudinal forecast validation over C007. |
| C043 | 55 | Med | Med | $0 (existing dental note) / Med | M-H | **Gated Prediction Feature.** Captures internal occlusal support/edentulism invisible in neutral C001; affects lower-face height and perioral support (E16). |
| C044 | 0 / Eliminated | Low | Low | $10k+ scanner / Low | H | Eliminated: intraoral scanners exceed budget and full arch STL adds negligible visible-face lift beyond concise C043 + C046. |
| C045 | 0 / Eliminated | Low-Med | None | $100+ if new; $0 existing / Barred | H | Eliminated: barred if newly acquired (radiation); redundant with C023/C034/C043 if pre-existing. |
| C046 | 80 | High | High | $0 (date-binned history $\le t_0$) / High | H | **Change-Point / Regime Flag.** Essential to prevent past braces, jaw surgery, extractions, or cosmetic work from corrupting natural velocity slopes between C003 and C001. |
| C047 | 64 | Med (Scenario) | Med-High (Scenario) | $0 (user UI choice) / High | M-H | **Conditional Scenario Only.** Explicit counterfactual (`what-if` dental restoration E16 or cosmetic procedure); barred from unconditioned baseline evaluation. |
| C048 | 58 | Med (Scenario) | High (Scenario) | $0 (user UI choice) / High | M | **Conditional Scenario Only (Split).** Must separate *past* slope (belongs strictly in C026) from *planned future* weight change to avoid future oracle leakage (E12); counterfactual only. |
| C049 | 62 | Med | Med-High | $0 (coarse non-diagnostic flags) / Med | VH | **Gated Regime Flag ($t \le t_0$).** Coarse functional flags for major trauma or visibly impactful treatments/illness explaining OOD baselines without ingesting medical diagnoses. |
| C050 | 62 | High | None | $0 (optional self-report) / Med | H | **Gated Growth Feature.** Optional menarche/voice-change milestone pins adolescent pubertal tempo when serial height C023 is short or missing (E06); recall error discounted. |
| C051 | 0 / Eliminated | High | None | $100–$300 clinic exam / Very Low | VH | Eliminated: high clinical burden and intimate pediatric sensitivity; non-intimate C023 + C050 already capture pubertal timing adequately for facial growth. |
| C052 | 0 / Eliminated | Med | None | $0 / Unacceptable | VH | Eliminated: collecting juvenile genital/development imagery poses severe child-safeguarding, privacy, and legal risk, while self-Tanner has large error vs. C023+C050. |
| C053 | 0 / Eliminated | Med | Low | $300–$2k invasive labs / Barred | VH | Eliminated: invasive venipuncture/stimulation tests solely for appearance are barred, exceed budget, and trespass into endocrine diagnosis. |
| C054 | 0 / Eliminated | Low-Med | Low | $100–$400 invasive labs / Barred | VH | Eliminated: invasive blood draws barred solely for appearance; single-sample diurnal/cycle variance adds minimal lift over C023/C050/C058/C059. |
| C055 | 0 / Eliminated | Low | Low | $150–$400 invasive labs / Barred | VH | Eliminated: invasive pituitary/gonadal hormone assays barred solely for appearance and redundant with non-invasive timing flags. |
| C056 | 0 / Eliminated | Low | Low | $50–$150 invasive labs / Barred | VH | Eliminated: invasive thyroid diagnostic testing is out of scope; treated thyroid states belong in coarse C049/C061 if visibly impactful. |
| C057 | 0 / Eliminated | Low | Low | $100–$300 diurnal kit / Low | H | Eliminated: extreme acute stress/circadian noise and unproved incremental lift for multi-year visible morphology over C001 + C026. |
| C058 | 54 | None | Med-High | $0 (optional self-report) / High | H | **Gated Aging Feature.** Voluntary perimenopause/menopause timing informs accelerated estrogen-related dermal thinning and midface soft-tissue shift beyond age (E15). |
| C059 | 58 | Med | Med-High | $0 (coarse date bins) / Med-High | VH | **Gated Regime / Scenario.** Date-binned menopause-HT (E15 KEEPS) or GAHT materially shifts skin, facial fat, and hair trajectories; strictly optional and minimized. |
| C060 | 0 / Eliminated | None | Low-Med | $0 / Med | VH | Eliminated: VH reproductive PHI with unproved multi-year incremental lift over C007 + C008 + C026; acute postpartum puffiness is captured by C106 QC. |
| C061 | 52 | Med | High | $0 (coarse drug-class checkboxes) / Med | VH | **Gated Regime Flag ($t \le t_0$).** Coarse non-EHR flags for GLP-1 rapid fat loss, systemic steroids, retinoids, antiandrogens, or chemo control major treatment confounding. |
| C062 | 0 / Eliminated | Low | None | $0 / Low-Med | H | Eliminated: infant catch-up stabilizes years before adolescent forecasting; negligible lift conditional on C001 + C023 + C020, with severe adult recall missingness. |
| C063 | 66 | High | Low | $0 (questionnaire) / High | M | **Gated Growth Prior.** Mid-parental stature and family growth tempo stabilize adolescent stature/jaw trajectory priors when individual C023 serial height is brief (E06). |
| C064 | 0 / Eliminated | Med | Med | $0 / Very Low | VH | Eliminated: severe third-party biometric consent failure (GDPR/BIPA), rare age-matched availability, and strong secular/environment confounding. |
| C065 | 0 / Eliminated | Med | Med | N/A (<0.4% MZ twins) / Very Low | VH | Eliminated: inapplicable to >99% of users and violates third-party biometric privacy; twin designs (E11) isolate research causality, not test-time prediction. |
| C066 | 0 / Eliminated | Low | Very Low | $100–$200 array / Low-Med | VH | Eliminated: GWAS geometry hits (E14) explain static traits already directly photographed in C001/C004; zero proved longitudinal lift and extreme genomic PHI risk. |
| C067 | 0 / Eliminated | Low-Med | None | $300–$1.5k+ sequencing / Barred | VH | Eliminated: exceeds budget, invites forbidden genetic/syndromic diagnosis, yields no general-population lift over C004, and creates irreversible genomic risk. |
| C068 | 0 / Eliminated | Very Low | Low | $100–$200 array / Low-Med | VH | Eliminated: *MC1R*/*IRF4* associations (E14) are directly superseded by photographed pigment/hair phenotype (C007, C016, C123) at zero genomic privacy risk. |
| C069 | 0 / Eliminated | Low-Med | Low | $100–$200 array / Low-Med | VH | Eliminated: PGS for height/baldness/BMI suffer steep cross-ancestry decay and add negligible lift once C023, C063, C016, and C026 are observed. |
| C070 | 0 / Eliminated | Low | Low | $0–$150 / Low | VH | Eliminated as predictor: conflates melanin/follicle biology (C016, C123) with UV/SES confounding and invites stereotyping; restrict optional labels strictly to fairness eval. |
| C071 | 0 / Eliminated | None | Low | $200–$500 kit (invasive) / Low | VH | Eliminated: consumes capture budget, requires invasive sampling, and measures systemic mortality/organ pace (E19) with zero proved spatial facial/body forecast lift. |
| C072 | 0 / Eliminated | None | Very Low | $100–$300 invasive kit / Low | VH | Eliminated: high assay variance, weak correlation with dermal/craniofacial tissue, invasive collection, and zero validated appearance forecast lift. |
| C073 | 0 / Eliminated | None | Low | $300–$2k+ biopsy/blood / Barred | VH | Eliminated: violates non-invasive testing rule and budget; severe tissue/batch confounding with no proved out-of-sample visual lift. |
| C074 | 0 / Eliminated | None | Very Low | $250–$1k+ blood lab / Barred | VH | Eliminated: invasive phlebotomy exceeds budget and reflects transient diet/metabolic disease rather than slow structural morphology. |
| C075 | 0 / Eliminated | None | Very Low | $50–$200 blood draw / Barred | VH | Eliminated: invasive diagnostic clinical lab testing solely for appearance is prohibited; systemic labs lack regional facial/body trajectory validation. |
| C076 | 0 / Eliminated | Very Low | Very Low | $100–$300 blood draw / Barred | H | Eliminated: invasive diagnostic blood work is prohibited; diagnosed severe deficiencies with visible impact are handled safely via coarse C049. |
| C077 | 0 / Eliminated | None | Very Low | $100–$300 seq kit / Low | H | Eliminated: massive hygiene/diet/ambient volatility and purely correlative disease links with zero causal or out-of-sample appearance lift. |
| C078 | 0 / Eliminated | None | Med | $300–$1k+ surgery / Barred | H | Eliminated: directly violates ban on invasive testing solely for appearance and causes physical scarring. |
| C079 | 0 / Eliminated | None | Low-Med | $5k–$20k lab probe / Very Low | L | Eliminated: commercial cutometers exceed the $500 envelope by >10x and lack proved longitudinal lift over dynamic C006 + cross-polarized C007. |
| C080 | 0 / Eliminated | None | Very Low | $2k–$10k probes / Very Low | L | Eliminated: out-of-budget hardware dominated by acute washing, ambient humidity, and topical moisturizer noise rather than multi-year aging. |
| C081 | 0 / Eliminated | None | Low-Med | $2k–$8k spot meter / Very Low | L | Eliminated: spot colorimetry is over-budget and spatially superseded by <$80 calibrated cross-polarized facial close-ups (C007). |
| C082 | 0 / Eliminated | None | Low-Med | $5k–$30k rig / Very Low | L | Eliminated: clinic fringe projection/silicone replicas (used on dorsal hand in E10) exceed budget and offer only tiny local patch coverage vs. C007. |
| C083 | 0 / Eliminated | None | Low | $30k–$150k imaging / Prohibitive | L | Eliminated: medical-grade subsurface microscopy is two orders of magnitude over budget with tiny field-of-view and zero forecast validation. |
| C084 | 0 / Eliminated | None | Low-Med | $15k+ booth or invalid phone UV / Low | M | Eliminated: VISIA booths bust budget; smartphone lenses filter UV excitation inconsistently and risk unshielded ocular UV exposure vs. safe visible C007. |
| C085 | 0 / Eliminated | None | Low | $5k–$15k AGE Reader / Very Low | H | Eliminated: out-of-budget clinic hardware measuring systemic glycation autofluorescence without regional facial/body trajectory validation. |
| C086 | 0 / Eliminated | None | None | $200–$1k IR cam / Low | M | Eliminated: thermal cameras track transient vasomotor perfusion and room temperature rather than stable morphology or dermal elastosis. |
| C087 | 70 | None | High | $0 (structured habit bins) / High | L | **Prediction Feature (Aging Slope).** Lifetime & ongoing UV/sunscreen habits strongly modulate extrinsic photoaging slope (E10 RCT, E11 twins) conditional on C007 baseline; discounted for recall noise. |
| C088 | 0 / Eliminated | None | Low | $0 / Med | VH | Eliminated: extreme residential-tracking privacy risk paired with severe ecological fallacy (indoor vs. outdoor lifestyle); dominated by individual C087 + C007. |
| C089 | 0 / Eliminated | None | Low-Med | $50–$200 badge + wear burden / Low | L-M | Eliminated: short-window wrist/collar dosimetry suffers seasonal sampling noise and fails to represent multi-year cumulative facial UV better than C087. |
| C090 | 72 | None | High | $0 (pack-year bins) / High | M-H | **Prediction Feature (Aging Slope).** Causal discordant-twin evidence (E11) links smoking to accelerated perioral/midface wrinkling and graying; ongoing smoking informs future slope. |
| C091 | 0 / Eliminated | None | Low | $30–$150 assay / Low | H | Eliminated: 2–4 day cotinine half-life misses cumulative pack-years, confounds NRT/vaping with smoke, and adds invasive cost over C090. |
| C092 | 0 / Eliminated | None | Low | $0 (geo-linked) or $200 sensor / Low | H | Eliminated: cross-sectional spot association (E15) is heavily confounded by SES/UV and requires geo-history (C088/C135 surveillance risk) for negligible incremental lift. |
| C093 | 0 / Eliminated | Very Low | Very Low | $0 (high logging burden) / Low | L-M | Eliminated: notorious dietary recall bias; long-term energetic/protein effects on visible appearance are already captured directly in C023, C026, and C008. |
| C094 | 0 / Eliminated | None | Very Low | $0 / Med | M-H | Eliminated: heavy under-reporting and smoking/SES confounding; structural fat is in C026/C028, redness in C007, and acute puffiness in C106 QC. |
| C095 | 0 / Eliminated | None | Very Low | $0–$300 wearable / Med | M-H | Eliminated: tracks transient day-to-day dark circles/fatigue (capture nuisance C106), not permanent multi-year structural growth or aging. |
| C096 | 0 / Eliminated | Low | Low | $0 / Med | VH | Eliminated: distal, heavily confounded socioeconomic/trauma proxy carrying extreme privacy and stereotyping hazard; model direct visible exposures instead. |
| C097 | 0 / Eliminated | Low | Low-Med | $0–$300 / Low-Med | L-M | Eliminated: self-reported exercise bias is severe and incremental lift over baseline clothed physique (C008) + weight (C026) + waist/hip (C028) is unestablished. |
| C098 | 0 / Eliminated | None | Low | $0 / Med | M | Eliminated: chronic outdoor UV burden is captured cleaner via C087 without occupational profiling, while acute weather effects belong in C011/C106 QC. |
| C099 | 60 | None | Med-High | $0 (coarse categories) / High | M | **Prediction Feature / Scenario.** Tracks baseline-resetting resurfacing (lasers/peels) and chronic retinoid turnover modifying adult photoaging slope alongside C087. |
| C100 | 55 | Low | Med-High | $0 (binary/choice flags) / High | L-M | **QC Nuisance + Conditional Scenario.** Prevents hair dye, wigs, or transplants from masking biological C016 state, while permitting user-selected styling/graying scenarios. |
| C101 | 0 / Eliminated | Very Low | Very Low | $0 / Low | L | Eliminated: existing lateral asymmetry is already observed in C001/C004; weak causal evidence that self-reported sleep/chewing side predicts future divergence. |
| C102 | 0 / Eliminated | Very Low | Very Low | $300–$2k clinic EMG / Very Low | M | Eliminated: clinic hardware outside budget; external masseter prominence and occlusal state are observed via C001/C002 + C043. |
| C103 | 0 / Eliminated | Low | Low-Med | $0 (video) / Med | H | Eliminated: habitual static sagittal posture is already captured in relaxed C008 side photos; gait/ROM video adds biometric risk without proved appearance lift. |
| C104 | 0 / Eliminated | None | Very Low | $150–$400 smartwatch / Med | H | Eliminated: systemic cardiorespiratory fitness proxies lack validated site-specific lift for facial or clothed-body appearance beyond C008 + C026 + C028. |
| C105 | 0 / Eliminated | None | Low | Clinic exam / Low | VH | Eliminated: ophthalmic diagnosis is out of scope, visible lids are in C001/C007, and rare prostaglandin fat atrophy fits under coarse C061 if declared. |
| C106 | 65 | None | QC-Only | $0 (pre-capture checklist) / High | L | **Measurement / QC Gate.** Flags acute morning edema, high-salt meals, or sunburn so transient swelling/erythema is not extrapolated as chronic volume/aging. |
| C107 | 0 / Eliminated | Low | Low | Legal/API prohibitive | VH | Eliminated: wholesale EHR/claims linkage violates data minimization and no-diagnosis bounds; visible medical regime changes are safely captured via coarse C046/C049/C061. |
| C108 | 62 | None | Eval/Label-Only | $0 at inference (cohort labels) / High | L | **Dev Supervision & Eval-Only.** Photonumeric/Glogau grades in consented adult cohorts (C116) supervise & benchmark skin aging (E09, E10); never test inputs and must be skin-tone audited. |
| C109 | 68 | Low | Eval-Only | Panel study cost (eval only) / Med | L | **Eval-Only Endpoint.** Human-rated perceived age assesses perceptual plausibility of adult projections (E11, E12, E19); strictly forbidden as input feature. |
| C110 | 0 / Eliminated | None | None | $0 / High | M-H | Eliminated: same-pixel derivative of C001 (zero conditional lift), embeds demographic training biases, and causes circular evaluation leakage (E17, E20). |
| C111 | 92 | High | High | Cohort DUA / High (Dev only) | H | **Dev Corpus Only.** Consented longitudinal 3D facial scans (E01, E02) provide true within-person multi-year 3D geometry targets; never a test-time personal input. |
| C112 | 78 | High | Med | $0–low (legacy archives) / Med (Dev only) | M-H | **Dev Corpus / Prior Only.** Legacy serial cephalograms (AAOF E18; E03–E05, E20) supply internal skeletal trajectories impossible to re-radiograph today; requires APC & ortho debiasing. |
| C113 | 66 | Med-High | Med | $0–low (public datasets) / High (Dev only) | L-M | **Dev Static Prior / Calibration Only.** Cross-sectional 3D body/head anthropometry (E13) regularizes static shape covariance and C004/C008 metric checks; barred from dynamic delta training. |
| C114 | 0 / Eliminated | Low | Low | $0 / Barred | VH | Eliminated: directly violates anti-scraping and consent rules, while celebrity/social archives suffer massive selection, makeup, surgery, and filter bias (E17). |
| C115 | 0 / Eliminated | None | None | $0 / High | L | Eliminated: synthetic age-progression pseudo-labels distill circular teacher hallucinations rather than human biology (camera/pose augmentation renders strictly from real C111 meshes). |
| C116 | 90 | Low | High | Cohort DUA / High (Dev only) | H | **Dev Corpus Only.** Consented adult longitudinal skin/face/body cohorts (E09, E13) establish genuine within-person aging slopes and dropout controls; never a test-time input. |
| C117 | 0 / Eliminated | None | Very Low | $0 (video) / Med | H | Eliminated: speech/blink dynamics add behavioral biometric risk and expression noise without improving structural prediction over C006. |
| C118 | 0 / Eliminated | None | None | $0–$50 / Low | VH | Eliminated: immutable forensic identity templates have zero relevance to growth/aging dynamics and maximal surveillance risk. |
| C119 | 0 / Eliminated | None | Very Low | $300–$2k clinical imaging / Barred | VH | Eliminated: expensive/clinical systemic organ aging proxies lack spatial relevance to visible facial or clothed-body appearance. |
| C120 | 0 / Eliminated | None | Low | $0–$200 / Low-Med | L-M | Eliminated: phone pitch/roll at capture belongs in C010/C011 calibration; continuous wearable posture sensors add burden without validated forecast lift. |
| C121 | 0 / Eliminated | None | Low-Med | $50–$300 clinic/clipping / Low | L-M | Eliminated: phototrichogram/hair-pull is semi-invasive or clinic-bound and restricted to micro-spots; dominated by $0 global scalp views (C016) + C100. |
| C122 | 0 / Eliminated | Very Low | None | $100–$300 destructive lab / Low | M | Eliminated: retrospective trace-element/enamel assays suffer lab contamination and provide zero incremental trajectory lift given C001 + C023. |
| C123 | 58 | None | Med-High | $0 (reactivity scale + C007) / High | L-M | **Prediction Feature (Effect Modifier).** Directly quantifies UV susceptibility (Fitzpatrick burn/tan response) interacting with C087 without using racial proxies (C070); fairness-audited. |
| C124 | 0 / Eliminated | Low | Low-Med | $0 / Med | M-H | Eliminated: noisy subjective logs overlap C007/C016/C061, lack validated multi-year appearance lift, and invite clinical dermatologic diagnosis creep. |
| C125 | 0 / Eliminated | Low-Med | Low | $100–$400 operator calipers / Low | H | Eliminated: requires in-person anthropometrist, introduces tissue-compression error, and is replaced at $0 by calibrated C002 + C004 + C010. |
| C126 | 0 / Eliminated | None | None | $0 / High | H | Eliminated: derived deterministically from C001/C008 pixels; zero conditional incremental information and propagates upstream model error. |
| C127 | 0 / Eliminated | Very Low | Very Low | Clinical NLP / Low | VH | Eliminated: severe indication confounding, incidental pathology leakage violating no-diagnosis rules, and zero validated healthy trajectory lift. |
| C128 | 0 / Eliminated | None | None | $50–$300 NIR/rPPG / Low | VH | Eliminated: measures transient cardiac pulse/perfusion rather than multi-year structural change while adding vascular biometric exposure. |
| C129 | 0 / Eliminated | None | None | $0 / Low | M-H | Eliminated: projecting future clothing/grooming by occupation or culture encodes socioeconomic/demographic stereotypes; biological hair choices stay neutral in C100. |
| C130 | 74 | High | Low | $0 (WHO/CDC/cohort tables) / High | L | **Dev Prior / Normalization.** Cohort-calibrated pediatric height/weight/BMI growth standards convert C023/C026 into z-scores and percentile trajectories (E06). |
| C131 | 0 / Eliminated | None (Leakage) | None (Leakage) | Impossible prospectively | VH | Eliminated: direct **future-information oracle leakage** unknowable at $t_0$; counterfactual user choices belong strictly in C047/C048 Scenarios. |
| C132 | 0 / Eliminated | Very Low | Very Low | $200–$3k clinic probes / Low | L | Eliminated: acute washing/weather fluctuations dominate sebum/pH/conductance, over-budget for validated probes, zero multi-year lift. |
| C133 | 0 / Eliminated | None | Very Low | $0–$100 / Low | VH | Eliminated: ocular/arcus changes invite forbidden medical diagnosis, face extreme specular/WB noise, create iris-biometric risk, and add negligible facial lift. |
| C134 | 0 / Eliminated | Low | None | EHR code / Low | VH | Eliminated: diagnostic ICD codes leak sensitive genetic/medical PHI without quantitative 3D geometry; visible anatomy belongs in C001/C004/C043/C046. |
| C135 | 0 / Eliminated | None | None | $0 / Barred | VH | Eliminated: severe GDPR/BIPA surveillance and re-identification risk; strip GPS coordinates, device serials, and persistent account IDs immediately after extracting C010/C011 optics. |
| C136 | 0 / Eliminated | None | None | $0 / High | L-M | Eliminated: unmechanistic pseudoscience and spurious correlations with zero reproducible biological basis or out-of-sample lift. |

---

### Concrete Scientific & Leakage Failures and Falsifiable Fixes

1. **Same-Pixel Information Illusion & Circular Evaluation (`C012`, `C013`, `C014`, `C015`, `C017`, `C110`, `C126`)**
   - **Failure:** Sol's raw catalog treats features extracted deterministically or via pretrained models from `C001`/`C004`/`C007`/`C008` as independent predictors. By the Data Processing Inequality, $I(Y_{t+\Delta}; g(X) \mid X, A_0) = 0$: these features add zero new physical information while importing upstream demographic/lighting biases (E17, E20) and creating circular validation if `C110` (apparent-age regressor) both informs and evaluates outputs.
   - **Falsifiable Fix:** Enforce a **strict conditional ablation gate**: reject any pixel-derived representation $g(X)$ from the input schema unless adding $g(X)$ to an end-to-end calibrated multi-view baseline (`C001+C002+C004+C007+C008+C010+C020`) produces a statistically significant out-of-sample reduction in longitudinal 3D/skin error ($95\%$ paired subject-bootstrap CI excluding zero) on held-out sites without increasing subgroup disparity. Keep `C108`/`C109` strictly as held-out evaluation targets.

2. **Future-Oracle, Post-$t_0$ Contamination, and Bundled Change-Point Leakage (`C131`, `C048`, `C003`, `E08`)**
   - **Failure:** `C131` injects unknowable future events prospectively; `C048` dangerously bundles *past* observed weight change ($t \le t_0$) with *planned future* weight trajectories ($t > t_0$); and `E08` notes repeat adult CT scans capture longitudinal remodeling *outcomes*, not baseline covariates. Worse, failing to isolate past surgery/ortho/drug jumps (`C046`, `C059`, `C061`) causes models fed `C003`/`C026` to extrapolate an acute intervention step as a permanent biological velocity.
   - **Falsifiable Fix:** Implement a **compile-time temporal causal barrier** asserting $\max(t_{\text{obs}}) \le t_0 < t_{\text{target}}$ across all passive features; split `C048` so $\le t_0$ mass lives exclusively in `C026` and future interventions (`C047`, `C048-future`) are evaluated strictly under explicit counterfactual `do(scenario)` tests separated from passive forecast error. Test falsifiability by comparing velocity extrapolation error with vs. without `C046` jump-masking on longitudinal holdouts containing historical orthodontic/cosmetic procedures.

3. **Missingness-Not-At-Random (MNAR) Clinical Indication Leakage (`C034`, `C037`, `C039`, `C043`, `C049`, `C061`, `C112`)**
   - **Failure:** Clinical hand-wrist X-rays (`C034`), serial cephalograms (`C037`, `C112`), and dental/medication records exist disproportionately for individuals with growth disorders, malocclusion, or chronic conditions. Feeding an unrestricted model both clinical covariates and a missingness mask lets it infer clinical status from *test availability* rather than anatomy—causing calibration collapse on healthy phone users.
   - **Falsifiable Fix:** Ban missingness-indicator features on all clinical inputs. Restrict `C034`/`C037` to a **mechanistically gated offset path** (using published bone-age/ceph growth priors rather than joint missingness weights), debias legacy orthodontic corpora (`C112`) against population growth norms (`C130`), and require passing an **invariance stress test** where masking clinical inputs in the clinical subset recovers community-tier baseline calibration without biased shifts.

4. **Cross-Sectional Age-Period-Cohort (APC) Confounding & Static-Genetic Fallacy (`C113`, `C114`, `C066`–`C069`, `E14`, `E20`)**
   - **Failure:** Cross-sectional 3D surveys (`C113`), age regressions (`E20`), and static GWAS morphology traits (`E14`, 946 traits) capture *between-cohort* differences (secular nutrition, historical smoking/UV, current static shape already visible in `C001`)—not within-person longitudinal change $\Delta y_{i, t_0 \to t_1}$. Training velocity modules on cross-sectional data hallucinates secular height/BMI cohort trends as individual aging.
   - **Falsifiable Fix:** Prohibit `C113` from supervising any longitudinal delta head ($\Delta y / \Delta t$); confine `C113` to static shape priors and metric validation. Supervise and test all trajectory models exclusively on true longitudinal cohorts (`C111`, `C112`, `C116`) benchmarked against a **zero-personal-velocity APC baseline** (`C001+C020+C021`).

5. **Uncalibrated Projection, Lighting, and Synthetic Teacher Circularity (`C003`, `C004` vs. `C005`, `C019`, `C115`)**
   - **Failure:** Smartphone selfies taken at different focal lengths distort nasal/mandibular ratios, ambient shadows mimic nasolabial aging, and training on synthetic age-progression pairs (`C115`) or filtered selfies (`C019`) teaches the generator's assumptions rather than biological trajectories. Furthermore, `E07` proves *concurrent* static smartphone-vs-stereophotogrammetry agreement, not longitudinal millimeter forecast lift.
   - **Falsifiable Fix:** Require metric distance/intrinsics normalization (`C010`) and editing/photometric QC gating (`C011`) prior to feature ingestion; audit geometric/color invariance under $\pm 30\%$ synthetic camera-distance and color-temperature perturbations on `C111` ground-truth meshes, rejecting any model whose predicted 10-year displacement shifts $>0.5\text{ mm}$ under capture nuisance.

---

### Literature Benchmarks, Endpoint Matching & Ablation / Coverage Plan

**Strict Endpoint Boundaries on Supplied Literature (No Extrapolated Product Claims):**
- **Pediatric 3D Surface (`E01`, `E02`):** Koudelová et al. (`E01`) reported **1.70–2.00 mm** mean observed-vs-predicted surface error at tested pediatric ages, and `E02` (**180 scans / 45 Czech children, ages 12–15**) showed marked sex- and region-specific variation. **Limitation:** These are narrow, ethnically homogeneous, short-horizon mean surface distances—not general global accuracy ceilings and not reflective of worst-case jaw/chin errors during peak growth velocity.
- **2D Cephalometric Growth (`E04`, `E05`):** `E04` (**N=303** childhood PLS) and `E05` (Bayesian childhood serial cephalograms to adult **2D soft-tissue dimensions**, **5-fold CV**) establish outcome-specific error reductions for *midsagittal 2D orthodontic landmarks*. **Limitation:** Does not generalize to 3D whole-face texture, non-orthodontic community populations, or adult aging.
- **Adult Skin & Prevention (`E09`, `E10`):** Hillebrand et al. (`E09`, **122 women, 8 years**) validates dynamic-to-static expression-line tracking (`C006`), while the Akita **11-year** cohort supports longitudinal female skin tracking (`C116`). Hughes et al. (`E10`) observed **~24% relative odds reduction** in skin microtopography worsening under randomized sunscreen use on the **dorsal hand**. **Limitation:** A dorsal-hand RCT relative odds ratio does not quantify individual multi-decade facial prediction error from retrospective self-reported SPF (`C087`).
- **Weight Loss, Body & Systemic Proxies (`E12`, `E14`, `E17`, `E19`, `E20`):** `E12` (**N=65** massive weight loss) evaluates *human-perceived age* shifts in a surgical extreme—not continuous geometry under moderate weight changes. `E14` (**946** static GWAS geometry traits; *MC1R* perceived age) and `E19` (Dunedin systemic pace vs. current perceived age) evaluate static/systemic endpoints with zero demonstrated conditional forecast lift over baseline RGB. `E17` and `E20` confirm that face recognition drift or cross-sectional age estimation are distinct from forward trajectory forecasting.

**Proposed Ablation & Conformal Coverage Protocol (No False Accuracy Ceiling):**
1. **Disjoint Longitudinal Evaluation:** Split strictly by **subject ID** and **external cohort/site** across separate **G** (pre-PHV, peri-PHV, post-PHV over $\Delta t \in \{2, 5, 10\}\text{ yr}$) and **A** (early, mid, late adult over $\Delta t \in \{5, 10, 15\}\text{ yr}$) tracks, keeping cross-sectional `C113` out of delta testing.
2. **Hierarchical Conditional-Lift Ablation Ladder:**
   - **T0 (Baseline):** `C001` + `C020` + `C010`/`C011` + `C021`/`C130` APC priors.
   - **T1 ($0 Multi-View & Body):** + `C002` + `C008` + `C024` + `C026` + `C028`.
   - **T2 ($0–$10 History, Tempo & Exposures):** + `C003` + `C023` + `C063` + `C087`/`C090`/`C123` + `C046`/`C049`/`C059`/`C061`/`C099`/`C100`/`C106`.
   - **T3 (<$100 Capture Hardware Extensions):** + `C004` (phone depth) + `C007` (cross-polarized close-up) + `C006` (expression) + `C016` (scalp/hair views).
   - **T4 (Gated Sub-cohort & Scenarios):** + `C034`/`C037`/`C043`/`C050`/`C058` (audited with clinical-input masking) and isolated scenario verification (`C047`, `C048`).
3. **Matching-Endpoint Metrics & Coverage Calibration:** Reject single universal accuracy ceilings; evaluate regional 3D surface RMSE and **90th-percentile tail error (mm)** on `C111`, regional photonumeric/skin endpoints (`C108` on `C116`), clothed body contour/girth error (`C008`/`C028`), and out-of-sample human perceived-age calibration (`C109`). Report **conformal prediction intervals calibrated to 80% and 95% marginal and subgroup coverage** stratified by horizon $\Delta t$, pubertal/menopausal phase, skin phototype (`C123`), and QA score (`C011`).

---

### Compact Survivor List (`ID=integer`)
- **Baseline Anchors:** `C001=100`, `C020=100`
- **Measurement / QC:** `C010=92`, `C011=86`, `C106=65`
- **Prediction Features (Visual & Surface):** `C002=88`, `C003=84`, `C008=82`, `C007=78`, `C004=74`, `C006=68`, `C016=64`
- **Prediction Features (Anthropometry, Growth & Exposures):** `C023=90`, `C046=80`, `C024=78`, `C026=76`, `C090=72`, `C087=70`, `C028=66`, `C063=66`, `C049=62`, `C050=62`, `C099=60`, `C059=58`, `C123=58`, `C043=55`, `C100=55`, `C058=54`, `C061=52`, `C034=42`, `C037=38`
- **Conditional Scenarios Only:** `C047=64`, `C048=58`
- **Developmental Corpora & Priors Only:** `C111=92`, `C116=90`, `C112=78`, `C021=75`, `C130=74`, `C113=66`
- **Eval / Label-Only:** `C109=68`, `C108=62`
*(41 survivors; 95 cut as `0 / Eliminated`.)*

---

### Open Issues for Sol to Challenge in Round 2
1. **Clothed Body Longitudinal Data Gap:** `C116` and `E13` rarely capture standardized fitted-clothing body images (`C008`) across multi-year longitudinal follow-ups. Without longitudinal 3D body scans (`C009` cut), how will clothed adult body aging be supervised without leaking cross-sectional `C113` cohort effects?
2. **`C004` Depth Mesh vs. Calibrated Multi-View `C002` Lift:** `E07` proves only static concurrent agreement. Should `C004` remain at `74` given hardware fragmentation and VH 3D-template BIPA liability if calibrated `C002+C010` photogrammetry captures most sagittal contour?
3. **Retention vs. Full Cut of `C034` / `C037`:** Does gating existing clinical radiographs (`C034`, `C037`) justify operational complexity for <5% of users, or should both be cut outright to eradicate MNAR clinical indication risk?
4. **Uncalibrated Counterfactual Scenarios (`C047`, `C048`, `C059`):** Absent randomized longitudinal outcome trials for cosmetic procedures, voluntary weight shifts, or GAHT, how do we prevent conditional scenario outputs from becoming uncalibrated artistic edits?
5. **Home Capture Compliance & Archive Drift (`C003`, `C007`, `C016`):** Requiring a clip-on polarizer + color card (`C007`), unstyled top-down scalp views (`C016`), and unretouched historical archives (`C003`) risks high user dropout or noisy QC failure; where should the minimum viable home capture floor be drawn?
~~~

### Round 2 · Sol prompt

~~~text
Do not use tools. Do not read or write files, browse, invoke functions, or edit the workspace. All evidence for this final round is in this prompt, including the full Round 1 response. You are Gemini 4 Hydrogen XHigh. This is Round 2, the final round of a strictly two-round dialogue with Sol. Settle scientific disagreements explicitly and issue one locked score or zero for every ID. Recheck every Round 1 elimination and retain its specific explanation if it still holds. Do not overclaim efficacy for the stack.

Sol's final scientific challenges and proposed decisions

1. C001 and C020 remain 100 as indispensable anchors. Distinguish C010/C011 from biological predictors. No promise to invert perspective without measured optics/scale and no promise to detect historical editing. C002 adds projections and occlusion evidence, not automatic calibrated metric depth. C004 receives measurement reliability by region and never sums independent precision with C002 when observations share error or a fusion pipeline; require drop-group proof beyond RGB/multiview. C003 is the first practical direct temporal source, while only genuine comparable sessions supply a slope. One neutral RGB anchor has meaningful role despite longitudinal age forecasts being unvalidated.
2. Re-score C006 and C007 downward. Hillebrand is evidence for expression-associated facial wrinkles in a restricted sample, not a generic future appearance forecast. C007 colored/polarized RGB reduces glare but does not reconstruct histology or guarantee marginal lift over good C001. Match exposure and geometry and score only incremental phenotype reliability. C016 requires nonduplicate hairline/vertex view, randomized/resampled nuisance controls for grooming and protections against sharp clinical inference. C106 should use current visible/capture artifact flags or retake, without recording diet, sleep, sodium, or diagnosing edema.
3. C023 is strongly useful for stature and maturational timing via SITAR, with facial bone or visible face transfer conditional and unvalidated. C024 is an absolute stature anchor only as fallback when C023 does not include it. C026 and C028 are stronger for body contours than individualized facial growth. E01 found no significant variation in its model's errors with BMI percentile change, and E12 selected massive weight loss and rated apparent age; E12 supplies no general facial weight coefficient. C063 should be a stature-only soft prior from coarse voluntarily reported parent stature, only if validated when informative serial heights are sparse. Do not collect relative identities/images for it. C130 is a matched cohort body prior/normalizer, with C021 limited to endpoint-specific temporal priors and no identifiable unconstrained joint age/period/cohort effects.
4. R1 underweighted the direct historical cephalogram evidence from Pandey 2026 (E05): 96 from four legacy archives, fivefold internal validation using history through 14 to predict withheld adult observations >20, eight cephalometric soft-tissue dimensions, MAE 0.73–2.85 mm, reported 95% interval coverage 94.1%–99.0%, residual SD reductions 3%–42% depending on dimension. Raise C037 modestly as approved research stratification for the same endpoints, never intake or an extrapolation to texture. Limit C034 to documented clinically obtained summaries in an already-authorized maturity research stratum only, with scoring driven by conditional utility beyond stature. Do not use clinical availability as a predictor. Keep C039/C040 cut in applied intake and note repeated CT research can inform anatomy only. C043 stays a limited existing summary research/coarse local support feature; use no diagnostic documents in general intake. C112 remains authorized dev-only. Widen intervals for indication bias, require external validation, avoid false debiasing guarantees.
5. Challenge C046–C061. C046 is a past structural regimen break; score below core capture, require date interval and magnitude unknown. C047/C048 score as labeled future event/weight scenarios with outcome-specific effect support, never inferred futures or global validation improvements. Do not count past weight history in C048 (belongs in C026). C049 broad illness/trauma collection, C059 hormonal medication intake and C061 prescription drug categories should be cut. Any visible timeline break can be declared in a narrowly scoped C046 protocol and otherwise dealt with as unsupported; avoid deriving diagnoses and remove redundant drug labels that are confounded by indication. Cut C050: serial stature if available, pubertal event collection sensitive for minors and specific incremental facial transfer unproved. Keep C058 as a very low score, optional adult-only research stratification motivated by transition/heterogeneity, with no clinical/no-treatment implication or production covariate. Keep C099 only as a low-priority adult research skin change-point or explicitly labeled supported scenario. Do not ingest broad product or regimen histories. Keep C100 as lighting/appearance nuisance or explicit cosmetic choice, and differentiate direct dye/wig choices from medical outcomes.
6. E10 is a 4.5-year randomized trial of sunscreen with dorsal-hand microtopography and relative odds 0.76 [0.59,0.98]. It does not yield a facial pixel or photodamage rate. E11 smoking twin comparisons are observational; quit/restart, intensity, selection, coexposures and baseline skin are confounders. Downgrade C087/C090 to optional adult skin-only research variables, static self-report as noisy history, future exposure latent. Recheck C123 and cut because subjective burning/tanning scales are imperfect, exposure distributions overlap, conditional marginal lift beyond observed phenotype and the optional exposure feature is unknown, and protected proxy risk increases. No race or geographic imputation.
7. C108 should train/evaluate separate ordinal signs with calibrated rater error and subgroup checks, not a universal clinical severity or physiological-age input. C109 survives evaluation-only, compare a blinded human panel's ratings of forecasts and true held-out photos, separate chronological age plausibility and actual age-appearance change. C111 and C116 are genuine label corpora, across development and adult regimes, C113 restricted to static covariance/calibration only, C112 limited historical clinical labels, C130 body reference. Cross-sectional labels, cohort convenience studies and generated outcomes cannot substitute for matched longitudinal external validation. Reconsider C005/C009 as possible validation-only optical references within a separately authorized existing dataset, not as inputs or guaranteed project spend. If keeping them at zero, specify that the same professional instruments can measure outcomes in C111/C116 without counting as independent deployment tests. Keep C014 cut as a conditioning signal and address independent blinded identity evaluation separately.
8. Supplement the accuracy evidence with Matthews et al. https://pubmed.ncbi.nlm.nih.gov/29567544/ (about 85% of tested facial surface and 75% of head within 3 mm, not a percent of people); the Koudelová E01 fits group trajectories and tests on its study series, 1.70–2.00 mm registered mean surface distance for 7→12 and 12→17; Shaweesh et al. https://hrcak.srce.hr/file/326651 Table 1 (125 pairs, 30 internally tested, ~10.5 years, adult Japanese male midsagittal profile, mean Fourier coefficient SSE 5.206 persistence versus 3.788 model, improvement in 17/30, no whole-face metric); Imaizumi et al. https://pubmed.ncbi.nlm.nih.gov/25381651/ (171 paired adult Japanese men at ~10 years, outcome-specific population change); Formby et al. https://doi.org/10.1016/S0889-5406(94)70007-9 (adult changes after age 25 in a selected cohort). No transfer of face geometry units into adult portrait, body, identity, or apparent age fitness. State precision targets versus validated capability. State minimal conditional MSE E[Var(Y|F)] and best delta-accuracy E[sup_a P(|Y−a| ≤ delta | F)], both unknown for the proposed stack. Registration format, participant and cohort separation, sensor covariance, change and subgroup calibration all matter.
9. Sol's mathematical proposal: x(a) has external geometry, texture, hair and clothed body blocks, optional clinical skeletal research block. y_js = h_j(x_a,q_s) + L_j u_s + e_js, with perspective or regional observation map, measured QC q_s, session random effect u_s, and repeat-calibrated joint residuals. Same pixels are one likelihood. Student-t residuals and domain uncertainty on historical photos. x_r(a+h) = x_r(a) + f_r(a+h,m) − f_r(a,m) + H_r(h)u_ir + time integral of B_r(s)(z_i(s)−z_ref(s)) + supported event responses + η_r(h). Fit separate linked shape/skin/hair/body functions, with smooth maturity blending for growth and aging, random slopes shrunk with GLS uncertainty and a SITAR stature posterior for maturity. Priors/event coefficients learned on matched training only. Future scenarios conditional on explicit user paths, marginalize paths or abstain in natural forecasts. No future target values as features. Use no-change and anchored age-only plus low-cost baseline, nested person/family/site and time separation, clustered CIs on same held-out participants, preregistered tolerance and practical lift, subgroup and horizon-conditional coverage and reporting of abstentions. Critique and amend where required.
10. Budget is the entire $0–$500 existing-device capture pilot; no recruitment, professional clinical purchase, dataset development guarantee, or newly ordered ionizing scans. Cost of a research DUA is unknown independently of train/test existence. Moderate/high/very high sensitivity depending on linked records, face/body media and minors. Use consent appropriate to each purpose, strict scope, and no device serial/location. Unknown conditional value needs an explicit ablation gate and an appropriately modest score.

Sol's proposed final scores. Each exact suggested value is Sol’s sign-off if the roles above are upheld. For a nonzero entry a change of up to 4 points is also acceptable to Sol when you provide a concrete scientific or feasibility reason consistent with the scope. Otherwise flag an unresolved decision explicitly. For zero entries your confirmation signs off on the cited cut criterion; if you identify a real scientific mistake, state the correction rather than signing off falsely.

C001=100, C002=86, C003=88, C004=69, C006=51, C007=57, C008=80, C010=90, C011=90, C016=55, C020=100, C021=72, C023=84, C024=61, C026=69, C028=55, C034=25, C037=48, C043=37, C046=68, C047=43, C048=47, C058=18, C063=40, C087=43, C090=36, C099=24, C100=36, C106=50, C108=59, C109=56, C111=94, C112=70, C113=51, C116=93, C130=68
All other IDs are proposed at zero.

Output requirements
- Start with a clear verdict about whether you accept the common ranking. Return a compact Markdown table with exactly one row per C001–C136, ascending IDs, columns ID | exact final score integer or `0 / Eliminated` | precise final role/reason. For every positive score, distinguish role and endpoints. For every zero, reaffirm the exact specific scientific reason (a few words to one sentence is fine). Keep rows short. Do not generate markdown links except where necessary. No missing or duplicate IDs, alternatives or score ranges.
- After the table, explain your major agreements and score changes, any unresolved scientific dispute, additions to fusion/validation and what numeric range can and cannot be defended. Use the terms "consensus judgment" and "conditional on external validation" as applicable. Scores are ranks, not effect sizes.
- The full Round 1 response follows verbatim. The original catalog follows after the audit so every ID can be checked against its full scope. For practical optical body labels, seek an authorized paired body cohort with standardized fitted clothing and repeat anthropometry, then abstain from body trajectory claims until it exists. Avoid migration of static priors to outcome-label supervision. Minimum home face capture is C001/C020 with C011, with additional inexpensive views encouraged where available; optional archives, dedicated hair views and polarizers are never required. Calibrate empirical interval coverage by horizon and authorized subgroups. Ordinary conformal intervals are marginal under exchangeability and do not guarantee conditional or external site coverage. Maintain the strictly two review rounds.


ROUND 1 HYDROGEN RESPONSE

## Round 1 Biometric & Statistical Audit

### Evaluation Protocol & Scoring Semantics
- **Prioritization Scores, Not Empirical Weights:** Integer scores (`0–100`) are **ruthless prioritization judgments** reflecting expected *conditional incremental out-of-sample lift* above the conditioning baseline (`C001` dated neutral RGB + `C020` age/horizon), causal identifiability, non-redundancy, privacy/regulatory compliance (GDPR/BIPA, E18), and operational fit. They are **not** percentages, explained variance ($R^2$), or trained model weights. **No actual model has been trained.**
- **Role Taxonomy (Strict Separation):** Survivors are partitioned into non-overlapping system roles so measurement artifacts, training corpora, and future scenarios cannot masquerade as passive test-time predictors:
  1. **Baseline Anchor:** Defines the $t_0$ conditioning state and temporal coordinate (`C001`, `C020`).
  2. **Measurement / QC:** Metric scale, optical calibration, and transient-nuisance gating (`C010`, `C011`, `C106`).
  3. **Prediction Feature:** Causal/associative test-time covariate strictly bounded to $t \le t_0$ with plausible non-redundant incremental lift (split into **G** = adolescent/young-adult skeletal & soft-tissue growth vs. **A** = adult shape, skin, hair, & clothed body aging).
  4. **Conditional Scenario:** Hypothetical user-specified counterfactual (`do(intervention)`) isolated from passive forecast scoring (`C047`, split `C048`, optional regime `C059`/`C099`/`C100`).
  5. **Dev Corpus / Prior:** Longitudinal or population reference data used strictly during development/regularization—never as a test-time personal input (`C021`, `C111`, `C112`, `C113`, `C116`, `C130`).
  6. **Eval / Label-Only:** External endpoints for validation or cohort supervision—never model inputs (`C108`, `C109`).
- **Envelope & Guardrails:** Cost bands are **planning assumptions** (not vendor quotes) scoped to a **$0–$500 incremental capture/system hardware envelope** atop an existing phone/computer or bounded local pilot—**not** $500 per test and **not** claiming longitudinal cohort acquisition fits inside $500. Any input violating non-ionizing/non-invasive appearance capture, anti-scraping/consent rules, no-diagnosis boundaries, or same-pixel independence (`I(Y; f(X) \mid X) = 0`) is cut (`0 / Eliminated`).

---

### Full Catalog Audit (C001–C136)

| ID | Utility (0–100) | G (Growth) | A (Aging) | Cost per Input / Feasibility | Privacy | Concrete Reason & Distinct Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| C001 | 100 | High (Anchor) | High (Anchor) | $0 (existing phone) / High | H | **Baseline Anchor.** Mandatory $t_0$ frontal appearance state; all other inputs are audited for incremental lift conditional on C001 + C020. |
| C002 | 88 | High | High | $0 (guided phone capture) / High | H | **Prediction Feature.** Resolves 2D occlusion of jaw projection, chin, nose, neck laxity, and temple hollowing critical for sagittal growth (E03–E05) and profile aging (E20). |
| C003 | 84 | High | Med-High | $0 (user archive) / Med | H | **Prediction Feature.** Only zero-hardware source of individual trajectory velocity ($dx/dt$ for $t \le t_0$); valuable if strictly dated, unedited, and C011-normalized. |
| C004 | 74 | High | Med-High | $0–$50 (existing TrueDepth/LiDAR + scale) / Med | VH | **Prediction Feature (HW-Gated).** Adds metric 3D midface/jaw curvature beyond 2D multi-view (E07 concurrent agreement), discounted because longitudinal forecast lift over C002+C010 is unproved. |
| C005 | 0 / Eliminated | Med | Med | $15k–$80k rig / Very Low | VH | Eliminated: studio photogrammetry busts the $0–$500 envelope by >30x; covered in dev by C111 and at test time by C002+C004 (E07 shows static, not forecast, parity). |
| C006 | 68 | Low | Med-High | $0 (guided phone burst/clip) / High | H | **Prediction Feature.** Separates dynamic muscular folding from permanent elastosis to locate incipient static creases (E09 8-yr tracking); minimal skeletal growth lift. |
| C007 | 78 | Low | High | $15–$80 (clip-on polarizer + macro + card) / Med-High | M | **Prediction Feature.** Strips specular glare to reveal subsurface melanin, telangiectasia, and fine texture precursors invisible in C001 within <$100 incremental kit. |
| C008 | 82 | Med-High | High | $0 (phone timer, fitted clothes) / Med-High | H | **Prediction Feature (Body Baseline).** Required visible counterpart to facial C001; captures clothed trunk/limb ratios, sagittal posture, and body contour across growth and aging (E13). |
| C009 | 0 / Eliminated | Low-Med | Med | $3k–$30k scanner / Very Low | VH | Eliminated: commercial 3D body booths exceed budget; consumer mesh reconstruction has severe clothing noise vs. C008 + C024 + C028 at ~$10. |
| C010 | 92 | High | Med-High | $0–$5 (EXIF optics + print fiducial) / High | L | **Measurement / Calibration.** Inverts perspective lens distortion and anchors absolute millimeters needed for real growth/sag comparisons (E01–E05, E07). |
| C011 | 86 | Med-High | High | $0 (automated CV/EXIF QA) / High | L | **Measurement / QC Gate.** Flags illumination shifts, blur, focal drift, and beauty filters (C019) so historical C003 domain shift is never mistaken for biological change. |
| C012 | 0 / Eliminated | None | None | $0 / High | H | Eliminated: deterministic function of C001/C002 pixels; zero conditional lift ($I(Y; f(X) \mid X)=0$) and violates same-pixel independence. |
| C013 | 0 / Eliminated | None | None | $0 / Med | VH | Eliminated: deterministic compression of C004/C005 geometry; zero additional signal over raw calibrated mesh + C010. |
| C014 | 0 / Eliminated | None | None | $0 / High | VH | Eliminated: derived from C001 with zero added information, injects age-invariance bias fighting real change (E17), and creates persistent BIPA template liability (E18). |
| C015 | 0 / Eliminated | None | None | $0 / High | M-H | Eliminated: derived directly from C001/C007 pixels; adds zero conditional information while propagating upstream rater noise (target labels belong in C108/C116). |
| C016 | 64 | Low-Med | High | $0 (dedicated hair-back/vertex views) / Med-High | M-H | **Prediction Feature (Non-Frontal Capture).** Survives solely as standardized hairline-pulled-back + top/vertex scalp shots exposing thinning/graying occluded in C001. |
| C017 | 0 / Eliminated | None | None | $0 / High | H | Eliminated: directly visible in C001/C002/C007 pixels; redundant extraction yields zero lift while elevating re-identification risk. |
| C018 | 0 / Eliminated | Low | Low | $0 / Low-Med | H | Eliminated: neutral C001 hides teeth, casual photos miss posterior support and suffer smile confounding; use C043/C046 instead. |
| C019 | 0 / Eliminated | None | None | $0 / Low | H | Eliminated: retouching/filters corrupt ground-truth morphology and texture, causing catastrophic baseline drift (must be rejected via C011). |
| C020 | 100 | High (Anchor) | High (Anchor) | $0 (dates) / High | M | **Baseline Anchor.** Primary temporal alignment coordinate ($\Delta t = a_{\text{target}} - a_0$) and observation spacing; required to identify any velocity or horizon. |
| C021 | 75 | High | High | $0 (public epidemiological curves) / High | L | **Dev Prior.** Hierarchical age/sex mean trajectories and cohort-period regularizers separating biological change from secular nutrition/exposure trends. |
| C022 | 0 / Eliminated | Low (Confounded) | Very Low | $0 / Med | VH | Eliminated: within-group pubertal timing spread swamps between-group shifts once C023/C050/C063 are observed; sensitive ancestry/demographic tags restricted to fairness eval only. |
| C023 | 90 | High | Med | $0–$10 (home stadiometer/pediatric log) / High | L-M | **Prediction Feature.** Gold-standard non-invasive pubertal tempo & peak-velocity tracker via SITAR (E06) driving jaw/vertical growth; tracks adult spine shrinkage (E13). |
| C024 | 78 | Med-High | Med | $0–$5 (tape measure) / High | L | **Prediction Feature (Body Anchor).** Supplies metric scale for clothed body C008 and baseline stature when serial C023 history is absent. |
| C025 | 0 / Eliminated | Low-Med | Low | $0–$15 / Low-Med | L-M | Eliminated: self-measured sitting height/limb lengths have high error and replicate proportions already visible in calibrated C008 + C023 + C024. |
| C026 | 76 | Med | High | $0–$30 (home scale) / High | M | **Prediction Feature ($t \le t_0$ Only).** Captures baseline mass and prior weight velocity driving submental/buccal volume, post-loss laxity (E12), and clothed body contour. |
| C027 | 0 / Eliminated | None | None | $0 / High | M | Eliminated: deterministic algebraic ratio $W/H^2$ of C024 + C026; zero conditional incremental lift and conflates lean mass with fat. |
| C028 | 66 | Low-Med | High | $5 (cloth tape) / Med-High | M | **Prediction Feature.** Measures regional waist/hip/neck girths obscured by everyday clothing in C008, capturing central/neck fat redistribution beyond total weight C026. |
| C029 | 0 / Eliminated | Low | Low-Med | $15–$50 / Low | M | Eliminated: untrained skinfold caliper error is huge; offers no validated incremental lift for visible face or clothed body over C008 + C026 + C028. |
| C030 | 0 / Eliminated | Low | Low | $30–$100 / Med | M | Eliminated: hydration-sensitive consumer BIA lacks spatial localization and adds no validated appearance lift above C008 + C026 + C028. |
| C031 | 0 / Eliminated | Low-Med | Med | $100–$300+/scan + clinic / Low | H | Eliminated: violates no-new-ionizing-radiation constraint solely for appearance; regional DXA lacks facial resolution (E13) and existing scans suffer indication bias. |
| C032 | 0 / Eliminated | Low | Low | $75–$150+ lab / Very Low | M-H | Eliminated: clinic-bound whole-body density gives zero regional or facial shape signal; strictly dominated by C008 + C026 + C028. |
| C033 | 0 / Eliminated | Med | Med | $500–$3,000+ / Prohibitive | VH | Eliminated: CT violates radiation ban, MRI exceeds entire $500 envelope per scan, and clinical archives carry severe pathology confounding. |
| C034 | 42 | Med (Gated) | None | $0 (if pre-existing record) / Low | H | **Gated Growth Channel.** Existing clinical bone-age offset ($\text{BA}-\text{CA}$) gauges remaining skeletal growth, strictly isolated from MNAR missingness indicators and narrow (<5% subset). |
| C035 | 0 / Eliminated | High | None | $100+ clinic + X-ray / Barred | H | Eliminated: explicitly violates prohibition on new ionizing radiation acquisition solely for appearance forecasting. |
| C036 | 0 / Eliminated | Low-Med | None | $0 (existing ceph) / Low | H | Eliminated: cervical maturation staging has substantial inter-rater error and is superseded whenever C023 + C034 or C037 exist. |
| C037 | 38 | Med (Gated) | Low | $0 (if pre-existing ortho) / Low | H | **Gated Growth Channel.** Pre-existing serial cephalometric landmarks quantify sagittal/vertical growth (E03–E05), narrowly gated to orthodontic subsets without missingness leakage. |
| C038 | 0 / Eliminated | High | Low | $150+ clinic + X-ray / Barred | H | Eliminated: explicitly violates prohibition on new ionizing radiation acquisition solely for appearance. |
| C039 | 0 / Eliminated | Low-Med | Low | $0 (if pre-existing) / Very Low | VH | Eliminated: severe clinical indication bias (E18), high PHI burden, and zero proved forecast lift over surface C004 + C037 (E08 follow-up CT measured outcome, not prediction). |
| C040 | 0 / Eliminated | Med | Low | $300+ clinic + CBCT / Barred | VH | Eliminated: violates new ionizing radiation ban (FDA CBCT guidance E18) and budget constraints. |
| C041 | 0 / Eliminated | Med | Med | $500–$2,000+ / Prohibitive | VH | Eliminated: exceeds total budget envelope, clinical indication bias, and zero demonstrated out-of-sample lift over C004 surface geometry. |
| C042 | 0 / Eliminated | Low | Low-Med | $1.5k–$10k probe / Low | M | Eliminated: commercial HFUS hardware busts budget, suffers probe-compression artifact, and lacks longitudinal forecast validation over C007. |
| C043 | 55 | Med | Med | $0 (existing dental note) / Med | M-H | **Gated Prediction Feature.** Captures internal occlusal support/edentulism invisible in neutral C001; affects lower-face height and perioral support (E16). |
| C044 | 0 / Eliminated | Low | Low | $10k+ scanner / Low | H | Eliminated: intraoral scanners exceed budget and full arch STL adds negligible visible-face lift beyond concise C043 + C046. |
| C045 | 0 / Eliminated | Low-Med | None | $100+ if new; $0 existing / Barred | H | Eliminated: barred if newly acquired (radiation); redundant with C023/C034/C043 if pre-existing. |
| C046 | 80 | High | High | $0 (date-binned history $\le t_0$) / High | H | **Change-Point / Regime Flag.** Essential to prevent past braces, jaw surgery, extractions, or cosmetic work from corrupting natural velocity slopes between C003 and C001. |
| C047 | 64 | Med (Scenario) | Med-High (Scenario) | $0 (user UI choice) / High | M-H | **Conditional Scenario Only.** Explicit counterfactual (`what-if` dental restoration E16 or cosmetic procedure); barred from unconditioned baseline evaluation. |
| C048 | 58 | Med (Scenario) | High (Scenario) | $0 (user UI choice) / High | M | **Conditional Scenario Only (Split).** Must separate *past* slope (belongs strictly in C026) from *planned future* weight change to avoid future oracle leakage (E12); counterfactual only. |
| C049 | 62 | Med | Med-High | $0 (coarse non-diagnostic flags) / Med | VH | **Gated Regime Flag ($t \le t_0$).** Coarse functional flags for major trauma or visibly impactful treatments/illness explaining OOD baselines without ingesting medical diagnoses. |
| C050 | 62 | High | None | $0 (optional self-report) / Med | H | **Gated Growth Feature.** Optional menarche/voice-change milestone pins adolescent pubertal tempo when serial height C023 is short or missing (E06); recall error discounted. |
| C051 | 0 / Eliminated | High | None | $100–$300 clinic exam / Very Low | VH | Eliminated: high clinical burden and intimate pediatric sensitivity; non-intimate C023 + C050 already capture pubertal timing adequately for facial growth. |
| C052 | 0 / Eliminated | Med | None | $0 / Unacceptable | VH | Eliminated: collecting juvenile genital/development imagery poses severe child-safeguarding, privacy, and legal risk, while self-Tanner has large error vs. C023+C050. |
| C053 | 0 / Eliminated | Med | Low | $300–$2k invasive labs / Barred | VH | Eliminated: invasive venipuncture/stimulation tests solely for appearance are barred, exceed budget, and trespass into endocrine diagnosis. |
| C054 | 0 / Eliminated | Low-Med | Low | $100–$400 invasive labs / Barred | VH | Eliminated: invasive blood draws barred solely for appearance; single-sample diurnal/cycle variance adds minimal lift over C023/C050/C058/C059. |
| C055 | 0 / Eliminated | Low | Low | $150–$400 invasive labs / Barred | VH | Eliminated: invasive pituitary/gonadal hormone assays barred solely for appearance and redundant with non-invasive timing flags. |
| C056 | 0 / Eliminated | Low | Low | $50–$150 invasive labs / Barred | VH | Eliminated: invasive thyroid diagnostic testing is out of scope; treated thyroid states belong in coarse C049/C061 if visibly impactful. |
| C057 | 0 / Eliminated | Low | Low | $100–$300 diurnal kit / Low | H | Eliminated: extreme acute stress/circadian noise and unproved incremental lift for multi-year visible morphology over C001 + C026. |
| C058 | 54 | None | Med-High | $0 (optional self-report) / High | H | **Gated Aging Feature.** Voluntary perimenopause/menopause timing informs accelerated estrogen-related dermal thinning and midface soft-tissue shift beyond age (E15). |
| C059 | 58 | Med | Med-High | $0 (coarse date bins) / Med-High | VH | **Gated Regime / Scenario.** Date-binned menopause-HT (E15 KEEPS) or GAHT materially shifts skin, facial fat, and hair trajectories; strictly optional and minimized. |
| C060 | 0 / Eliminated | None | Low-Med | $0 / Med | VH | Eliminated: VH reproductive PHI with unproved multi-year incremental lift over C007 + C008 + C026; acute postpartum puffiness is captured by C106 QC. |
| C061 | 52 | Med | High | $0 (coarse drug-class checkboxes) / Med | VH | **Gated Regime Flag ($t \le t_0$).** Coarse non-EHR flags for GLP-1 rapid fat loss, systemic steroids, retinoids, antiandrogens, or chemo control major treatment confounding. |
| C062 | 0 / Eliminated | Low | None | $0 / Low-Med | H | Eliminated: infant catch-up stabilizes years before adolescent forecasting; negligible lift conditional on C001 + C023 + C020, with severe adult recall missingness. |
| C063 | 66 | High | Low | $0 (questionnaire) / High | M | **Gated Growth Prior.** Mid-parental stature and family growth tempo stabilize adolescent stature/jaw trajectory priors when individual C023 serial height is brief (E06). |
| C064 | 0 / Eliminated | Med | Med | $0 / Very Low | VH | Eliminated: severe third-party biometric consent failure (GDPR/BIPA), rare age-matched availability, and strong secular/environment confounding. |
| C065 | 0 / Eliminated | Med | Med | N/A (<0.4% MZ twins) / Very Low | VH | Eliminated: inapplicable to >99% of users and violates third-party biometric privacy; twin designs (E11) isolate research causality, not test-time prediction. |
| C066 | 0 / Eliminated | Low | Very Low | $100–$200 array / Low-Med | VH | Eliminated: GWAS geometry hits (E14) explain static traits already directly photographed in C001/C004; zero proved longitudinal lift and extreme genomic PHI risk. |
| C067 | 0 / Eliminated | Low-Med | None | $300–$1.5k+ sequencing / Barred | VH | Eliminated: exceeds budget, invites forbidden genetic/syndromic diagnosis, yields no general-population lift over C004, and creates irreversible genomic risk. |
| C068 | 0 / Eliminated | Very Low | Low | $100–$200 array / Low-Med | VH | Eliminated: *MC1R*/*IRF4* associations (E14) are directly superseded by photographed pigment/hair phenotype (C007, C016, C123) at zero genomic privacy risk. |
| C069 | 0 / Eliminated | Low-Med | Low | $100–$200 array / Low-Med | VH | Eliminated: PGS for height/baldness/BMI suffer steep cross-ancestry decay and add negligible lift once C023, C063, C016, and C026 are observed. |
| C070 | 0 / Eliminated | Low | Low | $0–$150 / Low | VH | Eliminated as predictor: conflates melanin/follicle biology (C016, C123) with UV/SES confounding and invites stereotyping; restrict optional labels strictly to fairness eval. |
| C071 | 0 / Eliminated | None | Low | $200–$500 kit (invasive) / Low | VH | Eliminated: consumes capture budget, requires invasive sampling, and measures systemic mortality/organ pace (E19) with zero proved spatial facial/body forecast lift. |
| C072 | 0 / Eliminated | None | Very Low | $100–$300 invasive kit / Low | VH | Eliminated: high assay variance, weak correlation with dermal/craniofacial tissue, invasive collection, and zero validated appearance forecast lift. |
| C073 | 0 / Eliminated | None | Low | $300–$2k+ biopsy/blood / Barred | VH | Eliminated: violates non-invasive testing rule and budget; severe tissue/batch confounding with no proved out-of-sample visual lift. |
| C074 | 0 / Eliminated | None | Very Low | $250–$1k+ blood lab / Barred | VH | Eliminated: invasive phlebotomy exceeds budget and reflects transient diet/metabolic disease rather than slow structural morphology. |
| C075 | 0 / Eliminated | None | Very Low | $50–$200 blood draw / Barred | VH | Eliminated: invasive diagnostic clinical lab testing solely for appearance is prohibited; systemic labs lack regional facial/body trajectory validation. |
| C076 | 0 / Eliminated | Very Low | Very Low | $100–$300 blood draw / Barred | H | Eliminated: invasive diagnostic blood work is prohibited; diagnosed severe deficiencies with visible impact are handled safely via coarse C049. |
| C077 | 0 / Eliminated | None | Very Low | $100–$300 seq kit / Low | H | Eliminated: massive hygiene/diet/ambient volatility and purely correlative disease links with zero causal or out-of-sample appearance lift. |
| C078 | 0 / Eliminated | None | Med | $300–$1k+ surgery / Barred | H | Eliminated: directly violates ban on invasive testing solely for appearance and causes physical scarring. |
| C079 | 0 / Eliminated | None | Low-Med | $5k–$20k lab probe / Very Low | L | Eliminated: commercial cutometers exceed the $500 envelope by >10x and lack proved longitudinal lift over dynamic C006 + cross-polarized C007. |
| C080 | 0 / Eliminated | None | Very Low | $2k–$10k probes / Very Low | L | Eliminated: out-of-budget hardware dominated by acute washing, ambient humidity, and topical moisturizer noise rather than multi-year aging. |
| C081 | 0 / Eliminated | None | Low-Med | $2k–$8k spot meter / Very Low | L | Eliminated: spot colorimetry is over-budget and spatially superseded by <$80 calibrated cross-polarized facial close-ups (C007). |
| C082 | 0 / Eliminated | None | Low-Med | $5k–$30k rig / Very Low | L | Eliminated: clinic fringe projection/silicone replicas (used on dorsal hand in E10) exceed budget and offer only tiny local patch coverage vs. C007. |
| C083 | 0 / Eliminated | None | Low | $30k–$150k imaging / Prohibitive | L | Eliminated: medical-grade subsurface microscopy is two orders of magnitude over budget with tiny field-of-view and zero forecast validation. |
| C084 | 0 / Eliminated | None | Low-Med | $15k+ booth or invalid phone UV / Low | M | Eliminated: VISIA booths bust budget; smartphone lenses filter UV excitation inconsistently and risk unshielded ocular UV exposure vs. safe visible C007. |
| C085 | 0 / Eliminated | None | Low | $5k–$15k AGE Reader / Very Low | H | Eliminated: out-of-budget clinic hardware measuring systemic glycation autofluorescence without regional facial/body trajectory validation. |
| C086 | 0 / Eliminated | None | None | $200–$1k IR cam / Low | M | Eliminated: thermal cameras track transient vasomotor perfusion and room temperature rather than stable morphology or dermal elastosis. |
| C087 | 70 | None | High | $0 (structured habit bins) / High | L | **Prediction Feature (Aging Slope).** Lifetime & ongoing UV/sunscreen habits strongly modulate extrinsic photoaging slope (E10 RCT, E11 twins) conditional on C007 baseline; discounted for recall noise. |
| C088 | 0 / Eliminated | None | Low | $0 / Med | VH | Eliminated: extreme residential-tracking privacy risk paired with severe ecological fallacy (indoor vs. outdoor lifestyle); dominated by individual C087 + C007. |
| C089 | 0 / Eliminated | None | Low-Med | $50–$200 badge + wear burden / Low | L-M | Eliminated: short-window wrist/collar dosimetry suffers seasonal sampling noise and fails to represent multi-year cumulative facial UV better than C087. |
| C090 | 72 | None | High | $0 (pack-year bins) / High | M-H | **Prediction Feature (Aging Slope).** Causal discordant-twin evidence (E11) links smoking to accelerated perioral/midface wrinkling and graying; ongoing smoking informs future slope. |
| C091 | 0 / Eliminated | None | Low | $30–$150 assay / Low | H | Eliminated: 2–4 day cotinine half-life misses cumulative pack-years, confounds NRT/vaping with smoke, and adds invasive cost over C090. |
| C092 | 0 / Eliminated | None | Low | $0 (geo-linked) or $200 sensor / Low | H | Eliminated: cross-sectional spot association (E15) is heavily confounded by SES/UV and requires geo-history (C088/C135 surveillance risk) for negligible incremental lift. |
| C093 | 0 / Eliminated | Very Low | Very Low | $0 (high logging burden) / Low | L-M | Eliminated: notorious dietary recall bias; long-term energetic/protein effects on visible appearance are already captured directly in C023, C026, and C008. |
| C094 | 0 / Eliminated | None | Very Low | $0 / Med | M-H | Eliminated: heavy under-reporting and smoking/SES confounding; structural fat is in C026/C028, redness in C007, and acute puffiness in C106 QC. |
| C095 | 0 / Eliminated | None | Very Low | $0–$300 wearable / Med | M-H | Eliminated: tracks transient day-to-day dark circles/fatigue (capture nuisance C106), not permanent multi-year structural growth or aging. |
| C096 | 0 / Eliminated | Low | Low | $0 / Med | VH | Eliminated: distal, heavily confounded socioeconomic/trauma proxy carrying extreme privacy and stereotyping hazard; model direct visible exposures instead. |
| C097 | 0 / Eliminated | Low | Low-Med | $0–$300 / Low-Med | L-M | Eliminated: self-reported exercise bias is severe and incremental lift over baseline clothed physique (C008) + weight (C026) + waist/hip (C028) is unestablished. |
| C098 | 0 / Eliminated | None | Low | $0 / Med | M | Eliminated: chronic outdoor UV burden is captured cleaner via C087 without occupational profiling, while acute weather effects belong in C011/C106 QC. |
| C099 | 60 | None | Med-High | $0 (coarse categories) / High | M | **Prediction Feature / Scenario.** Tracks baseline-resetting resurfacing (lasers/peels) and chronic retinoid turnover modifying adult photoaging slope alongside C087. |
| C100 | 55 | Low | Med-High | $0 (binary/choice flags) / High | L-M | **QC Nuisance + Conditional Scenario.** Prevents hair dye, wigs, or transplants from masking biological C016 state, while permitting user-selected styling/graying scenarios. |
| C101 | 0 / Eliminated | Very Low | Very Low | $0 / Low | L | Eliminated: existing lateral asymmetry is already observed in C001/C004; weak causal evidence that self-reported sleep/chewing side predicts future divergence. |
| C102 | 0 / Eliminated | Very Low | Very Low | $300–$2k clinic EMG / Very Low | M | Eliminated: clinic hardware outside budget; external masseter prominence and occlusal state are observed via C001/C002 + C043. |
| C103 | 0 / Eliminated | Low | Low-Med | $0 (video) / Med | H | Eliminated: habitual static sagittal posture is already captured in relaxed C008 side photos; gait/ROM video adds biometric risk without proved appearance lift. |
| C104 | 0 / Eliminated | None | Very Low | $150–$400 smartwatch / Med | H | Eliminated: systemic cardiorespiratory fitness proxies lack validated site-specific lift for facial or clothed-body appearance beyond C008 + C026 + C028. |
| C105 | 0 / Eliminated | None | Low | Clinic exam / Low | VH | Eliminated: ophthalmic diagnosis is out of scope, visible lids are in C001/C007, and rare prostaglandin fat atrophy fits under coarse C061 if declared. |
| C106 | 65 | None | QC-Only | $0 (pre-capture checklist) / High | L | **Measurement / QC Gate.** Flags acute morning edema, high-salt meals, or sunburn so transient swelling/erythema is not extrapolated as chronic volume/aging. |
| C107 | 0 / Eliminated | Low | Low | Legal/API prohibitive | VH | Eliminated: wholesale EHR/claims linkage violates data minimization and no-diagnosis bounds; visible medical regime changes are safely captured via coarse C046/C049/C061. |
| C108 | 62 | None | Eval/Label-Only | $0 at inference (cohort labels) / High | L | **Dev Supervision & Eval-Only.** Photonumeric/Glogau grades in consented adult cohorts (C116) supervise & benchmark skin aging (E09, E10); never test inputs and must be skin-tone audited. |
| C109 | 68 | Low | Eval-Only | Panel study cost (eval only) / Med | L | **Eval-Only Endpoint.** Human-rated perceived age assesses perceptual plausibility of adult projections (E11, E12, E19); strictly forbidden as input feature. |
| C110 | 0 / Eliminated | None | None | $0 / High | M-H | Eliminated: same-pixel derivative of C001 (zero conditional lift), embeds demographic training biases, and causes circular evaluation leakage (E17, E20). |
| C111 | 92 | High | High | Cohort DUA / High (Dev only) | H | **Dev Corpus Only.** Consented longitudinal 3D facial scans (E01, E02) provide true within-person multi-year 3D geometry targets; never a test-time personal input. |
| C112 | 78 | High | Med | $0–low (legacy archives) / Med (Dev only) | M-H | **Dev Corpus / Prior Only.** Legacy serial cephalograms (AAOF E18; E03–E05, E20) supply internal skeletal trajectories impossible to re-radiograph today; requires APC & ortho debiasing. |
| C113 | 66 | Med-High | Med | $0–low (public datasets) / High (Dev only) | L-M | **Dev Static Prior / Calibration Only.** Cross-sectional 3D body/head anthropometry (E13) regularizes static shape covariance and C004/C008 metric checks; barred from dynamic delta training. |
| C114 | 0 / Eliminated | Low | Low | $0 / Barred | VH | Eliminated: directly violates anti-scraping and consent rules, while celebrity/social archives suffer massive selection, makeup, surgery, and filter bias (E17). |
| C115 | 0 / Eliminated | None | None | $0 / High | L | Eliminated: synthetic age-progression pseudo-labels distill circular teacher hallucinations rather than human biology (camera/pose augmentation renders strictly from real C111 meshes). |
| C116 | 90 | Low | High | Cohort DUA / High (Dev only) | H | **Dev Corpus Only.** Consented adult longitudinal skin/face/body cohorts (E09, E13) establish genuine within-person aging slopes and dropout controls; never a test-time input. |
| C117 | 0 / Eliminated | None | Very Low | $0 (video) / Med | H | Eliminated: speech/blink dynamics add behavioral biometric risk and expression noise without improving structural prediction over C006. |
| C118 | 0 / Eliminated | None | None | $0–$50 / Low | VH | Eliminated: immutable forensic identity templates have zero relevance to growth/aging dynamics and maximal surveillance risk. |
| C119 | 0 / Eliminated | None | Very Low | $300–$2k clinical imaging / Barred | VH | Eliminated: expensive/clinical systemic organ aging proxies lack spatial relevance to visible facial or clothed-body appearance. |
| C120 | 0 / Eliminated | None | Low | $0–$200 / Low-Med | L-M | Eliminated: phone pitch/roll at capture belongs in C010/C011 calibration; continuous wearable posture sensors add burden without validated forecast lift. |
| C121 | 0 / Eliminated | None | Low-Med | $50–$300 clinic/clipping / Low | L-M | Eliminated: phototrichogram/hair-pull is semi-invasive or clinic-bound and restricted to micro-spots; dominated by $0 global scalp views (C016) + C100. |
| C122 | 0 / Eliminated | Very Low | None | $100–$300 destructive lab / Low | M | Eliminated: retrospective trace-element/enamel assays suffer lab contamination and provide zero incremental trajectory lift given C001 + C023. |
| C123 | 58 | None | Med-High | $0 (reactivity scale + C007) / High | L-M | **Prediction Feature (Effect Modifier).** Directly quantifies UV susceptibility (Fitzpatrick burn/tan response) interacting with C087 without using racial proxies (C070); fairness-audited. |
| C124 | 0 / Eliminated | Low | Low-Med | $0 / Med | M-H | Eliminated: noisy subjective logs overlap C007/C016/C061, lack validated multi-year appearance lift, and invite clinical dermatologic diagnosis creep. |
| C125 | 0 / Eliminated | Low-Med | Low | $100–$400 operator calipers / Low | H | Eliminated: requires in-person anthropometrist, introduces tissue-compression error, and is replaced at $0 by calibrated C002 + C004 + C010. |
| C126 | 0 / Eliminated | None | None | $0 / High | H | Eliminated: derived deterministically from C001/C008 pixels; zero conditional incremental information and propagates upstream model error. |
| C127 | 0 / Eliminated | Very Low | Very Low | Clinical NLP / Low | VH | Eliminated: severe indication confounding, incidental pathology leakage violating no-diagnosis rules, and zero validated healthy trajectory lift. |
| C128 | 0 / Eliminated | None | None | $50–$300 NIR/rPPG / Low | VH | Eliminated: measures transient cardiac pulse/perfusion rather than multi-year structural change while adding vascular biometric exposure. |
| C129 | 0 / Eliminated | None | None | $0 / Low | M-H | Eliminated: projecting future clothing/grooming by occupation or culture encodes socioeconomic/demographic stereotypes; biological hair choices stay neutral in C100. |
| C130 | 74 | High | Low | $0 (WHO/CDC/cohort tables) / High | L | **Dev Prior / Normalization.** Cohort-calibrated pediatric height/weight/BMI growth standards convert C023/C026 into z-scores and percentile trajectories (E06). |
| C131 | 0 / Eliminated | None (Leakage) | None (Leakage) | Impossible prospectively | VH | Eliminated: direct **future-information oracle leakage** unknowable at $t_0$; counterfactual user choices belong strictly in C047/C048 Scenarios. |
| C132 | 0 / Eliminated | Very Low | Very Low | $200–$3k clinic probes / Low | L | Eliminated: acute washing/weather fluctuations dominate sebum/pH/conductance, over-budget for validated probes, zero multi-year lift. |
| C133 | 0 / Eliminated | None | Very Low | $0–$100 / Low | VH | Eliminated: ocular/arcus changes invite forbidden medical diagnosis, face extreme specular/WB noise, create iris-biometric risk, and add negligible facial lift. |
| C134 | 0 / Eliminated | Low | None | EHR code / Low | VH | Eliminated: diagnostic ICD codes leak sensitive genetic/medical PHI without quantitative 3D geometry; visible anatomy belongs in C001/C004/C043/C046. |
| C135 | 0 / Eliminated | None | None | $0 / Barred | VH | Eliminated: severe GDPR/BIPA surveillance and re-identification risk; strip GPS coordinates, device serials, and persistent account IDs immediately after extracting C010/C011 optics. |
| C136 | 0 / Eliminated | None | None | $0 / High | L-M | Eliminated: unmechanistic pseudoscience and spurious correlations with zero reproducible biological basis or out-of-sample lift. |

---

### Concrete Scientific & Leakage Failures and Falsifiable Fixes

1. **Same-Pixel Information Illusion & Circular Evaluation (`C012`, `C013`, `C014`, `C015`, `C017`, `C110`, `C126`)**
   - **Failure:** Sol's raw catalog treats features extracted deterministically or via pretrained models from `C001`/`C004`/`C007`/`C008` as independent predictors. By the Data Processing Inequality, $I(Y_{t+\Delta}; g(X) \mid X, A_0) = 0$: these features add zero new physical information while importing upstream demographic/lighting biases (E17, E20) and creating circular validation if `C110` (apparent-age regressor) both informs and evaluates outputs.
   - **Falsifiable Fix:** Enforce a **strict conditional ablation gate**: reject any pixel-derived representation $g(X)$ from the input schema unless adding $g(X)$ to an end-to-end calibrated multi-view baseline (`C001+C002+C004+C007+C008+C010+C020`) produces a statistically significant out-of-sample reduction in longitudinal 3D/skin error ($95\%$ paired subject-bootstrap CI excluding zero) on held-out sites without increasing subgroup disparity. Keep `C108`/`C109` strictly as held-out evaluation targets.

2. **Future-Oracle, Post-$t_0$ Contamination, and Bundled Change-Point Leakage (`C131`, `C048`, `C003`, `E08`)**
   - **Failure:** `C131` injects unknowable future events prospectively; `C048` dangerously bundles *past* observed weight change ($t \le t_0$) with *planned future* weight trajectories ($t > t_0$); and `E08` notes repeat adult CT scans capture longitudinal remodeling *outcomes*, not baseline covariates. Worse, failing to isolate past surgery/ortho/drug jumps (`C046`, `C059`, `C061`) causes models fed `C003`/`C026` to extrapolate an acute intervention step as a permanent biological velocity.
   - **Falsifiable Fix:** Implement a **compile-time temporal causal barrier** asserting $\max(t_{\text{obs}}) \le t_0 < t_{\text{target}}$ across all passive features; split `C048` so $\le t_0$ mass lives exclusively in `C026` and future interventions (`C047`, `C048-future`) are evaluated strictly under explicit counterfactual `do(scenario)` tests separated from passive forecast error. Test falsifiability by comparing velocity extrapolation error with vs. without `C046` jump-masking on longitudinal holdouts containing historical orthodontic/cosmetic procedures.

3. **Missingness-Not-At-Random (MNAR) Clinical Indication Leakage (`C034`, `C037`, `C039`, `C043`, `C049`, `C061`, `C112`)**
   - **Failure:** Clinical hand-wrist X-rays (`C034`), serial cephalograms (`C037`, `C112`), and dental/medication records exist disproportionately for individuals with growth disorders, malocclusion, or chronic conditions. Feeding an unrestricted model both clinical covariates and a missingness mask lets it infer clinical status from *test availability* rather than anatomy—causing calibration collapse on healthy phone users.
   - **Falsifiable Fix:** Ban missingness-indicator features on all clinical inputs. Restrict `C034`/`C037` to a **mechanistically gated offset path** (using published bone-age/ceph growth priors rather than joint missingness weights), debias legacy orthodontic corpora (`C112`) against population growth norms (`C130`), and require passing an **invariance stress test** where masking clinical inputs in the clinical subset recovers community-tier baseline calibration without biased shifts.

4. **Cross-Sectional Age-Period-Cohort (APC) Confounding & Static-Genetic Fallacy (`C113`, `C114`, `C066`–`C069`, `E14`, `E20`)**
   - **Failure:** Cross-sectional 3D surveys (`C113`), age regressions (`E20`), and static GWAS morphology traits (`E14`, 946 traits) capture *between-cohort* differences (secular nutrition, historical smoking/UV, current static shape already visible in `C001`)—not within-person longitudinal change $\Delta y_{i, t_0 \to t_1}$. Training velocity modules on cross-sectional data hallucinates secular height/BMI cohort trends as individual aging.
   - **Falsifiable Fix:** Prohibit `C113` from supervising any longitudinal delta head ($\Delta y / \Delta t$); confine `C113` to static shape priors and metric validation. Supervise and test all trajectory models exclusively on true longitudinal cohorts (`C111`, `C112`, `C116`) benchmarked against a **zero-personal-velocity APC baseline** (`C001+C020+C021`).

5. **Uncalibrated Projection, Lighting, and Synthetic Teacher Circularity (`C003`, `C004` vs. `C005`, `C019`, `C115`)**
   - **Failure:** Smartphone selfies taken at different focal lengths distort nasal/mandibular ratios, ambient shadows mimic nasolabial aging, and training on synthetic age-progression pairs (`C115`) or filtered selfies (`C019`) teaches the generator's assumptions rather than biological trajectories. Furthermore, `E07` proves *concurrent* static smartphone-vs-stereophotogrammetry agreement, not longitudinal millimeter forecast lift.
   - **Falsifiable Fix:** Require metric distance/intrinsics normalization (`C010`) and editing/photometric QC gating (`C011`) prior to feature ingestion; audit geometric/color invariance under $\pm 30\%$ synthetic camera-distance and color-temperature perturbations on `C111` ground-truth meshes, rejecting any model whose predicted 10-year displacement shifts $>0.5\text{ mm}$ under capture nuisance.

---

### Literature Benchmarks, Endpoint Matching & Ablation / Coverage Plan

**Strict Endpoint Boundaries on Supplied Literature (No Extrapolated Product Claims):**
- **Pediatric 3D Surface (`E01`, `E02`):** Koudelová et al. (`E01`) reported **1.70–2.00 mm** mean observed-vs-predicted surface error at tested pediatric ages, and `E02` (**180 scans / 45 Czech children, ages 12–15**) showed marked sex- and region-specific variation. **Limitation:** These are narrow, ethnically homogeneous, short-horizon mean surface distances—not general global accuracy ceilings and not reflective of worst-case jaw/chin errors during peak growth velocity.
- **2D Cephalometric Growth (`E04`, `E05`):** `E04` (**N=303** childhood PLS) and `E05` (Bayesian childhood serial cephalograms to adult **2D soft-tissue dimensions**, **5-fold CV**) establish outcome-specific error reductions for *midsagittal 2D orthodontic landmarks*. **Limitation:** Does not generalize to 3D whole-face texture, non-orthodontic community populations, or adult aging.
- **Adult Skin & Prevention (`E09`, `E10`):** Hillebrand et al. (`E09`, **122 women, 8 years**) validates dynamic-to-static expression-line tracking (`C006`), while the Akita **11-year** cohort supports longitudinal female skin tracking (`C116`). Hughes et al. (`E10`) observed **~24% relative odds reduction** in skin microtopography worsening under randomized sunscreen use on the **dorsal hand**. **Limitation:** A dorsal-hand RCT relative odds ratio does not quantify individual multi-decade facial prediction error from retrospective self-reported SPF (`C087`).
- **Weight Loss, Body & Systemic Proxies (`E12`, `E14`, `E17`, `E19`, `E20`):** `E12` (**N=65** massive weight loss) evaluates *human-perceived age* shifts in a surgical extreme—not continuous geometry under moderate weight changes. `E14` (**946** static GWAS geometry traits; *MC1R* perceived age) and `E19` (Dunedin systemic pace vs. current perceived age) evaluate static/systemic endpoints with zero demonstrated conditional forecast lift over baseline RGB. `E17` and `E20` confirm that face recognition drift or cross-sectional age estimation are distinct from forward trajectory forecasting.

**Proposed Ablation & Conformal Coverage Protocol (No False Accuracy Ceiling):**
1. **Disjoint Longitudinal Evaluation:** Split strictly by **subject ID** and **external cohort/site** across separate **G** (pre-PHV, peri-PHV, post-PHV over $\Delta t \in \{2, 5, 10\}\text{ yr}$) and **A** (early, mid, late adult over $\Delta t \in \{5, 10, 15\}\text{ yr}$) tracks, keeping cross-sectional `C113` out of delta testing.
2. **Hierarchical Conditional-Lift Ablation Ladder:**
   - **T0 (Baseline):** `C001` + `C020` + `C010`/`C011` + `C021`/`C130` APC priors.
   - **T1 ($0 Multi-View & Body):** + `C002` + `C008` + `C024` + `C026` + `C028`.
   - **T2 ($0–$10 History, Tempo & Exposures):** + `C003` + `C023` + `C063` + `C087`/`C090`/`C123` + `C046`/`C049`/`C059`/`C061`/`C099`/`C100`/`C106`.
   - **T3 (<$100 Capture Hardware Extensions):** + `C004` (phone depth) + `C007` (cross-polarized close-up) + `C006` (expression) + `C016` (scalp/hair views).
   - **T4 (Gated Sub-cohort & Scenarios):** + `C034`/`C037`/`C043`/`C050`/`C058` (audited with clinical-input masking) and isolated scenario verification (`C047`, `C048`).
3. **Matching-Endpoint Metrics & Coverage Calibration:** Reject single universal accuracy ceilings; evaluate regional 3D surface RMSE and **90th-percentile tail error (mm)** on `C111`, regional photonumeric/skin endpoints (`C108` on `C116`), clothed body contour/girth error (`C008`/`C028`), and out-of-sample human perceived-age calibration (`C109`). Report **conformal prediction intervals calibrated to 80% and 95% marginal and subgroup coverage** stratified by horizon $\Delta t$, pubertal/menopausal phase, skin phototype (`C123`), and QA score (`C011`).

---

### Compact Survivor List (`ID=integer`)
- **Baseline Anchors:** `C001=100`, `C020=100`
- **Measurement / QC:** `C010=92`, `C011=86`, `C106=65`
- **Prediction Features (Visual & Surface):** `C002=88`, `C003=84`, `C008=82`, `C007=78`, `C004=74`, `C006=68`, `C016=64`
- **Prediction Features (Anthropometry, Growth & Exposures):** `C023=90`, `C046=80`, `C024=78`, `C026=76`, `C090=72`, `C087=70`, `C028=66`, `C063=66`, `C049=62`, `C050=62`, `C099=60`, `C059=58`, `C123=58`, `C043=55`, `C100=55`, `C058=54`, `C061=52`, `C034=42`, `C037=38`
- **Conditional Scenarios Only:** `C047=64`, `C048=58`
- **Developmental Corpora & Priors Only:** `C111=92`, `C116=90`, `C112=78`, `C021=75`, `C130=74`, `C113=66`
- **Eval / Label-Only:** `C109=68`, `C108=62`
*(41 survivors; 95 cut as `0 / Eliminated`.)*

---

### Open Issues for Sol to Challenge in Round 2
1. **Clothed Body Longitudinal Data Gap:** `C116` and `E13` rarely capture standardized fitted-clothing body images (`C008`) across multi-year longitudinal follow-ups. Without longitudinal 3D body scans (`C009` cut), how will clothed adult body aging be supervised without leaking cross-sectional `C113` cohort effects?
2. **`C004` Depth Mesh vs. Calibrated Multi-View `C002` Lift:** `E07` proves only static concurrent agreement. Should `C004` remain at `74` given hardware fragmentation and VH 3D-template BIPA liability if calibrated `C002+C010` photogrammetry captures most sagittal contour?
3. **Retention vs. Full Cut of `C034` / `C037`:** Does gating existing clinical radiographs (`C034`, `C037`) justify operational complexity for <5% of users, or should both be cut outright to eradicate MNAR clinical indication risk?
4. **Uncalibrated Counterfactual Scenarios (`C047`, `C048`, `C059`):** Absent randomized longitudinal outcome trials for cosmetic procedures, voluntary weight shifts, or GAHT, how do we prevent conditional scenario outputs from becoming uncalibrated artistic edits?
5. **Home Capture Compliance & Archive Drift (`C003`, `C007`, `C016`):** Requiring a clip-on polarizer + color card (`C007`), unstyled top-down scalp views (`C016`), and unretouched historical archives (`C003`) risks high user dropout or noisy QC failure; where should the minimum viable home capture floor be drawn?


ORIGINAL RAW CATALOG

C001 | Dated standardized frontal neutral RGB portrait | Baseline surface texture, silhouette, landmarks and identity.
C002 | Same-session calibrated oblique and profile RGB views | Resolve profile and occluded contours; overlapping measurements.
C003 | Dated historical untreated/unretouched portraits | Repeated same-person observations for velocity if comparable.
C004 | Calibrated low-cost smartphone depth/photogrammetric face mesh | Metric external surface geometry and uncertainty by region.
C005 | Professional optical stereophotogrammetry or structured-light face scan | High-quality nonionizing surface observation.
C006 | Neutral-versus-standardized expression photo pair/short video | Separate dynamic from static lines; motion and habitual creasing.
C007 | High-resolution standardized color or cross-polarized skin close-up | Baseline wrinkle, pigment, redness, and reflectance phenotypes.
C008 | Dated standardized front/side full-body images in fitted everyday clothing | Body shape/silhouette, proportions, postural state.
C009 | Whole-body optical 3D scan | Surface girths and body-shape coefficients.
C010 | Camera intrinsics, camera-to-subject scale/known reference, capture distance | Projection and absolute metric scale.
C011 | Lighting, pose/expression, blur, device, lens and editing provenance | Measurement error, color and domain shift.
C012 | Derived 2D landmark distances, angles, ratios, asymmetry | Geometry from photos; possible correlated features.
C013 | Derived 3D regional surface shape PCs, physical landmarks and asymmetry | Compact geometry representation.
C014 | Identity embedding from recognition model | Latent shape and texture or identity evaluation.
C015 | Derived baseline regional wrinkle, spot, redness, sagging grades | Visible phenotype and region-specific future model state.
C016 | Baseline standardized hairline, density, gray fraction, shaft color and facial-hair grade | Appendage phenotype, age-dependent change.
C017 | Baseline visible iris color, freckles, birthmarks and scars | Stable or slowly changing baseline features.
C018 | Baseline visible smile/tooth, bite or missing-tooth phenotype from images | Oral-region anchor; expression bias.
C019 | Digital avatar, beauty-filtered selfie or edited portrait | Possible baseline with transformation bias.
C020 | Current chronological age at each observation and target age/horizon | Primary temporal alignment and forecast coordinate.
C021 | General population age/sex reference curves and age-period-cohort effects | Hierarchical prior, historical nutrition and secular trends.
C022 | Optional reported physiologic growth reference category for fitting skeletal timing | Population-level maturational differences; sensitive and non-deterministic, no inference from photos.
C023 | Repeated dated standing height and height velocity | Body length and developmental timing.
C024 | Current standing height | Metric anchor for stature/body imagery.
C025 | Sitting height, limb lengths, arm span and head circumference | Body segment allometry; also adult stature history.
C026 | Dated weight with measured baseline and slope | Body shape and possible facial volume covariate.
C027 | Current BMI or age-standardized BMI-for-age | Size-conditioned mass summary; derived from height and weight.
C028 | Repeated waist/hip and optional neck/circumference tape measures | Regional body shape and girth changes.
C029 | Skinfold calipers | Local subcutaneous thickness, operator-dependent.
C030 | Consumer bioelectrical impedance | Body water and composition proxy.
C031 | DXA total/regional fat, lean mass and bone density | Tissue composition; radiation, body versus face.
C032 | Air-displacement plethysmography or underwater weighing | Whole-body fat estimate without location.
C033 | Whole-body MRI/CT composition | Regional visceral and skeletal muscle/fat; different acquisition burdens.
C034 | Hand/wrist skeletal age from existing clinical radiograph | Skeletal maturity offset and growth remaining.
C035 | New hand/wrist radiograph for this product | Same potential maturity observation with radiation and expense.
C036 | Cervical vertebral maturation stage from existing lateral image | Skeletal maturity proxy and stage error.
C037 | Existing serial lateral cephalogram landmark summaries | True sagittal/vertical skeletal changes and soft profile.
C038 | Newly acquired lateral cephalograms for this product | True skeletal trajectory potential and radiation.
C039 | Existing CT/CBCT 3D face/skull landmark summaries | Jaw, midface, orbit, remodeling and deformity geometry.
C040 | New craniofacial CT/CBCT for this product | Same geometry with ionizing dose and cost.
C041 | Craniofacial MRI with soft-tissue/fat/muscle segmentation | Compartmental anatomy; clinical selection and cost.
C042 | High-frequency ultrasound facial skin/fat thickness | Local anatomy, pressure and site sensitivity.
C043 | Existing dentist/orthodontist summary of bite class, edentulism or occlusal support | Categorical region and mechanical support.
C044 | Intraoral dental 3D models and occlusal registration | Dental arch geometry, local support.
C045 | Panoramic dental radiograph and calcification/eruption age scores | Dental timing and anomalies.
C046 | Recorded past dated orthodontic, jaw surgery, tooth loss/prosthetic or facial procedure event | Observed change point and regime.
C047 | Hypothetical future documented or user-selected dental/cosmetic intervention | Explicit contingent scenario, uncertain timing/amplitude.
C048 | Dated major weight change or planned future weight trajectory | Observed change or separate scenario; avoid weight certainty.
C049 | Recorded major trauma, chronic condition, medications or treatment with visible effects | Potential regime change; minimize clinical detail.
C050 | Pubertal event timing, e.g., optional recalled menarche or voice change | Indirect maturity anchor with interval uncertainty and sparse applicability.
C051 | Clinician-assessed Tanner stage | Current maturation proxy with intimate data and collection burden.
C052 | Self-assessed Tanner stage or genital/body development imagery | Proxy for maturation, with greater error and sensitivity.
C053 | Serial IGF-1/GH axis measures or GH stimulation tests | Endocrine growth mechanism, diagnostic context.
C054 | Sex-steroid assays (estradiol/testosterone) | Pubertal, hormonal and body-composition dynamics.
C055 | LH/FSH/DHEA-S or sex-hormone binding globulin assays | Developmental or menopausal stage proxies.
C056 | Thyroid labs (TSH, free T4) | Disease-state effect on growth, skin, weight or hair.
C057 | Cortisol or salivary diurnal panel | Stress or endocrine disease state and fat distribution.
C058 | Menopause timing or perimenopause status, voluntarily reported | Potential soft tissue and hair regime shift.
C059 | Date-binned hormonal therapy or menopause/GAHT exposure | Affects soft tissue/hair, sensitive event with heterogeneity.
C060 | Pregnancy/postpartum timing or parity | Short-term body volume/pigment and longer-term effects; sensitive.
C061 | Prescription records for steroids, retinoids, antiandrogens, chemo, GLP-1 drugs | Drug-specific effects and confounding by indication.
C062 | Birth length/weight, gestation and early growth records | Developmental constraints and catch-up.
C063 | Parent stature or family timing of growth | Inherited body size or maturation prior.
C064 | Consented age-matched biological-relative images and family facial measurements | Family morphology and trajectories; third-party biometric risk.
C065 | Same-age identical twin or sibling trajectories | Shared genetic variance, distinct environmental effects.
C066 | Consumer genotyping array and facial shape polygenic scores | Static morphologic/appearance prior with ancestry dependence.
C067 | Whole-genome/exome sequencing or rare craniofacial variants | Large-effect syndromes or broad latent code, sensitive.
C068 | Pigment/hair GWAS variants such as MC1R, IRF4/EDAR | Specific pigmentation, gray/hair and apparent-age associations.
C069 | Polygenic scores for height, puberty, BMI, baldness or skin | Body or hair priors with cross-cohort limitations.
C070 | Genomic ancestry or self-reported race/ethnicity as phenotype predictor | Potential cohort correlation, sensitive proxy and equitable-validation issue.
C071 | DNA methylation clocks or estimated epigenetic pace | Systemic age and age acceleration surrogate.
C072 | Telomere length | Systemic aging/replicative marker with inter-tissue variability.
C073 | Transcriptomics, proteomics or age clocks from blood/skin | Systemic or local pathways and batch confounding.
C074 | Metabolomics/lipidomics/glycomics panels | Systemic age, metabolic status and skin-related substrates.
C075 | Standard CBC, metabolic panel, lipids, HbA1c and inflammatory markers | General health and metabolic/aging proxies.
C076 | Micronutrient assays (iron, ferritin, zinc, vitamin D etc.) | Deficiency can affect hair/skin/growth in clinical cases.
C077 | Skin/gut/oral microbiome sequencing | Aging signatures, inflammation and skin disease correlates.
C078 | Skin biopsy with collagen/elastin, senescence or histologic measures | Direct local tissue aging, invasive sampling.
C079 | Cutometry/elastic recoil testing | Site-specific elasticity and mechanical response.
C080 | Corneometry and transepidermal water loss | Hydration and barrier function; weather/acute effects.
C081 | Diffuse reflectance/skin colorimetry or melanin/erythema meter | Objective baseline color/response and photoaging.
C082 | 3D optical profilometry, fringe projection or silicone replica | Microtexture and wrinkle depth in a local patch.
C083 | Optical coherence tomography/confocal microscopy of skin | Subsurface texture and sun damage; expensive.
C084 | UV fluorescence or multispectral/hyperspectral imaging | Pigment and sun damage mapping; hardware/device variation.
C085 | Skin autofluorescence for advanced glycation products | Systemic/metabolic or local aging surrogate.
C086 | Thermal infrared facial imaging | Acute perfusion, inflammation, temperature; weak stable geometry.
C087 | Optional coarse lifetime and recent UV exposure/photoprotection | Potential region-specific pigment and wrinkle rates.
C088 | Regional UV index, latitude, altitude and residential history | Exposure proxy with behavioral error and location sensitivity.
C089 | Measured personal UV dosimetry | Objective short-window exposure and calibration limits.
C090 | Optional self-reported tobacco exposure, categorical or pack-year bins | Potential skin wrinkle/hair trajectory association.
C091 | Cotinine or personal smoke sensors | Objective acute smoking exposure with mislabeled cumulative dose.
C092 | Air pollution exposure estimates or personal particulate measurements | Skin spots/oxidative injury and confounding.
C093 | Diet, protein intake or food-frequency/nutrient diary | Growth, adiposity and skin, usually indirect.
C094 | Alcohol use | Skin vasculature, hydration, weight and long-term associations.
C095 | Sleep diary, actigraph, smartwatch sleep estimates | Acute visible fatigue and systemic aging proxies.
C096 | Psychosocial stress, adverse experience history or socioeconomic status | Exposure and resources correlated with aging/growth; strong proxy risks.
C097 | Activity, accelerometry, strength training or grip strength | Body composition, posture and skeletal loading.
C098 | Occupational/climate exposure, humidity, heat, wind and outdoor work | Cumulative skin effects and acute measurement effects.
C099 | Skincare practices and treatment history (e.g., retinoid, peels, lasers) | Exposure or change-point for skin outcomes.
C100 | Hair care, dye, styling, wigs/transplant choices | Appearance nuisance or explicit cosmetic scenario.
C101 | Handedness, side-sleeping, one-sided chewing/bruxism habit | Hypothesized mechanical influences and asymmetry.
C102 | Objective masticatory EMG or bite force | Functional loading and jaw muscle state.
C103 | Posture angle, spinal curvature, joint ROM or gait clip | Visible body carriage and age-related function.
C104 | Wearable heart rate/HRV, VO2max and fitness age | Systemic proxies rather than regional observations.
C105 | Eyes/periorbital findings, glaucoma meds and vision change | Local appearance changes; clinical context or visual observation.
C106 | Facial edema, time-of-day, hydration/salt, acute sunburn | Temporary visible variation and capture nuisance.
C107 | Detailed diagnosis/EHR and claims linkage | Broad disease/medication evidence but unrelated information and high privacy cost.
C108 | Composite clinician photoaging scales such as Glogau or photonumeric atlases | Derived ordinal labels; rater and ancestry transport.
C109 | Current perceived age assessed by human panel | Appearance endpoint and potential summary feature; bias and redundancy.
C110 | Current apparent age estimated by a trained age regressor | Potential latent summary, training bias and circularity.
C111 | Consented existing longitudinal 3D facial cohorts as model-development reference | Study priors and true follow-ups under permitted terms.
C112 | Historical longitudinal clinical cephalograms as reference labels | Skeletal prior and cohort shift; restricted access/uses.
C113 | Public cross-sectional population 3D anthropometry | Baseline morphology priors and measurement validation; age cohort confounding.
C114 | Public/celebrity scraped aging photos, archive IDs or social media | Apparent long follow-up; consent, identity duplication, editing and selection bias.
C115 | Synthetic age-progression/renders or model generated pairs | Simulate acquisition variation; pseudo labels reflect teacher assumptions.
C116 | Longitudinal consented adult skin or face/body cohorts as model-development reference | Regional transition labels and dropout/site bias.
C117 | Eye and lip movement/blink or speech articulation | Dynamic phenotype with weak long-term geometry and expression confounds.
C118 | Fingerprint, dental ID or iris recognition template | Identity linkability, biologic stability and irrelevance to changes.
C119 | Biometric age from retina, brain MRI or eye-lens proteins | Systemic age proxy with high burden; site unrelated target.
C120 | Inertial posture/time-sampled pose context | Distinguish repeat capture pose and physical-posture trajectories.
C121 | Current scalp trichoscopy, phototrichogram or hair-pull test | Baseline hair density and miniaturization; local field sampling.
C122 | Nails or hair mineral analysis and tooth enamel stress lines | Past nutrition/exposure markers of limited time resolution.
C123 | Tanning response/directly measured baseline phototype | Effect modification for pigment and UV, with potential tone/stereotype confounding.
C124 | Repeated patient-entered signs such as acne/scar, rosacea, or alopecia progression | Target-specific event/phenotype trajectories with reporting error.
C125 | Landmark palpation/calliper craniofacial anthropometry | Direct current facial linear distances and tissue pose artifacts.
C126 | Skin/body/body-fat distribution assessment from a photograph-only model | Model-derived adiposity and regional geometry proxies.
C127 | Head and neck radiology incidental findings or opportunistic ratios | Pathology/anatomy signal with indication bias.
C128 | Near-infrared veins or facial pulse imaging | Transient circulation rather than slow visible change.
C129 | Crude personal styling/occupational appearance at future age | Contingent cosmetic choices; uncertainty and stereotype bias.
C130 | Reference growth charts for height, weight and BMI by age, calibrated to cohort | Population body prior and growth standard.
C131 | Known future pregnancy, illness, trauma, or treatment as an oracle input | Can explain future variance but unavailable prospectively, apart from explicitly declared scenarios.
C132 | Electrical/laser skin conductance, pH and sebum measurements | Surface state and acne/shine variation, with acute confounds.
C133 | Standardized photographic scleral/iris/cornea color change | Local visible aging or disease; repeat setup and exposure sensitivity.
C134 | Orthodontic or craniofacial diagnosis/syndrome ICD category alone | Potential specialized branch, low prevalence and sensitive.
C135 | Raw EXIF geolocation/device serial or longitudinal identity account linkage | Could associate exposures or records, with excess linkage and surveillance risk.
C136 | Claimed horoscope, ABO type or broad pseudobiomarker relationships | Proposed correlations subject to confounding and falsification; no established trajectory mechanism.
~~~

### Round 2 · Hydrogen response

~~~text
**Verdict: Accept the common ranking.** I sign off on Sol’s proposed Round 2 scores across all 136 catalog entries (36 positive priorities and 100 eliminations) as our **consensus judgment**, **conditional on external validation**, the statistical/fusion amendments specified below, and explicit abstention wherever longitudinal validation corpora do not yet exist. All scores represent ordinal prioritization ranks—**not** effect sizes, explained variance, or model weights.

---

### Final Locked Audit Table (C001–C136)

| ID | Final Score | Precise Final Role / Reason |
| :--- | :--- | :--- |
| C001 | 100 | **Baseline Anchor (All Face Endpoints).** Mandatory $t_0$ neutral frontal RGB state; anchors texture, landmarks, and silhouette without implying validated longitudinal age forecasts alone. |
| C002 | 86 | **Prediction Feature (G/A Face Geometry).** Same-session oblique/profile RGB resolving occluded chin, jaw, nose, temple, and neck projections; adds views/occlusion evidence, not calibrated metric depth. |
| C003 | 88 | **Prediction Feature (G/A Temporal Face Slope).** First practical direct retrospective appearance source; supplies personal trajectory slope only across verified comparable sessions passing C011 QC. |
| C004 | 69 | **Prediction Feature (G/A HW-Gated 3D Surface).** Region-reliability-weighted low-cost phone mesh; shares session/fusion error with C002 (never sum independent precision) and requires drop-group lift proof. |
| C005 | 0 / Eliminated | Studio stereophotogrammetry exceeds the $0–$500 pilot capture envelope; the same hardware may measure outcomes in separately authorized C111 datasets without counting as independent deployment tests. |
| C006 | 51 | **Prediction Feature (A Dynamic-to-Static Wrinkles).** Expression-vs-neutral pair/clip informing region-specific dynamic crease susceptibility (E09 restricted sample), not generic future appearance forecasts. |
| C007 | 57 | **Prediction Feature (A Skin Phenotype).** Exposure- and geometry-matched glare-reduced close-up RGB improving baseline spot/redness/texture reliability; does not reconstruct histology or guarantee lift over C001. |
| C008 | 80 | **Prediction Feature (G/A Clothed Body Baseline).** Standardized fitted-clothing front/side body proportions and posture; body trajectory claims remain abstained until paired longitudinal body validation exists. |
| C009 | 0 / Eliminated | Commercial 3D body booths exceed the $0–$500 pilot envelope; the same optical scanners may measure outcomes in separately authorized C116 datasets without counting as independent deployment tests. |
| C010 | 90 | **Measurement / Scale Calibration.** Optics metadata and physical scale anchor (not a biological predictor); cannot promise perspective inversion without measured camera optics and distance/scale. |
| C011 | 90 | **Measurement / QC & Domain Gate.** Lighting, pose, blur, device, and provenance checks gating C003 comparability and session noise (not a biological predictor); cannot promise reliable detection of past editing. |
| C012 | 0 / Eliminated | Deterministic 2D landmark ratios/distances derived from C001/C002 pixels add zero conditional information ($I(Y;g(X)\mid X)=0$) and violate same-pixel independence. |
| C013 | 0 / Eliminated | Deterministic 3D shape PCs/landmarks compressed from C004/C005 meshes add zero conditional signal beyond the calibrated surface mesh and C010. |
| C014 | 0 / Eliminated | Recognition embeddings from C001 add zero new information, inject age-invariance bias fighting real change, and create BIPA template risk; blinded identity evaluation is handled separately. |
| C015 | 0 / Eliminated | Derived baseline wrinkle/spot/sag grades replicate C001/C007 pixels with zero conditional lift while propagating upstream rater noise. |
| C016 | 55 | **Prediction Feature (G/A Scalp & Hair).** Strictly nonduplicate pulled-back hairline and top/vertex views with randomized/resampled grooming nuisance controls and strict guards against clinical diagnosis. |
| C017 | 0 / Eliminated | Visible iris color, freckles, birthmarks, and scars are already captured in C001/C002/C007 pixels; separate extraction adds zero lift while increasing re-identification exposure. |
| C018 | 0 / Eliminated | Casual smile/tooth photos introduce expression bias and miss posterior occlusal support while neutral C001 obscures dentition. |
| C019 | 0 / Eliminated | Beauty filters, digital avatars, and retouched portraits corrupt true surface morphology and skin texture, introducing baseline drift that C011 QC must reject. |
| C020 | 100 | **Baseline Anchor (Temporal Coordinate).** Chronological age at every observation plus target age/horizon $\Delta t$; indispensable temporal alignment reference for all growth and aging blocks. |
| C021 | 72 | **Dev Prior (Endpoint-Specific Temporal).** Hierarchical age/sex baseline priors fitted separately per endpoint block; joint age-period-cohort effects are non-identifiable without structural constraints. |
| C022 | 0 / Eliminated | Sensitive demographic growth categories carry stereotyping/privacy risks and add negligible lift once serial stature (C023) is observed; reserve demographics strictly for fairness evaluation. |
| C023 | 84 | **Prediction Feature (G Stature & Maturational Tempo).** Repeated dated height/velocity via SITAR strongly informs stature and pubertal timing; transfer to facial bone or visible face is conditional and unvalidated. |
| C024 | 61 | **Prediction Feature (G/A Body Scale Fallback).** Current standing height used solely as an absolute metric stature anchor for C008 body scaling when serial C023 height history is absent. |
| C025 | 0 / Eliminated | Self-measured sitting height, limb lengths, and arm span suffer substantial tape error and duplicate body ratios already captured by calibrated C008 + C023/C024. |
| C026 | 69 | **Prediction Feature (G/A Body Mass, $t\le t_0$).** Dated baseline weight and historical slope driving clothed body contours; E01 found no BMI effect on facial error and E12 gives no general facial weight coefficient. |
| C027 | 0 / Eliminated | BMI is a deterministic ratio ($W/H^2$) of C024 and C026 adding zero conditional information while conflating lean mass and adiposity. |
| C028 | 55 | **Prediction Feature (A Regional Body Girths).** Repeated waist/hip/neck tape measures resolving central/neck contour under clothing; stronger for body shape than unvalidated facial growth. |
| C029 | 0 / Eliminated | Untrained skinfold caliper error is large and provides no validated incremental lift for visible face or clothed body beyond C008 + C026 + C028. |
| C030 | 0 / Eliminated | Consumer bioelectrical impedance fluctuates with hydration, lacks spatial localization, and adds no validated appearance lift beyond C008 + C026 + C028. |
| C031 | 0 / Eliminated | DXA uses ionizing radiation (barred for appearance), lacks facial resolution, and pre-existing clinical scans carry severe indication bias. |
| C032 | 0 / Eliminated | Clinic air-displacement/hydrostatic density yields zero regional or facial shape signal and adds high lab burden over C008 + C026 + C028. |
| C033 | 0 / Eliminated | Whole-body CT violates the ionizing radiation ban and whole-body MRI exceeds the entire $500 envelope with severe clinical selection bias. |
| C034 | 25 | **Authorized Maturity Research Stratum Only (G).** Documented clinical hand/wrist bone age restricted to an already-authorized maturity research stratum, scored on lift beyond C023 without availability leakage. |
| C035 | 0 / Eliminated | Explicitly barred: ordering new ionizing hand/wrist radiographs solely for appearance forecasting violates safety and radiation prohibitions. |
| C036 | 0 / Eliminated | Cervical vertebral maturation staging has high inter-rater error and is superseded whenever serial stature (C023) or cephalograms (C037) exist. |
| C037 | 48 | **Approved Research Stratification (G Midsagittal Profile).** Existing serial cephalogram landmark summaries for the same cephalometric soft-profile endpoints (E05); never general intake or skin-texture extrapolation. |
| C038 | 0 / Eliminated | Explicitly barred: acquiring new ionizing lateral cephalograms solely for appearance forecasting violates safety and radiation prohibitions. |
| C039 | 0 / Eliminated | Cut in applied intake due to clinical indication bias, high PHI, and unproved forecast lift over surface C004 + C037 (repeated CT research informs anatomy only). |
| C040 | 0 / Eliminated | Explicitly barred: acquiring new craniofacial CT/CBCT scans violates the ionizing radiation ban and budget envelope. |
| C041 | 0 / Eliminated | Craniofacial MRI exceeds the entire $500 envelope per scan, carries severe clinical indication bias, and lacks proved lift over C004 surface geometry. |
| C042 | 0 / Eliminated | High-frequency facial ultrasound exceeds the $500 pilot budget, introduces probe-compression error, and lacks longitudinal validation beyond C007. |
| C043 | 37 | **Research / Coarse Local Support (G/A Perioral).** Limited existing occlusal-support/edentulism summary for mechanical perioral support; no diagnostic dental documents ingested in general intake. |
| C044 | 0 / Eliminated | Intraoral 3D scanners ($10k+) blow the budget and full dental arch STLs add negligible visible-face lift over concise C043 + C046. |
| C045 | 0 / Eliminated | New panoramic X-rays are barred (radiation), while existing panoramic dental calcification scores are redundant with C023/C034/C043. |
| C046 | 68 | **Structural Change-Point ($t\le t_0$).** Narrowly scoped past dental/orthodontic/surgical or visible structural timeline break separating historical slope regimes; requires date interval, amplitude treated as unknown. |
| C047 | 43 | **Conditional Scenario Only (Face/Dental).** Explicitly labeled hypothetical future cosmetic/dental event with outcome-specific support only; never inferred prospectively or counted toward global validation. |
| C048 | 47 | **Conditional Scenario Only (Body Mass).** Explicitly labeled hypothetical future weight trajectory with outcome-specific support only (past weight slope lives strictly in C026); never inferred prospectively. |
| C049 | 0 / Eliminated | Broad illness, trauma, and treatment collection risks medical diagnosis inference and high PHI exposure without validated coefficients; structural breaks belong narrowly in C046 or stay unsupported. |
| C050 | 0 / Eliminated | Recalled menarche/voice-change milestones are sensitive for minors, noisy vs. serial stature (C023), and lack proved incremental facial transfer. |
| C051 | 0 / Eliminated | Clinician Tanner staging imposes unacceptable intimate pediatric burden and clinical cost when non-intimate C023 stature tracks maturation timing adequately. |
| C052 | 0 / Eliminated | Self-Tanner or juvenile developmental imagery creates severe child-safeguarding, legal, and privacy risks alongside high self-assessment error. |
| C053 | 0 / Eliminated | Invasive IGF-1/GH blood/stimulation assays are barred solely for appearance, bust the budget, and cross into endocrine diagnosis. |
| C054 | 0 / Eliminated | Invasive sex-steroid assays are barred solely for appearance and suffer large diurnal/cycle noise without validated multi-year visual forecast lift. |
| C055 | 0 / Eliminated | Invasive LH/FSH/DHEA-S/SHBG blood tests are barred solely for appearance and add no validated visual trajectory lift. |
| C056 | 0 / Eliminated | Invasive diagnostic thyroid labs (TSH/T4) violate non-diagnostic boundaries and pilot budget constraints. |
| C057 | 0 / Eliminated | Cortisol panels reflect acute stress/diurnal noise and lab cost without proved multi-year morphological lift over C001 + C026. |
| C058 | 18 | **Adult-Only Research Stratification (A Transition).** Low-priority voluntary perimenopause/menopause stratification motivated by transition heterogeneity (E15); zero clinical implication and never a production covariate. |
| C059 | 0 / Eliminated | Hormonal therapy / GAHT intake carries high sensitive PHI and severe confounding by indication, dose, and duration without validated longitudinal trajectory coefficients. |
| C060 | 0 / Eliminated | Pregnancy/parity records carry high reproductive PHI with unproved multi-year lift beyond C007 + C008 + C026 and acute C106 QC checks. |
| C061 | 0 / Eliminated | Prescription drug categories (steroids, retinoids, antiandrogens, chemo, GLP-1) suffer severe confounding by indication/adherence and duplicate visible C026/C046/C099 effects. |
| C062 | 0 / Eliminated | Birth/gestational records stabilize years before adolescent/adult horizons, suffer severe adult recall missingness, and add negligible lift beyond C001 + C023 + C020. |
| C063 | 40 | **Soft Stature Prior Only (G).** Coarse voluntarily reported parent height stabilizing stature priors only when validated and serial C023 is sparse; collect zero relative identities or images. |
| C064 | 0 / Eliminated | Biological relatives' photos/measurements violate third-party biometric consent (GDPR/BIPA) and suffer age-mismatch and secular confounding. |
| C065 | 0 / Eliminated | Identical twin/sibling trajectories apply to <1% of users and violate third-party biometric privacy (twin cohorts isolate causal signals, not intake features). |
| C066 | 0 / Eliminated | Facial-shape GWAS polygenic scores reflect static morphology already photographed in C001/C004 (E14) with zero proved longitudinal lift and extreme genomic PHI risk. |
| C067 | 0 / Eliminated | Whole-genome/exome sequencing busts budget, invites forbidden genetic/syndromic diagnosis, and creates irreversible genomic privacy risk. |
| C068 | 0 / Eliminated | Pigment/hair GWAS variants (*MC1R*/*IRF4*) are directly superseded by photographed skin and hair phenotypes (C007, C016) with zero genomic risk. |
| C069 | 0 / Eliminated | Polygenic scores for height, BMI, or baldness suffer steep cross-ancestry decay and add negligible lift once C023, C063, C016, and C026 are observed. |
| C070 | 0 / Eliminated | Genomic ancestry or race/ethnicity as a predictor confounds biology with UV/SES and invites stereotyping; race or geographic imputation is barred. |
| C071 | 0 / Eliminated | Epigenetic methylation clocks require invasive collection, consume the capture budget, and reflect systemic pace (E19) without proved spatial facial/body forecast lift. |
| C072 | 0 / Eliminated | Telomere length requires invasive collection, suffers inter-tissue/assay variance, and lacks validated appearance trajectory lift. |
| C073 | 0 / Eliminated | Blood/skin omics clocks violate non-invasive testing and budget bounds while suffering tissue/batch confounding without validated visual forecast lift. |
| C074 | 0 / Eliminated | Invasive metabolomics/lipidomics panels exceed budget and track transient systemic metabolism rather than slow visible morphology. |
| C075 | 0 / Eliminated | Invasive clinical blood panels (CBC, HbA1c, lipids) are barred solely for appearance and lack regional facial/body trajectory validation. |
| C076 | 0 / Eliminated | Invasive micronutrient blood tests violate non-invasive scope and address clinical deficiency states outside healthy appearance forecasting. |
| C077 | 0 / Eliminated | Microbiome sequencing exhibits massive hygiene/diet/ambient volatility and lacks causal or out-of-sample appearance forecast lift. |
| C078 | 0 / Eliminated | Skin biopsy violates the ban on invasive testing solely for appearance and causes physical scarring. |
| C079 | 0 / Eliminated | Commercial cutometers ($5k–$20k) exceed the $500 envelope by >10x and lack proved longitudinal lift over C006 + C007. |
| C080 | 0 / Eliminated | Corneometry/TEWL probes exceed the budget envelope and are dominated by acute washing, ambient humidity, and topical moisturizer noise. |
| C081 | 0 / Eliminated | Spot skin colorimetry/melanin meters ($2k–$8k) bust the budget and measure small spots vs. calibrated spatial close-ups (C007). |
| C082 | 0 / Eliminated | Clinical 3D fringe profilometry/silicone replicas (used on hands in E10) bust budget and sample tiny local patches vs. C007. |
| C083 | 0 / Eliminated | OCT/confocal microscopy ($30k–$150k) exceeds budget by two orders of magnitude with tiny FOV and zero longitudinal forecast validation. |
| C084 | 0 / Eliminated | VISIA UV booths bust budget while smartphone UV setups risk unshielded ocular UV exposure and inconsistent spectral filtering. |
| C085 | 0 / Eliminated | Clinic AGE readers ($5k–$15k) exceed budget and measure systemic glycation autofluorescence without validated regional facial/body trajectory lift. |
| C086 | 0 / Eliminated | Thermal IR cameras capture acute vasomotor perfusion and ambient room temperature rather than stable morphology or elastosis. |
| C087 | 43 | **Adult Skin-Only Research Variable (A Skin).** Optional noisy static self-report of UV/photoprotection with latent future exposure; E10 hand RCT provides no facial pixel photodamage rate. |
| C088 | 0 / Eliminated | Residential history and regional UV indices create surveillance/location privacy risk plus ecological fallacy over individual outdoor habits. |
| C089 | 0 / Eliminated | Personal UV badges suffer seasonal short-window sampling noise and wear burden while failing to represent multi-decade cumulative facial exposure. |
| C090 | 36 | **Adult Skin-Only Research Variable (A Skin).** Optional noisy static tobacco self-report with latent future exposure; E11 twin evidence is observational and confounded by cessation/intensity/coexposures. |
| C091 | 0 / Eliminated | Cotinine has a 2–4 day half-life, misses cumulative pack-years, confounds NRT/vaping with smoke, and adds invasive assay cost. |
| C092 | 0 / Eliminated | Air pollution proxies require residential geo-tracking (C088/C135 privacy risk) and suffer heavy SES/UV confounding for negligible lift. |
| C093 | 0 / Eliminated | Diet diaries suffer heavy recall bias while long-term nutritional/caloric impact on visible morphology is directly observed in C023, C026, and C008. |
| C094 | 0 / Eliminated | Self-reported alcohol suffers under-reporting and smoking/SES confounding while chronic vascular/mass effects appear in C007/C026. |
| C095 | 0 / Eliminated | Sleep logs/wearables track transient daily fatigue rather than slow structural aging and are excluded from C106 capture checks. |
| C096 | 0 / Eliminated | Psychosocial stress/adversity/SES are distal confounded proxies carrying severe stereotyping and sensitive-disclosure risk. |
| C097 | 0 / Eliminated | Exercise/grip self-reports suffer reporting bias and unproved conditional lift over baseline clothed physique (C008), weight (C026), and girths (C028). |
| C098 | 0 / Eliminated | Occupational/climate histories confound SES/location profiling with indoor-vs-outdoor variance without validated multi-year appearance rates. |
| C099 | 24 | **Adult Skin Research Change-Point / Scenario (A Skin).** Low-priority skin resurfacing change-point or explicitly labeled supported scenario; do not ingest broad skincare product/regimen histories. |
| C100 | 36 | **Appearance Nuisance / Cosmetic Choice (Hair).** Separates dye, wigs, or styling from biological C016 state or drives explicit styling choices; differentiate strictly from medical outcomes. |
| C101 | 0 / Eliminated | Existing asymmetry is directly observed in C001/C004 with weak causal evidence that self-reported sleep/chewing side predicts future divergence. |
| C102 | 0 / Eliminated | Clinic EMG/bite-force hardware busts budget and adds negligible lift beyond visible masseter prominence (C001/C002) and occlusal summary (C043). |
| C103 | 0 / Eliminated | Gait/ROM video adds behavioral biometric risk without proved longitudinal facial or clothed-body lift over static relaxed C008 views. |
| C104 | 0 / Eliminated | Smartwatch HR/HRV/VO2max are systemic cardiovascular fitness proxies lacking validated regional facial or clothed-body appearance lift. |
| C105 | 0 / Eliminated | Ophthalmic exam findings and glaucoma meds enter eye diagnosis and prescription PHI, while visible eyelids are already observed in C001/C007. |
| C106 | 50 | **Measurement / Capture QC Retake Gate.** Current visible transient-artifact flag or retake trigger (puffiness/erythema); do not record diet, sleep, sodium, or diagnose clinical edema. |
| C107 | 0 / Eliminated | Wholesale EHR/claims linkage violates data minimization and non-diagnostic bounds while incurring extreme medical PHI liability. |
| C108 | 59 | **Dev Supervision & Eval-Only (A Skin Signs).** Trains/evaluates separate regional ordinal photoaging signs with calibrated rater error and subgroup checks; never a universal severity score or input. |
| C109 | 56 | **Eval-Only Endpoint (Perceived Age).** Blinded human panel ratings of forecasts vs. held-out true photos separating chronological plausibility from actual age-appearance change; never an input. |
| C110 | 0 / Eliminated | Apparent-age regressors on C001 pixels add zero conditional information, import demographic training bias, and cause circular validation leakage. |
| C111 | 94 | **Dev & External Validation Corpus (G/A 3D Face).** Consented longitudinal 3D facial cohorts providing genuine within-person geometric follow-up labels (E01/E02); never a test-time personal input. |
| C112 | 70 | **Dev Corpus Only (G/A Cephalometry).** Historical longitudinal cephalograms (E03–E05, E20) authorized for dev only; widen intervals for indication bias, require external validation, avoid false debiasing guarantees. |
| C113 | 51 | **Dev Static Prior & Calibration Only.** Public cross-sectional 3D anthropometry restricted strictly to static covariance and measurement calibration; never dynamic delta supervision or external validation. |
| C114 | 0 / Eliminated | Scraped celebrity/social archives violate anti-scraping and consent rules while suffering severe selection, makeup, filter, and surgical bias. |
| C115 | 0 / Eliminated | Synthetic age-progression pairs distill circular teacher assumptions rather than human biology and cannot substitute for longitudinal external validation. |
| C116 | 93 | **Dev & External Validation Corpus (A Face/Skin/Body).** Consented longitudinal adult cohorts (E09/E13); paired clothed-body + anthropometry cohort still needed, with body trajectory claims abstained until available. |
| C117 | 0 / Eliminated | Speech/blink articulation adds behavioral biometric risk and expression noise without improving structural prediction beyond C006. |
| C118 | 0 / Eliminated | Fingerprint, dental ID, and iris templates are immutable identity markers irrelevant to soft-tissue/skeletal trajectory prediction and high surveillance risk. |
| C119 | 0 / Eliminated | Retinal, brain-MRI, and eye-lens biometric clocks are high-burden systemic clinical proxies irrelevant to external facial or clothed-body endpoints. |
| C120 | 0 / Eliminated | Capture pose context belongs in C010/C011 calibration while wearable posture monitoring adds burden without validated appearance forecast lift. |
| C121 | 0 / Eliminated | Trichoscopy/phototrichogram/hair-pull tests are clinic-bound or semi-invasive micro-spot measures dominated at home by nonduplicate C016 + C100. |
| C122 | 0 / Eliminated | Nail/hair mineral assays and tooth enamel lines suffer lab contamination, poor temporal resolution, and zero incremental lift over C001 + C023. |
| C123 | 0 / Eliminated | Subjective burning/tanning scales are noisy, reflectance distributions overlap, conditional lift beyond C001/C007 + C087 is unknown, and protected proxy risk rises. |
| C124 | 0 / Eliminated | Repeated self-logged acne/rosacea/alopecia progression suffers reporting error, overlaps C007/C016, and risks clinical dermatological diagnosis creep. |
| C125 | 0 / Eliminated | Operator facial caliper anthropometry requires clinic visits, suffers tissue-compression error, and is replaced at $0 by calibrated C002 + C004 + C010. |
| C126 | 0 / Eliminated | Photo-derived body-fat/composition scores add zero conditional information over C001/C008 pixels while propagating upstream model error. |
| C127 | 0 / Eliminated | Incidental head/neck radiology ratios suffer clinical indication confounding and leak pathology violating non-diagnostic constraints. |
| C128 | 0 / Eliminated | Near-infrared vein/pulse imaging measures transient perfusion rather than slow structural morphology while adding vascular biometric exposure. |
| C129 | 0 / Eliminated | Projecting future occupation/cultural styling encodes socioeconomic and demographic stereotypes rather than biological appearance change. |
| C130 | 68 | **Dev Prior / Cohort Body Normalizer (G/A Body).** Cohort-matched height, weight, and BMI growth standards normalizing C023/C026 trajectories and SITAR maturity priors. |
| C131 | 0 / Eliminated | Injecting future pregnancy, illness, trauma, or treatment prospectively is direct future-oracle leakage (explicit counterfactuals belong in C047/C048). |
| C132 | 0 / Eliminated | Skin conductance, pH, and sebum probes are lab/clinic instruments dominated by acute washing and ambient weather with zero validated multi-year lift. |
| C133 | 0 / Eliminated | Standardized scleral/corneal/arcus photography risks medical diagnosis, suffers specular/WB noise, creates iris-biometric risk, and adds negligible facial lift. |
| C134 | 0 / Eliminated | Craniofacial/orthodontic ICD codes expose sensitive medical/genetic PHI without metric geometry and violate non-diagnostic intake constraints. |
| C135 | 0 / Eliminated | Raw EXIF geolocation, device serials, and persistent cross-session IDs pose severe surveillance/re-identification risks and must be stripped immediately. |
| C136 | 0 / Eliminated | Horoscopes, ABO blood type, and unmechanistic pseudobiomarkers lack reproducible biological mechanisms and fail falsifiable out-of-sample tests. |

---

### Major Agreements, Score Revisions & Confirmed Eliminations

1. **Optical, QC & Capture Anchors (`C001–C016`, `C020`, `C106`):**
   - `C001=100` and `C020=100` stand as mandatory $t_0$ appearance and temporal anchors, with no implication that a single RGB image alone yields validated longitudinal age forecasts.
   - `C010=90` and `C011=90` are strictly distinguished from biological predictors, stripping Round 1’s overclaims of unmeasured perspective inversion (requires known optics and scale) and universal historical-edit detection.
   - `C003=88` (first direct retrospective slope source, strictly gated on genuine `C011`-comparable sessions) slightly leads `C002=86` (projections and occlusion resolution, not automatic metric depth), while `C004` drops to `69` to reflect region-wise reliability, shared session/fusion noise with `C002`, and required drop-group ablation proof beyond RGB/multi-view.
   - Heavy downward recalibrations remove Round 1 overreach on `C006` (`68→51`, expression-associated wrinkles in restricted samples only), `C007` (`78→57`, matched-geometry glare reduction without histology reconstruction or guaranteed marginal lift over `C001`), `C016` (`64→55`, nonduplicate hairline/vertex views with grooming randomization/resampling controls and no clinical hair-disorder inference), and `C106` (`65→50`, visible pre-capture artifact check/retake only—eliminating diet, sleep, sodium, and edema diagnosis).

2. **Growth, Body Composition & Clinical Strata (`C021–C043`, `C063`, `C112`, `C130`):**
   - `C023` (`90→84`) prioritizes SITAR stature and maturation timing while marking facial bone or visible-face transfer as conditional and unvalidated; `C024` (`78→61`) serves strictly as a stature fallback when `C023` is absent.
   - `C026` (`76→69`) and `C028` (`66→55`) are scoped to clothed body contours rather than individualized facial growth, reflecting E01’s null BMI-percentile error variation and E12’s restriction to massive weight loss and perceived age (yielding no general facial weight coefficient).
   - `C063` (`66→40`) shrinks to a coarse voluntary parent-height soft prior for *stature only* when serial `C023` is sparse (if validated, zero relative images/identities). `C130=68` normalizes matched cohort body priors, while `C021=72` is restricted to endpoint-specific temporal baselines with no non-identifiable unconstrained joint age-period-cohort effects.
   - Incorporating Pandey 2026 (`E05`) lifts `C037` (`38→48`) as approved research stratification strictly for the same cephalometric soft-profile endpoints (never general intake or texture). `C034` (`42→25`) narrows to documented clinical hand/wrist bone age in an already-authorized maturity research stratum judged on conditional lift beyond `C023` (never clinical availability as a predictor). `C043` (`55→37`) stays a limited research/coarse local occlusal-support feature without general-intake diagnostic records, `C112` (`78→70`) remains dev-only with widened indication-bias intervals and external validation (avoiding false debiasing guarantees), and `C039`/`C040` remain cut in intake (noting repeated CT research informs anatomy only).

3. **Change-Points, Scenarios, Exposures & Newly Confirmed Cuts (`C046–C100`, `C123`):**
   - `C046` (`80→68`) moves below core capture as a past structural break requiring a date interval with modification amplitude treated as unknown. `C047` (`64→43`) and `C048` (`58→47`) are strictly labeled future scenarios with outcome-specific support only (past weight remains solely in `C026`).
   - Five Round 1 survivors are cleanly cut to `0 / Eliminated`: `C049` (medical/trauma intake replaced by narrow structural timeline breaks in `C046` or abstention), `C050` (minor pubertal sensitivity, noisy recall vs. `C023`, unproved facial transfer), `C059` and `C061` (high sensitive PHI and severe confounding by indication/dose redundant with visible `C026`/`C046`/`C099`), and `C123` (noisy burning/tanning scales, overlapping reflectance distributions, unknown marginal lift over `C001`/`C007` + `C087`, and heightened protected-proxy risk; zero race or geographic imputation allowed).
   - Remaining research/nuisance strata are sharply pared back: `C058` (`54→18`, optional adult-only transition stratification, never production covariate), `C099` (`60→24`, low-priority adult skin resurfacing change-point or supported scenario, no product/regimen histories), `C100` (`55→36`, dye/wig nuisance or cosmetic styling distinct from medical outcomes), `C087` (`70→43`) and `C090` (`72→36`) downgraded to optional adult skin-only research covariates reflecting noisy static history, latent future exposure, dorsal-hand-only RCT scope in `E10`, and observational twin confounding in `E11`.

4. **Corpora, Evaluations & Zero Confirmations (`C005`, `C009`, `C014`, `C108–C116`):**
   - `C111=94` and `C116=93` rise as indispensable consented longitudinal corpora across growth and aging, widening separation from static cross-sectional `C113` (`66→51`, static covariance/calibration only). `C108=59` trains/evaluates separate calibrated ordinal signs with subgroup checks, and `C109=56` restricts blinded human perceived-age panels to held-out vs. forecast evaluation separating chronological plausibility from actual appearance change.
   - `C005` and `C009` remain `0 / Eliminated` as intake signals or guaranteed spend, with the explicit clarification that those professional optical scanners can measure ground-truth outcomes inside separately authorized `C111`/`C116` cohorts without counting as independent home-deployment validation tests. `C014` stays cut as a model conditioning signal while independent blinded identity evaluation is conducted separately.
   - Every Round 1 elimination across the remaining 95 zero entries was re-audited against the original catalog and confirmed unchanged.

---

### Unresolved Scientific & Empirical Gates

There is **no unresolved score disagreement** in the Round 2 ranking. However, four concrete empirical gaps remain unresolved prior to data access and ablation, leaving all stack capability claims **conditional on external validation**:
1. **Clothed-Body Longitudinal Data Gap:** Without an authorized paired longitudinal clothed-body + repeat-anthropometry cohort (`C116`-class), adult/adolescent body trajectory forecasts (`C008`/`C026`/`C028`) must **abstain** rather than borrowing cross-sectional slopes from `C113`.
2. **Stature-to-Face Transfer:** Conditional transfer of `C023` SITAR timing to facial skeletal/surface trajectories vs. chronological age + baseline geometry remains unproved outside specialized orthodontic series.
3. **Marginal Drop-Group Lift (`C004`, `C007`):** Neither smartphone depth nor polarized close-ups have demonstrated out-of-sample longitudinal improvement over well-captured `C001+C002+C010`.
4. **Counterfactual Calibration (`C047`, `C048`, `C099`, `C100`):** Scenario responses lack longitudinal interventional calibration and must be strictly restricted to outcome-specific evidence or abstained.

---

### Critique & Amendments to Sol’s Mathematical & Validation Proposal

Sol’s block-structured latent state $x(a)$, shared-session observation likelihood $y_{js} = h_j(x_a, q_s) + L_j u_s + e_{js}$, and integral transition equation provide a rigorous core architecture. Six mathematical and validation amendments are required before implementation:

1. **Link-Transformed Canonical State & Cross-Block Coupling:** Bounded hair fractions (`C016`), ordinal skin signs (`C108`), positive body girths (`C028`), and 3D shape manifolds cannot obey unconstrained Euclidean additions. Formulate transitions in canonical link/tangent spaces $\tilde{x}_r(a) = g_r(x_r(a))$ (logit, log, template tangent displacements) and introduce explicit cross-block residual/random-effect covariances (coupling mass change to clothed body and submental contour, and maturity to craniofacial growth) rather than independent block noise.
2. **Nonlinear Sensor Operators & Directional Historical Bias (`C003`):** Perspective foreshortening, pose, blur, and exposure scaling act **nonlinearly inside** $h_j(x_a, q_s)$, not solely via additive $L_j u_s$. Keep $L_j u_s$ for shared session/pipeline bias (`C002`+`C004` joint error, `C106` transient state), propagate uncertainty in estimated $q_s$ (`C010`/`C011`), and add a directional domain-shift bias vector $\delta_s$ with variance inflated when historical provenance is absent—because Student-$t$ tails attenuate random outliers but do not fix systematic directional selfie/filter drift. Sessions failing `C011` thresholds must trigger abstention rather than down-weighted fitting.
3. **Latent Future Exposure Marginalization & Unvalidated-$B_r$ Gating:** In the integral $\int_a^{a+h} B_r(s)\big(z_i(s) - z_{\text{ref}}(s)\big)\,ds$, future exposures $z_i(s)$ ($s > a$) are latent in natural forecasts. Marginalizing over an empirical stochastic transition law $P(z_i(a:a+h]\mid z_i(a), a)$ adds path uncertainty that grows non-linearly into predictive variance rather than collapsing to static baseline habits. Any block-exposure sensitivity $B_r$ without external longitudinal proof (e.g., `C087`/`C090` on facial geometry, `C026` on adult facial bone) must be constrained to $B_r \equiv 0$ in production.
4. **Full Posterior Maturity Integration & Damped Regime-Split Random Slopes:** Integrating over the SITAR stature posterior $p(m \mid \text{stature}_{0:a}, \text{age}, \text{sex}, \text{C130})$ rather than plugging in $\hat{m}$ preserves early-adolescent timing uncertainty. Pair this with a smooth sigmoidal maturity gate $w_{\text{grow}}(a,m)\to 0$ decoupling adolescent SITAR parameters from adult aging functions $f_{r,\text{adult}}(a)$, and gate stature-to-face coupling via a learned shrinkage weight tested against age-only curves. Replace unbounded linear random slopes $H_r(h)=h$ (whose variance explodes $\propto h^2$ and mis-models pre- vs. post-PHV deceleration) with GLS/REML-calibrated **damped horizon kernels** $H_r(h)$ split by growth/adult regime, and break the $u_{ir}$ likelihood across any `C046` date interval rather than estimating unknown procedure amplitudes.
5. **Heteroscedastic Process Innovations:** Parameterize $\eta_r(a, a+h \mid q_0, m)$ by starting age regime and horizon (since 5-year variance across peak growth $11\to 16$ differs sharply from $30\to 35$).
6. **Abstention-Audited Validation & Conditional Coverage Calibration:** Enforce nested participant, family/sibling, site, and time splits against zero-change, anchored age-only, and minimum-cost baselines (`C001`+`C020`+`C011`) with clustered CIs on identical held-out subjects. Evaluate selective risk-coverage curves alongside abstention rates so accuracy gains cannot hide behind selective abstention. Calibrate empirical intervals conditionally by horizon $h$ and authorized subgroup/QC strata—recognizing that ordinary split conformal prediction offers only marginal coverage under exchangeability and fails conditional subgroup and external-site transport.

---

### Defensible Numeric Accuracy, Unknown Bounds & Pilot Scope

- **Defensible Evidence Boundaries (Strictly Outcome- & Cohort-Specific):**
  - *Pediatric 3D facial surface (`E01`):* Group trajectory fits tested internally on Koudelová’s Czech longitudinal series achieved **1.70–2.00 mm** registered mean surface distance across **7→12** and **12→17** transitions (with no significant error variation by BMI percentile change); Matthews et al. reported ~**85%** of tested facial surface area and ~**75%** of head surface area within **3 mm** (percentage of surface area, **not** percentage of people).
  - *2D orthodontic cephalometric soft-tissue growth (`E05`, Pandey 2026):* Across **96** subjects from four legacy archives (history through age **14** predicting withheld observations **>20** via 5-fold internal CV across **8** cephalometric soft-tissue dimensions), internal MAE ranged **0.73–2.85 mm**, reported 95% interval coverage ranged **94.1%–99.0%**, and residual SD reductions ranged **3%–42%** by dimension.
  - *Adult midsagittal profile & secular cohort shifts:* Shaweesh et al. (Table 1; **125** total pairs, **30** internally tested over **~10.5 years**, adult Japanese male midsagittal profile only) found mean Fourier SSE improved from **5.206** (persistence) to **3.788** (model) in **17/30** cases with no whole-face metric; Imaizumi et al. (**171** adult Japanese men at ~10 years) and Formby et al. (after age 25 in a selected cohort) establish population/cohort-level outcome-specific shifts rather than individualized 3D face/body predictions.
  - *Adult skin prevention & perceived-age extremes (`E10`–`E12`):* Hughes et al. (`E10`) established relative odds **0.76 [0.59, 0.98]** on **dorsal-hand** silicone microtopography over **4.5 years** (no facial pixel photodamage rate); `E11` smoking comparisons remain observational and confounded; `E12` reflects perceived-age shifts after **massive weight loss** rather than continuous facial coefficients.
- **What Cannot Be Defended:** No transfer of facial/midsagittal millimeter errors into **adult portrait photorealism, clothed body contours, identity verification, or apparent-age accuracy**; no universal cross-ancestry or smartphone deployment accuracy ceiling; and no substitution of cross-sectional (`C113`) or synthetic (`C115`) outputs for matched longitudinal external validation. **Aspirational precision targets must remain separated from validated capability**: both minimal achievable conditional MSE $\mathbb{E}[\operatorname{Var}(Y \mid F)]$ and best achievable $\delta$-accuracy $\mathbb{E}[\sup_a \mathbb{P}(|Y - a| \le \delta \mid F)]$ are **currently unknown** for the proposed stack $F$, and depend heavily on registration format, participant/cohort separation, sensor covariance, change-point gating, and subgroup calibration.
- **Minimum Capture Floor, Privacy & Budget Envelope:** The minimum home face capture floor is **`C001` + `C020` + `C011`**, with additional low-cost views and scales encouraged where feasible; optional personal archives (`C003`), nonduplicate hair/scalp views (`C016`), and cross-polarized close-ups (`C007`) are **never required**. The entire pilot hardware/capture envelope is capped at **$0–$500 atop an existing user device**, excluding participant recruitment, professional clinical hardware purchases, guaranteed dataset development spending, or newly ordered ionizing scans; research DUA costs remain unknown independently of dataset availability. Sensitive media, minors’ data, and authorized clinical strata carry Moderate to Very High privacy sensitivity requiring purpose-specific consent, strict non-diagnostic scope, and zero device serial or geolocation retention (`C135`).
~~~
