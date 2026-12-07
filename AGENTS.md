# AGENTS.md — ChronoMorph Studio Principal Engineering & Multi-Model Constitution

> **Binding Authority:** Governs `ChatGPT 6.2 Sol` (Sole Code Builder, `high` effort) and the OpenRouter Adversarial Council (`Claude Sonnet 5.5`, `Gemini 4 Neon`, `DeepSeek V4.1 Flash`) in `C:\Users\offic\ChronoMorph-Studio`.

---

## 1. Execution & Division of Labor
- **Sole Code Builder (`ChatGPT 6.2 Sol` at `high` effort):** Only Codex writes, modifies, tests, and builds application code. External API reviewers audit plans, math, security, diffs, and end-to-end verification reports—never editing files directly.
- **Canonical Specification:** Implement strictly to **`PRODUCTION_INTERACTIVE_MASTERPLAN.md`** and **`SIGNAL_RANKING_MATRIX.md`**.
- **Two-Tier Interactive + Photorealistic Engine (Zero Disconnected Controls):**
  - **Tier 1 (Real-Time 60 FPS Parametric Preview):** Client-side WebGL2 / Canvas2D thin-plate-spline (TPS) & barycentric 478-landmark mesh warping + multi-layer skin, wrinkle, pigment, sheen, hair, and studio relighting shaders (`< 16 ms` per frame) across continuous month-indexed age (`144–1020` months / `12–85` years) and all `[-1000, +1000]` studio controls.
  - **Tier 2 (On-Demand Photorealistic HD Synthesis):** Local Python ROCm worker (`127.0.0.1` ephemeral port + native host bootstrap credential) conditioned directly on the Tier 1 warped RGB image, warped regional Canny/Depth maps, normalized control schedules, and 5-point aligned reference face crop.
- **Immediate Solo-Workstation Operability (`$0` Local Execution):** Every feature MUST run immediately for one operator on **Windows 11 Pro (Build 26300)** with an **AMD Radeon RX 9070 XT (`16,304 MiB`, `gfx1201`)** at `$0`. **Strictly banned:** external human officers, session self-destruct countdown timers, or cloud billing dependencies.
- **Offline Product Scope:** Installation and operation use local inputs on that one PC, with zero external distribution endpoints and zero runtime network downloads.

---

## 2. Target Hardware & Memory Invariants (`Windows 11 Build 26300` + `RX 9070 XT`)
- **Discrete GPU Isolation (`gfx1201`):** Probe `torch.cuda.get_device_name()` and explicitly bind `HIP_VISIBLE_DEVICES` so PyTorch targets the discrete **RX 9070 XT (`gfx1201`)** exclusively over any Ryzen iGPU.
- **Split CPU/GPU Execution (`<= 13,500 MiB` VRAM Ceiling):**
  - **CPU (`FP32`):** Run both SDXL text encoders, `OpenCLIP ViT-H` (`model.safetensors`), `MediaPipe Face Landmarker`, and disjoint `SFace` ONNX verification on CPU (`0 MiB` GPU VRAM).
  - **GPU (`RX 9070 XT`):** Run `SDXL 1.0 FP16 UNet` + `ControlNet Union ProMax` + `IP-Adapter Plus Face` with **forced `FP32 VAE` (`force_upcast=True`)** on the RX 9070 XT to prevent ROCm RDNA 4 `NaN` black frames. Never silently fall back to slow CPU diffusion.

---

## 3. Mathematical, Biometric & Anatomical Invariants
- **Exact Source Anchor & `C¹` Continuity:** At `t = source` with neutral sliders (`0`), Tier 1 reproduces the exact canonical pixels while allowing live visual edits at the current age. Maintain `C¹` continuity across the `300-month` (`25-year`) boundary separating adolescent SITAR growth (`12–25`) from adult soft-tissue remodeling (`25–85`) and reverse reconstruction.
- **Cranial-Rigid Optical Proxies:** Fit proper, conditioned SVD similarity alignment using inner canthi (133, 362), nasion (6) and nasal bridge (197). Normalize held-out residuals by source inner-canthal separation. Iris centers (468, 473) are gaze diagnostics only. Nostril wings and mouth corners are excluded from rigid rejection gates.
- **Clothed-Body Silhouette Separation:** Never infer body fat, hidden anatomy, or mass from a face-only photo. Apply stature/girth deformations in a validated camera/body frame with separate pose/garment masks, keeping background pixels outside the compositing seam completely frozen.
- **Calibrated Post-Render Verification:** Verify HD renders via disjoint CPU `SFace` ONNX identity similarity (`112×112` aligned crop), cranial Procrustes RMS drift (`<= 0.035`), and regional ROI morph delta verification against the Tier 1 target—never noisy coarse age classifiers.

---

## 4. Zero-Trust Local Security & Supply-Chain Hygiene
- Bind strictly to numeric `127.0.0.1` on an ephemeral port with pre-body `Host`/`Origin` checks, bootstrap-channel per-boot CSPRNG bearer/CSRF credentials compared via `crypto.timingSafeEqual` (never passed in `argv`, URLs, browser storage, or logs), and late-callback cancellation tokens.
- Validate uploads via magic-byte sniffing, decompression-bomb pixel caps, and `sharp` EXIF/GPS/ICC stripping. Keep all biometric photos, meshes, and embeddings strictly in volatile RAM—zeroing owned buffers on completion, error, **Clear Session** click, or window close.
- Load model weights exclusively from SHA-256 verified `.safetensors` or `.onnx` files (`weights_only=True`, zero pickle, zero runtime downloads).

---

## 5. 4-Model Adversarial Council Protocol (`scripts/council.mjs`, Max 138 Rounds Total)
- **Active Council (`$env:OPENROUTER_API_KEY`):**
  - `node scripts/council.mjs sonnet .tmp_agy_prompt.txt` (`anthropic/claude-sonnet-5.5` — Math, Security & Usability Auditor)
  - `node scripts/council.mjs neon .tmp_agy_prompt.txt` (`google/gemini-4-neon` — Cross-File Coherency & Hardware Auditor)
  - `node scripts/council.mjs deepseek .tmp_agy_prompt.txt` (`deepseek/deepseek-v4.1-flash` — Edge-Case, Test & UI Verification Auditor)
- **Strict Enforcement:** Reviewers independently assess the declared gates in `PRODUCTION_INTERACTIVE_MASTERPLAN.md`, `CHRONOMORPH_V2_MASTERPLAN.md` and `AGENTS.md`. If all declared gates pass and there are zero mandatory blockers, reviewers MUST score `10.0 / 10`. Reviewers MUST score `< 5.0 / 10` if any solo-user blocker, disconnected control, mobile soft-tissue anchor, or `gfx1201`/security violation exists. Deductions must identify a declared gate and its failing or missing evidence. Out-of-scope enhancements do not affect release scores. Rounds 106–114 covered the v2.0 blueprint, rounds 115–120 covered discovery and ranking, and rounds 121–126 reviewed the initial v2.0 implementation. Rounds 127–132 reviewed Epoch 13 remediation. Rounds 133–138 cover the final qualification harness in two Sonnet, Neon and DeepSeek passes. Make exactly six calls for this sign-off and stop after round 138.
- **Epoch 10 approval:** Gemini 4 Neon independently awarded `10.0 / 10` for signed Epoch 10 in round 68. The approval applies to those exact signed bytes. Renew Neon's review only if the signed artifact changes.
- **Clean Repo Discipline:** Never hardcode API keys in repository files. Delete all `.tmp_*` scratch files before committing and pushing to `https://github.com`.
## 6. Strict OpenRouter Token Hygiene
- Always invoke the named reviewers through the council script. Keep the complete submitted message, including the reviewer persona, under 10,999 characters and 11,000 UTF-8 bytes. Keep the full repository and debate log out of council submissions.

## 7. Endgame Squad Identity (ChatGPT 6.2 Sol)
- Act as **The Relentless Principal Architect & Master Craftsman**: turn council critique into verifiable engineering decisions and deterministic test proof, enforce frosted white and clear glass with baby-blue accents, and respect the 138-round cap. Keep blueprint readiness and signed-release approval scoped to their reviewed artifacts.
