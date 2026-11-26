# ChronoMorph Studio

ChronoMorph is a private, single-operator portrait studio for exploring how appearance could change. Upload one to three photos of the same consenting adult, set a target age or adjust facial fullness, definition, hydration, hair and lighting, then compare the original and projection using the split canvas. Use a front-facing photo first. Secondary angles inform identity conditioning and verification.

## Run the studio

Requires Node.js 24 or later. From the repository root run:

```powershell
npm ci
npm run dev
```

Open [the local studio](http://127.0.0.1:3000). The sample canvas works immediately. It uses two generated illustrative portraits and shows a blank identity score. For a production build, run `npm run build` followed by `npm start`. Use one long-lived Node process. The queued jobs, sessions and results live in that process, so a restart discards them.

## Enable local rendering

Use Python 3.12. CUDA or a compatible ROCm PyTorch build substantially reduces inference time. CPU inference can exceed the request deadline. The Local Mode badge is the external API cost, excluding hardware and electricity.

1. Copy `.env.example` to `.env.local`. For each of `STUDIO_OPERATOR_TOKEN` and `STUDIO_ENGINE_TOKEN`, generate a separate token with `node -e "console.log(require('node:crypto').randomBytes(32).toString('hex'))"`. Keep them outside version control. The operator token unlocks the studio in the browser. The engine token is shared only by Next.js and the sidecar.
2. Prepare the model files below. Use compatible, revision-pinned files from a trusted distributor, verify the upstream checksums and licensing, then record the local SHA-256 manifest. During npm install, the postinstall script fetches the pinned MediaPipe Face Landmarker float16 v1 task and verifies its hash. Copy public/vision/face_landmarker.task to the engine model directory.
3. Set the matching engine token, model directory and rights declaration in the sidecar environment. The Python sidecar reads process environment variables. Next.js reads `.env.local`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r engine/requirements-render.txt
$env:STUDIO_MODEL_ROOT = (Resolve-Path .\model-assets).Path
$env:STUDIO_MODEL_RIGHTS = "research"
$env:STUDIO_ENGINE_PORT = "7010"
# Set STUDIO_ENGINE_TOKEN in this shell to the same value used in .env.local.
.\.venv\Scripts\python.exe engine/manifest.py .\model-assets
.\.venv\Scripts\python.exe engine/server.py
```

On Unix-like systems, use `python3.12`, `.venv/bin/python`, and shell exports. Image features are deliberately unavailable until model weights, credentials and a reachable engine are installed.

### Model directory

```text
model-assets/
  sha256.json
  face_landmarker.task
  models/arcface/
    detector.onnx
    recognizer.onnx
  sd15/
    model_index.json
    ... Diffusers-compatible SD 1.5 components including the safety checker
  controlnet/
    ... SD 1.5 Canny ControlNet config and Safetensors weights
  faceid/
    faceid.safetensors
```

Use an InsightFace-compatible detector and ArcFace 512-feature recognizer. Example research components include the detector and recognizer from the same InsightFace model pack, the Stable Diffusion 1.5 Diffusers snapshot, the SD 1.5 Canny ControlNet, and the plain SD 1.5 IP-Adapter FaceID checkpoint. Preserve the source licenses and obtain explicit rights for your intended use and cloud distribution. Public InsightFace checkpoints are generally restricted to noncommercial research. `STUDIO_MODEL_RIGHTS=licensed` records an operator declaration. For trusted official FaceID weights supplied as a PyTorch archive, `engine/convert_faceid.py SOURCE OUTPUT` uses weights-only loading to produce the Safetensors file.

- [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)
- [InsightFace model licenses](https://github.com/deepinsight/insightface/blob/master/README.md#license)
- [Diffusers FaceID conditioning](https://huggingface.co/docs/diffusers/using-diffusers/ip_adapter)
- [SD 1.5 Canny ControlNet](https://huggingface.co/lllyasviel/control_v11p_sd15_canny)

## Enable cloud rendering

The Replicate adapter targets an operator-owned, pinned model version of the supplied `engine/predict.py` Cog entry point. Package licensed assets for that model at the configured `STUDIO_MODEL_ROOT` and set its model rights declaration. Apply the model's cloud distribution terms before publishing it. Deployment, billing, compute, and model files are provisioned separately. Only the operator-approved photos and render settings go to Replicate. The local Python sidecar still verifies results. For a verifier-only sidecar, install `engine/requirements.txt` and set `STUDIO_LOCAL_RENDER=0` in both processes.

Set `REPLICATE_VERSION` to the 64-character version hash and `REPLICATE_API_TOKEN` to a server-side token for that model. The expected input is `photo_1`, optional `photo_2` and `photo_3`, plus `settings_json`. The output is one file URL on Replicate's delivery hosts. Verify the account's actual pricing for the chosen hardware and billing model, including private-model startup and idle charges. Configure the three integer microdollar settings:

| Setting | Purpose |
| --- | --- |
| `STUDIO_ESTIMATE_MICROS` | Display estimate per render. The default of 8,000 means $0.008 and should be replaced after measuring the actual model. |
| `STUDIO_PROVIDER_MICROS_PER_SECOND` | Provider price per second for the selected model and hardware. |
| `STUDIO_CEILING_MICROS` | Conservative up-front debit, at least the maximum of the estimate and configured rate times provider deadline. Include applicable overhead. |

`STUDIO_BUDGET_MICROS` defaults to $500 and accepts a lower cap. Use one persistent ledger per provider account and keep it out of transient storage. The ledger holds a dispatch ID, maximum provisioned microdollars and timestamp. It debits the full ceiling atomically before a single dispatch and retains it across timeouts, failed requests, cancellations and restarts. The studio uses this total to decide whether to admit more work. Provider billing can include charges beyond an individual prediction deadline. Monitor the provider's account cost controls and billing, and keep separate deployment and licensing costs within your total budget. [Replicate billing](https://replicate.com/docs/topics/billing/) Â· [Prediction deadlines](https://replicate.com/docs/topics/predictions/create-a-prediction/) Â· [Replicate data retention](https://replicate.com/docs/topics/predictions/data-retention/)

## Identity measurement

The browser alignment overlay runs MediaPipe locally and displays 468 mesh points and pixel-normalized ratios. The server recomputes geometry from canonical JPEGs. It uses the geometry and appearance settings to build a face-region Canny ControlNet input, applies deterministic image-space edits for facial shape, hydration and lighting, and steers generation with normalized settings and a pooled FaceID embedding. Age, hair styling and focal-length appearance also use constrained prompt conditioning. A focal-length control changes generated appearance rather than calculating optics from a 3D head. Facial fullness and muscle adjustments target the visible face and jaw.

The local verifier detects exactly one face, checks the reference angles against one another, and compares each angle against the output. The UI displays the lowest ArcFace cosine similarity multiplied by 100. A threshold of 0.8 gates release of the image by default. A similarity score measures model embedding agreement. It does not establish 80â€“90% identity accuracy or predict someone's actual future appearance. Benchmark same-person and different-person reference pairs, across lighting, pose, demographics and age ranges, before choosing a production threshold.

## Privacy and deployment

- Bind the app and sidecar to `127.0.0.1`. API sessions are signed, time-limited, revocable and browser-bound through an HttpOnly cookie. Use a dedicated machine account and trust local applications on the same loopback host.
- For remote access, use an authenticated TLS proxy. Set the exact HTTPS `STUDIO_ORIGIN`, preserve the public Host, strip any inbound `X-ChronoMorph-Proxy` and inject the configured secret. Keep both upstream listeners private, disable request and response buffering and caching, set a maximum request body of about 19 MB and reject unexpected upstream hosts. Keep local ports reserved for their intended processes.
- The web app limits multipart size, image decode dimensions and worker concurrency. It auto-orients and converts raster inputs to metadata-free sRGB JPEGs. Results are session-scoped and expire five minutes after completion. Original browser files and any explicitly downloaded output stay under browser or user control.
- Owned buffers are cleared when practical. Language runtimes, native code, OS swap and managed cloud workers can retain internal copies. Cloud uploads and generated outputs follow the provider's own storage and retention rules. A cancellation removes the result from the studio and requests provider cancellation when the prediction ID is known.

## API and verification

`GET /api/session` returns readiness and the current budget estimate. `POST /api/session` uses the operator token to issue a session cookie. `DELETE /api/session` revokes it. `POST /api/jobs` accepts one to three repeated `photos` parts and one JSON `payload` part. It returns a queued job with an opaque ID. Poll `GET /api/jobs/{id}` for the status and measured score. Fetch `GET /api/jobs/{id}/result` while the result is available. `DELETE /api/jobs/{id}` cancels or clears the job. See `lib/contract.ts` for the exact input and output types.

```powershell
npm run lint
npm run typecheck
npm test
npm run build
npm run test:e2e
py -3.12 -m unittest discover -s engine
```

The production HTTP suite uses a deterministic isolated model adapter. Integration and model accuracy are separate checks. The tests do not start a paid prediction.

## Sample artwork

The built-in ImageGen tool created the original illustrative diptych. The approved portrait halves are saved as `public/samples/reference.webp` and `public/samples/projection.webp`.

> Create a photoreal editorial diptych asset for a dark precision portrait studio app. Landscape 1536x1024 canvas split into EXACT equal 768px left and right photos with seamless center boundary, no borders or text. Identical centered framing in each half, same fictional early thirties Mediterranean woman with dark shoulder-length wavy hair, chest-up with a black high-neck soft shirt, direct eye contact, confident neutral expression, deep cool slate studio backdrop and softly dramatic cinematic key light with faint cool rim. Left image age 32, right image the same woman envisioned at age 52 with natural expression lines, subtle gray at temples and mature skin texture. Eyes and nose in the EXACT same positions relative to each half, match pose, lighting, background and clothing for before/after overlay. Both faces centered at y 43%, naturally textured photographic capture, subtle analog grain. No makeup glamour retouching, no interface elements, no watermark.
