# ChronoMorph Studio

A local Windows workstation for month-indexed appearance illustrations, portrait edits, and clothed silhouette studies. The launcher opens a private WebView2 window and an ephemeral loopback listener.

```powershell
npm.cmd ci
npm.cmd run provision:vision
npm.cmd run build
npm.cmd run build:native
npm.cmd start
```

The connected provisioning command stages the MediaPipe task and verifies its digest alongside the four local WASM artifacts. Workstation startup uses staged assets. The launcher looks for a bundled runtime or the installed Windows WebView2 folder at version 158.0.4370.45. Supply `CHRONOMORPH_WEBVIEW_RUNTIME` to select another local folder for commissioning.

**Local HD commissioning**

Use Windows x64 Python 3.12 with AMD's Torch 2.13.0 and torchvision 0.28.0 ROCm 10.0.0 builds installed in `.venv`. The worker also supports a bundled Python at `.runtime/python/python.exe`. The version profile is in [hd_runtime.py](./renderer/hd_runtime.py).

For the existing development environment, install the workstation-specific packages in an overlay to preserve the earlier renderer's versions.

```powershell
.venv\Scripts\python.exe -m pip install --target .runtime/hd-packages --no-deps diffusers==0.36.0 transformers==4.57.6 mediapipe==0.10.32 huggingface-hub==0.36.0 tokenizers==0.22.2
.venv\Scripts\python.exe -m pip install --target .runtime/hd-packages --no-deps httpx==0.28.1 anyio==4.12.1 httpcore==1.0.9 matplotlib==3.10.8
```

```powershell
.venv\Scripts\python.exe scripts\setup_models.py --download
.venv\Scripts\python.exe scripts\setup_models.py
$env:CHRONOMORPH_LIVE_SFACE='1'
.venv\Scripts\python.exe -m pytest -q
$env:CHRONOMORPH_LIVE_HD='1'
node --test --test-name-pattern='HD comparison freezes' tests/workstation-integration.mjs
```

The explicit download stages the pinned upstream artifacts in `model-assets/workstation`. Check upstream terms for the intended use before packaging or redistribution. The worker reads local bytes only. **Generate HD** freezes the current preview and labels the outcome as a canonical comparison, a parametric illustration, or a local ROCm illustration that passed engineering checks. The live HD test requires a generated output and reports fallback as a test failure.

- [Interactive production specification](./PRODUCTION_INTERACTIVE_MASTERPLAN.md)
- [Longitudinal signal evidence](./SIGNAL_RANKING_MATRIX.md)
- [Build audits and verification record](./DEBATE_LOG.md)

The earlier browser preview remains available for regression work through `npm run start:preview`. The desktop window uses its own local entry point.
