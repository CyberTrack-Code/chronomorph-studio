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

The workstation opens in **Live 60Hz Preview**. Set your source age, climate and habits in **Step 1: Scenario & Baseline Setup**. Confirm consent to enable personal portrait intake, or use the bundled example defaults to proceed without supplying a personal image. **Step 2: Portrait Intake** accepts JPEG, PNG and WebP and strips metadata during intake. After a portrait loads, **Step 3: Interactive Playground** provides the age timeline, live scenario controls, inspection tools and Generate HD. **Clear Session** returns you to Step 1.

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

The native launcher runs the staged GPU worker in a capability-free AppContainer and passes the frame through inherited pipes. A separate local process samples adapter memory from the PCI address alone. Stage the interpreter, pinned models and renderer code after making changes.

```powershell
.venv\Scripts\python.exe scripts\stage_hd_runtime.py
npm.cmd run build:native
```

The native sandbox canary takes the physical GPU ordinal from the fresh HIP discovery result. The opt-in browser soak reports adapter samples, WebGL application work and animation-frame cadence. `CHRONOMORPH_HD_PRESENT=1` opens Chrome and waits for document focus before recording visible compositor timing during denoising in each run. Set `CHRONOMORPH_HD_SYNC=1` to measure with synchronous WebGL completion as well.

```powershell
powershell.exe -NoProfile -File scripts\hd-sandbox-canary.ps1 -GpuOrdinal 0
$env:CHRONOMORPH_NATIVE_LIVE_HD='1'
npm.cmd run test:native
Remove-Item Env:CHRONOMORPH_NATIVE_LIVE_HD
$env:CHRONOMORPH_HD_SOAK='1'
$env:CHRONOMORPH_HD_PRESENT='1'
node --test --test-name-pattern='50 consecutive accepted' tests/workstation-integration.mjs
```

The native soak keeps the workstation's WebView2 window in use and runs the restricted GPU worker for each requested render. Run the visible 60 Hz scrub qualification on the active RX 9070 XT display at a refresh rate of at least 60 Hz. Optional loss-checked compositor traces are saved per render in `.runtime/qualification/`.

The signed qualification wrapper supports `-V2Windows -MaximumBlur` for both trusted-drag windows and the maximum scenario render. On a build containing the full-signal harness, enable `-V2Pairs` for the synthetic warmup and three alternating pairs. The native source canary exposes the same harness through `CHRONOMORPH_NATIVE_LIVE_HD=1` and `CHRONOMORPH_NATIVE_V2_PAIRS=1`. Save its output and pass it to `scripts/qualify-v2-pairs.py` to check directional strength, settled WDDM baselines, peak deltas, and worker exit.

`CHRONOMORPH_PREVIEW_DRIVER=1` enables the RX 9070 XT browser process memory diagnostic and records the editable WebGL mount timestamp. `scripts/qualify-v2-preview-residency.py` evaluates the fixed preview and atlas extents using D3D11 texture lifecycle events and DxgKrnl allocation and page-in events from a WPR GPU capture. The resource trace and process-wide diagnostic have different measurement scopes.

```powershell
$env:CHRONOMORPH_NATIVE_LIVE_HD='1'
$env:CHRONOMORPH_NATIVE_PRESENT='1'
$env:CHRONOMORPH_NATIVE_SOAK_RUNS='50'
$env:CHRONOMORPH_NATIVE_TRACE='1'
npm.cmd run test:native
```

## Signed offline release

The v2.0 release bundle contains the self-contained Windows x64 launcher, private Node workstation host, fixed WebView2, isolated CPython 3.12.10, and the pinned model assets. The installer verifies the Ed25519 manifest with its embedded release key and checks each payload file before starting Python. It installs the wheel closure from the bundled `requirements.lock` with `--no-index --require-hashes`. Each installation store records the highest accepted signed build epoch, and each installer embeds its minimum epoch.

Use the release binary and public-key fingerprint from the authenticated release channel. Keep the signing key in the operator's protected Windows profile. The build script takes a new epoch, a new bundle directory under `.runtime`, and validated local Node, fixed WebView2, Python ZIP, and self-contained launcher inputs.

The published public pin is `release/installer/release-signing.pub` in the authenticated project repository. Compare the detached-signed bootstrap digest with that repository's pin through an independently trusted checkout. Install into a Windows-profile directory that other accounts cannot modify. The current Windows account, its profile permissions, and the OS form the local trust boundary.

Bootstrap verification depends on the integrity of that separately authenticated checkout and the published pin. A compromised checkout can substitute both the key and the installer. The installer threat model assumes the checkout used for bootstrapping is trusted. Downgrade checks rely on epoch records in the installation store. Restoring the entire Windows profile from an older backup can restore those records to their earlier state. If the signing key is suspected compromised, stop distributing installers pinned to it. Publish a replacement pin through the independently authenticated project channel, rebuild the verifier and installer with that pin, and issue a new build epoch above the last trusted one. Verify the new bootstrap against the replacement pin before opening it. Previously distributed offline installers retain their embedded key and cannot receive a revocation automatically. Recover from a suspect installation on a trusted machine or Windows profile. The Epoch 8 qualification tested signature, tampering, stale-epoch and recorded-downgrade rejection. Compromised-key recovery is an operator procedure.

The offline recovery rehearsal in `release/rehearse-recovery.py` uses two ephemeral signing keys, a bumped minimum epoch, the signed payload, and a disposable installation store beneath `%LOCALAPPDATA%`. The replacement installer checks its embedded pin and epoch floor before opening the store, including when the old installation record has been restored or is absent. If a trusted replacement installer rejects malformed epoch metadata, quarantine the affected store and install into a fresh directory. The rehearsal verifies every installed signed payload file again after activation.

The installer runs a native startup canary before publishing the version directory and its epoch receipt in one rename. If startup fails, the new version is discarded and a prior installation remains available. Forward recovery uses an independently approved content revision at or above the installed revision and a new signed release epoch.

The current installer embeds an independently approved payload ancestry and explicit revocations from `release/installer/release-content-policy.json`. The installer recomputes the tree digest from the signed path, size and SHA-256 records, checks its revision and parent against that ancestry, then verifies the actual files. An authorized manifest signing key cannot relabel a revoked tree or authorize new ancestry in this installer. Obtain the bootstrap and its expected digest through an independently authenticated project checkout. An operator who accepts a substituted bootstrap also accepts its embedded policy.

An Epoch 10 installed launcher verifies the detached manifest signature, the linked installation receipt and every installed file before it opens the loopback server or WebView2. The signed package also carries an inventory derived from the locked wheel records so files expanded during installation receive the same startup checks. Qualification output is written outside the installed tree. `ChronoMorph.exe --verify-installation` runs the same startup checks and exits without opening the studio.

The studio window opens after startup verification reads approximately 20.6 GB. Allow about 22 seconds on the qualification PC for the first launch from a fresh installation tree. Three independent unbuffered copies took 19.821–21.947 seconds in the verifier. Immediate repeat launches took 6.083–6.444 seconds. Each first pass took 3.09–3.41 times as long as its paired repeat. Windows caches were left intact. Two verification-only processes started together each passed in 24.866 seconds.

The current launcher source displays a native verification window while checking the signature and installed files. The existing signed Epoch 10 bundle carries the earlier launcher.

The product trusts the local installation owner and OS. The launcher checks for reparse points and refuses changed files and sharing violations before opening the studio. Installed files must stay protected from other writers throughout startup and operation. The rendering worker has read-only access to installed model files and holds read-share handles on verified model inputs during processing.

Use `--stage-only` to compute the payload digest before signing. Record the reviewed digest and its parent in the independent content policy, then use `--seal-staged --epoch … --content-revision … --key …`. The staging command uses local inputs and requires no signing key.

For the offline bundle, publish the native project for `win-x64` with `--self-contained true -p:ChronoMorphInstalledBuild=true`, then pass its output to `--native`. The `--webview` directory must directly contain `msedgewebview2.exe`. The release public key is embedded in both the bootstrap and the installed launcher. A key rotation therefore rebuilds both before authorizing the new payload revision.

```powershell
.venv\Scripts\python.exe scripts\fetch_release_wheels.py
npm.cmd run build
dotnet publish launcher/ChronoMorph.csproj -c Release -r win-x64 --self-contained true -o .runtime/release-input/native
.venv\Scripts\python.exe scripts\build_offline_release.py --help
```

For the clean-install qualification, run the test from elevated Windows PowerShell. It creates an isolated temporary installation store and removes its own per-program firewall rules after the test. The expected checks are outbound denial, a loopback Next.js response, an edited native WebView2 render, and the GPU AppContainer canary. The wrapper records each failed gate, completes the independent checks and rule cleanup, and exits with failure if any gate failed.

```powershell
powershell.exe -NoProfile -File scripts/verify-offline-release.ps1 -Bundle .runtime/release-epoch-8 -Epoch 8 -TrustedPointer -MaximumBlur
```

### Display and evidence limits

The app opens on 30 Hz displays and shows the refresh rate in its title bar below 60 Hz. The display and callback cadence can fall to approximately 33.7 ms there. Visible 60 Hz qualification stops at startup below 60 Hz or when Windows cannot report the refresh rate. Hardware qualification covers the tested Windows 11 Pro 26300 and RX 9070 XT configuration at 300 Hz. During the epoch 4 render, Chromium's software-replayed pointer measured 12.159 ms p95 from input generation to display feedback. One of 712 intervals took 41.210 ms. The trace placed 17.900 ms between handing input toward the renderer main thread and the start of processing. Chromium logged a further 17.840 ms from the compositor's swap request to GPU post-submit. The underlying cause of both delays remains unconfirmed. USB input and optical display response need a separate measurement.

The installed epoch 6 candidate recorded 720 presented drag intervals during the maximum-blur render. It measured 9.899 ms p95 and 21.996 ms maximum, with zero intervals above 33.4 ms. A separate elevated run verified outbound denial, working loopback and firewall rule removal. Its opt-in native timing check failed to read negative Chromium display IDs. Independent parsing found one interval above 33.4 ms, with a 35.205 ms maximum and 13.049 ms p95 across 725 samples.

For epoch 7, the workstation applies AboveNormal CPU priority to its native UI and private WebView2 browser, renderer and GPU processes. The restricted ROCm render worker runs at BelowNormal. The visible canary reports one second of warm-up separately from the following 15-second timing window and keeps the same drag pressed across both. The window requires at least 720 presented drag intervals, p95 at or below 16 ms and zero intervals above 33.4 ms. The trace records both signed and unsigned Chromium display IDs.

The signed epoch 7 local run recorded 906 measured intervals at 12.832 ms p95 and 22.119 ms maximum. The elevated run verified outbound denial, loopback and rule removal, and the same blur and wrinkle fixture produced accepted HD. Its 906 measured intervals had p95 of 16.256 ms and a maximum of 32.961 ms. The validator rejected the elevated timing result under the 16 ms p95 limit.

Epoch 8 applies High priority to the private WebView2 and native UI processes. The restricted ROCm worker stays BelowNormal. The portrait controls coalesce rapid range edits into the existing animation callback. Under Windows Firewall outbound blocks, the signed candidate measured 6.520 ms p95 and 9.690 ms maximum over 1,038 input intervals during a 17-second measurement at 300 Hz, with zero above 33.4 ms. The capture records the preceding one-second warm-up separately. The elevated maximum-blur render and separate GPU AppContainer canary also passed. ActiveStore contained zero qualification rules afterward. The archived 50-job runs measure longer rendering sequences, and the separate 60-second desktop Edge developer-host diagnostic produced seven correlated pairs, too few for a sustained input latency result.

The signed workstation starts through its native launcher. The bundled Next.js standalone preview remains available over loopback. The browser developer-host diagnostic is outside the release support matrix. It previously recorded intermittent Chromium throttling during concurrent HD work, including one solid-panel run with the glass filter disabled. The trigger remains unconfirmed. The archived native soak completed 50 jobs with zero compositor intervals over 33.4 ms. The interface follows the system's reduced-transparency preference.

The Epoch 8 Python transcript records 20 current passes and 140 deselections. The archived transcript records the 140 parameterized gain and cleanup passes separately. The epoch 4 clean install ran an independent native startup canary and an edited ROCm render under Windows outbound firewall rules. The adapter-wide 13,500 MiB limit measures graphics memory. The separate 16 GiB Windows Job Object limit measures committed process memory. The archived native soak reached 11,605 MiB and 13.565 GiB on those respective measures.

The signed Epoch 10 elevated max-blur run peaked at 11,127 MiB of adapter-wide memory. Two later spot runs began at roughly 4,100 MiB of existing adapter usage and peaked at 12,206 and 12,191 MiB. The first spot measurement failed the canary's 12,200 MiB engineering target and the repeat passed. Both stayed within the product's 13,500 MiB limit, produced an accepted image, and released all Torch allocations and reservations. The spot measurements describe those runs on the qualification PC. Temperature and ECC telemetry are unavailable for the archived soak.

Background blur uses a separate foreground mask to preserve the eyes, nostrils and mouth. Under defocus, the worker can reduce the denoised residual and rerun the full independent face and regional-detail verifier. The installed epoch 6 fixture at 1,000 blur ticks and +500 wrinkle ticks produced accepted HD detail. It measured 11,476 MiB peak adapter usage, zero final Torch allocated and reserved bytes, 0.995116 SFace similarity and 0.009924 cranial RMS.

- [Interactive production specification](./PRODUCTION_INTERACTIVE_MASTERPLAN.md)
- [Longitudinal signal evidence](./SIGNAL_RANKING_MATRIX.md)
- [Build audits and verification record](./DEBATE_LOG.md)

The earlier browser preview remains available for regression work through `npm run start:preview`. The desktop window uses its own local entry point.
