# ChronoMorph Studio

A local Windows workstation for month-indexed appearance illustrations, portrait edits, and clothed silhouette studies. The launcher opens a private WebView2 window and an ephemeral loopback listener.

```powershell
npm.cmd ci
npm.cmd run provision:vision
npm.cmd run build
npm.cmd run build:native
npm.cmd start
```

The connected provisioning command stages the MediaPipe task and verifies its digest alongside the four local WASM artifacts. Workstation startup uses staged assets. The launcher looks for a bundled runtime or the installed Windows WebView2 folder at version 158.0.4370.33. Supply `CHRONOMORPH_WEBVIEW_RUNTIME` to select another local folder for commissioning.

- [Interactive production specification](./PRODUCTION_INTERACTIVE_MASTERPLAN.md)
- [Longitudinal signal evidence](./SIGNAL_RANKING_MATRIX.md)
- [Build audits and verification record](./DEBATE_LOG.md)

The earlier browser preview remains available for regression work through `npm run start:preview`. The desktop window uses its own local entry point.
