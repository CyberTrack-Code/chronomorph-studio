# ChronoMorph Studio

A private portrait workspace with a verified deterministic lighting preview, browser face measurements, and evidence-gated Diffusers and Replicate adapters.

```powershell
npm.cmd ci
npm.cmd run build
npm.cmd start
```

Open `http://127.0.0.1:3000`. The default preview incurs no provider charges and requires no credentials. Live biometric and paid rendering require independently approved model, isolation, and billing evidence.

- [System blueprint and operations manual](./SYSTEM_BLUEPRINT_AND_MANUAL.md)
- [Architecture and primary-source research](./ARCHITECTURE.md)
- [Unedited Gemini Hydrogen debate and source audits](./DEBATE_LOG.md)

The previous implementation remains in Git history. This release uses `/api/studio` and `renderer/` in place of the earlier `/api/jobs`, `/api/session`, and `engine/` contracts. Keep the earlier billing database and provider records for reconciliation. Do not copy its credentials into the new release configuration until the evidence gates in the manual have been met.
