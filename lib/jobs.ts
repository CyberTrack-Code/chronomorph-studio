import { createHmac, randomBytes } from "node:crypto";
import { resolve } from "node:path";
import { Budget, type Outcome } from "./budget";
import { cloudConfig, localConfig, localCall, predictCloud, validatePrediction } from "./adapters";
import { normalize, type Controls, type Mode } from "./controls";
import { billingReceipt } from "./release";
import { StudioError } from "./http";
import { mediaProcess, sanitizePhoto } from "./photos";

const TTL = 300_000;
const STAGES = new Set<Outcome>(["RESERVED", "DISPATCHED", "VERIFYING"]);
const state = globalThis as typeof globalThis & { chronoStudio?: Studio; chronoHashKey?: Buffer };
const fingerprint = (mode: Mode, controls: Controls, images: Buffer[]) => {
  const secret = process.env.STUDIO_FINGERPRINT_KEY || (state.chronoHashKey ??= randomBytes(32));
  const hash = createHmac("sha256", secret).update(JSON.stringify([1, mode, controls]));
  for (const image of images) hash.update(String(image.length) + ":").update(image);
  return hash.digest("hex");
};

type Artifact = { expires: number; photo?: Buffer; score?: number; geometryDrift?: number; error?: string };
class Studio {
  readonly ledger = new Budget();
  private artifacts = new Map<string, Artifact>();
  private active = 0;
  private uploading = 0;
  private ingressTimes: number[] = [];

  constructor() {
    this.ledger.recover();
    const timer = setInterval(() => {
      try { this.maintenance(); }
      catch { console.error("Studio ledger maintenance is temporarily unavailable."); }
    }, 5000);
    timer.unref();
  }

  private maintenance() {
    this.ledger.recover();
    for (const [id, entry] of this.artifacts) if (entry.expires <= Date.now()) this.purge(id);
    const path = process.env.STUDIO_RECEIPT_DIRECTORY;
    if (!path) return;
    for (const row of this.ledger.reconciliations().slice(0, 16)) {
      const receipt = billingReceipt(resolve(path, row.id + ".json"));
      if (receipt?.job === row.id && (!row.provider || receipt.provider === row.provider)) {
        this.ledger.settle(row.id, receipt.provider, receipt.charged);
      }
    }
  }

  async ingress<T>(operation: () => Promise<T>) {
    const now = Date.now();
    this.ingressTimes = this.ingressTimes.filter(time => time > now - 60_000);
    if (this.uploading >= 2 || this.ingressTimes.length >= 20) throw new StudioError("Upload capacity reached.", 429, "INGRESS");
    this.ingressTimes.push(now);
    this.uploading++;
    try { return await operation(); } finally { this.uploading--; }
  }

  get(id: string) {
    const row = this.ledger.get(id);
    if (!row || row.principal !== "operator") throw new StudioError("Render could not be found.", 404, "JOB");
    return row;
  }

  photo(id: string) {
    const row = this.get(id);
    const entry = this.artifacts.get(id);
    if (row.result !== "ACCEPTED" || !entry?.photo || entry.expires <= Date.now()) throw new StudioError("Render expired or was cleared.", 404, "EXPIRED");
    return entry.photo;
  }

  view(id: string) {
    const row = this.get(id);
    const entry = this.artifacts.get(id);
    const status = row.result === "RESERVED" ? "queued" : STAGES.has(row.result) ? "running"
      : row.result === "ACCEPTED" && entry?.photo ? "succeeded" : row.result === "ACCEPTED" ? "expired" : "failed";
    return { id, status, state: row.result, mode: row.mode, score: entry?.score,
      geometryDrift: entry?.geometryDrift, geometryPassed: entry?.geometryDrift !== undefined ? true :
        row.result === "REJECTED" ? null : undefined, error: entry?.error, estimate: row.mode === "cloud" ? cloudConfig()?.estimate : 0 };
  }

  private purge(id: string) {
    this.artifacts.get(id)?.photo?.fill(0);
    this.artifacts.delete(id);
  }

  remove(id: string) {
    if (STAGES.has(this.get(id).result)) throw new StudioError("Wait for the active render to finish.", 409, "ACTIVE");
    this.purge(id);
  }

  async submit(key: string, mode: Mode, controls: Controls, images: Buffer[]) {
    const config = mode === "cloud" ? cloudConfig() : null;
    const input = normalize(controls);
    if (mode === "cloud") {
      if (!config) throw new StudioError("Cloud release and billing policy evidence is missing.", 503, "CLOUD_DISABLED");
      const preflight = await localCall("/preflight", images, input);
      if (!preflight || typeof preflight !== "object" || !("accepted" in preflight) || preflight.accepted !== true ||
          !("profile" in preflight) || preflight.profile !== localConfig()?.release.modelBundle) {
        throw new StudioError("Reference photos failed the release profile preflight.", 422, "PREFLIGHT");
      }
    }
    if (mode === "local" && !localConfig()) throw new StudioError("Local release evidence or worker configuration is missing.", 503, "LOCAL_DISABLED");
    const admission = this.ledger.admit("operator", key, fingerprint(mode, controls, images), mode,
      config?.bound ?? 0, Date.now(), this.active < 1, config?.ceiling);
    if (admission.replay) return { view: this.view(admission.row.id), ownsImages: false };
    const id = admission.row.id;
    this.active++;
    setImmediate(async () => {
      let result: "ACCEPTED" | "REJECTED" | "FAILED" = "FAILED";
      let entry: Artifact = { expires: Date.now() + TTL };
      try {
        if (!this.ledger.dispatch(id)) throw new StudioError("Render admission expired.", 409, "STALE");
        if (mode === "demo") {
          this.ledger.verify(id);
          entry.photo = await mediaProcess(images[0], controls.lighting);
        } else {
          const payload = config
            ? await predictCloud(config, id, images, input, provider => this.ledger.provider(id, provider))
            : await localCall("/predict", images, input);
          this.ledger.verify(id);
          const candidate = validatePrediction(payload, config?.profile);
          const bytes = Buffer.from(candidate.jpeg, "base64");
          try { entry.photo = await sanitizePhoto(bytes, "image/jpeg", process.env.STUDIO_MEDIA_LAUNCHER); }
          finally { bytes.fill(0); }
          entry.score = candidate.cosine;
          entry.geometryDrift = candidate.geometryDrift;
        }
        result = "ACCEPTED";
      } catch (error) {
        if (error instanceof StudioError) {
          entry.error = error.message;
          result = error.status === 422 ? "REJECTED" : "FAILED";
        } else {
          entry = { expires: Date.now() + TTL, error: "The renderer could not complete this job." };
        }
      } finally {
        for (const image of images) image.fill(0);
        entry.expires = Date.now() + TTL;
        try {
          this.ledger.finish(id, result);
          this.artifacts.set(id, entry);
        } catch {
          entry.photo?.fill(0);
          console.error("Studio result could not be committed.");
        } finally {
          this.active--;
        }
      }
    });
    return { view: this.view(id), ownsImages: true };
  }

  status() {
    const cloud = cloudConfig();
    return { ...this.ledger.snapshot(), localEnabled: Boolean(localConfig()), cloudEnabled: Boolean(cloud),
      estimate: cloud?.estimate ?? null, bound: cloud?.bound ?? null };
  }
}
export function studio() { return state.chronoStudio ??= new Studio(); }
