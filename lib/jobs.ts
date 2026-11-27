import { createHmac, randomBytes } from "node:crypto";
import { resolve } from "node:path";
import { Budget, type Outcome } from "./budget";
import { cloudConfig, localConfig, localCall, predictCloud, validatePrediction } from "./adapters";
import { defaults, keys, normalize, resolveConditioning, type Controls, type Mode } from "./controls";
import { compileAgeTrajectory, FIRST_MONTH, LAST_MONTH, renderAgeFrame } from "./age-trajectory";
import { billingReceipt } from "./release";
import { StudioError } from "./http";
import { mediaProcess, sanitizePhoto } from "./photos";

import { summarizeIntake, type Intake } from "./trajectory";

const TTL = 300_000;
const STAGES = new Set<Outcome>(["RESERVED", "DISPATCHED", "VERIFYING"]);
const state = globalThis as typeof globalThis & { chronoStudio?: Studio; chronoHashKey?: Buffer };
const fingerprint = (mode: Mode, controls: Controls, images: Buffer[], intake?: Intake) => {
  const secret = process.env.STUDIO_FINGERPRINT_KEY || (state.chronoHashKey ??= randomBytes(32));
  const hash = createHmac("sha256", secret).update(JSON.stringify([2, mode, controls, intake]));
  for (const image of images) hash.update(String(image.length) + ":").update(image);
  return hash.digest("hex");
};

type Artifact = { expires: number; photo?: Buffer; score?: number; geometryDrift?: number; geometryRmsPx?: number; baselineAge?: number; referenceIndex?: number; error?: string };
class Studio {
  readonly ledger = new Budget();
  private readonly personal = new Budget(":memory:");
  private owners = new Map<string,{session:string;expires:number}>();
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
    this.personal.recover();
    for (const [id, owner] of this.owners) {
      if (owner.expires <= Date.now()) {
        for (const removed of this.personal.clearPrivate(owner.session, Date.now() - TTL, id)) {
          this.owners.delete(removed);
          this.purge(removed);
        }
      }
    }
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

  get(id: string, session?: string) {
    const owner = this.owners.get(id);
    const row = owner ? (session && owner.session === session ? this.personal.get(id) : undefined) : this.ledger.get(id);
    if (!row) throw new StudioError("Render could not be found.", 404, "JOB");
    return row;
  }

  photo(id: string, session?: string) {
    const row = this.get(id,session);
    const entry = this.artifacts.get(id);
    if (row.result !== "ACCEPTED" || !entry?.photo || entry.expires <= Date.now()) throw new StudioError("Render expired or was cleared.", 404, "EXPIRED");
    return entry.photo;
  }

  view(id: string, session?: string) {
    const row = this.get(id,session);
    const entry = this.artifacts.get(id);
    const status = row.result === "RESERVED" ? "queued" : STAGES.has(row.result) ? "running"
      : row.result === "ACCEPTED" && entry?.photo ? "succeeded" : row.result === "ACCEPTED" ? "expired" : "failed";
    return { id, status, state: row.result, mode: row.mode, score: entry?.score,
      geometryDrift: entry?.geometryDrift, geometryRmsPx: entry?.geometryRmsPx, baselineAge: entry?.baselineAge,
      referenceIndex: entry?.referenceIndex, geometryPassed: entry?.geometryDrift !== undefined ? true :
        row.result === "REJECTED" ? null : undefined, error: entry?.error, estimate: row.mode === "cloud" ? cloudConfig()?.estimate : 0 };
  }

  private purge(id: string) {
    this.artifacts.get(id)?.photo?.fill(0);
    this.artifacts.delete(id);
  }

  remove(id: string, session?: string) {
    if (STAGES.has(this.get(id,session).result)) throw new StudioError("Wait for the active render to finish.", 409, "ACTIVE");
    this.purge(id);
  }

  clearSession(session: string) {
    for (const [job,owner] of this.owners) {
      if (owner.session === session && STAGES.has(this.get(job,session).result)) {
        throw new StudioError("Wait for the active private render to finish.",409,"ACTIVE");
      }
    }
    for (const job of this.personal.clearPrivate(session,Date.now())) {
      this.owners.delete(job);
      this.purge(job);
    }
  }

  async inspect(images: Buffer[], controls: Controls) {
    const result = await localCall("/preflight",images,normalize(controls));
    if (!result || typeof result !== "object" || !("profile" in result) || result.profile !== localConfig()?.release.modelBundle ||
        !("baselineAge" in result) || typeof result.baselineAge !== "number" || !Number.isFinite(result.baselineAge)) {
      throw new StudioError("An apparent-age estimate is unavailable.",422,"BASELINE");
    }
    return {baselineAge: result.baselineAge};
  }

  async submit(key: string, mode: Mode, controls: Controls, images: Buffer[], intake?: Intake, session?: string) {
    const config = mode === "cloud" ? cloudConfig() : null;
    const input = normalize(controls);
    const privateRun = Boolean(intake && session);
    const ledger = privateRun ? this.personal : this.ledger;
    const chronology = intake ? summarizeIntake(intake.visits) : undefined;
    if (mode === "cloud" && intake) throw new StudioError("Clear local intake before any cloud submission.", 422, "INTAKE_LOCAL");
    if (mode === "cloud") {
      if (!config) throw new StudioError("Cloud release and billing policy evidence is missing.", 503, "CLOUD_DISABLED");
      const preflight = await localCall("/preflight", images, input);
      if (!preflight || typeof preflight !== "object" || !("accepted" in preflight) || preflight.accepted !== true ||
          !("profile" in preflight) || preflight.profile !== localConfig()?.release.modelBundle) {
        throw new StudioError("Reference photos failed the release profile preflight.", 422, "PREFLIGHT");
      }
    }
    if (mode === "local" && !localConfig()) throw new StudioError("Local release evidence or worker configuration is missing.", 503, "LOCAL_DISABLED");
    const admission = ledger.admit(privateRun ? session! : "operator", key, fingerprint(mode, controls, images, intake), mode,
      config?.bound ?? 0, Date.now(), this.active < 1, config?.ceiling);
    if (admission.replay) return { view: this.view(admission.row.id,session), ownsImages: false };
    const id = admission.row.id;
    if (privateRun) this.owners.set(id,{session:session!,expires:Date.now()+900_000});
    this.active++;
    setImmediate(async () => {
      let result: "ACCEPTED" | "REJECTED" | "FAILED" = "FAILED";
      let entry: Artifact = { expires: Date.now() + TTL };
      try {
        if (!ledger.dispatch(id)) throw new StudioError("Render admission expired.", 409, "STALE");
        if (mode === "demo") {
          ledger.verify(id);
          const primary = chronology?.latest ?? 0;
          const encoded = Buffer.from(JSON.stringify(resolveConditioning(input).effective)).toString("base64url");
          const render = () => mediaProcess(images[primary], "matrix:" + encoded);
          const referenceMonth = intake?.visits[primary].ageMonths;
          const known = chronology?.latest !== undefined && referenceMonth != null &&
            referenceMonth >= FIRST_MONTH && referenceMonth <= LAST_MONTH;
          const selected = known ? renderAgeFrame<Buffer | Promise<Buffer>>({
            canonical: images[primary],
            trajectory: compileAgeTrajectory({ referenceMonth }).evaluate(controls.age * 12),
            hasOtherEdits: keys.some(field => field !== "age" && controls[field] !== defaults[field]),
            render,
          }) : render();
          entry.photo = selected === images[primary] ? Buffer.from(selected) : await selected;
          entry.referenceIndex = primary;
        } else {
          const payload = config
            ? await predictCloud(config, id, images, input, provider => ledger.provider(id, provider))
            : await localCall("/predict", images, input, chronology?.latest);
          ledger.verify(id);
          const candidate = validatePrediction(payload, config?.profile);
          const bytes = Buffer.from(candidate.jpeg, "base64");
          try { entry.photo = await sanitizePhoto(bytes, "image/jpeg", process.env.STUDIO_MEDIA_LAUNCHER); }
          finally { bytes.fill(0); }
          entry.score = candidate.cosine;
          entry.geometryDrift = candidate.geometryDrift;
          entry.geometryRmsPx = candidate.geometryRmsPx;
          entry.baselineAge = candidate.baselineAge;
          entry.referenceIndex = candidate.referenceIndex;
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
        const owner = this.owners.get(id);
        if (owner) owner.expires = entry.expires;
        try {
          ledger.finish(id, result);
          this.artifacts.set(id, entry);
        } catch {
          entry.photo?.fill(0);
          console.error("Studio result could not be committed.");
        } finally {
          this.active--;
        }
      }
    });
    return { view: this.view(id,session), ownsImages: true };
  }

  status() {
    const cloud = cloudConfig();
    return { ...this.ledger.snapshot(), localEnabled: Boolean(localConfig()), cloudEnabled: Boolean(cloud),
      estimate: cloud?.estimate ?? null, bound: cloud?.bound ?? null };
  }
}
export function studio() { return state.chronoStudio ??= new Studio(); }
