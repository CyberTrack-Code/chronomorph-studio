import {randomUUID} from "node:crypto";
import type {PublicJob, StudioStatus, Submission} from "@/lib/contract";
import {config} from "./config";
import {normalizeImage} from "./images";
import {Ledger} from "./ledger";
import {cloudRender, cosine, embeddings, localRender} from "./providers";
import {StudioError} from "./security";

const queueTtl = 75_000;
const resultTtl = 5 * 60_000;
const maxActive = 3;
const maxJobs = 24;
type Job = PublicJob & {
  owner: string; payload: Submission; photos: Buffer[]; image: Buffer | null;
  expires: number; controller: AbortController;
};

class Jobs {
  private jobs = new Map<string, Job>();
  private active: Job | null = null;
  private ingress = 0;
  private db?: Ledger;

  constructor() { setInterval(() => this.sweep(), 5000).unref(); }
  private ledger() { return this.db ??= new Ledger(config.ledger); }
  status(authenticated: boolean): StudioStatus {
    return {
      authenticated, authConfigured: config.authConfigured, local: config.local, cloud: config.cloud,
      estimate: config.estimate, ceiling: config.ceiling, cap: config.cap, threshold: config.threshold,
      encumbered: authenticated && config.cloud ? this.ledger().total() : 0,
    };
  }
  private countActive() {
    return Array.from(this.jobs.values()).filter(job => job.status === "queued" || job.status === "running").length +
      (this.active && !this.jobs.has(this.active.id) ? 1 : 0);
  }
  admitUpload() {
    this.sweep();
    if (this.ingress >= 2 || this.jobs.size + this.ingress >= maxJobs ||
        this.countActive() + this.ingress >= maxActive) {
      throw new StudioError(429, "The render queue is full. Try again shortly.");
    }
    this.ingress++;
    return () => { this.ingress--; };
  }
  submit(owner: string, payload: Submission, photos: Buffer[]) {
    if (!config[payload.mode]) throw new StudioError(503, "This render mode is not configured.");
    if (payload.mode === "cloud") {
      if (!payload.cloudConsent || payload.approvedCeiling !== config.ceiling) {
        throw new StudioError(400, "Confirm cloud processing and the current budget reserve.");
      }
      if (this.ledger().total() > config.cap - config.ceiling) throw new StudioError(409, "The app budget cap has been reached.");
    }
    const id = randomUUID();
    const job: Job = {
      id, owner, payload, photos, image: null, controller: new AbortController(), mode: payload.mode,
      status: "queued", estimatedMicros: payload.mode === "cloud" ? config.estimate : 0, score: null,
      result: null, message: null, expires: Date.now() + queueTtl,
    };
    this.jobs.set(id, job);
    const snapshot = this.public(job);
    void this.drain();
    return snapshot;
  }
  public(job: Job): PublicJob {
    return {
      id: job.id, mode: job.mode, status: job.status, estimatedMicros: job.estimatedMicros,
      score: job.score, result: job.result, message: job.message,
    };
  }
  find(owner: string, id: string) {
    this.sweep();
    const job = this.jobs.get(id);
    if (job?.owner !== owner) throw new StudioError(404, "Render expired or was not found.");
    return job;
  }
  remove(job: Job) {
    this.jobs.delete(job.id);
    job.controller.abort();
    if (job !== this.active) this.clearInput(job);
    job.image?.fill(0);
    job.image = null;
  }
  removeOwner(owner: string) {
    for (const job of this.jobs.values()) if (job.owner === owner) this.remove(job);
  }
  private clearInput(job: Job) {
    job.photos.forEach(photo => photo.fill(0));
    job.photos.length = 0;
  }
  private sweep() {
    const now = Date.now();
    for (const job of this.jobs.values()) {
      if (job.expires <= now && job.status !== "running") this.remove(job);
    }
  }
  private async drain() {
    if (this.active) return;
    this.sweep();
    const job = Array.from(this.jobs.values()).find(item => item.status === "queued");
    if (!job) return;
    this.active = job;
    job.status = "running";
    const signal = AbortSignal.any([job.controller.signal, AbortSignal.timeout(job.mode === "local" ? 180_000 : (config.deadline + 35) * 1000)]);
    let refs: number[][] = [];
    let candidate: Buffer | undefined;
    let verified: number[] | undefined;
    try {
      refs = await embeddings(job.photos, AbortSignal.any([signal, AbortSignal.timeout(12_000)]));
      for (let i = 0; i < refs.length; i++) {
        for (let j = i + 1; j < refs.length; j++) {
          if (cosine(refs[i], refs[j]) < config.threshold) throw new StudioError(422, "The reference angles are too dissimilar. Try clearer photos of one person.");
        }
      }
      signal.throwIfAborted();
      const raw = job.mode === "local" ? await localRender(job.photos, job.payload.settings, signal) :
        await cloudRender(job.photos, job.payload.settings, signal, () => {
          if (!this.ledger().reserve(job.id, config.ceiling, config.cap)) throw new StudioError(409, "The app budget cap has been reached.");
        });
      try { candidate = await normalizeImage(raw); }
      finally { raw.fill(0); this.clearInput(job); }
      [verified] = await embeddings([candidate], AbortSignal.any([signal, AbortSignal.timeout(12_000)]));
      const score = Math.min(...refs.map(item => cosine(item, verified!)));
      signal.throwIfAborted();
      job.score = Math.round(Math.max(0, score) * 1000) / 10;
      if (score < config.threshold) {
        job.status = "rejected";
        job.message = "The render fell below the identity threshold. Try smaller adjustments.";
      } else {
        job.status = "completed";
        job.image = candidate;
        job.result = "/api/jobs/" + job.id + "/result";
        candidate = undefined;
      }
    } catch (error) {
      job.status = error instanceof StudioError && error.status === 422 ? "rejected" : "failed";
      job.message = error instanceof StudioError ? error.message :
        signal.aborted ? "The render was canceled or exceeded its time limit." : "The render engine or identity verifier could not complete this request.";
    } finally {
      refs.forEach(item => item.fill(0));
      verified?.fill(0);
      candidate?.fill(0);
      this.clearInput(job);
      job.expires = Date.now() + resultTtl;
      this.active = null;
      void this.drain();
    }
  }
}
const globals = globalThis as typeof globalThis & {studioJobs?: Jobs};
export const jobs = globals.studioJobs ??= new Jobs();
