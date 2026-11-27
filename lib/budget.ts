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
  private memoryOnly: boolean;
  constructor(path = process.env.STUDIO_DB || resolve(".studio", "ledger.sqlite")) {
    this.memoryOnly = path === ":memory:";
    if (path !== ":memory:") mkdirSync(dirname(path), { recursive: true });
    this.db = new DatabaseSync(path, { timeout: 5000 });
    this.db.exec(`
      PRAGMA temp_store=MEMORY;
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
      CREATE INDEX IF NOT EXISTS jobs_open ON studio_jobs(phase,expires) WHERE phase<>'FINAL';
      CREATE INDEX IF NOT EXISTS jobs_charged ON studio_jobs(charged,bound) WHERE charged>0;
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
    catch (error) {
      try { this.db.exec("ROLLBACK"); } catch { /* Preserve original failure. */ }
      throw error;
    }
  }
  private event(id: string, label: string, held = 0, spent = 0, now = Date.now()) {
    this.db.prepare("INSERT INTO studio_events(job_id,event,held_delta,spent_delta,created) VALUES (?,?,?,?,?)")
      .run(id, label, held, spent, now);
  }
  snapshot() {
    const row = this.db.prepare(`
      SELECT (SELECT COALESCE(SUM(charged),0) FROM studio_jobs WHERE charged>0) AS spent,
             (SELECT COALESCE(SUM(bound),0) FROM studio_jobs WHERE phase<>'FINAL') AS held,
             (SELECT COUNT(*) FROM studio_jobs WHERE phase<>'FINAL' AND mode='cloud' AND phase IN ('DISPATCHING','DISPATCHED','UNKNOWN')) AS pending,
             (SELECT COUNT(*) FROM studio_jobs WHERE charged>0 AND charged>bound) AS overruns
    `).get() as { spent: number; held: number; pending: number; overruns: number };
    return { ...row, cap: CAP };
  }
  get(id: string) {
    return this.db.prepare("SELECT * FROM studio_jobs WHERE id=?").get(id) as JobRow | undefined;
  }
  private recoverReservations(now: number) {
    const expired = this.db.prepare(`SELECT * FROM studio_jobs WHERE phase<>'FINAL' AND expires<=?
      AND (phase IN ('RESERVED','DISPATCHING') OR (phase='DISPATCHED' AND result IN ('DISPATCHED','VERIFYING')))`)
      .all(now) as unknown as JobRow[];
    for (const job of expired) {
      const isFree = job.mode !== "cloud" || job.phase === "RESERVED";
      const phase = isFree ? "FINAL" : job.phase === "DISPATCHING" ? "UNKNOWN" : job.phase;
      this.db.prepare("UPDATE studio_jobs SET phase=?,result='FAILED',charged=? WHERE id=?")
        .run(phase, isFree ? 0 : null, job.id);
      this.event(job.id, job.phase === "RESERVED" ? "EXPIRED_BEFORE_DISPATCH" : "EXPIRED_AFTER_DISPATCH",
        isFree ? -job.bound : 0, 0, now);
    }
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
      this.event(id, "RESERVED", bound, 0, now);
      return { row: this.get(id)!, replay: false };
    });
  }
  dispatch(id: string, duration = 900_000) {
    return this.tx(() => {
      const now = Date.now();
      const job = this.get(id);
      if (job?.mode === "cloud" && (this.snapshot().pending || this.snapshot().overruns)) return false;
      if (this.db.prepare(`UPDATE studio_jobs SET phase='DISPATCHING',result='DISPATCHED',expires=?
          WHERE id=? AND phase='RESERVED' AND expires>?`).run(now + duration, id, now).changes !== 1) return false;
      this.event(id, "DISPATCHING", 0, 0, now);
      return true;
    });
  }
  provider(id: string, remote: string) {
    if (!/^[a-zA-Z0-9_-]{1,100}$/.test(remote)) throw new StudioError("Invalid provider identifier.", 502, "PROVIDER");
    this.tx(() => {
      const now = Date.now();
      const count = this.db.prepare(`UPDATE studio_jobs SET provider=?,phase='DISPATCHED'
        WHERE id=? AND mode='cloud' AND phase='DISPATCHING' AND expires>?`).run(remote, id, now).changes;
      if (count !== 1) throw new StudioError("Provider job could not be attached.", 409, "PROVIDER_STATE");
      this.event(id, "PROVIDER_ATTACHED");
    });
  }
  verify(id: string) {
    this.tx(() => {
      const now = Date.now();
      const changed = this.db.prepare(`UPDATE studio_jobs SET result='VERIFYING'
        WHERE id=? AND result='DISPATCHED' AND expires>?
          AND (phase='DISPATCHED' OR (phase='DISPATCHING' AND mode<>'cloud'))`).run(id, now).changes;
      if (changed !== 1) throw new StudioError("Render is outside its verification window.", 409, "VERIFY_STATE");
      this.event(id, "VERIFYING", 0, 0, now);
    });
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
    return this.db.prepare("SELECT id,provider,bound FROM studio_jobs WHERE phase IN ('DISPATCHED','UNKNOWN') ORDER BY created")
      .all() as unknown as { id: string; provider: string | null; bound: number }[];
  }
  settle(id: string, provider: string, amount: number) {
    if (!Number.isSafeInteger(amount) || amount < 0 || amount > 9_000_000_000_000) throw new StudioError("Invalid billed amount.", 422);
    return this.tx(() => {
      const job = this.get(id);
      if (!job || (job.provider !== null && job.provider !== provider) ||
          !["DISPATCHED","UNKNOWN"].includes(job.phase) ||
          !["ACCEPTED","REJECTED","FAILED"].includes(job.result)) return false;
      const other = this.db.prepare("SELECT id FROM studio_jobs WHERE provider=? AND id<>?").get(provider, id);
      if (other) return false;
      this.db.prepare("UPDATE studio_jobs SET phase='FINAL',charged=?,reconciled=?,provider=? WHERE id=?").run(amount, Date.now(), provider, id);
      this.event(id, "SETTLED", -job.bound, amount);
      return true;
    });
  }
  close() { this.db.close(); }

  clearPrivate(principal: string, now: number, onlyId?: string) {
    if (!this.memoryOnly) throw new Error("Private clearing requires a memory-only ledger.");
    return this.tx(() => {
      const matches = this.db.prepare(`SELECT id FROM studio_jobs
        WHERE principal=? AND phase='FINAL' AND created<=? AND (? IS NULL OR id=?)`)
        .all(principal,now,onlyId??null,onlyId??null) as unknown as {id:string}[];
      for (const {id} of matches) {
        this.db.prepare("DELETE FROM studio_events WHERE job_id=?").run(id);
        this.db.prepare("DELETE FROM studio_jobs WHERE id=?").run(id);
      }
      return matches.map(row => row.id);
    });
  }
}
