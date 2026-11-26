import {mkdirSync} from "node:fs";
import {dirname} from "node:path";
import {DatabaseSync} from "node:sqlite";

export class Ledger {
  private db: DatabaseSync;
  constructor(path: string) {
    if (path !== ":memory:") mkdirSync(dirname(path), {recursive: true, mode: 0o700});
    this.db = new DatabaseSync(path);
    this.db.exec("PRAGMA busy_timeout=5000; PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;");
    this.db.exec("CREATE TABLE IF NOT EXISTS exposure (dispatch TEXT PRIMARY KEY, micros INTEGER NOT NULL CHECK (micros > 0), created_at INTEGER NOT NULL) STRICT");
  }
  total() {
    const row = this.db.prepare("SELECT COALESCE(SUM(micros), 0) AS amount FROM exposure").get();
    return Number(row?.amount);
  }
  reserve(id: string, micros: number, cap: number) {
    if (!Number.isSafeInteger(micros) || !Number.isSafeInteger(cap) ||
        micros < 1 || cap < micros || cap > 500_000_000) return false;
    this.db.exec("BEGIN IMMEDIATE");
    try {
      const accepted = this.total() <= cap - micros &&
        this.db.prepare("INSERT OR IGNORE INTO exposure VALUES (?, ?, ?)").run(id, micros, Date.now()).changes === 1;
      this.db.exec("COMMIT");
      return accepted;
    } catch (error) {
      this.db.exec("ROLLBACK");
      throw error;
    }
  }
  close() { this.db.close(); }
}
