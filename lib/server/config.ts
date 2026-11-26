import {z} from "zod";
import {estimateDefault} from "@/lib/contract";

const money = (name: string, fallback: number, min = 1) => {
  const raw = process.env[name];
  const value = raw === undefined ? fallback : /^\d+$/.test(raw) ? Number(raw) : NaN;
  return z.number().int().min(min).max(500_000_000).parse(value);
};
const operator = process.env.STUDIO_OPERATOR_TOKEN || "";
const engineSecret = process.env.STUDIO_ENGINE_TOKEN || "";
const proxySecret = process.env.STUDIO_PROXY_TOKEN || "";
const origin = new URL(process.env.STUDIO_ORIGIN || "http://127.0.0.1:3000");
const engine = process.env.STUDIO_ENGINE_URL ? new URL(process.env.STUDIO_ENGINE_URL) : null;
if (origin.href !== origin.origin + "/" ||
    (origin.protocol !== "https:" && !(origin.protocol === "http:" && origin.hostname === "127.0.0.1"))) {
  throw new Error("STUDIO_ORIGIN must be the exact loopback HTTP or authenticated HTTPS origin.");
}
if (engine && (engine.protocol !== "http:" || engine.hostname !== "127.0.0.1" ||
    engine.href !== engine.origin + "/")) {
  throw new Error("STUDIO_ENGINE_URL must be a loopback HTTP origin.");
}
const version = process.env.REPLICATE_VERSION || "";
const token = process.env.REPLICATE_API_TOKEN || "";
const estimate = money("STUDIO_ESTIMATE_MICROS", estimateDefault);
const ceiling = money("STUDIO_CEILING_MICROS", 0, 0);
const rate = money("STUDIO_PROVIDER_MICROS_PER_SECOND", 0, 0);
const cap = money("STUDIO_BUDGET_MICROS", 500_000_000);
const deadline = Number(process.env.STUDIO_CLOUD_DEADLINE_SECONDS ?? 60);
const threshold = z.number().min(0.5).max(0.99).parse(Number(process.env.STUDIO_IDENTITY_THRESHOLD ?? 0.8));

export const config = {
  origin, operator, proxySecret, engine, engineSecret, version, token, estimate, ceiling,
  cap, deadline, threshold,
  ledger: process.env.STUDIO_LEDGER_PATH || ".data/spend.sqlite",
  get authConfigured() {return operator.length >= 32 && (origin.protocol !== "https:" || proxySecret.length >= 32);},
  get local() {return this.authConfigured && !!engine && engineSecret.length >= 32 && process.env.STUDIO_LOCAL_RENDER !== "0";},
  get cloud() {
    return this.authConfigured && !!engine && engineSecret.length >= 32 &&
      /^[a-f0-9]{64}$/.test(version) && !!token && Number.isInteger(deadline) &&
      deadline >= 5 && deadline <= 180 && rate > 0 &&
      ceiling >= Math.max(estimate, rate * deadline) && ceiling <= cap;
  },
};
