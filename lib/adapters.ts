import { z } from "zod";
import { request } from "node:https";
import { readFileSync } from "node:fs";
import type { Conditioning } from "./controls";
import { boundedBody, loopback, StudioError } from "./http";
import { cloudEvidence, localEvidence } from "./release";

export const resultSchema = z.object({
  jpeg: z.string().min(20).max(3_400_000).regex(/^[A-Za-z0-9+/]+={0,2}$/),
  cosine: z.number().min(-1).max(1),
  geometryDrift: z.number().nonnegative().max(10),
  geometryRmsPx: z.number().nonnegative().max(1000), baselineAge: z.number().min(18).max(120),
  referenceIndex: z.number().int().min(0).max(2),
  geometryPassed: z.literal(true), fidelityPassed: z.literal(true), profile: z.string().regex(/^[0-9a-f]{64}$/)
}).strict();

export function validatePrediction(value: unknown, expected = localEvidence()?.modelBundle) {
  const result = resultSchema.safeParse(value);
  if (!result.success || result.data.profile !== expected) {
    throw new StudioError("The renderer did not return an accepted result for this release profile.", 422, "GATE");
  }
  return result.data;
}

export function localConfig() {
  const release = localEvidence();
  const token = process.env.STUDIO_WORKER_TOKEN;
  const ca = process.env.STUDIO_WORKER_CA;
  const cert = process.env.STUDIO_WORKER_CLIENT_CERT;
  const key = process.env.STUDIO_WORKER_CLIENT_KEY;
  if (!release || !token || token.length < 32 || !ca || !cert || !key) return null;
  const origin = loopback(process.env.DIFFUSERS_URL || "https://127.0.0.1:8123", "https");
  return { release, origin, token, ca, cert, key };
}

export function cloudConfig() {
  const policy = cloudEvidence();
  const token = process.env.REPLICATE_API_TOKEN;
  return policy && token && localConfig() ? { ...policy, token } : null;
}

export async function localCall(path: "/preflight" | "/predict", images: Buffer[], controls: Conditioning, primaryIndex?: number) {
  const config = localConfig();
  if (!config) throw new StudioError("The approved local renderer is unconfigured.", 503, "LOCAL_DISABLED");
  const body = JSON.stringify({ images: images.map(image => image.toString("base64")), controls, primaryIndex });
  return new Promise<unknown>((resolve, reject) => {
    const failure = () => reject(new StudioError("The authenticated local renderer is unavailable.", 502, "LOCAL_WORKER"));
    let count = 0;
    const chunks: Buffer[] = [];
    const connection = request(new URL(path, config.origin), {
      method: "POST", ca: readFileSync(config.ca), cert: readFileSync(config.cert), key: readFileSync(config.key),
      rejectUnauthorized: true, minVersion: "TLSv1.3", agent: false,
      signal: AbortSignal.timeout(path === "/preflight" ? 135_000 : 360_000),
      headers: { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(body), "X-Worker-Auth": config.token }
    }, response => {
      response.on("error", failure);
      response.on("data", (chunk: Buffer) => {
        count += chunk.length;
        if (count > 4_000_000) { chunk.fill(0); response.destroy(); failure(); }
        else chunks.push(chunk);
      });
      response.on("close", () => { for (const chunk of chunks) chunk.fill(0); });
      response.on("end", () => {
        if (response.statusCode === 422) {
          reject(new StudioError("The reference or candidate failed the release profile gates.", 422, "GATE"));
          return;
        }
        if (response.statusCode !== 200) { failure(); return; }
        const answer = Buffer.concat(chunks, count);
        try { resolve(JSON.parse(answer.toString("utf8"))); } catch { failure(); }
        finally { answer.fill(0); }
      });
    });
    connection.on("error", failure);
    connection.end(body);
  });
}

const responseSchema = z.object({
  id: z.string().regex(/^[a-zA-Z0-9_-]{1,100}$/),
  status: z.enum(["starting", "processing", "succeeded", "failed", "canceled", "aborted"]),
  version: z.string(), input: z.object({ request_id: z.uuid() }), output: z.unknown()
});
const root = "https://api.replicate.com/v1/predictions";

export async function predictCloud(config: NonNullable<ReturnType<typeof cloudConfig>>, id: string,
  images: Buffer[], controls: Conditioning, onProvider: (id: string) => void) {
  const headers = { Authorization: "Bearer " + config.token, "Content-Type": "application/json" };
  const deadline = Date.now() + (config.seconds + 15) * 1000;
  async function call(url: string, init?: RequestInit) {
    const remaining = deadline - Date.now();
    if (remaining <= 0) throw new Error("Deadline exceeded");
    const response = await fetch(url, { ...init, headers: { ...headers, ...init?.headers }, redirect: "error",
      signal: AbortSignal.timeout(Math.min(remaining, 15_000)) });
    if (!response.ok) { void response.body?.cancel(); throw new Error("Provider response"); }
    const bytes = await boundedBody(response.body, 4_000_000);
    try { return responseSchema.parse(JSON.parse(bytes.toString("utf8"))); }
    finally { bytes.fill(0); }
  }
  try {
    let result = await call(root, {
      method: "POST", headers: { "Cancel-After": config.seconds + "s" },
      body: JSON.stringify({
        version: config.model,
        input: { request_id: id, photos_json: JSON.stringify(images.map(image => image.toString("base64"))), controls_json: JSON.stringify(controls) }
      })
    });
    if (result.version !== config.model || result.input.request_id !== id) throw new Error("Provider correlation");
    onProvider(result.id);
    const remote = result.id;
    while (result.status === "starting" || result.status === "processing") {
      if (result.version !== config.model) throw new Error("Provider version");
      await new Promise(resolve => setTimeout(resolve, 1250));
      result = await call(root + "/" + remote);
      if (result.id !== remote || result.input.request_id !== id) throw new Error("Provider ID");
    }
    if (result.version !== config.model) throw new Error("Provider version");
    if (result.status === "succeeded") return result.output;
    if (result.status === "failed") throw new StudioError("The cloud candidate was rejected or failed.", 422, "CLOUD_RESULT");
  } catch (error) {
    if (error instanceof StudioError && error.code === "CLOUD_RESULT") throw error;
  }
  throw new StudioError("Cloud request could not be confirmed. Its hold remains in the ledger.", 502, "CLOUD_UNCERTAIN");
}
