import {setTimeout as delay} from "node:timers/promises";
import {lookup} from "node:dns";
import ipaddr from "ipaddr.js";
import {Agent, fetch as directFetch} from "undici";
import {z} from "zod";
import type {Settings} from "@/lib/contract";
import {config} from "./config";
import {StudioError} from "./security";

const predictionId = z.string().regex(/^[a-z0-9]{1,128}$/);
const prediction = z.object({
  id: predictionId,
  version: z.string(),
  status: z.enum(["starting", "processing", "succeeded", "failed", "canceled", "aborted"]),
  output: z.unknown().optional(),
});
const vector = z.array(z.number().finite()).length(512);
const vectors = z.object({embeddings: z.array(vector).min(1).max(3)});
const jpgData = (photo: Buffer) => "data:image/jpeg;base64," + photo.toString("base64");
const outputHosts = new Set(["replicate.delivery", "pbxt.replicate.delivery"]);
const nat64 = ["64:ff9b::/96", "64:ff9b:1::/48"].map(address => ipaddr.IPv6.parseCIDR(address));
export function isPublicAddress(value: string) {
  if (!ipaddr.isValid(value)) return false;
  const address = ipaddr.process(value);
  return address.range() === "unicast" &&
    !(address instanceof ipaddr.IPv6 && nat64.some(range => address.match(range)));
}
const cdn = new Agent({connect: {
  timeout: 5000,
  lookup(host, options, callback) {
    lookup(host, {all: true, family: options.family, hints: options.hints}, (error, addresses) => {
      if (error || !addresses?.length) return callback(error ?? new Error("Output host did not resolve."), "", 0);
      const publicAddresses = addresses.filter(item => isPublicAddress(item.address));
      if (!publicAddresses.length) return callback(new Error("No public output address."), "", 0);
      if (options.all) callback(null, publicAddresses);
      else callback(null, publicAddresses[0].address, publicAddresses[0].family);
    });
  },
}});

type ByteResponse = {
  ok: boolean;
  headers: {get(name: string): string | null};
  body: ReadableStream<Uint8Array> | import("node:stream/web").ReadableStream<Uint8Array> | null;
};
export async function boundedBytes(response: ByteResponse, maximum: number) {
  if (!response.ok || !response.body) {
    await response.body?.cancel();
    throw new Error("Upstream response failed.");
  }
  if (Number(response.headers.get("content-length")) > maximum) {
    await response.body.cancel();
    throw new Error("Upstream body too large.");
  }
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  try {
    for (;;) {
      const {done, value} = await reader.read();
      if (done) return Buffer.concat(chunks, size);
      size += value.byteLength;
      if (size > maximum) {
        value.fill(0);
        throw new Error("Upstream body too large.");
      }
      chunks.push(value);
    }
  } finally {
    try { await reader.cancel(); } catch { /* Stream already closed or aborted. */ }
    reader.releaseLock();
    chunks.forEach(chunk => chunk.fill(0));
  }
}
async function readJson(response: Response, limit: number) {
  const bytes = await boundedBytes(response, limit);
  try { return JSON.parse(bytes.toString("utf8")) as unknown; }
  finally { bytes.fill(0); }
}

async function engine(path: "/v1/embeddings" | "/v1/render", photos: Buffer[], signal: AbortSignal, settings?: Settings) {
  if (!config.engine) throw new Error("Engine unavailable.");
  const response = await fetch(new URL(path, config.engine), {
    method: "POST", redirect: "error", cache: "no-store", signal,
    headers: {"Content-Type": "application/json", Authorization: "Bearer " + config.engineSecret},
    body: JSON.stringify({photos: photos.map(jpgData), ...(settings ? {settings} : {})}),
  });
  if (response.status === 422) {
    await response.body?.cancel();
    throw new StudioError(422, "Each image needs one clear, well-lit face.");
  }
  return response;
}
export async function embeddings(photos: Buffer[], signal: AbortSignal) {
  const result = vectors.parse(await readJson(await engine("/v1/embeddings", photos, signal), 65_536)).embeddings;
  if (result.length !== photos.length) throw new Error("Verifier returned the wrong number of faces.");
  return result;
}
export function cosine(a: number[], b: number[]) {
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] ** 2;
    normB += b[i] ** 2;
  }
  if (!normA || !normB) throw new Error("Invalid embedding norm.");
  const score = dot / Math.sqrt(normA * normB);
  if (!Number.isFinite(score)) throw new Error("Invalid cosine result.");
  return Math.max(-1, Math.min(1, score));
}

export function allowedOutput(value: unknown) {
  const url = typeof value === "string" ? new URL(value) : null;
  if (!url || url.protocol !== "https:" || url.port || url.username || url.password || !outputHosts.has(url.hostname)) {
    throw new Error("Provider output host is not allowed.");
  }
  return url;
}

export async function localRender(photos: Buffer[], settings: Settings, signal: AbortSignal) {
  return boundedBytes(await engine("/v1/render", photos, signal, settings), 8 * 1024 * 1024);
}

export async function cloudRender(photos: Buffer[], settings: Settings, signal: AbortSignal, reserve: () => void) {
  const api = "https://api.replicate.com/v1/predictions";
  const headers = {Authorization: "Bearer " + config.token, "Content-Type": "application/json"};
  const input = Object.fromEntries(photos.map((photo, index) => ["photo_" + (index + 1), jpgData(photo)]));
  const body = JSON.stringify({version: config.version, input: {...input, settings_json: JSON.stringify(settings)}});
  if (Buffer.byteLength(body) > 3_000_000) throw new StudioError(422, "Cloud inputs exceeded the provider upload limit.");
  let id: string | undefined;
  let terminal = false;
  try {
    signal.throwIfAborted();
    reserve();
    const created = await fetch(api, {
      method: "POST", redirect: "error", cache: "no-store",
      headers: {...headers, "Cancel-After": config.deadline + "s"},
      // Keep this response window open on user cancellation so its prediction ID can be canceled.
      signal: AbortSignal.timeout(15_000), body,
    });
    const reply = await readJson(created, 4_000_000);
    id = z.object({id: predictionId}).safeParse(reply).data?.id;
    signal.throwIfAborted();
    let current = prediction.parse(reply);
    for (;;) {
      signal.throwIfAborted();
      if (current.id !== id || current.version !== config.version) throw new Error("Provider prediction mismatch.");
      terminal = !["starting", "processing"].includes(current.status);
      if (terminal) break;
      await delay(850, undefined, {signal});
      current = prediction.parse(await readJson(await fetch(api + "/" + id, {
        headers, signal, redirect: "error", cache: "no-store",
      }), 4_000_000));
    }
    if (current.status !== "succeeded") throw new Error("Provider render did not complete.");
    return boundedBytes(await directFetch(allowedOutput(current.output), {
      signal: AbortSignal.any([signal, AbortSignal.timeout(12_000)]), redirect: "error", dispatcher: cdn,
    }), 8 * 1024 * 1024);
  } finally {
    if (id && !terminal) {
      try {
        const response = await fetch(api + "/" + id + "/cancel", {
          method: "POST", headers, redirect: "error", cache: "no-store", signal: AbortSignal.timeout(2500),
        });
        await response.body?.cancel();
      } catch { /* The ledger retains the full ceiling for an uncertain dispatch. */ }
    }
  }
}
