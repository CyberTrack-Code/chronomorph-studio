import { createHash, timingSafeEqual, randomBytes } from "node:crypto";

export class StudioError extends Error {
  constructor(message: string, public status = 400, public code = "STUDIO_REQUEST") { super(message); }
}
export const MAX_FILE = 8 * 1024 * 1024;
export const MAX_REQUEST = 3 * MAX_FILE + 32 * 1024;
const local = globalThis as typeof globalThis & { studioBootProof?: string };
const boot = local.studioBootProof ??= randomBytes(32).toString("base64url");
const digest = (value: string) => createHash("sha256").update(value).digest();
export const equal = (left: string, right: string) => timingSafeEqual(digest(left), digest(right));
export const requestProof = () => boot;

export function loopback(value: string, protocol: "http" | "https") {
  const match = new RegExp("^" + protocol + "://127\\.0\\.0\\.1:(\\d{1,5})$").exec(value);
  if (!match || Number(match[1]) < 1 || Number(match[1]) > 65535 ||
    String(Number(match[1])) !== match[1]) {
    throw new StudioError("A fixed numeric loopback origin with an explicit port is required.", 503, "LOOPBACK");
  }
  return new URL(value);
}

export async function boundedBody(body: ReadableStream<Uint8Array> | null, limit: number, timeout = 15000) {
  if (!body) throw new StudioError("Request body is empty.");
  const reader = body.getReader();
  const chunks: Uint8Array[] = [];
  const expire = AbortSignal.timeout(timeout);
  const cancel = () => { void reader.cancel().catch(() => {}); };
  expire.addEventListener("abort", cancel, { once: true });
  let bytes = 0;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (expire.aborted) throw new StudioError("Upload deadline expired.", 408, "DEADLINE");
      if (done) break;
      bytes += value.byteLength;
      if (bytes > limit) {
        value.fill(0);
        cancel();
        throw new StudioError("Request exceeds the byte limit.", 413, "BYTES");
      }
      chunks.push(value);
    }
    return Buffer.concat(chunks, bytes);
  } finally {
    expire.removeEventListener("abort", cancel);
    for (const chunk of chunks) chunk.fill(0);
    reader.releaseLock();
  }
}

export function json(data: unknown, status = 200) {
  return Response.json(data, { status, headers: { "Cache-Control": "no-store" } });
}
export function sameOrigin(request: Request) {
  const origin = loopback(process.env.STUDIO_ORIGIN || "http://127.0.0.1:3000", "http");
  const site = request.headers.get("sec-fetch-site");
  const sent = request.headers.get("origin");
  const mutation = request.method !== "GET" && request.method !== "HEAD";
  if (request.headers.get("host") !== origin.host || (site && !["same-origin", "none"].includes(site)) ||
      (mutation ? sent !== origin.origin : sent && sent !== origin.origin)) {
    throw new StudioError("Origin or host is not authorized.", 403, "ORIGIN");
  }
  const operator = process.env.STUDIO_OPERATOR_TOKEN;
  if (operator !== undefined) {
    if (operator.length < 32) throw new StudioError("The configured operator token is too short.", 503, "AUTH_CONFIG");
    const header = request.headers.get("authorization") || "";
    const basic = "Basic " + Buffer.from("operator:" + operator).toString("base64");
    if (!equal(header, "Bearer " + operator) && !equal(header, basic)) {
      throw new StudioError("Operator authentication required.", 401, "AUTH");
    }
  }
  if (mutation && !equal(request.headers.get("x-studio-proof") || "", boot)) {
    throw new StudioError("Studio request proof is missing or expired.", 403, "PROOF");
  }
}

export function errorResponse(error: unknown) {
  if (error instanceof StudioError) {
    if (error.status === 401) return Response.json({ error: error.message, code: error.code }, {
      status: 401, headers: { "WWW-Authenticate": 'Basic realm="ChronoMorph Studio", charset="UTF-8"', "Cache-Control": "no-store" }
    });
    return json({ error: error.message, code: error.code }, error.status);
  }
  return json({ error: "The studio could not complete the request.", code: "INTERNAL" }, 500);
}
