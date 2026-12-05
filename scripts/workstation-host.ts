import { createHash, createHmac, randomBytes, timingSafeEqual } from "node:crypto";
import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { resolve } from "node:path";
import { canonicalizePhoto } from "../lib/photos";
import { MAX_FILE, StudioError } from "../lib/http";
import { hdFrameLimit, hdFrameMinimum, hdHeaderSizeV2, validateHdFrame, validateHdHeader } from "../lib/workstation-hd";
import { runHd, type HdStage } from "./hd-child";

if (existsSync(resolve(".runtime", "native-entry-required")) && !process.env.CHRONOMORPH_MEDIA_LAUNCHER) {
  throw Error("The packaged workstation must start from its native launcher.");
}

const assetDirectory = resolve(".next", "workstation");
const assets = new Map(Object.entries({
  "/": ["index.html", "text/html; charset=utf-8"],
  "/studio.js": ["studio.js", "application/javascript"],
  "/studio.css": ["studio.css", "text/css; charset=utf-8"],
  "/portrait.webp": ["portrait.webp", "image/webp"],
  "/vision/face_landmarker.task": ["vision/face_landmarker.task", "application/octet-stream"],
  "/vision/vision_wasm_internal.js": ["vision/vision_wasm_internal.js", "application/javascript"],
  "/vision/vision_wasm_internal.wasm": ["vision/vision_wasm_internal.wasm", "application/wasm"],
  "/vision/vision_wasm_nosimd_internal.js": ["vision/vision_wasm_nosimd_internal.js", "application/javascript"],
  "/vision/vision_wasm_nosimd_internal.wasm": ["vision/vision_wasm_nosimd_internal.wasm", "application/wasm"],
}));
const csp = [
  "default-src 'none'", "script-src 'self' 'wasm-unsafe-eval'", "style-src 'self'", "img-src 'self' blob:",
  "connect-src 'self'", "worker-src 'none'", "frame-ancestors 'none'", "base-uri 'none'", "form-action 'none'",
].join("; ");
const bearer = randomBytes(32), csrf = randomBytes(32);
let origin = "";
let operation: { controller: AbortController; settled: Promise<void> } | undefined;
let hd: { controller: AbortController; settled: Promise<void>; phase: HdStage } | undefined;
let epoch = 0;
let shuttingDown = false;
const headerNames = new Set(["host", "origin", "authorization", "x-studio-csrf", "content-length", "content-type", "x-hd-digest"]);
const blockedHeaders = new Set(["expect", "transfer-encoding", "upgrade", "forwarded", "x-forwarded-host", "x-forwarded-for"]);

function respond(response: ServerResponse, status: number, message?: string) {
  response.writeHead(status, { "Content-Type": "application/json", "Cache-Control": "no-store" });
  response.end(message ? JSON.stringify({ error: message }) : undefined);
}

function uniqueHeaders(request: IncomingMessage) {
  const found = new Set<string>();
  for (let i = 0; i < request.rawHeaders.length; i += 2) {
    const key = request.rawHeaders[i].toLowerCase();
    if (blockedHeaders.has(key) || (headerNames.has(key) && found.has(key))) return false;
    found.add(key);
  }
  return true;
}

function matches(value: string | undefined, secret: Buffer) {
  if (!value || !/^[A-Za-z0-9_-]{43}$/.test(value)) return false;
  const bytes = Buffer.from(value, "base64url");
  try {
    return bytes.length === secret.length && bytes.toString("base64url") === value && timingSafeEqual(bytes, secret);
  } finally {
    bytes.fill(0);
  }
}

async function readImage(request: IncomingMessage, length: number, signal: AbortSignal) {
  const bytes = Buffer.alloc(length);
  let offset = 0;
  try {
    for await (const chunk of request as AsyncIterable<Buffer>) {
      try {
        signal.throwIfAborted();
        if (offset + chunk.length > length) throw new StudioError("Upload framing is invalid.", 400);
        offset += chunk.copy(bytes, offset);
      } finally {
        chunk.fill(0);
      }
    }
    if (offset !== length) throw new StudioError("Upload ended early.", 400);
    signal.throwIfAborted();
    return bytes;
  } catch (error) {
    bytes.fill(0);
    throw error;
  }
}

async function readHd(request: IncomingMessage, length: number, signal: AbortSignal, digest?: string) {
  const prefix = Buffer.alloc(hdHeaderSizeV2);
  let packet: Buffer | undefined;
  let offset = 0;
  try {
    for await (const chunk of request.iterator({ destroyOnReturn: false }) as AsyncIterable<Buffer>) {
      try {
        signal.throwIfAborted();
        if (offset + chunk.length > length) throw Error("Invalid HD framing.");
        let start = 0;
        if (!packet) {
          start = chunk.copy(prefix, offset, 0, Math.min(prefix.length - offset, chunk.length));
          offset += start;
          if (offset < prefix.length) continue;
          const header = validateHdHeader(prefix, length);
          if (header.header === hdHeaderSizeV2 && !digest) throw Error("Missing HD draft digest.");
          packet = Buffer.alloc(length);
          prefix.copy(packet);
        }
        offset += chunk.copy(packet, offset, start);
      } finally {
        chunk.fill(0);
      }
    }
    if (!packet || offset !== length) throw Error("Incomplete HD frame.");
    signal.throwIfAborted();
    if (digest && createHash("sha256").update(packet).digest("hex") !== digest) throw Error("Invalid HD draft digest.");
    return packet;
  } catch (error) {
    packet?.fill(0);
    throw error;
  } finally {
    prefix.fill(0);
  }
}

async function renderHd(request: IncomingMessage, response: ServerResponse) {
  const length = request.headers["content-length"];
  if (!length || !/^[1-9][0-9]{0,6}$/.test(length) || Number(length) < hdFrameMinimum || Number(length) > hdFrameLimit) {
    response.setHeader("Connection", "close");
    respond(response, 413);
    return;
  }
  if (request.headers["content-type"] !== "application/octet-stream") {
    response.setHeader("Connection", "close");
    respond(response, 415);
    return;
  }
  const digest = request.headers["x-hd-digest"];
  if (digest !== undefined && (typeof digest !== "string" || !/^[0-9a-f]{64}$/.test(digest))) {
    response.setHeader("Connection", "close");
    respond(response, 400);
    return;
  }
  if (hd) { response.setHeader("Connection", "close"); respond(response, 429); return; }
  const controller = new AbortController();
  const { signal } = controller;
  const { promise: settled, resolve: release } = Promise.withResolvers<void>();
  const job = { controller, settled, phase: "preparing" as HdStage };
  const ownEpoch = epoch;
  hd = job;
  const fence = () => controller.abort();
  const abortRead = () => request.destroy();
  let packet: Buffer | undefined, pixels: Buffer | undefined;
  response.once("close", fence);
  const uploadTimeout = setTimeout(fence, 12_000);
  try {
    signal.addEventListener("abort", abortRead, { once: true });
    try {
      packet = await readHd(request, Number(length), signal, digest);
    } finally {
      clearTimeout(uploadTimeout);
      signal.removeEventListener("abort", abortRead);
    }
    let frame;
    try {
      frame = validateHdFrame(packet);
    } catch {
      respond(response, 400, "The frozen HD frame was invalid.");
      return;
    }
    let peakMiB: number | undefined;
    const result = await runHd(packet, frame.flags, frame.target, origin, signal,
      phase => { job.phase = phase; }, peak => { peakMiB = peak; });
    pixels = result.pixels;
    if (signal.aborted || epoch !== ownEpoch || hd !== job || response.destroyed) { respond(response, 409); return; }
    const header = Buffer.alloc(8);
    header.writeUInt32BE(frame.width, 0);
    header.writeUInt32BE(frame.height, 4);
    if (peakMiB !== undefined) response.setHeader("X-HD-Peak-MiB", String(peakMiB));
    if (digest) response.setHeader("X-HD-Digest", digest);
    response.writeHead(200, {
      "Content-Type": "application/octet-stream", "Content-Length": header.length + pixels.length,
      "Cache-Control": "no-store", "X-HD-Result": result.kind, "X-HD-Revision": String(frame.revision),
    });
    response.write(header);
    await new Promise<void>(done => {
      response.once("close", done);
      response.end(pixels, done);
    });
  } catch {
    if (!response.headersSent && !response.destroyed) {
      response.setHeader("Connection", "close");
      respond(response, signal.aborted ? 409 : 400);
    }
  } finally {
    response.removeListener("close", fence);
    packet?.fill(0);
    pixels?.fill(0);
    hd = undefined;
    release();
  }
}

async function serve(request: IncomingMessage, response: ServerResponse) {
  response.setHeader("Content-Security-Policy", csp);
  response.setHeader("Referrer-Policy", "no-referrer");
  response.setHeader("X-Content-Type-Options", "nosniff");
  response.setHeader("Permissions-Policy", "camera=(), microphone=(), geolocation=()");
  if (shuttingDown || !uniqueHeaders(request) || request.headers.host !== new URL(origin).host ||
      request.socket.remoteAddress !== "127.0.0.1" || !request.url || request.httpVersion !== "1.1") {
    response.setHeader("Connection", "close");
    respond(response, 403, "Request boundary rejected.");
    return;
  }
  if (request.method === "GET") {
    if (request.headers["content-length"] || (request.headers.origin && request.headers.origin !== origin)) {
      respond(response, 403, "Body or origin is not permitted.");
      return;
    }
    const asset = assets.get(request.url);
    if (!asset) { respond(response, 404); return; }
    const file = resolve(assetDirectory, asset[0]);
    const details = statSync(file);
    response.writeHead(200, { "Content-Type": asset[1], "Content-Length": details.size, "Cache-Control": "no-store" });
    const stream = createReadStream(file);
    response.on("close", () => stream.destroy());
    stream.on("error", () => response.destroy());
    stream.pipe(response);
    return;
  }
  if (request.method !== "POST" || !["/intake", "/session/clear", "/hd", "/hd/status", "/hd/cancel"].includes(request.url)) {
    response.setHeader("Connection", "close");
    respond(response, 404);
    return;
  }
  if (request.headers.origin !== origin ||
      (request.headers["sec-fetch-site"] && request.headers["sec-fetch-site"] !== "same-origin") ||
      !request.headers.authorization?.startsWith("Bearer ") ||
      !matches(request.headers.authorization.slice(7), bearer) ||
      !matches(request.headers["x-studio-csrf"] as string | undefined, csrf)) {
    response.setHeader("Connection", "close");
    respond(response, 403, "Workstation credentials were rejected.");
    return;
  }
  if (request.url === "/hd") { await renderHd(request, response); return; }
  if (request.url !== "/intake") {
    if ((request.headers["content-length"] ?? "0") !== "0") {
      response.setHeader("Connection", "close");
      respond(response, 400);
      return;
    }
    if (request.url === "/hd/status") {
      response.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
      response.end(JSON.stringify({ phase: hd?.phase ?? "idle" }));
      return;
    }
    const hdPending = hd;
    hdPending?.controller.abort();
    if (request.url === "/session/clear") {
      epoch++;
      const pending = operation;
      pending?.controller.abort();
      await pending?.settled;
    }
    await hdPending?.settled;
    respond(response, 204);
    return;
  }
  const contentType = request.headers["content-type"];
  const contentLength = request.headers["content-length"];
  if (!contentLength || !/^[1-9][0-9]{0,7}$/.test(contentLength) || Number(contentLength) > MAX_FILE) {
    response.setHeader("Connection", "close");
    respond(response, 413, "An upload must have a declared size of at most 8 MiB.");
    return;
  }
  if (!contentType || !["image/jpeg", "image/png", "image/webp"].includes(contentType)) {
    response.setHeader("Connection", "close");
    respond(response, 415, "Choose a JPEG, PNG or WebP.");
    return;
  }
  if (operation) { response.setHeader("Connection", "close"); respond(response, 429, "An import is already running."); return; }
  const ownEpoch = epoch;
  const controller = new AbortController();
  const { promise: settled, resolve: release } = Promise.withResolvers<void>();
  operation = { controller, settled };
  const timeout = setTimeout(() => { controller.abort(); request.destroy(); }, 12_000);
  const disconnected = () => controller.abort();
  const abortRead = () => request.destroy();
  response.once("close", disconnected);
  let input: Buffer | undefined;
  let frame: Awaited<ReturnType<typeof canonicalizePhoto>> | undefined;
  try {
    controller.signal.addEventListener("abort", abortRead, { once: true });
    try {
      input = await readImage(request, Number(contentLength), controller.signal);
    } finally {
      controller.signal.removeEventListener("abort", abortRead);
    }
    frame = await canonicalizePhoto(input, contentType, {
      signal: controller.signal, edge: 1024, launcher: process.env.CHRONOMORPH_MEDIA_LAUNCHER,
    });
    if (epoch !== ownEpoch || controller.signal.aborted) { respond(response, 409); return; }
    const header = Buffer.alloc(8);
    header.writeUInt32BE(frame.width, 0);
    header.writeUInt32BE(frame.height, 4);
    response.writeHead(200, {
      "Content-Type": "application/octet-stream", "Content-Length": frame.pixels.length + header.length, "Cache-Control": "no-store",
    });
    response.write(header);
    await new Promise<void>(done => {
      response.once("close", done);
      response.end(frame!.pixels, done);
    });
  } catch (error) {
    if (!response.headersSent && !response.destroyed) {
      respond(response, error instanceof StudioError ? error.status : 409,
        error instanceof StudioError ? error.message : "The import was cancelled.");
    }
  } finally {
    clearTimeout(timeout);
    response.removeListener("close", disconnected);
    input?.fill(0);
    frame?.dispose();
    operation = undefined;
    release();
  }
}

const server = createServer({ maxHeaderSize: 8192, requestTimeout: 15000, headersTimeout: 5000 }, (request, response) => {
  void serve(request, response).catch(() => {
    if (response.headersSent) response.destroy();
    else respond(response, 500, "The workstation could not complete this request.");
  });
});
server.on("checkContinue", (_request, response) => {
  response.setHeader("Connection", "close");
  respond(response, 417);
});
server.on("checkExpectation", (_request, response) => {
  response.setHeader("Connection", "close");
  respond(response, 417);
});
server.on("upgrade", (_request, socket) => socket.destroy());
server.on("connect", (_request, socket) => socket.destroy());

if (process.stdout.isTTY || process.stdin.isTTY) throw Error("Start the workstation using the private launcher.");
function close() {
  if (shuttingDown) return;
  shuttingDown = true;
  epoch++;
  operation?.controller.abort();
  hd?.controller.abort();
  bearer.fill(0);
  csrf.fill(0);
  server.close();
  server.closeAllConnections();
}
process.stdin.on("end", close);
process.on("SIGINT", close);
process.on("SIGTERM", close);

function openLocalHost(authority?: Buffer) {
  server.listen({ host: "127.0.0.1", port: 0, exclusive: true }, () => {
    try {
      const address = server.address();
      if (!address || typeof address === "string") { close(); return; }
      origin = "http://127.0.0.1:" + address.port;
      const boot = authority && createHmac("sha256", authority).update(origin).digest("hex");
      process.stdout.write(JSON.stringify({ origin, bearer: bearer.toString("base64url"),
        csrf: csrf.toString("base64url"), boot }) + "\n");
    } finally {
      authority?.fill(0);
    }
  });
}

if (process.env.CHRONOMORPH_MEDIA_LAUNCHER) {
  const authority = Buffer.alloc(32);
  let offset = 0;
  const expire = () => { authority.fill(0); close(); };
  const timeout = setTimeout(expire, 5000);
  process.stdin.once("end", () => { clearTimeout(timeout); expire(); });
  const receiveAuthority = (chunk: Buffer) => {
    try {
      if (offset + chunk.length > authority.length) { clearTimeout(timeout); expire(); return; }
      offset += chunk.copy(authority, offset);
      if (offset !== authority.length) return;
      clearTimeout(timeout);
      process.stdin.off("data", receiveAuthority);
      // No later pipe record can reopen or replace this boot.
      process.stdin.on("data", (extra: Buffer) => extra.fill(0));
      if (!shuttingDown) openLocalHost(authority);
      else authority.fill(0);
    } finally {
      chunk.fill(0);
    }
  };
  process.stdin.on("data", receiveAuthority);
} else {
  process.stdin.resume();
  openLocalHost();
}
