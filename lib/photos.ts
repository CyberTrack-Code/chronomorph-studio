import { spawn } from "node:child_process";
import { resolve } from "node:path";
import sharp from "sharp";
import { MAX_FILE, StudioError } from "./http";

const mimeTypes = { jpeg: "image/jpeg", png: "image/png", webp: "image/webp" };
const CANONICAL_EDGE = 1280;
const RGB_HEADER_BYTES = 8;
export function magic(bytes: Buffer) {
  if (bytes.length < 12) return null;
  if (bytes[0] === 255 && bytes[1] === 216 && bytes[2] === 255) return "jpeg";
  if (bytes.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]))) return "png";
  if (bytes.toString("ascii", 0, 4) === "RIFF" && bytes.toString("ascii", 8, 12) === "WEBP") return "webp";
  return null;
}

export function mediaProcess(bytes: Buffer, operation = "jpeg", launcher?: string, signal?: AbortSignal) {
  return new Promise<Buffer>((resolveOutput, reject) => {
    signal?.throwIfAborted();
    const entry = resolve("scripts", "decode.mjs");
    const command = launcher || process.execPath;
    const args = launcher ? [operation] :
      ["--permission", "--allow-addons", "--allow-fs-read=" + resolve("scripts"), "--allow-fs-read=" + resolve("node_modules"),
        "--max-old-space-size=96", entry, operation];
    const environment: NodeJS.ProcessEnv = { NODE_ENV: "production" };
    const diagnostics = !!launcher && process.env.CHRONOMORPH_MEDIA_DIAGNOSTICS === "1";
    if (diagnostics) environment.CHRONOMORPH_MEDIA_DIAGNOSTICS = "1";
    if (process.platform === "win32") {
      environment.SystemRoot = process.env.SystemRoot;
      environment.WINDIR = process.env.WINDIR;
      if (launcher && process.env.CHRONOMORPH_DECODER_ROOT && process.env.CHRONOMORPH_DECODER_PROFILE) {
        environment.CHRONOMORPH_DECODER_ROOT = process.env.CHRONOMORPH_DECODER_ROOT;
        environment.CHRONOMORPH_DECODER_PROFILE = process.env.CHRONOMORPH_DECODER_PROFILE;
        for (const name of ["TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA"]) environment[name] = process.env[name];
      }
    }
    const child = diagnostics
      ? spawn(command, args, { env: environment, stdio: ["pipe", "pipe", "pipe"], windowsHide: true })
      : spawn(command, args, { env: environment, stdio: ["pipe", "pipe", "ignore"], windowsHide: true });
    if (diagnostics) child.stderr?.pipe(process.stderr, { end: false });
    const parts: Buffer[] = [];
    let length = 0;
    let invalid = false;
    const rawEdge = operation === "rgb1024" ? 1024 : operation === "rgb" ? CANONICAL_EDGE : 0;
    const maxOutput = rawEdge ? rawEdge ** 2 * 3 + RGB_HEADER_BYTES : 2_500_000;
    const stop = () => {
      invalid = true;
      child.stdin.destroy();
      child.kill();
    };
    signal?.addEventListener("abort", stop, { once: true });
    const expire = setTimeout(stop, 8000);
    child.stdin.on("error", () => {});
    child.stdout.on("data", (part: Buffer) => {
      length += part.length;
      if (invalid || length > maxOutput) {
        part.fill(0);
        if (!invalid) stop();
      } else parts.push(part);
    });
    child.on("error", () => { invalid = true; });
    child.on("close", (code) => {
      clearTimeout(expire);
      signal?.removeEventListener("abort", stop);
      const valid = !invalid && code === 0 && length > 0;
      const result = valid ? Buffer.concat(parts, length) : null;
      for (const part of parts) part.fill(0);
      if (result) resolveOutput(result);
      else if (signal?.aborted) reject(signal.reason);
      else reject(new StudioError("Use a valid still image with supported dimensions.", 422, "IMAGE_DECODE"));
    });
    child.stdin.end(bytes);
  });
}

function validatePhotoType(bytes: Buffer, declared?: string) {
  if (bytes.length > MAX_FILE) throw new StudioError("Each photo must be 8 MB or smaller.", 413, "PHOTO_BYTES");
  const format = magic(bytes);
  if (!format || (declared !== undefined && declared !== mimeTypes[format])) {
    throw new StudioError("The photo signature must match its JPEG, PNG, or WebP MIME type.", 415, "PHOTO_TYPE");
  }
}

export async function sanitizePhoto(bytes: Buffer, declared?: string, launcher?: string) {
  if (launcher) {
    validatePhotoType(bytes, declared);
    return mediaProcess(bytes, "jpeg", launcher);
  }
  const canonical = await canonicalizePhoto(bytes, declared);
  try {
    // The preview protocol expects JPEG. Only the child parses the original media.
    return await sharp(canonical.pixels, {
      raw: { width: canonical.width, height: canonical.height, channels: 3 },
    }).jpeg({ quality: 89 }).toBuffer();
  } finally {
    canonical.dispose();
  }
}

export async function canonicalizePhoto(bytes: Buffer, declared?: string, options: {
  launcher?: string;
  signal?: AbortSignal;
  edge?: 1024 | 1280;
} = {}) {
  validatePhotoType(bytes, declared);
  const edge = options.edge ?? CANONICAL_EDGE;
  const frame = await mediaProcess(bytes, edge === 1024 ? "rgb1024" : "rgb", options.launcher, options.signal);
  const width = frame.length >= RGB_HEADER_BYTES ? frame.readUInt32BE(0) : 0;
  const height = frame.length >= RGB_HEADER_BYTES ? frame.readUInt32BE(4) : 0;
  if (options.signal?.aborted || width < 128 || height < 128 ||
      width > edge || height > edge ||
      Math.max(width, height) > Math.min(width, height) * 8 ||
      frame.length !== RGB_HEADER_BYTES + width * height * 3) {
    frame.fill(0);
    options.signal?.throwIfAborted();
    throw new StudioError("The decoder did not return a valid canonical frame.", 422, "IMAGE_FRAME");
  }
  const pixels = frame.subarray(RGB_HEADER_BYTES);
  return { width, height, pixels, dispose: () => { frame.fill(0); } };
}
