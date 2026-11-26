import { spawn } from "node:child_process";
import { resolve } from "node:path";
import { MAX_FILE, StudioError } from "./http";

const mimeTypes = { jpeg: "image/jpeg", png: "image/png", webp: "image/webp" };
export function magic(bytes: Buffer) {
  if (bytes.length < 12) return null;
  if (bytes[0] === 255 && bytes[1] === 216 && bytes[2] === 255) return "jpeg";
  if (bytes.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]))) return "png";
  if (bytes.toString("ascii", 0, 4) === "RIFF" && bytes.toString("ascii", 8, 12) === "WEBP") return "webp";
  return null;
}

export function mediaProcess(bytes: Buffer, operation: "jpeg" | "Soft studio" | "Daylight" | "Dramatic" = "jpeg", launcher?: string) {
  return new Promise<Buffer>((resolveOutput, reject) => {
    const entry = resolve("scripts", "decode.mjs");
    const command = launcher || process.execPath;
    const args = launcher ? [operation] :
      ["--permission", "--allow-addons", "--allow-fs-read=" + entry, "--allow-fs-read=" + resolve("node_modules"),
        "--max-old-space-size=96", entry, operation];
    const environment: NodeJS.ProcessEnv = { NODE_ENV: "production" };
    if (process.platform === "win32") {
      environment.SystemRoot = process.env.SystemRoot;
      environment.WINDIR = process.env.WINDIR;
    }
    const child = spawn(command, args, { env: environment, stdio: ["pipe", "pipe", "ignore"], windowsHide: true });
    const parts: Buffer[] = [];
    let length = 0;
    let invalid = false;
    const expire = setTimeout(() => { invalid = true; child.kill(); }, 8000);
    child.stdin.on("error", () => {});
    child.stdout.on("data", (part: Buffer) => {
      length += part.length;
      if (length > 2_500_000) {
        invalid = true;
        part.fill(0);
        child.kill();
      } else parts.push(part);
    });
    child.on("error", () => { invalid = true; });
    child.on("close", (code) => {
      clearTimeout(expire);
      const valid = !invalid && code === 0 && length > 0;
      const result = valid ? Buffer.concat(parts, length) : null;
      for (const part of parts) part.fill(0);
      if (result) resolveOutput(result);
      else reject(new StudioError("Use a valid still image with supported dimensions.", 422, "IMAGE_DECODE"));
    });
    child.stdin.end(bytes);
  });
}

export async function sanitizePhoto(bytes: Buffer, declared?: string, launcher?: string) {
  if (bytes.length > MAX_FILE) throw new StudioError("Each photo must be 8 MB or smaller.", 413, "PHOTO_BYTES");
  const format = magic(bytes);
  if (!format || (declared !== undefined && declared !== mimeTypes[format])) {
    throw new StudioError("The photo signature must match its JPEG, PNG, or WebP MIME type.", 415, "PHOTO_TYPE");
  }
  return mediaProcess(bytes, "jpeg", launcher);
}
