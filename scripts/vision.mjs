import { mkdir, writeFile, readFile } from "node:fs/promises";
import { createHash } from "node:crypto";

const directory = new URL("../public/vision/", import.meta.url);
await mkdir(directory, { recursive: true });
const wasm = new URL("../node_modules/@mediapipe/tasks-vision/wasm/", import.meta.url);
const wasmDigests = {
  "vision_wasm_internal.js": "6f6b86509cf9e163ea1cfec7edc8cf53732699c04781e4c21c557c1ba402310e",
  "vision_wasm_internal.wasm": "cb3ec20026a9aecc2a81a93c25630ceb5389297ddb7a5f0bd61dd09cde606b9b",
  "vision_wasm_nosimd_internal.js": "9f8fc960e363f0fb2f42f7937b97ae9cf9a5630490f71031fa90caa9bb121938",
  "vision_wasm_nosimd_internal.wasm": "924274fcd5ac8985f6570a8573e7971b7bd2d580ba1b8f3beb0ba8f95db6347c",
};
const sha256 = bytes => createHash("sha256").update(bytes).digest("hex");
for (const [name, checksum] of Object.entries(wasmDigests)) {
  const bytes = await readFile(new URL(name, wasm));
  if (sha256(bytes) !== checksum) throw Error("Pinned MediaPipe runtime hash mismatch: " + name);
  await writeFile(new URL(name, directory), bytes);
}
const model = new URL("face_landmarker.task", directory);
let data;
try { data = await readFile(model); }
catch (error) {
  if (error.code !== "ENOENT") throw error;
  if (!process.argv.includes("--provision")) {
    throw Error("MediaPipe model is missing. Stage the verified offline asset or run npm run provision:vision while connected.");
  }
  const response = await fetch("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    { redirect: "error", signal: AbortSignal.timeout(15_000) });
  if (!response.ok) throw new Error("MediaPipe model download failed: " + response.status);
  data = Buffer.from(await response.arrayBuffer());
}
if (sha256(data) !== "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff") {
  throw new Error("Pinned MediaPipe model hash mismatch. Check public/vision/face_landmarker.task.");
}
await writeFile(model, data);
