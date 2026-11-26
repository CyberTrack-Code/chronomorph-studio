import { mkdir, cp, writeFile, readFile } from "node:fs/promises";
import { createHash } from "node:crypto";

const directory = new URL("../public/vision/", import.meta.url);
await mkdir(directory, { recursive: true });
await cp(new URL("../node_modules/@mediapipe/tasks-vision/wasm/", import.meta.url), directory, { recursive: true });
const model = new URL("face_landmarker.task", directory);
let data;
try { data = await readFile(model); }
catch {
  const response = await fetch("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task");
  if (!response.ok) throw new Error("MediaPipe model download failed: " + response.status);
  data = Buffer.from(await response.arrayBuffer());
}
const sha256 = createHash("sha256").update(data).digest("hex");
if (sha256 !== "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff") {
  throw new Error("Pinned MediaPipe model hash mismatch. Check public/vision/face_landmarker.task.");
}
await writeFile(model, data);
