import {createHash} from "node:crypto";
import {cp, mkdir, readFile, writeFile} from "node:fs/promises";

const directory = new URL("../public/vision/", import.meta.url);
await mkdir(directory, {recursive:true});
await cp(new URL("../node_modules/@mediapipe/tasks-vision/wasm/", import.meta.url),
  new URL("wasm/", directory), {recursive:true});
const model = new URL("face_landmarker.task", directory);
const expected = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff";
const checksum = data => createHash("sha256").update(data).digest("hex");
const existing = await readFile(model).catch(error => {
  if (error.code === "ENOENT") return null;
  throw error;
});
if (!existing || checksum(existing) !== expected) {
  const response = await fetch("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task", {
    redirect: "error", signal: AbortSignal.timeout(35_000),
  });
  if (!response.ok) throw new Error("Could not download the pinned Face Landmarker model.");
  const data = Buffer.from(await response.arrayBuffer());
  if (checksum(data) !== expected) throw new Error("Face Landmarker checksum did not match.");
  await writeFile(model, data);
}
