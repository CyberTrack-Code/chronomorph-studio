import Busboy from "busboy";
import sharp from "sharp";
import {Readable, Transform} from "node:stream";
import {pipeline} from "node:stream/promises";
import type {ReadableStream as NodeStream} from "node:stream/web";
import {maxPhotoBytes, maxPhotos, submissionSchema} from "@/lib/contract";
import {StudioError} from "./security";

sharp.cache(false);
export const totalUpload = maxPhotoBytes * maxPhotos + 16_384;
const pixelLimit = 20_000_000;

function signature(bytes: Buffer) {
  if (bytes.subarray(0, 3).equals(Buffer.from([255, 216, 255]))) return "jpeg";
  if (bytes.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]))) return "png";
  if (bytes.toString("ascii", 0, 4) === "RIFF" && bytes.toString("ascii", 8, 12) === "WEBP") return "webp";
  return null;
}
export function animatedPng(bytes: Buffer) {
  for (let offset = 8; offset + 12 <= bytes.length;) {
    const length = bytes.readUInt32BE(offset);
    if (offset + length + 12 > bytes.length) break;
    const chunk = bytes.toString("ascii", offset + 4, offset + 8);
    if (chunk === "acTL") return true;
    if (chunk === "IEND") break;
    offset += length + 12;
  }
  return false;
}
export async function normalizeImage(bytes: Buffer, declared?: string) {
  const format = signature(bytes);
  if (!format || (declared !== undefined && declared !== "image/" + format)) {
    throw new StudioError(415, "Use a valid JPEG, PNG, or WebP image.");
  }
  try {
    const input = sharp(bytes, {limitInputPixels: pixelLimit, pages: 1, failOn: "warning"});
    const meta = await input.metadata();
    if (meta.format !== format || !meta.width || !meta.height ||
        meta.width * meta.height > pixelLimit || (meta.pages ?? 1) > 1 ||
        (format === "png" && animatedPng(bytes))) {
      throw new Error("Invalid raster.");
    }
    return await input.rotate().toColorspace("srgb")
      .resize(1024, 1024, {fit: "inside", withoutEnlargement: true})
      .flatten({background: "#202020"}).jpeg({quality: 86}).toBuffer();
  } catch { throw new StudioError(422, "Image could not be decoded or exceeds the still-image limits."); }
}
export async function upload(request: Request) {
  const type = request.headers.get("content-type") || "";
  const length = request.headers.get("content-length");
  if (!request.body || !/^multipart\/form-data\s*;/i.test(type)) throw new StudioError(415, "Use a multipart photo upload.");
  if (length !== null && (!/^\d+$/.test(length) || Number(length) > totalUpload)) throw new StudioError(413, "Upload is too large.");
  const photos: Buffer[] = [];
  const files: {mime: string; chunks: Buffer[]}[] = [];
  let rawPayload: string | undefined;
  let problem: StudioError | undefined;
  let seen = 0;
  let parser: ReturnType<typeof Busboy>;
  try {
    parser = Busboy({headers: {"content-type": type}, limits: {
      files: maxPhotos + 1, fileSize: maxPhotoBytes + 1, fields: 2, fieldSize: 2048, parts: 5, headerPairs: 16,
    }});
  } catch { throw new StudioError(400, "Invalid multipart boundary."); }

  const limit = new Transform({
    transform(chunk: Buffer, _encoding, done) {
      seen += chunk.length;
      if (seen > totalUpload) done(new StudioError(413, "Upload is too large."));
      else done(null, chunk);
    },
  });
  function stop(status: number, message: string) {
    problem ??= new StudioError(status, message);
    limit.destroy(problem);
  }
  parser.on("file", (name, file, info) => {
    // Busboy can propagate a parser failure to a file stream during teardown.
    file.on("error", () => {});
    if (name !== "photos" || files.length >= maxPhotos) {
      file.resume();
      stop(400, "Upload one to three photos.");
      return;
    }
    const chunks: Buffer[] = [];
    files.push({mime: info.mimeType, chunks});
    file.on("data", (chunk: Buffer) => chunks.push(Buffer.from(chunk)));
    file.on("limit", () => stop(413, "Each photo must be 6 MB or smaller."));
  });
  parser.on("field", (name, value, info) => {
    if (rawPayload !== undefined || name !== "payload" || info.valueTruncated || info.nameTruncated) {
      stop(400, "Invalid render parameters.");
    } else rawPayload = value;
  });
  for (const event of ["filesLimit", "fieldsLimit", "partsLimit"]) {
    parser.on(event, () => stop(400, "Too many upload parts."));
  }
  try {
    await pipeline(Readable.fromWeb(request.body as NodeStream), limit, parser, {
      signal: AbortSignal.any([request.signal, AbortSignal.timeout(15_000)]),
    });
    let parsed: unknown;
    try { parsed = JSON.parse(rawPayload ?? ""); } catch { throw new StudioError(400, "Invalid render parameters."); }
    const payload = submissionSchema.safeParse(parsed);
    if (!files.length || !payload.success) throw new StudioError(400, "Add photos and confirm consent before rendering.");
    for (const file of files) {
      const data = Buffer.concat(file.chunks);
      try { photos.push(await normalizeImage(data, file.mime)); }
      finally { data.fill(0); file.chunks.forEach(chunk => chunk.fill(0)); }
    }
    return {photos, payload: payload.data};
  } catch (error) {
    photos.forEach(photo => photo.fill(0));
    throw problem ?? (error instanceof StudioError ? error :
      new StudioError(400, "Upload was interrupted or invalid."));
  } finally {
    files.forEach(file => file.chunks.forEach(chunk => chunk.fill(0)));
  }
}
