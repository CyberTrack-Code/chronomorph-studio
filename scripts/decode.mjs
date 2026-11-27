import sharp from "sharp";
import { previewMatrix } from "./preview-matrix.mjs";

const MAX = 8 * 1024 * 1024;
const MAX_PIXELS = 4096 * 4096;
const MAX_METADATA = 256 * 1024;
const chunks = [];
let input;
let output;
let raw;
let metadata;

function checkJpeg(bytes) {
  let offset = 2;
  let metadataBytes = 0;
  let inScan = false;
  let hasScan = false;
  while (offset < bytes.length) {
    if (inScan) {
      offset = bytes.indexOf(255, offset);
      if (offset === -1) break;
    } else if (bytes[offset] !== 255) throw new Error("jpeg marker");
    while (bytes[offset] === 255) offset++;
    const marker = bytes[offset++];
    if (inScan && (marker === 0 || (marker >= 0xd0 && marker <= 0xd7))) continue;
    if (marker === 0xd9 && hasScan && offset === bytes.length) return;
    if (offset + 2 > bytes.length || marker < 0xc0 || marker === 0xd8 ||
        (marker >= 0xd0 && marker < 0xda)) throw new Error("jpeg marker");
    const length = bytes.readUInt16BE(offset);
    if (length < 2 || offset + length > bytes.length) throw new Error("jpeg segment");
    if ((marker >= 0xe0 && marker <= 0xef) || marker === 0xfe) {
      metadataBytes += length - 2;
      if (metadataBytes > MAX_METADATA) throw new Error("metadata");
    }
    inScan = marker === 0xda;
    hasScan ||= inScan;
    offset += length;
  }
  throw new Error("jpeg trailer");
}

try {
  let length = 0;
  for await (const chunk of process.stdin) {
    length += chunk.length;
    if (length > MAX) {
      chunk.fill(0);
      throw new Error("length");
    }
    chunks.push(chunk);
  }
  input = Buffer.concat(chunks, length);
  const type = input[0] === 255 && input[1] === 216 && input[2] === 255 ? "jpeg"
    : input.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10])) ? "png"
      : input.toString("ascii", 0, 4) === "RIFF" && input.toString("ascii", 8, 12) === "WEBP" ? "webp" : null;

  if (!type) throw new Error("signature");
  if (type === "jpeg") checkJpeg(input);
  if (type === "png" || type === "webp") {
    const png = type === "png";
    if (!png && input.readUInt32LE(4) + 8 !== length) throw new Error("riff");
    let offset = png ? 8 : 12;
    let ended = !png;
    let metadataBytes = 0;
    while (offset + (png ? 12 : 8) <= length) {
      const name = input.toString("ascii", png ? offset + 4 : offset, png ? offset + 8 : offset + 4);
      const size = png ? input.readUInt32BE(offset) : input.readUInt32LE(offset + 4);
      if (["acTL", "fcTL", "fdAT", "ANIM", "ANMF"].includes(name)) throw new Error("animation");
      if (["eXIf", "iCCP", "iTXt", "tEXt", "zTXt", "EXIF", "ICCP", "XMP "].includes(name)) {
        metadataBytes += size;
        if (metadataBytes > MAX_METADATA) throw new Error("metadata");
      }
      offset += (png ? 12 : 8) + size + (!png ? size % 2 : 0);
      if (offset > length) throw new Error("container");
      if (png && name === "IEND") { ended = true; break; }
    }
    if (!ended || offset !== length) throw new Error("trailer");
  }

  const image = sharp(input, { limitInputPixels: MAX_PIXELS, failOn: "warning", animated: false });
  const meta = metadata = await image.metadata();
  const min = Math.min(meta.width, meta.height);
  const max = Math.max(meta.width, meta.height);
  const metadataSize = (meta.exif?.length ?? 0) + (meta.icc?.length ?? 0) +
    (meta.iptc?.length ?? 0) + (meta.xmp?.length ?? 0);
  if (type !== meta.format || (meta.pages || 1) !== 1 || !min || min < 128 || max / min > 8 ||
    meta.width * meta.height > MAX_PIXELS || metadataSize > MAX_METADATA ||
    (meta.orientation !== undefined && (meta.orientation < 1 || meta.orientation > 8))) throw new Error("dimensions");
  const mode = process.argv[2];
  const edge = mode === "rgb1024" ? 1024 : 1280;
  const transform = image.autoOrient().resize(edge, edge, { fit: "inside", withoutEnlargement: true })
    .flatten({ background: "#292638" }).toColourspace("srgb").withIccProfile("srgb", { attach: false });
  if (mode === "Daylight") transform.modulate({ brightness: 1.12, saturation: 1.07 });
  else if (mode === "Dramatic") transform.linear(1.27, -34).modulate({ saturation: 0.81 });
  else if (mode === "Soft studio") transform.linear(0.92, 14).modulate({ saturation: 0.92 });
  else if (mode !== "jpeg" && mode !== "rgb" && mode !== "rgb1024" && !mode.startsWith("matrix:")) throw new Error("operation");
  if (mode === "rgb" || mode === "rgb1024") {
    const { data, info } = await transform.removeAlpha().raw().toBuffer({ resolveWithObject: true });
    raw = data;
    if (info.channels !== 3 || Math.min(info.width, info.height) < 128 || Math.max(info.width, info.height) > edge ||
        raw.length !== info.width * info.height * 3) throw new Error("output");
    output = Buffer.allocUnsafe(raw.length + 8);
    output.writeUInt32BE(info.width, 0);
    output.writeUInt32BE(info.height, 4);
    raw.copy(output, 8);
  } else {
    const { data, info } = mode.startsWith("matrix:")
      ? await previewMatrix(transform.removeAlpha(), mode.slice(7))
      : await transform.jpeg({ quality: 89 }).toBuffer({ resolveWithObject: true });
    output = data;
    if (Math.min(info.width, info.height) < 128 || output.length > 2_500_000) throw new Error("output");
  }
  await new Promise((resolve, reject) => process.stdout.write(output, error => error ? reject(error) : resolve()));
} catch {
  process.exitCode = 1;
} finally {
  for (const chunk of chunks) chunk.fill(0);
  input?.fill(0);
  raw?.fill(0);
  metadata?.exif?.fill(0);
  metadata?.icc?.fill(0);
  metadata?.iptc?.fill(0);
  metadata?.xmp?.fill(0);
  output?.fill(0);
}
