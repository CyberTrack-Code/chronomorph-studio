import sharp from "sharp";

const MAX = 8 * 1024 * 1024;
const chunks = [];
let input;
let output;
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

  if (type === "png" || type === "webp") {
    const png = type === "png";
    if (!png && input.readUInt32LE(4) + 8 !== length) throw new Error("riff");
    let offset = png ? 8 : 12;
    let ended = !png;
    while (offset + (png ? 12 : 8) <= length) {
      const name = input.toString("ascii", png ? offset + 4 : offset, png ? offset + 8 : offset + 4);
      const size = png ? input.readUInt32BE(offset) : input.readUInt32LE(offset + 4);
      if (["acTL", "fcTL", "fdAT", "ANIM", "ANMF"].includes(name)) throw new Error("animation");
      offset += (png ? 12 : 8) + size + (!png ? size % 2 : 0);
      if (offset > length) throw new Error("container");
      if (png && name === "IEND") { ended = true; break; }
    }
    if (!ended || offset !== length) throw new Error("trailer");
  }

  const image = sharp(input, { limitInputPixels: 16_000_000, failOn: "warning", animated: false });
  const meta = await image.metadata();
  const min = Math.min(meta.width, meta.height);
  const max = Math.max(meta.width, meta.height);
  if (!type || type !== meta.format || (meta.pages || 1) !== 1 || !min || min < 128 || max / min > 8 ||
    (meta.orientation !== undefined && (meta.orientation < 1 || meta.orientation > 8))) throw new Error("dimensions");
  const transform = image.autoOrient().resize(1280, 1280, { fit: "inside", withoutEnlargement: true })
    .flatten({ background: "#292638" }).toColourspace("srgb");
  const mode = process.argv[2];
  if (mode === "Daylight") transform.modulate({ brightness: 1.12, saturation: 1.07 });
  else if (mode === "Dramatic") transform.linear(1.27, -34).modulate({ saturation: 0.81 });
  else if (mode === "Soft studio") transform.linear(0.92, 14).modulate({ saturation: 0.92 });
  else if (mode !== "jpeg") throw new Error("operation");
  const { data, info } = await transform.jpeg({ quality: 89 }).toBuffer({ resolveWithObject: true });
  output = data;
  if (Math.min(info.width, info.height) < 128 || output.length > 2_500_000) throw new Error("output");
  await new Promise((resolve, reject) => process.stdout.write(output, error => error ? reject(error) : resolve()));
} catch {
  process.exitCode = 1;
} finally {
  for (const chunk of chunks) chunk.fill(0);
  input?.fill(0);
  output?.fill(0);
}
