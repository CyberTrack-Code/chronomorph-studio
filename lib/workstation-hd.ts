import { editKeys, minimumEdit, type Edits } from "./workstation-controls";

export const hdHeaderSize = 18 + 2 * editKeys.length;
export const hdFrameLimit = hdHeaderSize + 7 * 1024 ** 2;
export const hdAnchor = 1;
export const hdGarment = 2;
export const hdDepth = 4;

export function freezeHdFrame(source: ImageData, target: ImageData, sourceMonth: number, targetMonth: number,
  revision: number, flags: number, edits: Edits) {
  if (source.width !== target.width || source.height !== target.height) throw Error("The revision dimensions changed.");
  const pixels = source.width * source.height, rgb = pixels * 3;
  const bytes = new Uint8Array(hdHeaderSize + rgb * 2);
  const frame = new DataView(bytes.buffer);
  frame.setUint32(0, 0x434d4831);
  frame.setUint16(4, source.width);
  frame.setUint16(6, source.height);
  frame.setUint16(8, sourceMonth);
  frame.setUint16(10, targetMonth);
  frame.setUint32(12, revision);
  frame.setUint16(16, flags);
  editKeys.forEach((key, i) => frame.setInt16(18 + 2 * i, edits[key]));
  for (let i = 0, a = hdHeaderSize, b = hdHeaderSize + rgb; i < source.data.length; i += 4) {
    for (let channel = 0; channel < 3; channel++) {
      bytes[a++] = source.data[i + channel];
      bytes[b++] = target.data[i + channel];
    }
  }
  return bytes;
}

export function validateHdFrame(bytes: Uint8Array) {
  if (bytes.byteLength < hdHeaderSize) throw Error("Incomplete HD frame.");
  const frame = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const width = frame.getUint16(4), height = frame.getUint16(6), rgb = 3 * width * height;
  const flags = frame.getUint16(16), revision = frame.getUint32(12);
  const target = bytes.subarray(hdHeaderSize + rgb, hdHeaderSize + 2 * rgb);
  if (frame.getUint32(0) !== 0x434d4831 || !revision || Math.min(width, height) < 128 || Math.max(width, height) > 1024 ||
      ![8, 10].every(offset => frame.getUint16(offset) >= 144 && frame.getUint16(offset) <= 1020) ||
      (flags & ~(hdAnchor | hdGarment | hdDepth)) || ((flags & hdDepth) && (flags & (hdAnchor | hdGarment))) ||
      bytes.byteLength !== hdHeaderSize + 2 * rgb + (flags & hdDepth ? rgb / 3 : 0) ||
      !editKeys.every((key, i) => {
        const v = frame.getInt16(18 + 2 * i);
        return v >= minimumEdit(key) && v <= 1000;
      }) || ((flags & hdAnchor) && target.some((v, i) => v !== bytes[hdHeaderSize + i]))) {
    throw Error("Invalid frozen HD frame.");
  }
  return { width, height, flags, revision, target };
}
