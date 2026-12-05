import { editKeys, minimumEdit, type Edits } from "./workstation-controls";
import { extrinsicRecipe, neutralScenario, validScenario, type Scenario } from "./extrinsic-aging";

export const hdHeaderSize = 18 + 2 * editKeys.length;
export const hdHeaderSizeV2 = hdHeaderSize + 8;
export const hdFrameMinimum = hdHeaderSize + 6 * 128 ** 2;
export const hdFrameLimit = hdHeaderSizeV2 + 7 * 1024 ** 2;
export const hdBootLimit = 1024;
export const hdAnchor = 1;
export const hdGarment = 2;
export const hdDepth = 4;

export function freezeHdFrame(source: ImageData, target: ImageData, sourceMonth: number, targetMonth: number,
  revision: number, flags: number, edits: Edits, scenario = neutralScenario, depth?: Uint8Array) {
  if (source.width !== target.width || source.height !== target.height) throw Error("The revision dimensions changed.");
  if (!Number.isInteger(revision) || revision < 1 || revision > 0xffffffff ||
      !Number.isInteger(flags) || flags < 0 || flags > 7 ||
      ![sourceMonth, targetMonth].every(month => Number.isInteger(month) && month >= 144 && month <= 1020) ||
      !validScenario(scenario) || !editKeys.every(key => Number.isInteger(edits[key]) &&
        edits[key] >= minimumEdit(key) && edits[key] <= 1000))
    throw Error("Invalid HD draft.");
  const pixels = source.width * source.height, rgb = pixels * 3;
  if (Math.min(source.width, source.height) < 128 || Math.max(source.width, source.height) > 1024 ||
      source.data.length !== pixels * 4 || target.data.length !== pixels * 4 ||
      (flags & hdDepth ? depth?.byteLength !== pixels : depth !== undefined))
    throw Error("Invalid HD draft dimensions.");
  const bytes = new Uint8Array(hdHeaderSizeV2 + rgb * 2 + (depth?.byteLength ?? 0));
  const frame = new DataView(bytes.buffer);
  frame.setUint32(0, 0x434d4832);
  frame.setUint16(4, source.width);
  frame.setUint16(6, source.height);
  frame.setUint16(8, sourceMonth);
  frame.setUint16(10, targetMonth);
  frame.setUint32(12, revision);
  frame.setUint16(16, flags);
  editKeys.forEach((key, i) => frame.setInt16(18 + 2 * i, edits[key]));
  frame.setUint8(60, scenario.preset);
  frame.setUint8(61, extrinsicRecipe);
  frame.setInt16(62, scenario.uv);
  frame.setInt16(64, scenario.routine);
  try { validateHdHeader(bytes, bytes.byteLength); }
  catch (error) { bytes.fill(0); throw error; }
  for (let i = 0, a = hdHeaderSizeV2, b = hdHeaderSizeV2 + rgb; i < source.data.length; i += 4) {
    for (let channel = 0; channel < 3; channel++) {
      bytes[a++] = source.data[i + channel];
      bytes[b++] = target.data[i + channel];
    }
  }
  if (depth) bytes.set(depth, hdHeaderSizeV2 + 2 * rgb);
  if ((flags & hdAnchor) && !equalAnchor(bytes, hdHeaderSizeV2, rgb)) {
    bytes.fill(0);
    throw Error("Invalid frozen HD anchor.");
  }
  return bytes;
}

export function validateHdHeader(bytes: Uint8Array, length: number) {
  if (bytes.byteLength < hdHeaderSize) throw Error("Incomplete HD frame.");
  const frame = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = frame.getUint32(0);
  const header = magic === 0x434d4831 ? hdHeaderSize : magic === 0x434d4832 ? hdHeaderSizeV2 : 0;
  if (!header || bytes.byteLength < header) throw Error("Invalid HD frame version.");
  const width = frame.getUint16(4), height = frame.getUint16(6), rgb = 3 * width * height;
  const flags = frame.getUint16(16), revision = frame.getUint32(12);
  const sourceMonth = frame.getUint16(8), targetMonth = frame.getUint16(10);
  const scenario: Scenario = header === hdHeaderSize ? neutralScenario : {
    preset: frame.getUint8(60), uv: frame.getInt16(62), routine: frame.getInt16(64),
  };
  if (!revision || Math.min(width, height) < 128 || Math.max(width, height) > 1024 ||
      ![sourceMonth, targetMonth].every(month => month >= 144 && month <= 1020) ||
      (flags & ~(hdAnchor | hdGarment | hdDepth)) || ((flags & hdDepth) && (flags & (hdAnchor | hdGarment))) ||
      length !== header + 2 * rgb + (flags & hdDepth ? rgb / 3 : 0) ||
      !validScenario(scenario) || (header === hdHeaderSizeV2 &&
        (frame.getUint8(61) !== extrinsicRecipe || frame.getUint16(66) !== 0)) ||
      ((flags & hdGarment) && (scenario.preset || scenario.uv || scenario.routine)) ||
      !editKeys.every((key, i) => {
        const v = frame.getInt16(18 + 2 * i);
        return v >= minimumEdit(key) && v <= 1000;
      })) {
    throw Error("Invalid frozen HD frame.");
  }
  return { width, height, flags, revision, header, rgb, sourceMonth, targetMonth, scenario };
}

function equalAnchor(bytes: Uint8Array, header: number, rgb: number) {
  for (let i = 0; i < rgb; i++) if (bytes[header + i] !== bytes[header + rgb + i]) return false;
  return true;
}

export function validateHdFrame(bytes: Uint8Array) {
  const metadata = validateHdHeader(bytes, bytes.byteLength);
  const { header, rgb, flags } = metadata;
  if ((flags & hdAnchor) && !equalAnchor(bytes, header, rgb)) throw Error("Invalid frozen HD anchor.");
  return { ...metadata, target: bytes.subarray(header + rgb, header + 2 * rgb) };
}
