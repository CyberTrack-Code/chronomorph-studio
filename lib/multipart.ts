import { StudioError } from "./http";

const CRLF = Buffer.from("\r\n");
const DIVIDER = Buffer.from("\r\n\r\n");
const CLOSING = Buffer.from("--");
const text = new TextDecoder("utf-8", { fatal: true });
const acceptedMime = new Set(["image/jpeg", "image/png", "image/webp"]);

export function multipartBoundary(type: string) {
  const match = /^multipart\/form-data;[ \t]*boundary=(?:([A-Za-z0-9_'.()+,-]{1,70})|"([A-Za-z0-9_'.()+,-]{1,70})")$/i.exec(type);
  if (!match) throw new StudioError("Use a supported multipart upload boundary.", 415, "MULTIPART_TYPE");
  return match[1] ?? match[2];
}

type PhotoPart = { bytes: Buffer; type: string };
export function multipart(data: Buffer, boundary: string) {
  const first = Buffer.from("--" + boundary);
  const marker = Buffer.from("\r\n--" + boundary);
  const same = (offset: number, bytes: Buffer) => data.subarray(offset, offset + bytes.length).equals(bytes);
  const fields = new Map<string, string>();
  const photos: PhotoPart[] = [];
  const invalid = () => new StudioError("Multipart upload is malformed.", 400, "MULTIPART");
  if (!same(0, first)) throw invalid();
  let at = first.length;
  for (let part = 0; part < 7; part++) {
    if (!same(at, CRLF)) throw invalid();
    const headersAt = at + CRLF.length;
    const separator = data.subarray(headersAt, headersAt + 4096 + DIVIDER.length).indexOf(DIVIDER);
    if (separator === -1) throw invalid();
    const end = headersAt + separator;
    const headers = data.toString("latin1", headersAt, end).split("\r\n");
    if (headers.some(line => [...line].some(char => char.charCodeAt(0) < 32 || char.charCodeAt(0) === 127))) throw invalid();
    const disposition = headers.filter(line => /^content-disposition:/i.test(line));
    const types = headers.filter(line => /^content-type:/i.test(line));
    if (disposition.length !== 1 || types.length > 1 || headers.length !== disposition.length + types.length) throw invalid();
    const parsed = /^content-disposition: *form-data; *name="(mode|consent|controls|intake|photos)"(?:; *filename="([^"]*)")?$/i.exec(disposition[0]);
    if (!parsed || !["mode", "consent", "controls", "intake", "photos"].includes(parsed[1])) throw invalid();
    const [, name, filename] = parsed;
    const beginning = end + DIVIDER.length;
    let next = data.indexOf(marker, beginning);
    while (next !== -1 && !same(next + marker.length, CRLF) && !same(next + marker.length, CLOSING)) {
      next = data.indexOf(marker, next + 1);
    }
    if (next === -1) throw invalid();
    const bytes = data.subarray(beginning, next);
    if (name === "photos") {
      const type = types[0]?.slice("content-type:".length).trim().toLowerCase();
      if (!type || !acceptedMime.has(type)) throw new StudioError("Unsupported photo MIME type.", 415, "PHOTO_TYPE");
      if (!filename || !bytes.length || photos.length === 3) throw invalid();
      photos.push({ bytes, type });
    } else {
      if (filename !== undefined || types.length || fields.has(name) || bytes.length > 1024) throw invalid();
      try { fields.set(name, text.decode(bytes)); } catch { throw invalid(); }
    }
    at = next + marker.length;
    if (same(at, CLOSING)) {
      at += CLOSING.length;
      if (at !== data.length && !(at + CRLF.length === data.length && same(at, CRLF))) throw invalid();
      return { fields, photos };
    }
  }
  throw invalid();
}
