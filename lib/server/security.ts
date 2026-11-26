import {createHash, createHmac, randomBytes, randomUUID, timingSafeEqual} from "node:crypto";
import type {NextRequest} from "next/server";
import {config} from "./config";

export class StudioError extends Error {
  constructor(public status: number, message: string) { super(message); }
}
const globals = globalThis as typeof globalThis & {studioSigningKey?: Buffer; studioSessions?: Map<string, number>};
const secret = globals.studioSigningKey ??= randomBytes(32);
const sessions = globals.studioSessions ??= new Map();
export const privateHeaders = {"Cache-Control": "no-store, private", "Vary": "Cookie", "X-Content-Type-Options": "nosniff"};
const secure = config.origin.protocol === "https:";
const cookieName = secure ? "__Host-chronomorph" : "chronomorph_session";
const sign = (value: string) => createHmac("sha256", secret).update(value).digest("hex");
export function sameSecret(a: string, b: string) {
  const hash = (s: string) => createHash("sha256").update(s).digest();
  return timingSafeEqual(hash(a), hash(b));
}
export function boundary(request: NextRequest) {
  const site = request.headers.get("sec-fetch-site");
  if (request.headers.get("host") !== config.origin.host ||
      (site !== null && site !== "same-origin" && site !== "none") ||
      (secure && (config.proxySecret.length < 32 ||
        !sameSecret(request.headers.get("x-chronomorph-proxy") || "", config.proxySecret))) ||
      (request.method !== "GET" && request.headers.get("origin") !== config.origin.origin)) {
    throw new StudioError(403, "Request origin is not permitted.");
  }
}
export function session(request: NextRequest) {
  const cookie = request.cookies.get(cookieName)?.value ?? "";
  if (!/^[0-9a-f-]{36}\.\d{13}\.[0-9a-f]{64}$/.test(cookie)) return null;
  const [id, expiry, signature] = cookie.split(".");
  return Number(expiry) > Date.now() && sessions.get(id) === Number(expiry) &&
    sameSecret(signature, sign(id + "." + expiry)) ? id : null;
}
export function requireSession(request: NextRequest) {
  boundary(request);
  const id = session(request);
  if (!id || !config.authConfigured) throw new StudioError(401, "Unlock the studio to render.");
  return id;
}
export function makeSession() {
  const duration = 8 * 60 * 60;
  const now = Date.now();
  for (const [id, expiry] of sessions) if (expiry <= now) sessions.delete(id);
  const id = randomUUID();
  const expiry = now + duration * 1000;
  sessions.set(id, expiry);
  const value = id + "." + expiry;
  return cookieName + "=" + value + "." + sign(value) + "; Path=/; HttpOnly; SameSite=Strict; Max-Age=" + duration +
    (secure ? "; Secure" : "");
}
export function revokeSession(id: string | null) {
  if (id) sessions.delete(id);
  return cookieName + "=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0" + (secure ? "; Secure" : "");
}
export function json(data: unknown, status = 200, headers: Record<string, string> = {}) {
  return Response.json(data, {status, headers: {...privateHeaders, ...headers}});
}
export function failure(error: unknown) {
  if (error instanceof StudioError) return json({error: error.message}, error.status);
  return json({error: "The studio could not complete this request."}, 500);
}
