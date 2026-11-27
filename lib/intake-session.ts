import { createHmac, randomBytes } from "node:crypto";
import { equal, StudioError } from "./http";

const globalSession = globalThis as typeof globalThis & {chronoIntakeKey?: Buffer};
const key = globalSession.chronoIntakeKey ??= randomBytes(32);
const sign = (text:string) => createHmac("sha256",key).update(text).digest("base64url");
const lifetime = 15 * 60_000;

export function intakeSession(token?: string | null) {
  if ((process.env.STUDIO_OPERATOR_TOKEN?.length ?? 0) < 32 || !token) return undefined;
  const fields = token.split(".");
  if (fields.length !== 3 || !/^[a-zA-Z0-9_-]{24}$/.test(fields[0]) ||
      !/^\d{13}$/.test(fields[1]) || !/^[a-zA-Z0-9_-]{43}$/.test(fields[2]) ||
      Number(fields[1]) <= Date.now() || !equal(fields[2],sign(fields[0]+"."+fields[1]))) return undefined;
  return fields[0];
}

export function issueIntakeSession(token: string | null) {
  if ((process.env.STUDIO_OPERATOR_TOKEN?.length ?? 0) < 32) return undefined;
  if (intakeSession(token)) return token!;
  const text = randomBytes(18).toString("base64url") + "." + (Date.now()+lifetime);
  return text + "." + sign(text);
}

export function requireIntakeSession(token: string | null) {
  const session = intakeSession(token);
  if (!session) throw new StudioError("An authenticated private intake session is required.",403,"INTAKE_SESSION");
  return session;
}
