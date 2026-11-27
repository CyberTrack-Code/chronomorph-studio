import { readFileSync } from "node:fs";
import { createHash, createPublicKey, verify } from "node:crypto";
import { z } from "zod";

const artifact = z.string().regex(/^[0-9a-f]{64}$/);
const timestamp = z.number().int().positive().safe();
const evidence = z.object({
  version: z.literal(1), matrixVersion: z.literal(2), issued: timestamp, expires: timestamp,
  sandboxEvidence: artifact, calibrationEvidence: artifact, licenseEvidence: artifact,
  hipSoakEvidence: artifact, modelBundle: artifact, decoderSha256: artifact
}).strict();
const cloud = z.object({
  version: z.literal(1), matrixVersion: z.literal(2), issued: timestamp, expires: timestamp, provider: z.literal("replicate"),
  model: artifact, profile: artifact, ceiling: z.number().int().min(1).max(500_000_000),
  bound: z.number().int().min(1).max(500_000_000),
  estimate: z.number().int().min(1), seconds: z.number().int().min(10).max(600),
  contractEvidence: artifact, custodyEvidence: artifact, correlationEvidence: artifact
}).strict().refine(data => data.estimate <= data.bound && data.bound <= data.ceiling);
const receipt = z.object({ receiptVersion: z.literal(1), job: z.string().uuid(), provider: z.string().regex(/^[a-zA-Z0-9_-]{1,100}$/),
  charged: z.number().int().min(0).max(9_000_000_000_000), final: z.literal(true) }).strict();

function readSigned<T>(file: string | undefined, keyFile: string | undefined, schema: z.ZodType<T>) {
  if (!file || !keyFile) return null;
  try {
    const data = readFileSync(file);
    if (data.length > 16_384) return null;
    const signature = readFileSync(file + ".sig");
    const key = createPublicKey(readFileSync(keyFile));
    if (signature.length !== 64 || key.asymmetricKeyType !== "ed25519" || !verify(null, data, key, signature)) return null;
    return schema.parse(JSON.parse(data.toString("utf8")));
  } catch { return null; }
}

function validEpoch(entry: { issued: number; expires: number }) {
  const minimum = Number(process.env.STUDIO_MIN_RELEASE_EPOCH);
  const now = Math.floor(Date.now() / 1000);
  return Number.isSafeInteger(minimum) && minimum > 0 && entry.issued >= minimum && entry.issued <= now && entry.expires > now;
}
export function localEvidence() {
  if ((process.env.STUDIO_OPERATOR_TOKEN?.length ?? 0) < 32 || (process.env.STUDIO_FINGERPRINT_KEY?.length ?? 0) < 32) return null;
  const data = readSigned(process.env.STUDIO_RELEASE_EVIDENCE, process.env.STUDIO_RELEASE_KEY, evidence);
  const decoder = process.env.STUDIO_MEDIA_LAUNCHER;
  if (!data || !validEpoch(data) || !decoder) return null;
  try {
    return createHash("sha256").update(readFileSync(decoder)).digest("hex") === data.decoderSha256 ? data : null;
  } catch { return null; }
}
export function cloudEvidence() {
  if (!localEvidence()) return null;
  const data = readSigned(process.env.STUDIO_BILLING_POLICY, process.env.STUDIO_BILLING_KEY, cloud);
  return data && validEpoch(data) ? data : null;
}
export function billingReceipt(file: string) {
  return readSigned(file, process.env.STUDIO_BILLING_KEY, receipt);
}
