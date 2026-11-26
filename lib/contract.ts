import {z} from "zod";

const percent = z.number().int().min(0).max(100);
export const settingsSchema = z.strictObject({
  age: z.number().int().min(18).max(80),
  fullness: z.number().int().min(-30).max(30),
  definition: percent,
  hydration: percent,
  hairLength: percent,
  lighting: percent,
  hairStyle: z.enum(["original", "straight", "wavy", "curly"]),
  lens: z.enum(["35mm", "50mm", "85mm"]),
});
export type Settings = z.infer<typeof settingsSchema>;
export const defaults: Settings = {
  age: 52, fullness: 0, definition: 50, hydration: 55, hairLength: 50,
  lighting: 50, hairStyle: "original", lens: "85mm",
};
export const estimateDefault = 8000;
export const maxPhotoBytes = 6 * 1024 * 1024;
export const maxPhotos = 3;
export const submissionSchema = z.strictObject({
  mode: z.enum(["local", "cloud"]),
  settings: settingsSchema,
  consent: z.literal(true),
  cloudConsent: z.boolean(),
  approvedCeiling: z.number().int().nonnegative(),
});
export type Submission = z.infer<typeof submissionSchema>;
export type JobStatus = "queued" | "running" | "completed" | "rejected" | "failed";
export type PublicJob = {
  id: string; mode: Submission["mode"]; status: JobStatus;
  estimatedMicros: number; score: number | null; result: string | null; message: string | null;
};
export type StudioStatus = {
  authenticated: boolean; authConfigured: boolean; local: boolean; cloud: boolean;
  estimate: number; ceiling: number; encumbered: number; cap: number; threshold: number;
};
export const dollars = (micros: number, digits = 3) => "$" + (micros / 1_000_000).toFixed(digits);
