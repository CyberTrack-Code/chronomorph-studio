import { z } from "zod";

export const groups = [
  { id: "age", title: "Biological & Age", fields: ["age", "elasticity", "fullness"] },
  { id: "shape", title: "Craniofacial & Muscle Tone", fields: ["definition", "neck", "brow"] },
  { id: "hair", title: "Hair & Facial Hair", fields: ["hairLength", "hairDensity", "silver", "facialHair"] },
  { id: "skin", title: "Skin & Micro-Detail", fields: ["hydration", "tan", "fatigue"] },
  { id: "optics", title: "Camera & Studio Lighting", fields: ["focal", "temperature", "grain"] }
] as const;

type ControlSpec = {label: string; min: number; max: number; initial: number; unit?: string; step?: number; choices?: readonly string[]};
export const matrix = {
  age: { label: "Target age", min: 18, max: 85, initial: 45, unit: " yrs" },
  elasticity: { label: "Collagen & elasticity", min: -50, max: 50, initial: 0, unit: "%" },
  fullness: { label: "Facial volume & fat", min: -30, max: 30, initial: 0, unit: "%" },
  definition: { label: "Masseter & jawline", min: -40, max: 60, initial: 0, unit: "%" },
  neck: { label: "Neck & submental tone", min: -40, max: 60, initial: 0, unit: "%" },
  brow: { label: "Brow & periorbital tone", min: -30, max: 30, initial: 0, unit: "%" },
  hairLength: { label: "Hair length", min: 0, max: 4, initial: 2, choices: ["Buzz", "Short", "Medium", "Long", "Shoulder"] },
  hairDensity: { label: "Hair density & hairline", min: -40, max: 30, initial: 0, unit: "%" },
  silver: { label: "Silver & graying", min: 0, max: 100, initial: 0, unit: "%" },
  facialHair: { label: "Facial hair", min: 0, max: 3, initial: 0, choices: ["Clean shaven", "Stubble", "Short beard", "Full beard"] },
  hydration: { label: "Hydration & pore clarity", min: -40, max: 50, initial: 0, unit: "%" },
  tan: { label: "Complexion & tan shift", min: -30, max: 30, initial: 0, unit: "%" },
  fatigue: { label: "Under-eye fatigue", min: -50, max: 50, initial: 0, unit: "%" },
  focal: { label: "Focal length", min: 0, max: 3, initial: 2, choices: ["24 mm", "50 mm", "85 mm", "135 mm"] },
  temperature: { label: "Key light & temperature", min: 2800, max: 7000, initial: 5600, step: 100, unit: " K" },
  grain: { label: "Micro-texture & film grain", min: 0, max: 100, initial: 0, unit: "%" }
} satisfies Record<string, ControlSpec>;

export type Control = keyof typeof matrix;
export type Controls = Record<Control, number>;
export const keys = Object.keys(matrix) as Control[];
const shape = Object.fromEntries(keys.map(key => {
  const spec: ControlSpec = matrix[key];
  const rule = z.number().int().min(spec.min).max(spec.max);
  return [key, spec.step ? rule.multipleOf(spec.step) : rule];
})) as Record<Control, z.ZodNumber>;
export const controlsSchema = z.object(shape).strict();
export const defaults = Object.fromEntries(keys.map(key => [key, matrix[key].initial])) as Controls;
export const modeSchema = z.enum(["demo", "local", "cloud"]);
export type Mode = z.infer<typeof modeSchema>;

const signed = new Set<Control>(["elasticity","fullness","definition","neck","brow","hairDensity","hydration","tan","fatigue"]);
const focalLengths = [24, 50, 85, 135] as const;
export const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));
export function display(key: Control, value: number) {
  const spec: ControlSpec = matrix[key];
  return spec.choices?.[value] ?? (signed.has(key) && value > 0 ? "+" : "") + value + (spec.unit ?? "");
}

export type Conditioning = Controls & {matrixVersion: 2};
export function normalize(raw: Controls): Conditioning {
  const normalized = {} as Controls;
  for (const key of keys) {
    const { min, max } = matrix[key];
    const value = raw[key];
    normalized[key] = signed.has(key) ? value / (value < 0 ? -min : max) : (value - min) / (max - min);
  }
  return { matrixVersion: 2, ...normalized };
}

export function resolveConditioning(value: Conditioning) {
  const effective = { ...value };
  const maturity = clamp((18 + 67 * value.age - 55) / 30, 0, 1);
  effective.elasticity = Math.min(value.elasticity, 1 - 0.65 * maturity);
  effective.hydration = Math.min(value.hydration, 1 - 0.4 * maturity);
  if (value.fullness > 0 && value.definition > 0) {
    effective.definition = Math.min(value.definition, 1 - 0.7 * value.fullness);
  }
  const demand = Math.abs(effective.fullness) + Math.abs(effective.definition) +
    0.7 * Math.abs(effective.neck) + 0.55 * Math.abs(effective.brow);
  const factor = demand > 1.85 ? 1.85 / demand : 1;
  for (const key of ["fullness", "definition", "neck", "brow"] as const) effective[key] *= factor;
  return {
    effective, clipped: keys.filter(key => Math.abs(effective[key] - value[key]) > 1e-8),
    focalMm: focalLengths[Math.round(value.focal * 3)],
    kelvin: Math.round(2800 + 4200 * value.temperature),
    keyFill: 1.6 + 2.4 * Math.abs(value.temperature - 2 / 3)
  };
}

export const presets = [
  { name: "+15 Years Natural", years: 15, values: { elasticity: -18, silver: 24, fatigue: 8 } },
  { name: "+30 Years Silver", years: 30, values: { elasticity: -34, silver: 80, hairDensity: -16, fatigue: 16 } },
  { name: "Lean Athlete −15% BF", values: { fullness: -15, definition: 37, neck: 26, hydration: 9 } },
  { name: "Bulk +15% Mass", values: { fullness: 15, definition: 11, neck: -15, brow: 5 } },
  { name: "Editorial 85mm Portrait", values: { focal: 2, temperature: 5600, hydration: 14, grain: 20 } },
  { name: "Reset All", reset: true, values: {} }
] satisfies ReadonlyArray<{name: string; years?: number; reset?: boolean; values: Partial<Controls>}>;

export function applyPreset(index: number, current: Controls, baseline?: number): Controls | null {
  const preset = presets[index];
  if (!preset) return null;
  if (preset.years !== undefined && baseline === undefined) return null;
  const result = { ...(preset.reset ? defaults : current), ...preset.values };
  if (baseline !== undefined && (preset.years !== undefined || preset.reset)) {
    result.age = clamp(Math.round(baseline) + (preset.years ?? 0), 18, 85);
  }
  return result;
}
