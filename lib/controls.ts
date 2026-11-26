import { z } from "zod";

export const controlsSchema = z.object({
  age: z.number().int().min(18).max(80),
  fullness: z.number().int().min(-30).max(30),
  definition: z.number().int().min(0).max(100),
  hydration: z.number().int().min(0).max(100),
  hairLength: z.number().int().min(0).max(100),
  hairStyle: z.enum(["Natural", "Textured", "Sleek"]),
  lighting: z.enum(["Soft studio", "Daylight", "Dramatic"]),
  lens: z.enum(["35 mm", "50 mm", "85 mm"])
}).strict();

export type Controls = z.infer<typeof controlsSchema>;
export const defaults: Controls = {
  age: 54, fullness: 0, definition: 55, hydration: 65, hairLength: 38,
  hairStyle: "Natural", lighting: "Soft studio", lens: "85 mm"
};
export const modeSchema = z.enum(["demo", "local", "cloud"]);
export type Mode = z.infer<typeof modeSchema>;

export function normalize(value: Controls) {
  return {
    age: (value.age - 18) / 62, fullness: value.fullness / 30,
    definition: value.definition / 100, hydration: value.hydration / 100,
    hairLength: value.hairLength / 100, hairStyle: value.hairStyle,
    lighting: value.lighting, lens: Number.parseInt(value.lens, 10)
  };
}
export type Conditioning = ReturnType<typeof normalize>;
