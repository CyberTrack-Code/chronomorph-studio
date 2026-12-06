import { FIRST_MONTH, LAST_MONTH } from "./age-trajectory";

export const defaultSourceMonth = 420;

export function validSourceMonth(month: number) {
  return Number.isInteger(month) && month >= FIRST_MONTH && month <= LAST_MONTH;
}

export const editGroups = {
  face: {
    cheek: "Cheek fullness", definition: "Cheek definition", eyes: "Periorbital fullness",
    jaw: "Jaw contour", lips: "Lip fullness",
    texture: "Fine texture", wrinkles: "Wrinkles", pigment: "Pigment contrast", sheen: "Sheen",
    gray: "Gray hair", density: "Visible hair density", styling: "Hair styling",
  },
  body: { stature: "Stature", waist: "Waist", hip: "Hip" },
  studio: {
    blur: "Background blur", roll: "Roll", framing: "Framing", light: "Light azimuth",
    whiteBalance: "White balance", exposure: "Exposure",
  },
} as const;

type Group = keyof typeof editGroups;
export type Edit = { [K in Group]: keyof typeof editGroups[K] }[Group];
export type Edits = Record<Edit, number>;
export const editLabels = { ...editGroups.face, ...editGroups.body, ...editGroups.studio };
export const editKeys = Object.values(editGroups).flatMap(group => Object.keys(group)) as Edit[];
export const neutralEdits = Object.freeze(Object.fromEntries(editKeys.map(key => [key, 0])) as Edits);
export const minimumEdit = (key: Edit) => key === "blur" ? 0 : -1000;

export function boundedEdits(values: Edits) {
  for (const key of editKeys) {
    if (!Number.isInteger(values[key]) || values[key] < minimumEdit(key) || values[key] > 1000) {
      throw new RangeError("Studio edits must use the declared tick ranges.");
    }
  }
  return values;
}
export const habitLabels = { uv: "Outdoor UV Exposure", routine: "SPF / Skin Hydration Routine" } as const;
export const habitKeys = ["uv", "routine"] as const;
export function habitTick(value: number) {
  return Number.isFinite(value) ? Math.max(-1000, Math.min(1000, Math.round(value))) : null;
}
