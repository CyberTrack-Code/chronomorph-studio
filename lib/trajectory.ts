import { z } from "zod";

export const intakeSchema = z.object({
  version: z.literal(1),
  visits: z.array(z.object({
    ageMonths: z.number().int().min(216).max(1440).nullable(),
    uncertaintyMonths: z.number().int().min(0).max(24),
    capture: z.enum(["matched-declared","unknown"])
  }).strict()).min(1).max(3)
}).strict().superRefine(({visits}, ctx) => {
  for (const [index, visit] of visits.entries()) {
    if (visit.ageMonths !== null && visit.ageMonths - visit.uncertaintyMonths < 216) {
      ctx.addIssue({code:"custom",path:["visits",index,"ageMonths"],message:"The entire declared age interval must be adult."});
    }
  }
});
export type Intake = z.infer<typeof intakeSchema>;
export type Visit = Intake["visits"][number];
export const emptyVisit: Visit = {ageMonths:null,uncertaintyMonths:6,capture:"unknown"};

export function summarizeIntake(visits: readonly Visit[]) {
  const dated = visits.flatMap((visit,index) => visit.ageMonths === null ? [] :
    [{age:visit.ageMonths, error:visit.uncertaintyMonths, index, matched:visit.capture === "matched-declared"}]);
  const ordered = dated.sort((a,b) => a.age-b.age || a.index-b.index);
  const latest = ordered.at(-1);
  const gaps = ordered.slice(1).map((item,i) => item.age-item.error-ordered[i].age-ordered[i].error);
  const unique = Boolean(latest && (ordered.length === 1
    ? latest.index === 0
    : ordered.length === visits.length && gaps.every(gap => gap > 0)));
  const span = unique && latest && ordered.length > 1
    ? latest.age-latest.error-ordered[0].age-ordered[0].error : null;
  return {
    latest: unique ? latest?.index : undefined,
    baseline: unique && latest ? latest.age/12 : undefined,
    comparable: span !== null && span >= 12 && ordered.every(item => item.matched),
    spanMonths: span,
    dated: dated.length
  };
}
export type MassObservation = {kg: number; errorKg: number; source: "same-scale" | "other"};
export function describeMass(before: MassObservation | undefined, after: MassObservation | undefined) {
  const valid = (record: MassObservation | undefined): record is MassObservation =>
    Boolean(record && Number.isFinite(record.kg) && record.kg >= 25 && record.kg <= 450 &&
      Number.isFinite(record.errorKg) && record.errorKg >= .1 && record.errorKg <= 10 && record.source === "same-scale");
  if (!valid(before) || !valid(after)) return null;
  const delta = after.kg-before.kg;
  return Math.abs(delta) > before.errorKg+after.errorKg ? (delta>0 ? "gain" : "loss") : "within uncertainty";
}
