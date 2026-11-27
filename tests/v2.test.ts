import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { budgets } from "./v2-fixtures";
import { applyPreset, controlsSchema, defaults, keys, matrix, normalize, resolveConditioning } from "../lib/controls";
import { describeMass, intakeSchema, summarizeIntake } from "../lib/trajectory";
import { mediaProcess, sanitizePhoto } from "../lib/photos";

test("all 16 controls validate exact ranges, units and stepped values",()=>{
  assert.equal(keys.length,16);
  assert.deepEqual(controlsSchema.parse(defaults),defaults);
  for(const key of keys) {
    const {min,max}=matrix[key];
    for(const value of [min,max]) assert.ok(controlsSchema.safeParse({...defaults,[key]:value}).success,key);
    for(const value of [min-1,max+1,Number.NaN,1.25,"1"]) assert.equal(controlsSchema.safeParse({...defaults,[key]:value}).success,false,key);
  }
  assert.equal(controlsSchema.safeParse({...defaults,temperature:5650}).success,false);
  assert.equal(normalize({...defaults,definition:-20}).definition,-.5);
  assert.equal(normalize({...defaults,definition:30}).definition,.5);
  assert.equal(normalize({...defaults,age:85}).age,1);
});

test("conflict order caps age effects and shares only local shape budget",()=>{
  const raw=normalize({...defaults,...budgets});
  const result=resolveConditioning(raw);
  assert.ok(raw.definition>result.effective.definition);
  assert.deepEqual(raw.definition,1);
  assert.ok(result.effective.hydration<1);
  assert.ok(result.effective.elasticity<1);
  assert.deepEqual(result.effective.tan,raw.tan);
  const v=result.effective;
  assert.ok(Math.abs(v.fullness)+Math.abs(v.definition)+.7*Math.abs(v.neck)+.55*Math.abs(v.brow)<=1.85+1e-12);
  assert.equal(applyPreset(0,defaults),null);
  assert.equal(applyPreset(1,defaults,75)?.age,85);
  assert.equal(applyPreset(5,{...defaults,grain:90},49)?.age,49);
});

test("intake uses conservative adult age intervals and does not accept raw mass fields",()=>{
  const record=(ageMonths:number,uncertaintyMonths:number)=>({ageMonths,uncertaintyMonths,capture:"matched-declared" as const});
  const mixed=[record(390,3),record(360,6),record(410,3)];
  assert.equal(summarizeIntake(mixed).latest,2);
  assert.equal(summarizeIntake(mixed).comparable,true);
  assert.equal(summarizeIntake([record(400,6),record(412,6)]).latest,undefined);
  assert.equal(summarizeIntake([record(400,4),record(418,4)]).comparable,false);
  assert.equal(summarizeIntake([record(410,2),record(400,2),record(405,4)]).comparable,false);
  assert.equal(intakeSchema.safeParse({version:1,visits:[record(216,1)]}).success,false);
  assert.equal(intakeSchema.safeParse({version:1,visits:[{...record(400,1),kg:70}]}).success,false);
  assert.equal(describeMass({kg:75,errorKg:.5,source:"same-scale"},{kg:75.9,errorKg:.5,source:"same-scale"}),"within uncertainty");
  assert.equal(describeMass({kg:75,errorKg:.5,source:"same-scale"},{kg:77,errorKg:.5,source:"same-scale"}),"gain");
  assert.equal(describeMass({kg:75,errorKg:.5,source:"other"},{kg:77,errorKg:.5,source:"same-scale"}),null);
});

test("each flagship slider changes actual deterministic preview output",async()=>{
  const photo=await sanitizePhoto(await readFile("public/demo/reference.webp"),"image/webp");
  const output=(controls:typeof defaults)=>mediaProcess(photo,"matrix:"+Buffer.from(JSON.stringify(resolveConditioning(normalize(controls)).effective)).toString("base64url"));
  const baseline=await output(defaults);
  for(const field of keys){
    const {max}=matrix[field];
    const transformed=await output({...defaults,[field]:max});
    assert.notDeepEqual(transformed,baseline,field);
    transformed.fill(0);
  }
  assert.deepEqual(await output(defaults),baseline);
  baseline.fill(0);photo.fill(0);
});
