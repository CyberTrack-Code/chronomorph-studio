import { test } from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createServer } from "node:net";
import { DatabaseSync } from "node:sqlite";
import sharp from "sharp";

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

test("production Next server: upload, validation, deterministic edit, replay and purge", async () => {
  const probe = createServer();
  await new Promise(resolve => probe.listen(0, "127.0.0.1", resolve));
  const port = probe.address().port;
  await new Promise(resolve => probe.close(resolve));
  const origin = "http://127.0.0.1:" + port;
  const directory = await mkdtemp(join(tmpdir(), "chrono-http-"));
  const environment = { ...process.env, STUDIO_ORIGIN: origin, STUDIO_DB: join(directory, "ledger.sqlite"), STUDIO_RELEASE_EVIDENCE: "" };
  const operator = "integration-test-credential-is-not-a-secret";
  environment.STUDIO_OPERATOR_TOKEN = operator;
  const auth = { Authorization: "Bearer " + operator };
  const child = spawn(process.execPath, ["node_modules/next/dist/bin/next", "start", "--hostname", "127.0.0.1", "--port", String(port)], {
    env: environment,
    stdio: ["ignore", "pipe", "pipe"], windowsHide: true
  });
  let logs = "";
  child.stdout.on("data", bytes => { logs += bytes; });
  child.stderr.on("data", bytes => { logs += bytes; });
  try {
    let ready;
    for (let n = 0; n < 60 && !ready; n++) {
      await sleep(200);
      ready = await fetch(origin).catch(() => null);
    }
    assert.ok(ready?.ok, logs);
    assert.match(await ready.text(), /Portrait Studio/);
    assert.equal((await fetch(origin + "/api/studio")).status, 401);
    assert.equal((await (await fetch(origin + "/api/studio",{headers:auth})).json()).proof, undefined);
    const initial = await (await fetch(origin + "/api/studio", { headers: { ...auth, "X-Studio-Intent": "boot", "Sec-Fetch-Site": "same-origin" } })).json();
    assert.equal(initial.localEnabled, false);
    assert.equal(initial.cloudEnabled, false);
    assert.equal(initial.cap, 500_000_000);
    assert.equal(initial.spent, 0);
    const proof = { ...auth, Origin: origin, "X-Studio-Proof": initial.proof };
    const controls = {age:54,elasticity:0,fullness:0,definition:0,neck:0,brow:0,hairLength:2,hairDensity:0,
      silver:0,facialHair:0,hydration:0,tan:0,fatigue:0,focal:2,temperature:7000,grain:15};
    const source = await readFile("public/demo/reference.webp");
    function submit(key, mode = "demo", contentType = "image/webp", values = controls, headers = proof, intake) {
      const multipart = new FormData();
      multipart.set("mode", mode);
      multipart.set("consent", "yes");
      multipart.set("controls", JSON.stringify(values));
      if (intake) multipart.set("intake",JSON.stringify(intake));
      multipart.append("photos", new Blob([source], { type: contentType }), "reference.webp");
      return fetch(origin + "/api/studio", { method: "POST", headers: { ...headers, "Idempotency-Key": key }, body: multipart });
    }
    assert.equal((await submit(randomUUID(), "demo", "image/png")).status, 415);
    assert.equal((await submit(randomUUID(), "cloud")).status, 503);
    assert.equal((await submit(randomUUID(), "demo", "image/webp", controls, { ...proof, Origin: "http://127.0.0.1:9" })).status, 403);
    const key = randomUUID();
    const accepted = await submit(key);
    assert.equal(accepted.status, 202, logs);
    const job = await accepted.json();
    let terminal;
    for (let n = 0; n < 60; n++) {
      terminal = await (await fetch(origin + "/api/studio/" + job.id,{headers:auth})).json();
      if (terminal.status === "succeeded" || terminal.status === "failed") break;
      await sleep(200);
    }
    assert.equal(terminal.status, "succeeded", JSON.stringify(terminal) + logs);
    assert.equal(terminal.score, undefined);
    const photo = await fetch(origin + "/api/studio/" + job.id + "?photo",{headers:auth});
    assert.equal(photo.headers.get("content-type"), "image/jpeg");
    assert.match(photo.headers.get("cache-control"), /no-store/);
    const bytes = new Uint8Array(await photo.arrayBuffer());
    assert.ok(bytes.length > 2000);
    assert.equal(bytes[0], 255);
    const replay = await submit(key);
    assert.equal(replay.status, 200);
    assert.equal((await replay.json()).id, job.id);
    assert.equal((await submit(key, "demo", "image/webp", { ...controls, age: 40 })).status, 409);
    assert.equal((await fetch(origin + "/api/studio/" + job.id, { method: "DELETE", headers: proof })).status, 200);
    assert.equal((await fetch(origin + "/api/studio/" + job.id + "?photo",{headers:auth})).status, 404);
    const cloned = {...proof,"X-Intake-Session":initial.intakeSession};
    const intake = {version:1,visits:[{ageMonths:480,uncertaintyMonths:2,capture:"matched-declared"}]};
    assert.equal((await submit(randomUUID(),"demo","image/webp",controls,proof,intake)).status,403);
    assert.equal((await submit(randomUUID(),"cloud","image/webp",controls,cloned,intake)).status,422);
    const privateStart = await submit(randomUUID(),"demo","image/webp",controls,cloned,intake);
    assert.equal(privateStart.status,202);
    const privateJob = await privateStart.json();
    assert.equal((await fetch(origin+"/api/studio/"+privateJob.id,{headers:auth})).status,404);
    let privateStatus;
    for(let n=0;n<60;n++){
      privateStatus=await (await fetch(origin+"/api/studio/"+privateJob.id,{headers:cloned})).json();
      if(privateStatus.status==="succeeded"||privateStatus.status==="failed")break;
      await sleep(200);
    }
    assert.equal(privateStatus.status,"succeeded");
    assert.equal((await fetch(origin+"/api/studio/"+privateJob.id+"?photo",{headers:cloned})).status,200);
    const db=new DatabaseSync(join(directory,"ledger.sqlite"),{readOnly:true});
    try { assert.equal(db.prepare("SELECT id FROM studio_jobs WHERE id=?").get(privateJob.id),undefined); }
    finally { db.close(); }
    async function renderAtSource(values) {
      const submitted = await submit(randomUUID(), "demo", "image/webp", values, cloned, intake);
      assert.equal(submitted.status, 202);
      const renderJob = await submitted.json();
      for (let n = 0; n < 60; n++) {
        const frame = await fetch(origin + "/api/studio/" + renderJob.id + "?photo", { headers: cloned });
        if (frame.ok) return Buffer.from(await frame.arrayBuffer());
        await frame.arrayBuffer();
        await sleep(200);
      }
      assert.fail("Private render did not publish a frame.");
    }
    const neutral = { ...controls, age: 40, temperature: 5600, grain: 0 };
    const { data: pixels, info } = await sharp(source).autoOrient()
      .resize(1280, 1280, { fit: "inside", withoutEnlargement: true })
      .flatten({ background: "#292638" }).toColourspace("srgb").withIccProfile("srgb", { attach: false })
      .raw().toBuffer({ resolveWithObject: true });
    const canonical = await sharp(pixels, { raw: { width: info.width, height: info.height, channels: 3 } })
      .jpeg({ quality: 89 }).toBuffer();
    assert.deepEqual(await renderAtSource(neutral), canonical);
    assert.notDeepEqual(await renderAtSource({ ...neutral, temperature: 7000 }), canonical);
    assert.equal((await fetch(origin+"/api/studio",{method:"DELETE",headers:cloned})).status,200);
    assert.equal((await fetch(origin+"/api/studio/"+privateJob.id,{headers:cloned})).status,404);
  } finally {
    const stopped = new Promise(resolve => child.once("exit", resolve));
    if (child.exitCode === null) { child.kill(); await stopped; }
    await rm(directory, { recursive: true, force: true });
  }
});
