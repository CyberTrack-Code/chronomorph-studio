import { test } from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createServer } from "node:net";

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

test("production Next server: upload, validation, deterministic edit, replay and purge", async () => {
  const probe = createServer();
  await new Promise(resolve => probe.listen(0, "127.0.0.1", resolve));
  const port = probe.address().port;
  await new Promise(resolve => probe.close(resolve));
  const origin = "http://127.0.0.1:" + port;
  const directory = await mkdtemp(join(tmpdir(), "chrono-http-"));
  const environment = { ...process.env, STUDIO_ORIGIN: origin, STUDIO_DB: join(directory, "ledger.sqlite"), STUDIO_RELEASE_EVIDENCE: "" };
  delete environment.STUDIO_OPERATOR_TOKEN;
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
    assert.equal((await (await fetch(origin + "/api/studio")).json()).proof, undefined);
    const initial = await (await fetch(origin + "/api/studio", { headers: { "X-Studio-Intent": "boot", "Sec-Fetch-Site": "same-origin" } })).json();
    assert.equal(initial.localEnabled, false);
    assert.equal(initial.cloudEnabled, false);
    assert.equal(initial.cap, 500_000_000);
    assert.equal(initial.spent, 0);
    const proof = { Origin: origin, "X-Studio-Proof": initial.proof };
    const controls = { age: 54, fullness: 0, definition: 55, hydration: 65, hairLength: 38,
      hairStyle: "Natural", lighting: "Dramatic", lens: "85 mm" };
    const source = await readFile("public/demo/reference.webp");
    function submit(key, mode = "demo", contentType = "image/webp", values = controls, headers = proof) {
      const multipart = new FormData();
      multipart.set("mode", mode);
      multipart.set("consent", "yes");
      multipart.set("controls", JSON.stringify(values));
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
      terminal = await (await fetch(origin + "/api/studio/" + job.id)).json();
      if (terminal.status === "succeeded" || terminal.status === "failed") break;
      await sleep(200);
    }
    assert.equal(terminal.status, "succeeded", JSON.stringify(terminal) + logs);
    assert.equal(terminal.score, undefined);
    const photo = await fetch(origin + "/api/studio/" + job.id + "?photo");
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
    assert.equal((await fetch(origin + "/api/studio/" + job.id + "?photo")).status, 404);
  } finally {
    const stopped = new Promise(resolve => child.once("exit", resolve));
    if (child.exitCode === null) { child.kill(); await stopped; }
    await rm(directory, { recursive: true, force: true });
  }
});
