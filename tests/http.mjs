// Exercises the production HTTP routes against an isolated, deterministic model adapter.
import assert from "node:assert/strict";
import {once} from "node:events";
import {createServer} from "node:http";
import {spawn} from "node:child_process";
import {setTimeout as delay} from "node:timers/promises";
import sharp from "sharp";

const jpeg = async background => sharp({create:{width:120,height:120,channels:3,background}}).jpeg().toBuffer();
const [reference, result] = await Promise.all([jpeg("#225533"), jpeg("#aa3322")]);
const token = "integration-operator-token-1234567890";
const engineToken = "integration-engine-token-1234567890";
let rejectResult = false;
let holdRender = false;
let renders = 0;
const engine = createServer(async (request, response) => {
  try {
    assert.equal(request.headers.authorization, "Bearer " + engineToken);
    const chunks = [];
    for await (const chunk of request) chunks.push(chunk);
    const input = JSON.parse(Buffer.concat(chunks));
    assert.ok(input.photos.length >= 1);
    if (request.url === "/v1/embeddings") {
      const vectors = await Promise.all(input.photos.map(async photo => {
        const stats = await sharp(Buffer.from(photo.split(",")[1], "base64")).stats();
        const mismatch = rejectResult && stats.channels[0].mean > stats.channels[1].mean;
        const embedding = Array(512).fill(0);
        embedding[mismatch ? 1 : 0] = 1;
        return embedding;
      }));
      response.setHeader("Content-Type", "application/json");
      response.end(JSON.stringify({embeddings:vectors}));
    } else if (request.url === "/v1/render") {
      assert.equal(input.settings.age, 52);
      renders++;
      if (holdRender) await delay(1800);
      response.setHeader("Content-Type", "image/jpeg");
      response.end(result);
    } else {response.writeHead(404).end();}
  } catch (error) {console.error(error); response.writeHead(500).end();}
}).listen(0, "127.0.0.1");
await once(engine, "listening");
const portProbe = createServer().listen(0, "127.0.0.1");
await once(portProbe, "listening");
const port = portProbe.address().port;
await new Promise(resolve => portProbe.close(resolve));
const origin = "http://127.0.0.1:" + port;
const child = spawn(process.execPath, ["node_modules/next/dist/bin/next","start","--hostname","127.0.0.1","--port",String(port)],
  {stdio: "inherit", env: {...process.env, STUDIO_ORIGIN:origin, STUDIO_OPERATOR_TOKEN:token,
    STUDIO_ENGINE_TOKEN:engineToken, STUDIO_LOCAL_RENDER:"1", REPLICATE_API_TOKEN:"",
    STUDIO_ENGINE_URL:"http://127.0.0.1:" + engine.address().port}});
const headers = {"origin":origin, "sec-fetch-site":"same-origin"};
const fields = {mode:"local",settings:{age:52,fullness:0,definition:50,hydration:55,hairLength:50,
  lighting:50,hairStyle:"original",lens:"85mm"},consent:true,cloudConsent:false,approvedCeiling:0};

const route = (path, options) => fetch(origin + path, options);
const mutate = (path, cookie, method, body) => route(path, {method, body, headers:{...headers, cookie}});
async function unlock() {
  const response = await route("/api/session", {method:"POST", headers:{...headers,"x-studio-token":token}});
  assert.equal(response.status, 200);
  const cookie = response.headers.get("set-cookie");
  assert.match(cookie, /HttpOnly; SameSite=Strict/);
  return cookie.split(";")[0];
}
async function submit(cookie, files = [reference], opts = {}) {
  const body = new FormData();
  body.append("payload", JSON.stringify({...fields,...opts}));
  for (const photo of files) body.append("photos", new Blob([photo],{type:"image/jpeg"}), "test.jpg");
  return mutate("/api/jobs", cookie, "POST", body);
}
async function finish(job, cookie) {
  for (let tries = 0; tries < 60; tries++) {
    const response = await route("/api/jobs/" + job.id, {headers:{cookie}});
    assert.equal(response.status, 200);
    const next = await response.json();
    if (!["queued","running"].includes(next.status)) return next;
    await delay(100);
  }
  throw new Error("Job did not finish.");
}

try {
  let page;
  for (let i = 0; i < 60; i++) {
    try {page = await route("/"); break;} catch {await delay(250);}
  }
  assert.equal(page?.status, 200);
  assert.match(await page.text(), /Prediction Studio/);
  assert.equal((await route("/api/session", {headers:{"sec-fetch-site":"cross-site"}})).status, 403);
  assert.equal((await route("/api/session", {method:"POST", headers:{"x-studio-token":token}})).status, 403);
  assert.equal((await submit("")).status, 401);
  const cookie = await unlock();
  const other = await unlock();
  const config = await route("/api/session", {headers:{cookie}}).then(res => res.json());
  assert.equal(config.local, true);
  assert.equal(config.cloud, false);
  assert.equal((await submit(cookie, [Buffer.from("<svg/>")])).status, 415);
  assert.equal((await submit(cookie, [reference], {consent:false})).status, 400);
  let response = await submit(cookie, [reference, reference, reference]);
  assert.equal(response.status, 202);
  let job = await finish(await response.json(), cookie);
  assert.equal(job.status, "completed");
  assert.equal(job.score, 100);
  assert.equal(job.estimatedMicros, 0);
  assert.equal((await route(job.result, {headers:{cookie:other}})).status, 404);
  assert.equal((await route(job.result)).status, 401);
  response = await route(job.result, {headers:{cookie}});
  assert.equal(response.status, 200);
  assert.match(response.headers.get("cache-control"), /no-store/);
  assert.equal(response.headers.get("content-type"), "image/jpeg");
  assert.equal((await sharp(Buffer.from(await response.arrayBuffer())).metadata()).format, "jpeg");
  assert.equal((await mutate("/api/jobs/" + job.id, cookie, "DELETE")).status, 204);
  assert.equal((await route(job.result, {headers:{cookie}})).status, 404);

  rejectResult = true;
  response = await submit(cookie);
  assert.equal(response.status, 202);
  job = await finish(await response.json(), cookie);
  assert.equal(job.status, "rejected");
  assert.equal(job.score, 0);
  assert.equal(job.result, null);
  const rendersBefore = renders;
  response = await submit(cookie, [reference, result]);
  assert.equal(response.status, 202);
  assert.equal((await finish(await response.json(), cookie)).status, "rejected");
  assert.equal(renders, rendersBefore);
  rejectResult = false;

  holdRender = true;
  response = await submit(cookie);
  assert.equal(response.status, 202);
  job = await response.json();
  assert.equal((await mutate("/api/jobs/" + job.id, cookie, "DELETE")).status, 204);
  assert.equal((await route("/api/jobs/" + job.id, {headers:{cookie}})).status, 404);
  assert.equal((await mutate("/api/session", cookie, "DELETE")).status, 200);
  assert.equal((await submit(cookie)).status, 401);
  console.log("Production HTTP smoke test passed (session isolation, uploads, render, rejection, cancellation and revocation).");
} finally {
  child.kill();
  engine.closeAllConnections();
  engine.close();
}
