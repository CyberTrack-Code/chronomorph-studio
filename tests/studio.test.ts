import { test } from "node:test";
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { randomUUID } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import sharp from "sharp";
import { Budget, CAP } from "../lib/budget";
import { boundedBody, loopback, requestProof, sameOrigin } from "../lib/http";
import { sanitizePhoto } from "../lib/photos";
import { analyzePose } from "../lib/pose";
import { validatePrediction } from "../lib/adapters";
import { multipart, multipartBoundary } from "../lib/multipart";

const run = promisify(execFile);
const id = () => randomUUID();

test("SQLite concurrent processes preserve integer cap", async () => {
  const folder = await mkdtemp(join(tmpdir(), "chrono-ledger-"));
  const db = new Budget(join(folder, "race.sqlite"));
  try {
    db.admit("initial", id(), "a", "cloud", 470_000_000);
    const racer = `const {Budget}=require('./lib/budget.ts');const db=new Budget(process.argv[1]);try {
      db.admit(process.argv[2],process.argv[2],'digest','cloud',4_000_000);console.log('accepted')
    }catch(e){if(e.code!=='CAP')throw e;console.log('refused')}finally{db.close()}`;
    const responses = await Promise.all(Array.from({ length: 12 }, (_, n) =>
      run(process.execPath, ["--import", "tsx", "-e", racer, join(folder, "race.sqlite"), String(n)])));
    assert.equal(responses.filter(r => r.stdout.trim() === "accepted").length, 7);
    assert.equal(db.snapshot().held, 498_000_000);
    assert.equal(db.snapshot().cap, CAP);
  } finally {
    db.close();
    await rm(folder, { recursive: true, force: true });
  }
});

test("idempotency, expired pre-dispatch holds, ambiguous and settled outcomes", () => {
  const db = new Budget(":memory:");
  try {
    const old = db.admit("operator", "prior", "input", "cloud", CAP, Date.now() - 20_000).row;
    db.recover();
    assert.equal(db.get(old.id)?.charged, 0);
    const job = db.admit("operator", "new", "input", "cloud", 8000).row;
    assert.equal(db.admit("operator", "new", "input", "cloud", 8000).row.id, job.id);
    assert.throws(() => db.admit("operator", "new", "changed", "cloud", 8000), /different submission/);
    assert.equal(db.dispatch(job.id, 1), true);
    assert.equal(db.dispatch(job.id), false);
    db.recover(Date.now() + 500);
    assert.equal(db.get(job.id)?.phase, "UNKNOWN");
    assert.equal(db.snapshot().held, 8000);
    assert.throws(() => db.admit("operator", "third", "x", "cloud", 8000), /reconciliation/);
    const local = db.admit("operator", "demo", "x", "demo", 0).row;
    assert.equal(db.dispatch(local.id), true);
    db.verify(local.id);
    db.finish(local.id, "ACCEPTED");
    assert.equal(db.get(local.id)?.phase, "FINAL");
    assert.equal(db.settle(job.id, "recovered-provider", 7000), true);
    assert.equal(db.snapshot().pending, 0);
    assert.equal(db.snapshot().spent, 7000);
  } finally { db.close(); }
});

test("signed-receipt accounting transition is terminal and idempotent", () => {
  const db = new Budget(":memory:");
  try {
    const job = db.admit("a", "b", "c", "cloud", 9000).row;
    db.dispatch(job.id);
    db.provider(job.id, "remote-id");
    assert.equal(db.settle(job.id, "remote-id", 9001), false);
    db.verify(job.id);
    db.finish(job.id, "REJECTED");
    assert.equal(db.settle(job.id, "different", 9001), false);
    assert.equal(db.settle(job.id, "remote-id", 9001), true);
    assert.equal(db.settle(job.id, "remote-id", 100), false);
    assert.equal(db.snapshot().spent, 9001);
    assert.equal(db.snapshot().overruns, 1);
    assert.equal(db.snapshot().held, 0);
  } finally { db.close(); }
});

test("photos reject spoofed MIME and pixel bombs and strip EXIF GPS", async () => {
  const pixels = { create: { width: 180, height: 140, channels: 3 as const, background: "red" } };
  const gps = await sharp(pixels).withExif({ IFD0: { Artist: "Private" }, IFD3: {
    GPSLatitudeRef: "N", GPSLatitude: "51/1 30/1 0/1", GPSLongitudeRef: "W", GPSLongitude: "0/1 7/1 0/1"
  } }).jpeg().toBuffer();
  assert.ok((await sharp(gps).metadata()).exif);
  await assert.rejects(sanitizePhoto(gps, "image/png"), /signature/);
  const clean = await sanitizePhoto(gps, "image/jpeg");
  const meta = await sharp(clean).metadata();
  assert.equal(meta.exif, undefined);
  assert.equal(meta.icc, undefined);
  const oversized = await sharp({ create: { width: 4097, height: 4096, channels: 3, background: "#fff" } })
    .png().toBuffer();
  await assert.rejects(sanitizePhoto(oversized, "image/png"), /dimensions/);
  await assert.rejects(sanitizePhoto(gps.subarray(0, 30), "image/jpeg"), /valid still/);
});

test("loopback and pre-body origin proof prevent arbitrary routing and cross-port requests", () => {
  assert.equal(loopback("https://127.0.0.1:8123", "https").hostname, "127.0.0.1");
  for (const address of ["http://127.0.0.1:8123", "https://localhost:8123", "https://2130706433:8123",
    "https://127.0.0.1:8123/path", "https://user@127.0.0.1:8123", "https://169.254.169.254:80"]) {
    assert.throws(() => loopback(address, "https"));
  }
  const request = (origin: string, proof: string) => new Request("http://127.0.0.1:3000/api/studio", {
    method: "POST", headers: { Host: "127.0.0.1:3000", Origin: origin, "X-Studio-Proof": proof }
  });
  assert.doesNotThrow(() => sameOrigin(request("http://127.0.0.1:3000", requestProof())));
  assert.throws(() => sameOrigin(request("http://127.0.0.1:3001", requestProof())));
  assert.throws(() => sameOrigin(request("http://127.0.0.1:3000", "wrong")));
});

test("stream cap and slow body deadline release admission", async () => {
  const data = new Uint8Array(10).fill(1);
  await assert.rejects(boundedBody(new ReadableStream({ start(c) { c.enqueue(data); c.close(); } }), 8), /limit/);
  assert.ok(data.every(x => x === 0));
  await assert.rejects(boundedBody(new ReadableStream(), 10, 20), /deadline/);
});

test("multipart returns owned-buffer views and rejects truncated or repeated fields", () => {
  const boundary = multipartBoundary('multipart/form-data; boundary="chrono-test"');
  const part = '--chrono-test\r\nContent-Disposition: form-data; name="photos"; filename="test.webp"\r\nContent-Type: image/webp\r\n\r\n';
  const photo = "first\r\n--chrono-test-not-a-delimiter\r\nlast";
  const separator = '\r\n--chrono-test\r\nContent-Disposition: form-data; name="mode"\r\n\r\ndemo';
  const ending = '\r\n--chrono-test--';
  const owned = Buffer.from(part + photo + separator + ending);
  const parsed = multipart(owned, boundary);
  assert.equal(parsed.fields.get("mode"), "demo");
  assert.equal(parsed.photos[0].bytes.toString(), photo);
  parsed.photos[0].bytes.fill(0);
  assert.equal(owned.includes(photo), false);
  assert.throws(() => multipart(Buffer.from(part + photo), boundary));
  assert.throws(() => multipart(Buffer.from(part + photo + separator + separator + ending), boundary));
  assert.throws(() => multipart(Buffer.from((part + photo + ending).replace('name="photos"', 'name="Photos"')), boundary));
  assert.throws(() => multipart(Buffer.from((part + photo + ending).replace("image/webp", "image/we\0bp")), boundary));
});

test("browser pose unpacks column-major yaw and excludes reflected and tiny faces", () => {
  const a = 10 * Math.PI / 180;
  const c = Math.cos(a), s = Math.sin(a);
  const matrix = [c,0,-s,0, 0,1,0,0, s,0,c,0, 0,0,-10,1];
  const points = Array.from({ length: 478 }, () => ({ x: 0, y: 0 }));
  points[362].x = .15;
  points[473].x = .2;
  const pose = analyzePose(matrix, points, 800, 900);
  assert.ok(Math.abs(pose.yaw - 10) < 1e-8);
  assert.deepEqual(pose.warnings, []);
  points[473].x = 0;
  assert.deepEqual(analyzePose(matrix, points, 800, 900).warnings, []);
  assert.match(analyzePose(matrix, points, 200, 900).warnings.join(), /closer/);
  const reflected = [...matrix]; reflected[5] = -1;
  assert.throws(() => analyzePose(reflected, points, 800, 900), /reflected/);
});

test("render protocol refuses missing, foreign or failed verification", () => {
  const profile = "a".repeat(64);
  const result = { jpeg: "a".repeat(30), cosine: .8, geometryDrift: .02, geometryRmsPx: 1.2, baselineAge: 44,
    referenceIndex: 0, geometryPassed: true, fidelityPassed: true, profile };
  assert.equal(validatePrediction(result, profile).cosine, .8);
  assert.throws(() => validatePrediction(result, "b".repeat(64)), /accepted/);
  assert.throws(() => validatePrediction({ ...result, geometryPassed: false }, profile), /accepted/);
  assert.throws(() => validatePrediction({ ...result, jpeg: "https://other.invalid/photo" }, profile), /accepted/);
});
