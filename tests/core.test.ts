import {test} from "node:test";
import assert from "node:assert/strict";
import {mkdtempSync, rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import sharp from "sharp";
import {defaults, settingsSchema, submissionSchema} from "../lib/contract";
import {normalizeImage, upload} from "../lib/server/images";
import {Ledger} from "../lib/server/ledger";
import {allowedOutput, boundedBytes, cloudRender, cosine, isPublicAddress} from "../lib/server/providers";

test("settings reject coercion, unknown options, and out-of-range changes", () => {
  assert.deepEqual(settingsSchema.parse(defaults), defaults);
  assert.equal(settingsSchema.safeParse({...defaults, age: "52"}).success, false);
  assert.equal(settingsSchema.safeParse({...defaults, hydration: 101}).success, false);
  assert.equal(settingsSchema.safeParse({...defaults, lens: "200mm"}).success, false);
  assert.equal(submissionSchema.safeParse({mode:"local", settings:defaults, consent:false, cloudConsent:false, approvedCeiling:0}).success, false);
});

test("the durable integer ledger rejects duplicate and over-cap dispatches", () => {
  const directory = mkdtempSync(join(tmpdir(), "chrono-ledger-"));
  const path = join(directory, "ledger.sqlite");
  const first = new Ledger(path);
  const second = new Ledger(path);
  try {
    assert.equal(first.reserve("a", 8000, 16000), true);
    assert.equal(second.reserve("a", 8000, 16000), false);
    assert.equal(second.reserve("b", 8001, 16000), false);
    assert.equal(second.reserve("b", 8000, 16000), true);
    assert.equal(first.reserve("c", 1, 16000), false);
    assert.equal(first.total(), 16000);
    const reopened = new Ledger(path);
    assert.equal(reopened.total(), 16000);
    reopened.close();
  } finally {
    first.close(); second.close();
    rmSync(directory, {recursive:true, force:true});
  }
});

test("raster normalization strips metadata and aligns EXIF orientation", async () => {
  const image = await sharp({create:{width:80,height:100,channels:3,background:"#7ad"}})
    .jpeg().withMetadata({orientation:6}).toBuffer();
  const output = await sharp(await normalizeImage(image, "image/jpeg")).metadata();
  assert.equal(output.exif, undefined);
  assert.equal(output.icc, undefined);
  assert.equal(output.width, 100);
  assert.equal(output.height, 80);
  await assert.rejects(normalizeImage(image, "image/png"), /valid JPEG/);
  await assert.rejects(normalizeImage(Buffer.from("<svg/>"), "image/jpeg"), /valid JPEG/);
});

test("multipart decode cleansly rejects extra photos and corrupt bytes", async () => {
  const body = new FormData();
  body.append("payload", JSON.stringify({mode:"local", settings:defaults, consent:true, cloudConsent:false, approvedCeiling:0}));
  const broken = new Blob([new Uint8Array([255,216,255,1,2,3])], {type:"image/jpeg"});
  body.append("photos", broken, "test.jpg");
  await assert.rejects(upload(new Request("http://127.0.0.1", {method:"POST", body})), /could not be decoded/);
  for (let i = 0; i < 3; i++) body.append("photos", broken, "extra.jpg");
  await assert.rejects(upload(new Request("http://127.0.0.1", {method:"POST", body})), /one to three|Too many/);
});

test("cloud result URLs and streamed responses are bounded", async () => {
  assert.equal(allowedOutput("https://pbxt.replicate.delivery/a.jpg").hostname, "pbxt.replicate.delivery");
  assert.throws(() => allowedOutput("https://other.replicate.delivery/a.jpg"));
  assert.throws(() => allowedOutput("https://replicate.delivery:8080/a.jpg"));
  assert.throws(() => allowedOutput("http://replicate.delivery/a.jpg"));
  assert.throws(() => allowedOutput("https://cdn.replicate.delivery.example.org/a.jpg"));
  assert.throws(() => allowedOutput("https://user@replicate.delivery/a.jpg"));
  assert.equal(isPublicAddress("2606:4700::1111"), true);
  for (const address of ["127.0.0.1", "::ffff:127.0.0.1", "64:ff9b::1234", "64:ff9b:1::1234", "fe80::1"]) {
    assert.equal(isPublicAddress(address), false);
  }
  const tooLarge = new ReadableStream({start(controller) {controller.enqueue(new Uint8Array(33));controller.close();}});
  await assert.rejects(boundedBytes(new Response(tooLarge), 32), /too large/);
});

test("cosine rejects undefined norms and preserves real similarity", () => {
  assert.equal(cosine([1,0], [1,0]), 1);
  assert.equal(cosine([1,0], [-1,0]), -1);
  assert.equal(cosine([1,0], [0,1]), 0);
  assert.throws(() => cosine([0,0], [1,0]), /norm/);
});

test("an ambiguous provider create is debited exactly once and never re-dispatched", async context => {
  let debit = 0;
  const upstream = context.mock.method(globalThis, "fetch", async (_url: RequestInfo | URL, options?: RequestInit) => {
    assert.equal(options?.method, "POST");
    assert.equal(options?.redirect, "error");
    assert.ok(new Headers(options?.headers).get("Cancel-After"));
    throw new Error("Connection lost after submit.");
  });
  await assert.rejects(cloudRender([Buffer.from("sample")], defaults, new AbortController().signal, () => {debit++;}), /Connection lost/);
  assert.equal(upstream.mock.callCount(), 1);
  assert.equal(debit, 1);
});

test("cancel during create retains the debit and cancels the known remote prediction", async context => {
  const controller = new AbortController();
  const calls: string[] = [];
  let debit = 0;
  context.mock.method(globalThis, "fetch", async (url: RequestInfo | URL, options?: RequestInit) => {
    calls.push(String(url));
    if (calls.length === 1) {
      controller.abort();
      assert.equal(options?.signal?.aborted, false);
      return Response.json({id:"prediction123", status:"starting", version:""});
    }
    return new Response(null, {status: 204});
  });
  await assert.rejects(cloudRender([Buffer.from("sample")], defaults, controller.signal, () => {debit++;}), {name:"AbortError"});
  assert.equal(debit, 1);
  assert.deepEqual(calls, [
    "https://api.replicate.com/v1/predictions",
    "https://api.replicate.com/v1/predictions/prediction123/cancel",
  ]);
});
