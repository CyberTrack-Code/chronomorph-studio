import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { readFile } from "node:fs/promises";
import { createInterface } from "node:readline";
import { request } from "node:http";
import { once } from "node:events";
import { test } from "node:test";
import { chromium } from "playwright-core";
import sharp from "sharp";

async function launchHost(env = {}) {
  const child = spawn(process.execPath, [".next/workstation-host.mjs"], {
    stdio: ["pipe", "pipe", "pipe"], windowsHide: true, env: { ...process.env, ...env },
  });
  child.stderr.on("data", chunk => {
    if (env.CHRONOMORPH_HD_DIAGNOSTICS === "1") process.stderr.write(chunk);
  });
  const lines = createInterface({ input: child.stdout });
  const stop = async () => {
    const closed = child.exitCode === null ? once(child, "exit") : Promise.resolve();
    child.stdin.end();
    await closed;
    lines.close();
  };
  try {
    const [raw] = await once(lines, "line", { signal: AbortSignal.timeout(6000) });
    const proof = JSON.parse(raw);
    assert.match(proof.origin, /^http:\/\/127\.0\.0\.1:\d{1,5}$/);
    assert.match(proof.bearer, /^[A-Za-z0-9_-]{43}$/);
    assert.match(proof.csrf, /^[A-Za-z0-9_-]{43}$/);
    assert.notEqual(proof.bearer, proof.csrf);
    assert.ok(!child.spawnargs.some(value => value.includes(proof.bearer) || value.includes(proof.csrf)));
    return { proof, stop };
  } catch (error) {
    await stop();
    throw error;
  }
}

test("HD host rejects invalid framing and joins a cancelled partial upload before reuse", async () => {
  const host = await launchHost();
  const { proof } = host;
  const headers = { Origin: proof.origin, Authorization: "Bearer " + proof.bearer,
    "X-Studio-CSRF": proof.csrf, "Content-Type": "application/octet-stream" };
  const origin = new URL(proof.origin);
  const post = (path, body, input = headers) => fetch(proof.origin + path, { method: "POST", headers: input, body });
  const packet = Buffer.alloc(60 + 6 * 128 * 128);
  packet.write("CMH1");
  [128, 128, 420, 420].forEach((value, i) => packet.writeUInt16BE(value, 4 + i * 2));
  packet.writeUInt32BE(1, 12);
  packet.writeUInt16BE(1, 16);
  packet.fill(90, 60);
  let pending;
  try {
    assert.equal((await post("/hd", packet, { ...headers, Origin: "http://127.0.0.1:1" })).status, 403);
    assert.equal((await post("/hd", Buffer.alloc(59))).status, 413);
    assert.equal((await post("/hd", packet, { ...headers, "Content-Type": "image/png" })).status, 415);
    assert.equal((await post("/hd", Buffer.alloc(60))).status, 400);
    pending = request(origin + "hd", { method: "POST", headers: { ...headers, "Content-Length": packet.length } });
    pending.on("error", () => {});
    pending.write(packet.subarray(0, 61));
    let phase;
    for (let n = 0; n < 20; n++) {
      phase = (await (await post("/hd/status")).json()).phase;
      if (phase === "preparing") break;
      await new Promise(done => setTimeout(done, 25));
    }
    assert.equal(phase, "preparing");
    assert.equal((await post("/hd", packet)).status, 429);
    assert.equal((await post("/session/clear")).status, 204);
    assert.equal((await (await post("/hd/status")).json()).phase, "idle");
    const retry = await post("/hd", packet);
    assert.equal(retry.status, 200);
    assert.equal(retry.headers.get("x-hd-result"), "anchor");
    assert.equal(retry.headers.get("x-hd-revision"), "1");
    assert.deepEqual(Buffer.from(await retry.arrayBuffer()).subarray(8), packet.subarray(60 + 3 * 128 * 128));
  } finally {
    pending?.destroy();
    packet.fill(0);
    await host.stop();
  }
});

async function connectPage(page, proof) {
  await page.addInitScript(credentials => {
    window.studioFrameProbe = true;
    window.addEventListener("studio-anchor-probed", event => { window.testAnchor = event.detail; });
    const bridge = new EventTarget();
    bridge.postMessage = message => {
      if (message === "bootstrap-ready") {
        queueMicrotask(() => bridge.dispatchEvent(new MessageEvent("message", { data: credentials })));
      }
    };
    Object.defineProperty(window.chrome ??= {}, "webview", { value: bridge });
  }, proof);
  await page.goto(proof.origin);
  await page.getByRole("button", { name: "Open portrait example" }).click();
}

test("static workstation host authenticates before ingest and serves canonical bytes over live loopback", async () => {
  const { proof, stop } = await launchHost();
  const portrait = await readFile("public/demo/reference.webp");
  try {
    const landing = await fetch(proof.origin);
    assert.equal(landing.status, 200);
    assert.match(landing.headers.get("content-security-policy"), /frame-ancestors 'none'/);
    assert.equal((await landing.text()).includes(proof.bearer), false);
    const headers = { Origin: proof.origin, "Content-Type": "image/webp",
      Authorization: "Bearer " + proof.bearer, "X-Studio-CSRF": proof.csrf };
    const send = (path, values) => fetch(proof.origin + path, { ...values, method: "POST" });
    assert.equal((await send("/intake", { headers: { ...headers, Origin: "http://127.0.0.1:1" }, body: portrait })).status, 403);
    assert.equal((await send("/intake", { headers: { ...headers, "X-Studio-CSRF": "invalid" }, body: portrait })).status, 403);
    assert.equal((await send("/intake", { headers: { ...headers, Authorization: "Bearer invalid" }, body: portrait })).status, 403);
    assert.equal((await send("/intake", { headers, body: Buffer.from("not an image") })).status, 415);

    const loaded = await send("/intake", { headers, body: portrait });
    assert.equal(loaded.status, 200);
    const frame = Buffer.from(await loaded.arrayBuffer());
    const { data, info } = await sharp(portrait).toColourspace("srgb").withIccProfile("srgb", { attach: false })
      .removeAlpha().raw().toBuffer({ resolveWithObject: true });
    assert.equal(frame.readUInt32BE(0), info.width);
    assert.equal(frame.readUInt32BE(4), info.height);
    assert.deepEqual(frame.subarray(8), data);
    assert.equal((await send("/session/clear", { headers })).status, 204);
    frame.fill(0);
    data.fill(0);
  } finally {
    portrait.fill(0);
    await stop();
  }
});

test("Clear Session fences an unfinished intake before another portrait can publish", async () => {
  const { proof, stop } = await launchHost();
  const image = await readFile("public/demo/reference.webp");
  const headers = { Origin: proof.origin, Authorization: "Bearer " + proof.bearer, "X-Studio-CSRF": proof.csrf };
  const intakeHeaders = { ...headers, "Content-Type": "image/webp" };
  let stalled;
  try {
    stalled = request(proof.origin + "/intake", {
      method: "POST", headers: { ...intakeHeaders, "Content-Length": image.length },
    });
    const stalledClosed = new Promise(resolve => {
      stalled.once("error", resolve);
      stalled.once("close", resolve);
    });
    await new Promise((resolve, reject) => stalled.write(image.subarray(0, 1024), error => error ? reject(error) : resolve()));
    const send = () => fetch(proof.origin + "/intake", { method: "POST", headers: intakeHeaders, body: image });
    assert.equal((await send()).status, 429);
    assert.equal((await fetch(proof.origin + "/session/clear", { method: "POST", headers })).status, 204);
    await stalledClosed;
    const next = await send();
    assert.equal(next.status, 200);
    new Uint8Array(await next.arrayBuffer()).fill(0);
  } finally {
    stalled?.destroy();
    image.fill(0);
    await stop();
  }
});

test("Edge executes real 478-landmark intake, WebGL2 same-age edits and the independent garment view", async () => {
  const { proof, stop } = await launchHost();
  let browser;
  try {
    browser = await chromium.launch({ channel: "msedge", headless: true });
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await connectPage(page, proof);
    const status = page.getByRole("status");
    try {
      await page.getByText("Portrait ready · WebGL2", { exact: true }).waitFor({ timeout: 12000 });
    } catch (error) {
      throw new Error("Portrait state was " + await status.innerText() + ". " + errors.join(" "), { cause: error });
    }
    const preview = page.getByLabel("WebGL2 portrait illustration");
    await page.waitForFunction(() => typeof window.testAnchor === "boolean");
    assert.equal(await page.evaluate(() => window.testAnchor), true);
    const before = await preview.screenshot();
    await page.getByRole("button", { name: "Split wipe" }).click();
    await page.getByRole("slider", { name: "Split" }).fill("100");
    await page.getByLabel("Canonical portrait").waitFor();
    await page.getByRole("button", { name: "Edit view" }).click();
    assert.deepEqual(await page.evaluate(async () => ({
      query: location.search, hash: location.hash,
      local: localStorage.length, session: sessionStorage.length, cookies: document.cookie,
      databases: (await indexedDB.databases()).length,
      workers: (await navigator.serviceWorker.getRegistrations()).length,
    })), { query: "", hash: "", local: 0, session: 0, cookies: "", databases: 0, workers: 0 });
    await page.getByRole("spinbutton", { name: "Exposure in ticks" }).fill("650");
    await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
    const after = await preview.screenshot();
    assert.ok(!after.equals(before), "Exposure did not reach the framebuffer.");
    await page.getByRole("button", { name: "Reset edits" }).click();
    await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
    assert.ok((await preview.screenshot()).equals(before), "Neutral reset pixels diverged.");
    const renderCases = [
      "Cheek fullness", "Cheek definition", "Periorbital fullness", "Jaw contour", "Lip fullness",
      "Fine texture", "Wrinkles", "Pigment contrast", "Sheen", "Gray hair", "Visible hair density",
      "Hair styling", "Background blur", "Roll", "Framing", "Light azimuth", "White balance",
    ];
    for (const name of renderCases) {
      const levels = name === "Background blur" ? [250, 500, 1000] : [-1000, -500, -250, 250, 500, 1000];
      for (const value of levels) {
        await page.getByRole("spinbutton", { name: name + " in ticks" }).fill(String(value));
        await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
        assert.ok(!(await preview.screenshot()).equals(before), name + " did not reach the framebuffer at " + value + ".");
      }
      await page.getByRole("button", { name: "Reset edits" }).click();
    }
    if (process.env.CHRONOMORPH_STRESS === "1") {
      const timing = await page.evaluate(async () => {
        const field = document.getElementById("tick-cheek");
        const context = document.querySelector('[aria-label="WebGL2 portrait illustration"]').getContext("webgl2");
        const debug = context.getExtension("WEBGL_debug_renderer_info");
        const renderer = debug ? context.getParameter(debug.UNMASKED_RENDERER_WEBGL) : "unavailable";
        window.studioSyncProbe = true;
        const nativeValue = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set;
        const cadence = [];
        performance.clearMeasures("studio-frame-work");
        let previous = performance.now();
        const start = previous;
        await new Promise(resolve => {
          function scrub(now) {
            if (now - start >= 60_000) { resolve(); return; }
            cadence.push(now - previous);
            previous = now;
            nativeValue.call(field, String(Math.round(Math.sin((now - start) / 260) * 1000)));
            field.dispatchEvent(new Event("input", { bubbles: true }));
            requestAnimationFrame(scrub);
          }
          requestAnimationFrame(scrub);
        });
        const work = performance.getEntriesByName("studio-frame-work").map(entry => entry.duration);
        const percentile = (values, ratio) => {
          const ordered = [...values].sort((a, b) => a - b);
          return ordered[Math.min(ordered.length - 1, Math.floor(ratio * ordered.length))];
        };
        window.studioSyncProbe = false;
        return { renderer, measuredFrames: work.length, cadenceFrames: cadence.length,
          p95Work: percentile(work, .95), p99Work: percentile(work, .99),
          p95RefreshInterval: percentile(cadence, .95), p99RefreshInterval: percentile(cadence, .99),
          intervalsOver33Ms: cadence.filter(value => value > 33.4).length };
      });
      assert.ok(timing.measuredFrames > 2500, JSON.stringify(timing));
      assert.ok(timing.p95Work < 16, JSON.stringify(timing));
      assert.ok(timing.p95RefreshInterval <= 33.4, JSON.stringify(timing));
      process.stdout.write("60-second Edge scrub " + JSON.stringify(timing) + "\n");
    }
    await page.getByRole("button", { name: "Landmarks" }).click();
    await page.getByLabel("Cranial proxies in cyan and gaze diagnostics in pink").waitFor();
    await page.getByRole("button", { name: "Open garment example" }).click();
    const garment = page.getByLabel("Clothed garment illustration");
    const garmentBefore = await garment.screenshot();
    const background = () => garment.evaluate(canvas => [...canvas.getContext("2d").getImageData(12, 12, 25, 25).data]);
    const seamExterior = await background();
    for (const control of ["Stature", "Waist", "Hip"]) {
      const slider = page.getByRole("spinbutton", { name: control + " in ticks" });
      await slider.fill("1000");
      await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
      assert.ok(!(await garment.screenshot()).equals(garmentBefore), control + " did not reach the silhouette.");
      assert.deepEqual(await background(), seamExterior);
      await slider.fill("0");
    }
    const cleared = page.evaluate(() => new Promise(resolve => {
      window.addEventListener("studio-owned-frames-cleared", event => resolve(event.detail), { once: true });
    }));
    await page.getByRole("button", { name: "Clear Session" }).click();
    await page.getByText("Session cleared.", { exact: true }).waitFor();
    assert.deepEqual(await cleared, { portrait: true, garment: true });
    assert.equal(await preview.isVisible(), false);
    assert.equal(await garment.isVisible(), false);
    assert.deepEqual(errors, []);
  } finally {
    await browser?.close();
    await stop();
  }
});

test("Canvas2D fallback paints material changes and cleans up its owned frames", async () => {
  const { proof, stop } = await launchHost();
  let browser;
  try {
    browser = await chromium.launch({ channel: "msedge", headless: true });
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    await page.addInitScript(() => {
      const getContext = HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext = function (mode, ...settings) {
        if (mode === "webgl2" && this.getAttribute("aria-label") === "WebGL2 portrait illustration") return null;
        return getContext.call(this, mode, ...settings);
      };
    });
    await connectPage(page, proof);
    await page.getByText("Portrait ready · Canvas2D fallback", { exact: true }).waitFor();
    const preview = page.getByLabel("Canvas2D portrait illustration");
    const original = await preview.screenshot();
    for (const name of ["Wrinkles", "Sheen", "Gray hair", "White balance"]) {
      await page.getByRole("spinbutton", { name: name + " in ticks" }).fill("1000");
      await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
      assert.ok(!(await preview.screenshot()).equals(original), name + " did not reach Canvas2D.");
      await page.getByRole("button", { name: "Reset edits" }).click();
    }
    const cleared = page.evaluate(() => new Promise(resolve => {
      window.addEventListener("studio-owned-frames-cleared", event => resolve(event.detail), { once: true });
    }));
    await page.getByRole("button", { name: "Clear Session" }).click();
    assert.deepEqual(await cleared, { portrait: true, garment: true });
  } finally {
    await browser?.close();
    await stop();
  }
});

test("HD comparison freezes the Tier 1 layout, retains an earlier revision and clears owned output", async () => {
  const live = process.env.CHRONOMORPH_LIVE_HD === "1";
  const host = await launchHost(live ? { CHRONOMORPH_HD_DIAGNOSTICS: "1" } :
    { CHRONOMORPH_HD_PYTHON: "C:/ChronoMorph-fixture/absent-python.exe" });
  let browser;
  try {
    browser = await chromium.launch({ channel: "msedge", headless: true });
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    await connectPage(page, host.proof);
    await page.getByText("Portrait ready · WebGL2", { exact: true }).waitFor();
    const generate = page.getByRole("button", { name: "Generate HD" });
    const frozen = page.getByLabel("Frozen HD comparison");
    await generate.click();
    await page.getByText(/Canonical comparison · no edit · Revision/).waitFor();
    assert.equal(await page.evaluate(() => {
      const result = document.querySelector('[aria-label="Frozen HD comparison"]');
      const source = document.querySelector('[aria-label="Canonical portrait"]');
      const read = canvas => canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
      const a = read(result), b = read(source);
      return a.length === b.length && a.every((value, i) => value === b[i]);
    }), true);
    const anchor = await frozen.evaluate(canvas => canvas.toDataURL());
    await page.getByRole("spinbutton", { name: "Wrinkles in ticks" }).fill("500");
    await page.getByText(/Earlier edits/).waitFor();
    await generate.click();
    if (live) {
      const outcome = page.locator(".hd-result figcaption");
      await page.waitForFunction(() => /Local parametric HD|Generated HD illustration/.test(
        document.querySelector(".hd-result figcaption")?.textContent ?? ""), undefined, { timeout: 160000 });
      assert.match(await outcome.textContent(), /Generated HD illustration · local ROCm engineering checks passed/);
    } else {
      await page.getByText(/Local parametric HD · ROCm worker unavailable/).waitFor();
    }
    assert.notEqual(await frozen.evaluate(canvas => canvas.toDataURL()), anchor);
    await page.getByRole("button", { name: "Clear Session" }).click();
    assert.equal(await frozen.isVisible(), false);
    assert.deepEqual(await frozen.evaluate(canvas => [canvas.width, canvas.height]), [1, 1]);
  } finally {
    await browser?.close();
    await host.stop();
  }
});
