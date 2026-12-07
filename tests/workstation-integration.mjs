import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { execFile, spawn } from "node:child_process";
import { readFile, writeFile } from "node:fs/promises";
import { createInterface } from "node:readline";
import { request } from "node:http";
import { once } from "node:events";
import { test } from "node:test";
import { setTimeout as delay } from "node:timers/promises";
import { promisify } from "node:util";
import { chromium } from "playwright-core";
import sharp from "sharp";
import modeSwitchAudit from "./mode-switch-audit.mjs";
import installFullSignalPortrait from "./fixtures/full-signal-portrait.mjs";

async function launchHost(env = {}) {
  const child = spawn(process.execPath, [".next/workstation-host.mjs"], {
    stdio: ["pipe", "pipe", "pipe"], windowsHide: true, env: { ...process.env, ...env },
  });
  const traces = [];
  let proof;
  let leakedProof = false;
  const diagnostics = createInterface({ input: child.stderr });
  diagnostics.on("line", line => {
    if (proof && (line.includes(proof.bearer) || line.includes(proof.csrf))) {
      leakedProof = true;
      return;
    }
    if (env.CHRONOMORPH_HD_DIAGNOSTICS === "1" && line.startsWith("trace ")) {
      traces.push(line);
      process.stderr.write(line + "\n");
    }
  });
  const lines = createInterface({ input: child.stdout });
  const stop = async () => {
    const closed = child.exitCode === null ? once(child, "exit") : Promise.resolve();
    child.stdin.end();
    await closed;
    lines.close();
    diagnostics.close();
    assert.equal(leakedProof, false, "The workstation host exposed a bootstrap proof in diagnostics.");
  };
  try {
    const [raw] = await once(lines, "line", { signal: AbortSignal.timeout(6000) });
    proof = JSON.parse(raw);
    assert.match(proof.origin, /^http:\/\/127\.0\.0\.1:\d{1,5}$/);
    assert.match(proof.bearer, /^[A-Za-z0-9_-]{43}$/);
    assert.match(proof.csrf, /^[A-Za-z0-9_-]{43}$/);
    assert.notEqual(proof.bearer, proof.csrf);
    assert.ok(!child.spawnargs.some(value => value.includes(proof.bearer) || value.includes(proof.csrf)));
    return { proof, stop, traces };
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
    assert.equal((await post("/hd", Buffer.alloc(60))).status, 413);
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
    const revised = Buffer.concat([packet.subarray(0, 60), Buffer.from([4, 1, 3, 232, 252, 24, 0, 0]),
      packet.subarray(60)]);
    revised.write("CMH2");
    revised.writeUInt32BE(2, 12);
    const digest = () => createHash("sha256").update(revised).digest("hex");
    const v2 = await post("/hd", revised, { ...headers, "X-HD-Digest": digest() });
    assert.equal(v2.status, 200);
    assert.equal(v2.headers.get("X-HD-Revision"), "2");
    assert.equal(v2.headers.get("X-HD-Digest"), digest());
    assert.deepEqual(Buffer.from(await v2.arrayBuffer()).subarray(8), packet.subarray(60 + 3 * 128 * 128));
    assert.equal((await post("/hd", revised)).status, 400);
    assert.equal((await post("/hd", revised, { ...headers, "X-HD-Digest": "0".repeat(64) })).status, 400);
    revised[61] = 2;
    assert.equal((await post("/hd", revised, { ...headers, "X-HD-Digest": digest() })).status, 400);
    revised.fill(0);
  } finally {
    pending?.destroy();
    packet.fill(0);
    await host.stop();
  }
});

async function connectPage(page, proof, { openExample = true } = {}) {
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
  if (openExample) await openPortraitExample(page);
}

async function openPortraitExample(page) {
  await page.getByRole("button", { name: "Use defaults for the bundled example" }).click();
  await page.getByRole("button", { name: "Open portrait example" }).click();
}

test("guided onboarding validates baseline, preserves the selected scenario, and clears back to Step 1", async () => {
  const host = await launchHost();
  let browser;
  try {
    browser = await chromium.launch({ channel: "msedge", headless: true });
    const page = await browser.newPage({ viewport: { width: 320, height: 800 } });
    await connectPage(page, host.proof, { openExample: false });
    const upload = page.getByRole("button", { name: "Upload Portrait" });
    const live = page.getByRole("button", { name: "Live 60Hz Preview" });
    const example = page.getByRole("button", { name: "Open portrait example" });
    const continueButton = page.getByRole("button", { name: "Continue to portrait intake" });
    const sourceAge = page.getByRole("spinbutton", { name: "Source age in months" });
    const climate = page.getByRole("combobox", { name: "Climate preset" });
    const uv = page.getByRole("spinbutton", { name: "Outdoor UV Exposure in ticks" });
    const routine = page.getByRole("spinbutton", { name: "SPF / Skin Hydration Routine in ticks" });
    const consent = page.getByRole("checkbox", { name: /^I am an adult/ });
    const stepOne = page.getByRole("heading", { name: "Step 1: Scenario & Baseline Setup" });
    const stepTwo = page.getByRole("heading", { name: "Step 2: Portrait Intake" });
    await stepOne.waitFor();
    assert.equal(await live.getAttribute("aria-pressed"), "true");
    assert.equal(await upload.isDisabled(), true);
    assert.equal(await example.isVisible(), false);
    assert.equal(await page.getByRole("slider", { name: "Target age" }).isVisible(), false);
    assert.equal(await continueButton.isDisabled(), true);
    await consent.check();
    for (const bad of ["", "143", "1021", "420.5"]) {
      await sourceAge.fill(bad);
      assert.equal(await continueButton.isDisabled(), true, bad);
    }
    for (const endpoint of ["144", "1020"]) {
      await sourceAge.fill(endpoint);
      assert.equal(await continueButton.isEnabled(), true, endpoint);
    }
    await sourceAge.fill("347");
    await climate.selectOption("2");
    await uv.fill("1200");
    await routine.fill("-1200");
    assert.equal(await uv.inputValue(), "1000");
    assert.equal(await routine.inputValue(), "-1000");
    await page.getByRole("button", { name: "Reset scenario" }).click();
    assert.equal(await climate.inputValue(), "0");
    assert.equal(await uv.inputValue(), "0");
    assert.equal(await routine.inputValue(), "0");
    await climate.selectOption("4");
    await uv.fill("723");
    await routine.fill("-375");

    async function assertNarrowSpacing() {
      const metrics = await page.evaluate(() => {
        const boxes = [...document.querySelectorAll("button, select, input")]
          .filter(element => element.checkVisibility({ visibilityProperty: true }))
          .map(element => element.getBoundingClientRect());
        let smallest = Infinity, overlaps = 0;
        boxes.forEach((a, i) => boxes.slice(i + 1).forEach(b => {
          const horizontal = Math.max(a.left, b.left) - Math.min(a.right, b.right);
          const vertical = Math.max(a.top, b.top) - Math.min(a.bottom, b.bottom);
          if (horizontal < 0 && vertical < 0) overlaps++;
          smallest = Math.min(smallest, Math.hypot(Math.max(0, horizontal), Math.max(0, vertical)));
        }));
        return { smallest, overlaps, width: document.documentElement.scrollWidth };
      });
      assert.ok(metrics.width <= 320 && metrics.smallest >= 8 && metrics.overlaps === 0, JSON.stringify(metrics));
    }

    await assertNarrowSpacing();
    await continueButton.click();
    await stepTwo.waitFor();
    assert.equal(await upload.isEnabled(), true);
    assert.equal(await page.getByRole("button", { name: "Generate HD" }).isVisible(), false);
    await assertNarrowSpacing();
    await example.click();
    await page.getByRole("heading", { name: "Step 3: Interactive Playground" }).waitFor();
    await page.getByLabel("WebGL2 portrait illustration").waitFor();
    assert.equal(await live.getAttribute("aria-pressed"), "true");
    assert.equal(await sourceAge.inputValue(), "347");
    assert.equal(await page.getByRole("slider", { name: "Target age" }).inputValue(), "347");
    await page.getByText("Environment & Habits", { exact: true }).click();
    assert.equal(await climate.inputValue(), "4");
    assert.equal(await uv.inputValue(), "723");
    assert.equal(await routine.inputValue(), "-375");
    assert.equal(await page.getByRole("button", { name: "Generate HD" }).isEnabled(), true);
    await page.getByRole("button", { name: "Clear Session" }).click();
    await stepOne.waitFor();
    assert.equal(await consent.isChecked(), false);
    assert.equal(await sourceAge.inputValue(), "420");
    assert.equal(await climate.inputValue(), "0");
    await page.getByRole("button", { name: "Use defaults for the bundled example" }).click();
    await stepTwo.waitFor();
    assert.equal(await upload.isDisabled(), true);
    assert.equal(await example.isEnabled(), true);
    await consent.check();
    await page.evaluate(() => {
      const fetchLocal = window.fetch;
      window.fetch = (resource, options) => {
        if (resource !== "/intake") return fetchLocal(resource, options);
        window.onboardingIntakeStarted = true;
        return new Promise((_, reject) => options.signal.addEventListener("abort", () => {
          window.onboardingIntakeAborted = true;
          reject(options.signal.reason);
        }, { once: true }));
      };
    });
    await page.getByLabel("Import JPEG, PNG or WebP").setInputFiles("public/demo/reference.webp");
    await page.waitForFunction(() => window.onboardingIntakeStarted);
    await consent.uncheck();
    await stepOne.waitFor();
    await page.waitForFunction(() => window.onboardingIntakeAborted);
    assert.equal(await page.getByLabel("WebGL2 portrait illustration").isVisible(), false);
  } finally {
    await browser?.close();
    await host.stop();
  }
});
test("an expired boot proof is refused before reading the next session body", async () => {
  const first = await launchHost();
  await first.stop();
  const second = await launchHost();
  try {
    assert.notEqual(first.proof.bearer, second.proof.bearer);
    assert.notEqual(first.proof.csrf, second.proof.csrf);
    const { origin, bearer, csrf } = second.proof;
    for (const [name, authorization, token] of [
      ["old pair", first.proof.bearer, first.proof.csrf],
      ["old bearer", first.proof.bearer, csrf],
      ["old CSRF", bearer, first.proof.csrf],
    ]) {
      const expired = request(origin + "/hd", { method: "POST", headers: {
        Origin: origin, Authorization: "Bearer " + authorization, "X-Studio-CSRF": token,
        "Content-Type": "application/octet-stream", "Content-Length": 61,
      } });
      try {
        const completion = once(expired, "response", { signal: AbortSignal.timeout(5000) });
        expired.flushHeaders();
        const [response] = await completion;
        response.resume();
        assert.equal(response.statusCode, 403);
        console.log(JSON.stringify({ expiredProof: name, status: response.statusCode, bodyBytesSent: 0 }));
      } finally { expired.destroy(); }
    }
    const valid = await fetch(origin + "/hd/status", { method: "POST", headers: {
      Origin: origin, Authorization: "Bearer " + bearer, "X-Studio-CSRF": csrf,
    } });
    assert.equal(valid.status, 200);
    assert.deepEqual(await valid.json(), { phase: "idle" });
  } finally { await second.stop(); }
});

test("gallery polish audit measures its responsive geometry, focus and real glass filter", async () => {
  const host = await launchHost();
  let browser;
  try {
    browser = await chromium.launch({ channel: "msedge", headless: true });
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, reducedMotion: "reduce" });
    await connectPage(page, host.proof);
    await page.getByText("Portrait ready · WebGL2", { exact: true }).waitFor();
    await page.getByRole("button", { name: "Split wipe" }).click();
    for (const [width, height] of [[1440, 900], [320, 800]]) {
      await page.setViewportSize({ width, height });
      await page.getByRole("slider", { name: "Split" }).fill("37");
      await page.keyboard.press("Tab");
      await page.getByRole("button", { name: "Clear Session" }).focus();
      await page.evaluate(() => scrollTo(0, 0));
      const layout = await page.evaluate(() => {
        const get = selector => document.querySelector(selector);
        const rect = selector => get(selector).getBoundingClientRect();
        const style = selector => getComputedStyle(get(selector));
        const items = [...document.querySelectorAll("button, summary, input")].filter(element => {
          const closed = element.closest("details:not([open])");
          return (!closed || closed.querySelector("summary") === element)
            && element.checkVisibility({ visibilityProperty: true });
        });
        const overlaps = [];
        const narrowGaps = [];
        items.forEach((first, index) => {
          const a = first.getBoundingClientRect();
          for (const second of items.slice(index + 1)) {
            if (first.contains(second) || second.contains(first)) continue;
            const b = second.getBoundingClientRect();
            const horiz = Math.max(a.left, b.left) - Math.min(a.right, b.right);
            const vert = Math.max(a.top, b.top) - Math.min(a.bottom, b.bottom);
            const pair = [first.id || first.getAttribute("aria-label") || first.textContent,
              second.id || second.getAttribute("aria-label") || second.textContent];
            if (horiz < 0 && vert < 0) overlaps.push(pair);
            narrowGaps.push({ pair, px: Math.hypot(Math.max(0, horiz), Math.max(0, vert)) });
          }
        });
        const bar = rect(".topbar"), button = rect(".clear"), focus = style(".clear");
        const halo = parseFloat(focus.outlineWidth) + parseFloat(focus.outlineOffset);
        const mode = rect(".tier-switch");
        const inactive = get('.tier-switch button[aria-pressed="false"]');
        const inactiveBox = inactive.getBoundingClientRect();
        const textRange = document.createRange();
        textRange.selectNodeContents(inactive);
        const inactiveText = textRange.getBoundingClientRect();
        const wipe = rect(".wipe"), divider = rect(".wipe-divider");
        const stage = rect(".stage"), timeline = rect(".timeline"), track = rect("#target-age");
        const ticks = [...document.querySelectorAll(".age-ticks span")].map(el => el.getBoundingClientRect());
        return {
          viewport: [innerWidth, innerHeight], documentWidth: document.documentElement.scrollWidth,
          controls: items.length, overlaps, spacing: {
            pairs: narrowGaps.length, smallest: narrowGaps.reduce((nearest, item) => item.px < nearest.px ? item : nearest),
            under8: narrowGaps.filter(item => item.px < 8),
          }, glass: [style(".topbar").backgroundColor, style(".topbar").backdropFilter,
            style(".topbar").borderTopColor], accent: style(".wipe-divider").backgroundColor,
          numbers: [style(".telemetry").fontVariantNumeric, style(".target-age output").fontVariantNumeric,
            style(".tick-readout span").fontVariantNumeric],
          telemetry: [style(".telemetry").color, style(".telemetry").fontSize, style(".telemetry").gap],
          inactiveMode: {
            color: getComputedStyle(inactive).color,
            pillToHeader: bar.right - mode.right,
            textToPill: mode.right - inactiveText.right,
            textToButton: inactiveBox.right - inactiveText.right,
          },
          focus: [focus.outlineColor, focus.outlineWidth, focus.outlineOffset],
          focusClearance: Math.min(button.left - bar.left, bar.right - button.right,
            button.top - bar.top, bar.bottom - button.bottom) - halo,
          wipeError: Math.abs(divider.left + divider.width / 2 - (wipe.left + wipe.width * 0.37)),
          galleryAlign: Math.max(Math.abs(stage.left - timeline.left), Math.abs(stage.right - timeline.right)),
          timelineTrackMargin: Math.min(track.left - timeline.left, timeline.right - track.right),
          tickMinGap: Math.min(...ticks.slice(1).map((tick, i) => tick.left - ticks[i].right)),
        };
      });
      const { under8, ...spacing } = layout.spacing;
      console.log("gallery-layout " + JSON.stringify({ ...layout, spacing }));
      const mode = await page.evaluate(modeSwitchAudit);
      console.log("mode-switch " + JSON.stringify(mode));
      assert.deepEqual(mode.viewport, [width, height]);
      assert.equal(mode.overlap, false);
      assert.ok(mode.gap >= 8 && mode.inset >= 8, JSON.stringify(mode));
      assert.ok(mode.options.every(option => option.textClearance >= 8), JSON.stringify(mode));
      assert.equal(mode.contrast.length, 2);
      assert.ok(mode.contrast[0] >= 8.32 && mode.contrast[1] >= 12.10, JSON.stringify(mode));
      assert.deepEqual(layout.viewport, [width, height]);
      assert.ok(layout.documentWidth <= width);
      assert.ok(layout.controls >= 20);
      assert.deepEqual(layout.overlaps, []);
      if (width === 320) {
        assert.equal(layout.controls, 33);
        assert.equal(spacing.pairs, 528);
        assert.deepEqual(under8, [], "Every independent control pair needs at least 8 CSS px between bounding boxes.");
      }
      assert.deepEqual(layout.glass, ["rgba(255, 255, 255, 0.74)", "blur(22px) saturate(1.8)", "rgba(186, 230, 253, 0.8)"]);
      assert.equal(layout.accent, "rgb(56, 189, 248)");
      assert.deepEqual(layout.numbers, Array(3).fill("tabular-nums"));
      assert.deepEqual(layout.telemetry, ["rgb(71, 85, 105)", "10.5px", "7.5px"]);
      assert.equal(layout.inactiveMode.color, "rgb(71, 85, 105)");
      assert.ok(layout.inactiveMode.pillToHeader >= 6 && layout.inactiveMode.textToPill >= 7
        && layout.inactiveMode.textToButton >= 6, JSON.stringify(layout.inactiveMode));
      assert.deepEqual(layout.focus, ["rgb(3, 105, 161)", "2px", "3px"]);
      assert.ok(layout.focusClearance >= 4, "Clear Session keyboard focus needs space inside the header.");
      assert.ok(layout.wipeError <= 0.5 && layout.galleryAlign <= 0.5);
      assert.ok(layout.timelineTrackMargin >= 12 && layout.tickMinGap > 0);
      if (process.env.CHRONOMORPH_GALLERY_CAPTURE === "1")
        await page.screenshot({ path: `.next/chronomorph-polish-${width}.png`, animations: "disabled" });
    }

    await page.evaluate(() => {
      const swatch = document.createElement("div");
      swatch.id = "glass-audit";
      Object.assign(swatch.style, { position: "fixed", left: "40px", top: "300px", width: "220px", height: "90px",
        background: "repeating-linear-gradient(90deg, #05345a 0 4px, #fff 4px 8px)", zIndex: "10000" });
      const glass = document.createElement("div");
      glass.className = "topbar";
      Object.assign(glass.style, { position: "absolute", inset: "0", borderRadius: "0" });
      swatch.append(glass);
      document.body.append(swatch);
    });
    const stripeContrast = async () => {
      const png = await page.locator("#glass-audit").screenshot();
      const { data, info } = await sharp(png).extract({ left: 40, top: 40, width: 140, height: 1 }).raw()
        .toBuffer({ resolveWithObject: true });
      const intensity = Array.from({ length: info.width }, (_, i) => data[i * info.channels]);
      return Math.max(...intensity) - Math.min(...intensity);
    };
    const filtered = await stripeContrast();
    await page.locator("#glass-audit .topbar").evaluate(element => { element.style.backdropFilter = "none"; });
    const control = await stripeContrast();
    assert.ok(control >= 40 && filtered <= control / 4, JSON.stringify({ control, filtered }));
    console.log("gallery-glass-pixels " + JSON.stringify({ stripeRedChannelSpan: { filtered, control }, blur: "22px" }));
  } finally {
    await browser?.close();
    await host.stop();
  }
});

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
    const invalidHost = request(proof.origin + "/intake", { method: "POST",
      headers: { ...headers, Host: "localhost", "Content-Length": portrait.length } });
    try {
      const reply = once(invalidHost, "response", { signal: AbortSignal.timeout(5000) });
      invalidHost.flushHeaders();
      const [response] = await reply;
      response.resume();
      assert.equal(response.statusCode, 403);
    } finally { invalidHost.destroy(); }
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
    let externalRequests = 0;
    page.on("pageerror", error => errors.push(error.message));
    page.on("request", request => {
      const url = new URL(request.url());
      if ((url.protocol === "https:" || url.protocol === "http:") && url.origin !== proof.origin) externalRequests++;
    });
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
    const glass = await page.locator(".topbar").evaluate(element => {
      const style = getComputedStyle(element);
      return [style.backdropFilter, style.backgroundColor, style.borderTopColor];
    });
    assert.deepEqual(glass, ["blur(22px) saturate(1.8)", "rgba(255, 255, 255, 0.74)", "rgba(186, 230, 253, 0.8)"]);
    const media = await page.context().newCDPSession(page);
    await media.send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-reduced-transparency", value: "reduce" }] });
    assert.deepEqual(await page.locator(".topbar").evaluate(bar => {
      const style = getComputedStyle(bar);
      return [style.backdropFilter, style.backgroundColor];
    }), ["none", "rgb(255, 255, 255)"]);
    await media.send("Emulation.setEmulatedMedia", { features: [] });
    await media.detach();
    assert.equal(await page.getByRole("button", { name: "Live 60Hz Preview" }).getAttribute("aria-pressed"), "true");
    await page.getByRole("button", { name: "HD RX 9070 XT Render" }).click();
    await page.getByText("Generate HD to compare a frozen edit.").waitFor();
    assert.equal(await preview.isVisible(), false);
    await page.getByRole("button", { name: "Live 60Hz Preview" }).click();
    const signed = page.locator("#tick-cheek");
    await page.evaluate(async () => {
      const frame = () => new Promise(resolve => requestAnimationFrame(resolve));
      await frame();
      await frame();
      performance.clearMeasures("studio-frame-work");
      const range = document.getElementById("tick-cheek");
      const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set;
      for (const value of [-300, 100, 400, 500]) {
        set.call(range, String(value));
        range.dispatchEvent(new Event("input", { bubbles: true }));
      }
      await frame();
      await frame();
    });
    assert.equal(await page.evaluate(() => performance.getEntriesByName("studio-frame-work").length), 1);
    assert.equal(await page.getByRole("spinbutton", { name: "Cheek fullness in ticks" }).inputValue(), "500");
    for (const [tick, start, end] of [[-500, "25%", "50%"], [250, "50%", "62.5%"]]) {
      await signed.fill(String(tick));
      await page.waitForFunction(value => document.querySelector("#tick-cheek").closest(".adjustment")
        .querySelector(".tick-readout input").valueAsNumber === value, tick);
      assert.deepEqual(await signed.evaluate(element => [element.style.getPropertyValue("--fill-start"),
        element.style.getPropertyValue("--fill-end"), element.closest(".adjustment").querySelector(".tick-readout span").textContent]),
      [start, end, tick > 0 ? "+" + tick : String(tick)]);
    }
    await signed.press("ArrowRight");
    assert.equal(await signed.inputValue(), "251");
    await signed.dblclick({ position: { x: 25, y: 10 } });
    assert.equal(await signed.inputValue(), "0");
    const age = page.locator("#target-age");
    await age.press("Home");
    assert.equal(await age.inputValue(), "144");
    await age.press("End");
    assert.equal(await age.inputValue(), "1020");
    await age.dblclick({ position: { x: 25, y: 10 } });
    assert.equal(await age.inputValue(), "420");
    await page.getByText("Cranial & Growth", { exact: true }).click();
    assert.equal(await signed.isVisible(), false);
    await page.getByText("Cranial & Growth", { exact: true }).click();
    await page.getByRole("button", { name: "Split wipe" }).click();
    await page.locator(".wipe-divider").waitFor();
    if (process.env.CHRONOMORPH_GALLERY_CAPTURE === "1") {
      await page.screenshot({ path: ".next/chronomorph-gallery-desktop.png", animations: "disabled" });
      await page.keyboard.press("Tab");
      const clear = page.getByRole("button", { name: "Clear Session" });
      await clear.focus();
      assert.equal(await clear.evaluate(element => getComputedStyle(element).outlineColor), "rgb(3, 105, 161)");
      await page.screenshot({ path: ".next/chronomorph-gallery-focus.png", animations: "disabled" });
      await page.setViewportSize({ width: 390, height: 844 });
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
      await page.screenshot({ path: ".next/chronomorph-gallery-mobile.png", animations: "disabled" });
      const narrowBefore = await preview.screenshot();
      await signed.fill("500");
      await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
      assert.ok(!(await preview.screenshot()).equals(narrowBefore), "The narrow gallery must render the cheek edit.");
      await page.getByRole("button", { name: "Reset All" }).click();
      await page.keyboard.press("Tab");
      await page.setViewportSize({ width: 1440, height: 900 });
      const scaling = await page.context().newCDPSession(page);
      try {
        const sizes = [];
        for (const [percent, width, height] of [[125, 1152, 720], [150, 960, 600]]) {
          const ratio = percent / 100;
          await scaling.send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: ratio, mobile: false });
          assert.deepEqual(await page.evaluate(() => ({ width: innerWidth, ratio: devicePixelRatio,
            overflows: document.documentElement.scrollWidth > innerWidth })), { width, ratio, overflows: false });
          await clear.focus();
          assert.equal(await clear.evaluate(element => getComputedStyle(element).outlineColor), "rgb(3, 105, 161)");
          const { data } = await scaling.send("Page.captureScreenshot", { format: "png", fromSurface: true });
          const image = Buffer.from(data, "base64");
          const { width: pixelsWide, height: pixelsHigh } = await sharp(image).metadata();
          assert.deepEqual([pixelsWide, pixelsHigh], [width * ratio, height * ratio]);
          sizes.push(image);
          await writeFile(`.next/chronomorph-gallery-scale-${percent}.png`, image);
        }
        assert.ok(!sizes[0].equals(sizes[1]), "The scaled layouts produced identical screenshots.");
      } finally {
        await scaling.send("Emulation.clearDeviceMetricsOverride");
        await scaling.detach();
      }
    }
    await page.getByRole("slider", { name: "Split" }).fill("100");
    await page.getByLabel("Canonical portrait").waitFor();
    await page.getByRole("button", { name: "Edit view" }).click();
    assert.deepEqual(await page.evaluate(async () => ({
      query: location.search, hash: location.hash,
      local: localStorage.length, session: sessionStorage.length, cookies: document.cookie,
      databases: (await indexedDB.databases()).length,
      workers: (await navigator.serviceWorker.getRegistrations()).length,
    })), { query: "", hash: "", local: 0, session: 0, cookies: "", databases: 0, workers: 0 });
    for (const group of ["Skin & Aging", "Expression & Gaze", "Relighting & Studio"]) {
      await page.getByText(group, { exact: true }).click();
    }
    await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
    const before = await preview.screenshot();
    await page.getByRole("spinbutton", { name: "Exposure in ticks" }).fill("650");
    await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
    const after = await preview.screenshot();
    assert.ok(!after.equals(before), "Exposure did not reach the framebuffer.");
    const anchorRestored = page.evaluate(() => new Promise(resolve => {
      window.addEventListener("studio-anchor-probed", event => resolve(event.detail), { once: true });
    }));
    await page.getByRole("button", { name: "Reset All" }).click();
    assert.equal(await anchorRestored, true, "Neutral reset pixels diverged.");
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
      await page.getByRole("button", { name: "Reset All" }).click();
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
    assert.deepEqual(await cleared, { portrait: true, garment: true, hd: true });
    assert.equal(await preview.isVisible(), false);
    assert.equal(await garment.isVisible(), false);
    await openPortraitExample(page);
    await page.getByText("Portrait ready · WebGL2", { exact: true }).waitFor();
    assert.deepEqual(await page.evaluate(() => new Promise(resolve => {
      window.addEventListener("studio-owned-frames-cleared", event => resolve(event.detail), { once: true });
      window.dispatchEvent(new Event("pagehide"));
    })), { portrait: true, garment: true, hd: true });
    assert.deepEqual(errors, []);
    assert.equal(externalRequests, 0, "The workstation page attempted a non-loopback HTTP request.");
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
    await page.getByText("Skin & Aging", { exact: true }).click();
    await page.getByText("Relighting & Studio", { exact: true }).click();
    for (const name of ["Wrinkles", "Sheen", "Gray hair", "White balance"]) {
      await page.getByRole("spinbutton", { name: name + " in ticks" }).fill("1000");
      await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
      assert.ok(!(await preview.screenshot()).equals(original), name + " did not reach Canvas2D.");
      await page.getByRole("button", { name: "Reset All" }).click();
    }
    const cleared = page.evaluate(() => new Promise(resolve => {
      window.addEventListener("studio-owned-frames-cleared", event => resolve(event.detail), { once: true });
    }));
    await page.getByRole("button", { name: "Clear Session" }).click();
    assert.deepEqual(await cleared, { portrait: true, garment: true, hd: true });
  } finally {
    await browser?.close();
    await stop();
  }
});

test("Environment and Habits preserves anchors, renderer parity and static WebGL storage", { timeout: 60_000 }, async () => {
  const host = await launchHost({ CHRONOMORPH_HD_PYTHON: "C:/ChronoMorph-fixture/absent-python.exe" });
  let browser;
  try {
    browser = await chromium.launch({ channel: "msedge", headless: true });
    const render = async (software, dpr) => {
      const page = await browser.newPage({ viewport: { width: 320, height: 800 }, deviceScaleFactor: dpr, hasTouch: true });
      await page.addInitScript(installFullSignalPortrait);
      const outbound = [];
      page.on("request", req => { if (new URL(req.url()).origin !== host.proof.origin) outbound.push(req.url()); });
      await page.addInitScript(cpu => {
        const getContext = HTMLCanvasElement.prototype.getContext;
        HTMLCanvasElement.prototype.getContext = function (mode, ...args) {
          if (cpu && mode === "webgl2" && this.getAttribute("aria-label") === "WebGL2 portrait illustration") return null;
          return getContext.call(this, mode, ...args);
        };
        const proto = WebGL2RenderingContext.prototype;
        window.previewCalls = {
          createTexture: 0, deleteTexture: 0, texImage2D: 0, texSubImage2D: 0,
          texStorage2D: 0, copyTexImage2D: 0, readPixels: 0,
        };
        window.previewTextureSizes = [];
        window.previewTextureLifecycle = [];
        window.previewEncode = bytes => {
          let binary = "";
          for (let offset = 0; offset < bytes.length; offset += 4096)
            binary += String.fromCharCode(...bytes.subarray(offset, offset + 4096));
          return btoa(binary);
        };
        for (const key of Object.keys(window.previewCalls)) {
          const original = proto[key];
          proto[key] = function (...args) {
            if (this.canvas.getAttribute?.("aria-label") === "WebGL2 portrait illustration") {
              window.previewCalls[key]++;
              if (key === "texImage2D") window.previewTextureSizes.push([args[3], args[4]]);
              if (key === "createTexture" || key === "deleteTexture") window.previewTextureLifecycle.push(key);
            }
            return original.apply(this, args);
          };
        }
        const draw = proto.drawArrays;
        proto.drawArrays = function (...args) {
          const result = draw.apply(this, args);
          if (window.previewCapture && this.canvas.getAttribute("aria-label") === "WebGL2 portrait illustration") {
            window.previewCapture = false;
            const row = this.drawingBufferWidth * 4, height = this.drawingBufferHeight;
            const flipped = new Uint8Array(row * height), pixels = new Uint8Array(flipped.length);
            this.readPixels(0, 0, this.drawingBufferWidth, height, this.RGBA, this.UNSIGNED_BYTE, flipped);
            for (let y = 0; y < height; y++) pixels.set(flipped.subarray(y * row, (y + 1) * row), (height - y - 1) * row);
            window.previewRaster = window.previewEncode(pixels);
          }
          return result;
        };
      }, software);
      await connectPage(page, host.proof);
      await page.getByText(software ? "Portrait ready · Canvas2D fallback" : "Portrait ready · WebGL2", { exact: true }).waitFor();
      await page.getByText("Environment & Habits", { exact: true }).tap();
      const layout = await page.evaluate(modeSwitchAudit);
      assert.equal(layout.scenarioControls, 6);
      assert.equal(layout.scenarioOverlap, false);
      assert.equal(layout.scenarioInBounds, true);
      assert.ok(layout.gap >= 8);
      const climate = page.getByRole("combobox", { name: "Climate preset" });
      const outdoor = page.getByRole("slider", { name: "Outdoor UV Exposure" });
      const routine = page.getByRole("spinbutton", { name: "SPF / Skin Hydration Routine in ticks" });
      if (!software && dpr === 1) {
        await outdoor.scrollIntoViewIfNeeded();
        const bounds = await outdoor.boundingBox();
        assert.ok(bounds);
        await page.mouse.move(bounds.x + bounds.width / 2, bounds.y + bounds.height / 2);
        await page.mouse.down();
        const backdrop = () => page.locator(".adjustments").evaluate(node => getComputedStyle(node).backdropFilter);
        assert.equal(await backdrop(), "none");
        await page.mouse.up();
        assert.equal(await backdrop(), "blur(22px) saturate(1.8)");
      }
      await climate.selectOption({ label: "Subtropical / High-UV" });
      await outdoor.focus();
      await outdoor.press("End");
      await routine.fill("-1000");
      assert.equal(await outdoor.inputValue(), "1000");
      const initial = page.getByRole("button", { name: "Generate HD" });
      await initial.click();
      await page.getByText(/Canonical comparison · no edit · Revision/).waitFor();
      const age = page.getByRole("slider", { name: "Target age" });
      await page.getByText("Relighting & Studio", { exact: true }).click();
      await page.getByRole("spinbutton", { name: "Exposure in ticks", exact: true }).fill("750");
      await page.evaluate(() => { window.studioFrameProbe = false; });
      if (!software) {
        await age.fill("660");
        const before = await page.evaluate(() => ({ ...window.previewCalls }));
        assert.deepEqual(await page.evaluate(() => window.previewTextureSizes[4]), [1024, 1024]);
        assert.equal(before.createTexture, 6);
        assert.equal(before.texSubImage2D, 1);
        for (let group = 0; group < 20; group++) {
          await page.setViewportSize({ width: 320 + group % 4, height: 800 + group % 3 });
          await page.evaluate(index => {
            const slider = document.getElementById("habit-uv");
            const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set;
            for (let tick = 0; tick < 50; tick++) {
              set.call(slider, String(-1000 + 2 * (index * 50 + tick)));
              slider.dispatchEvent(new Event("input", { bubbles: true }));
            }
            return new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
          }, group);
        }
        assert.deepEqual(await page.evaluate(() => window.previewCalls), before);
        await outdoor.fill("1000");
      }
      await age.fill("659");
      await page.evaluate(async () => {
        await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
        window.previewCapture = true;
        const input = document.getElementById("target-age");
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(input, "660");
        input.dispatchEvent(new Event("input", { bubbles: true }));
      });
      const pixels = software ? await page.getByLabel("Canvas2D portrait illustration").evaluate(async canvas => {
        await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
        return window.previewEncode(canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data);
      }) : await page.evaluate(async () => {
        await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
        return window.previewRaster;
      });
      assert.ok(pixels);
      if (!software && dpr === 1) {
        const sent = page.waitForRequest(req => new URL(req.url()).pathname === "/hd" && req.method() === "POST");
        const captured = await initial.evaluate(button => {
          window.previewCapture = true;
          button.click();
          if (window.previewCapture) throw Error("The frozen revision did not capture a compositor draw.");
          return window.previewRaster;
        });
        const packet = (await sent).postDataBuffer();
        assert.equal(packet.toString("ascii", 0, 4), "CMH2");
        assert.deepEqual([packet.readUInt16BE(8), packet.readUInt16BE(10)], [420, 660]);
        assert.deepEqual([packet[60], packet[61], packet.readInt16BE(62), packet.readInt16BE(64)], [1, 1, 1000, -1000]);
        packet.fill(0);
        await page.getByText(/ROCm worker unavailable · Frozen Tier 1/).waitFor();
        const fallback = await page.getByLabel("Frozen HD comparison").evaluate(canvas =>
          window.previewEncode(canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data));
        assert.equal(fallback === captured, true, "The frozen fallback must preserve the exact Tier 1 bytes.");
      }
      await page.getByRole("button", { name: "Reset scenario" }).tap();
      assert.equal(await climate.inputValue(), "0");
      assert.equal(await outdoor.inputValue(), "0");
      assert.equal(await routine.inputValue(), "0");
      assert.deepEqual(outbound, []);
      if (!software && dpr === 1) {
        await page.getByRole("button", { name: "Open portrait example" }).click();
        await page.waitForFunction(() => window.previewCalls.createTexture === 12);
        assert.deepEqual(await page.evaluate(() => window.previewTextureLifecycle), [
          ...Array(6).fill("createTexture"), ...Array(6).fill("deleteTexture"), ...Array(6).fill("createTexture"),
        ]);
      }
      await page.close();
      return Buffer.from(pixels, "base64");
    };
    const gpu = await render(false, 1);
    const cpu = await render(true, 1.25);
    assert.equal(gpu.length, cpu.length);
    const errors = Array(256).fill(0);
    for (let i = 0; i < gpu.length; i++) if (i % 4 !== 3) errors[Math.abs(gpu[i] - cpu[i])]++;
    let sum = 0;
    const p95 = errors.findIndex(count => (sum += count) >= gpu.length * .75 * .95);
    const maximum = errors.findLastIndex(Boolean);
    console.log(JSON.stringify({ scenarioParity: "RGBA8", p95, maximum, pixels: gpu.length / 4,
      scrubEvents: 1000, resizes: 20, extraTextureAllocations: 0, extraTextureUploads: 0, extraReadbacks: 0 }));
    assert.ok(p95 <= 2 && maximum <= 4, JSON.stringify({ p95, maximum, largeErrors: errors.slice(5).reduce((a, b) => a + b, 0) }));
    await render(false, 1.5);
  } finally {
    await browser?.close();
    await host.stop();
  }
});

test("physical WebGL process backing diagnostic on the Radeon workstation", {
  skip: process.env.CHRONOMORPH_PREVIEW_DRIVER !== "1", timeout: 120_000,
}, async () => {
  const host = await launchHost();
  let browser;
  let meter;
  try {
    browser = await chromium.launch({ channel: "msedge", headless: true, args: ["--disable-background-networking"] });
    const cdp = await browser.newBrowserCDPSession();
    const { gpu } = await cdp.send("SystemInfo.getInfo");
    const renderer = gpu.auxAttributes.glRenderer;
    assert.match(renderer, /AMD Radeon RX 9070 XT.*Direct3D11/);
    const { processInfo } = await cdp.send("SystemInfo.getProcessInfo");
    const processId = processInfo.find(item => item.type === "GPU")?.id;
    assert.ok(processId);
    meter = spawn(".venv/Scripts/python.exe", ["-u", "tests/preview-driver-memory.py", String(processId)], {
      stdio: ["pipe", "pipe", "inherit"], windowsHide: true,
    });
    const lines = createInterface({ input: meter.stdout });
    const sample = async () => {
      const next = once(lines, "line", { signal: AbortSignal.timeout(4000) });
      meter.stdin.write("sample\n");
      return JSON.parse((await next)[0]);
    };
    const page = await browser.newPage({ viewport: { width: 320, height: 800 } });
    await page.addInitScript(() => {
      window.previewReferenceOnly = true;
      window.previewMountedAt = null;
      window.previewResources = { calls: 0, allocated: 0, uploaded: 0, readback: 0 };
      const isEditable = canvas => canvas.getAttribute?.("aria-label") === "WebGL2 portrait illustration";
      const getContext = HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext = function (kind, ...options) {
        if (kind === "webgl2" && isEditable(this)) {
          if (window.previewReferenceOnly) return null;
          window.previewMountedAt ??= Date.now();
        }
        return getContext.call(this, kind, ...options);
      };
      const proto = WebGL2RenderingContext.prototype;
      for (const name of ["createTexture", "deleteTexture", "texImage2D", "texStorage2D", "texSubImage2D",
        "copyTexImage2D", "copyTexSubImage2D", "readPixels"]) {
        const original = proto[name];
        proto[name] = function (...args) {
          if (isEditable(this.canvas)) {
            const resources = window.previewResources;
            resources.calls++;
            if (name === "texImage2D") {
              resources.allocated += args[3] * args[4] * 4;
              resources.uploaded += args[8]?.byteLength ?? 0;
            }
            if (name === "texSubImage2D") resources.uploaded += args[8]?.byteLength ?? 0;
            if (name === "readPixels") resources.readback += args[6]?.byteLength ?? 0;
          }
          return original.apply(this, args);
        };
      }
    });
    await connectPage(page, host.proof);
    await page.getByLabel("Canvas2D portrait illustration").waitFor();
    await page.getByText("Environment & Habits", { exact: true }).click();
    await page.getByRole("slider", { name: "Target age" }).fill("660");
    const settle = () => page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
    const resize = index => page.setViewportSize({ width: 320 + index % 4, height: 800 + index % 3 });
    const drag = type => page.dispatchEvent("#habit-uv", type, { button: 0, pointerId: 42, isPrimary: true });
    const baseline = [];
    const baselineTimestamps = [];
    await drag("pointerdown");
    for (let index = 0; index < 20; index++) {
      await resize(index);
      await settle();
      baseline.push(await sample());
      baselineTimestamps.push(Date.now());
    }
    await drag("pointerup");
    assert.equal((await page.evaluate(modeSwitchAudit)).editableWebGlMounted, false);
    assert.equal((await page.evaluate(() => window.previewResources)).calls, 0);
    await page.evaluate(() => { window.previewReferenceOnly = false; });
    await page.getByRole("button", { name: "Open portrait example" }).click();
    await page.getByLabel("WebGL2 portrait illustration").waitFor();
    assert.equal((await page.evaluate(modeSwitchAudit)).editableWebGlMounted, true);
    const before = await page.evaluate(() => ({ ...window.previewResources }));
    assert.ok(before.allocated > 0 && before.uploaded > 0);
    const active = [];
    const activeTimestamps = [];
    await drag("pointerdown");
    assert.equal(await page.locator("main").getAttribute("data-scrubbing"), "");
    for (let index = 0; index < 20; index++) {
      await resize(index);
      await page.evaluate(group => {
        const field = document.querySelector("#habit-uv");
        const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set;
        for (let tick = 0; tick < 50; tick++) {
          set.call(field, String(-1000 + 2 * (group * 50 + tick)));
          field.dispatchEvent(new Event("input", { bubbles: true }));
        }
      }, index);
      await settle();
      active.push(await sample());
      activeTimestamps.push(Date.now());
    }
    await drag("pointerup");
    const after = await page.evaluate(() => ({ ...window.previewResources }));
    const bytes = row => row["Dedicated Usage"] + row["Shared Usage"];
    const deltas = active.map((row, index) => bytes(row) - bytes(baseline[index]));
    const peakDeltaBytes = Math.max(...deltas);
    const viewMount = await page.evaluate(() => ({ utc: window.previewMountedAt,
      width: document.querySelector('[aria-label="WebGL2 portrait illustration"]').width,
      height: document.querySelector('[aria-label="WebGL2 portrait illustration"]').height }));
    assert.ok(viewMount.utc > baselineTimestamps.at(-1));
    console.log(JSON.stringify({ renderer, processId, viewMount, baselineTimestamps, activeTimestamps,
      baseline, active, deltas, processPeakDeltaBytes: peakDeltaBytes,
      scrubEvents: 1000, resizes: 20, allocationDeltaBytes: after.allocated - before.allocated,
      uploadDeltaBytes: after.uploaded - before.uploaded, readbackDeltaBytes: after.readback - before.readback }));
    assert.deepEqual(after, before);
    assert.ok(active.every((row, index) => row.adapter === baseline[index].adapter && bytes(row) > 0));
  } finally {
    meter?.stdin.end();
    await browser?.close();
    await host.stop();
  }
});

test("HD comparison freezes the Tier 1 layout, retains an earlier revision and clears owned output", async () => {
  const live = process.env.CHRONOMORPH_LIVE_HD === "1";
  const fixture = process.env.CHRONOMORPH_LIVE_HD_FIXTURE;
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
    await page.getByRole("button", { name: "HD RX 9070 XT Render" }).click();
    await frozen.waitFor();
    await page.getByRole("button", { name: "Live 60Hz Preview" }).click();
    assert.equal(await frozen.isVisible(), false);
    if (live && fixture === "maximum-blur") {
      await page.getByText("Relighting & Studio", { exact: true }).click();
      await page.getByRole("spinbutton", { name: "Background blur in ticks" }).fill("1000");
      await page.getByText("Skin & Aging", { exact: true }).click();
      await page.getByRole("spinbutton", { name: "Wrinkles in ticks" }).fill("500");
    } else if (live && fixture === "relighting") {
      await page.getByText("Relighting & Studio", { exact: true }).click();
      await page.getByRole("spinbutton", { name: "Exposure in ticks" }).fill("250");
      await page.getByRole("spinbutton", { name: "White balance in ticks" }).fill("-250");
    } else {
      await page.getByText("Skin & Aging", { exact: true }).click();
      await page.getByRole("spinbutton", { name: "Wrinkles in ticks" }).fill("500");
    }
    await page.getByText(/Earlier edits/).waitFor();
    const started = performance.now();
    await generate.click();
    if (live) {
      const outcome = page.locator(".hd-result figcaption");
      await page.waitForFunction(() => /Local parametric HD|Generated HD illustration/.test(
        document.querySelector(".hd-result figcaption")?.textContent ?? ""), undefined, { timeout: 160000 });
      const elapsedMs = Math.round(performance.now() - started);
      const caption = await outcome.textContent();
      const report = host.traces.find(line => line.startsWith("trace vram="));
      assert.ok(report, "The ROCm worker did not report adapter-wide memory.");
      const memory = JSON.parse(report.slice("trace vram=".length));
      assert.ok(memory.peakMiB <= 12_200, report);
      assert.equal(memory.torchFinalAllocatedBytes, 0, report);
      assert.equal(memory.torchFinalReservedBytes, 0, report);
      if (fixture === "maximum-blur") {
        console.log(`Maximum background blur edited render ${JSON.stringify({ blurTicks: 1000,
          wrinkleTicks: 500, elapsedMs, caption, ...memory })}`);
      }
      assert.match(caption, /Generated HD illustration · local ROCm engineering checks passed/);
      await page.getByText(memory.peakMiB.toLocaleString("en-US") + " MiB", { exact: true }).waitFor();
    } else {
      await page.getByText(/Local parametric HD · ROCm worker unavailable/).waitFor();
    }
    assert.notEqual(await frozen.evaluate(canvas => canvas.toDataURL()), anchor);
    const cleared = page.evaluate(() => new Promise(resolve => {
      window.addEventListener("studio-owned-frames-cleared", event => resolve(event.detail), { once: true });
    }));
    await page.getByRole("button", { name: "Clear Session" }).click();
    assert.deepEqual(await cleared, { portrait: true, garment: true, hd: true });
    assert.equal(await frozen.isVisible(), false);
    assert.deepEqual(await frozen.evaluate(canvas => [canvas.width, canvas.height]), [1, 1]);
    assert.equal(await page.getByRole("button", { name: "HD RX 9070 XT Render" }).isDisabled(), true);
    assert.equal(await page.locator(".hd-result figcaption").count(), 0);
    await openPortraitExample(page);
    await page.getByText("Portrait ready · WebGL2", { exact: true }).waitFor();
    assert.equal(await page.locator(".hd-result figcaption").count(), 0);
    if (!live) console.log("fallback-isolation " + JSON.stringify({
      runtimeCaptionOnly: true, hdCleared: true, canvas: [1, 1], nextSessionCaptions: 0,
    }));
  } finally {
    await browser?.close();
    await host.stop();
  }
});

if (process.env.CHRONOMORPH_HD_CANCEL === "1") {
  test("Cancelling active ROCm denoising joins the job and returns adapter memory", { timeout: 400_000 }, async () => {
    const trials = Number(process.env.CHRONOMORPH_HD_CANCEL_TRIALS ?? "1");
    assert.ok(Number.isInteger(trials) && trials >= 1 && trials <= 4);
    const host = await launchHost({ CHRONOMORPH_HD_DIAGNOSTICS: "1" });
    const browser = await chromium.launch({ channel: "msedge", headless: true });
    async function adapterSample() {
      const { stdout } = await promisify(execFile)(process.env.CHRONOMORPH_HD_PYTHON ?? ".venv/Scripts/python.exe", ["-c", `
import json
import torch
from renderer.hd_hardware import VideoMemory, discover
_, bus, device = discover(torch)['identity']['pci']
monitor = VideoMemory((bus, device, 0))
try:
    print(json.dumps({'adapter': monitor.luid, 'usedMiB': monitor.sample()[0]}))
finally:
    monitor.close()
`], { windowsHide: true, timeout: 15_000 });
      return JSON.parse(stdout);
    }
    try {
      const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
      await connectPage(page, host.proof);
      await page.getByText("Portrait ready · WebGL2", { exact: true }).waitFor();
      const baseline = await adapterSample();
      await page.getByText("Skin & Aging", { exact: true }).click();
      await page.getByRole("spinbutton", { name: "Wrinkles in ticks" }).fill("500");
      const generate = page.getByRole("button", { name: "Generate HD" });
      for (let trial = 1; trial <= trials; trial++) {
        const start = host.traces.length;
        await generate.click();
        const limit = performance.now() + 100_000;
        const reachedDenoising = () => host.traces.indexOf("trace first denoising step completed", start) >= start;
        while (!reachedDenoising() && performance.now() < limit) await delay(100);
        assert.ok(reachedDenoising(), "The cancel test never reached GPU denoising.");
        await page.getByRole("button", { name: "Cancel HD" }).click();
        await page.waitForFunction(() => ![...document.querySelectorAll("button")]
          .find(button => button.textContent === "Generate HD")?.disabled);
        const after = await adapterSample();
        assert.equal(after.adapter, baseline.adapter);
        assert.ok(after.usedMiB <= baseline.usedMiB + 256, JSON.stringify({ trial, baseline, after }));
        assert.equal(await page.locator(".hd-result figcaption").count(), 0);
        console.log("ROCm cancellation memory " + JSON.stringify({ trial, baseline, after, deltaMiB: after.usedMiB - baseline.usedMiB }));
      }
      await generate.click();
      await page.getByText(/Generated HD illustration.*engineering checks passed/).waitFor({ timeout: 160_000 });
      if (process.env.CHRONOMORPH_GALLERY_CAPTURE === "1") {
        await page.setViewportSize({ width: 320, height: 800 });
        await page.getByRole("button", { name: "HD RX 9070 XT Render" }).click();
        await page.keyboard.press("Tab");
        await page.getByRole("button", { name: "Clear Session" }).focus();
        await page.evaluate(() => scrollTo(0, 0));
        const header = page.locator(".topbar");
        const telemetry = await header.locator(".telemetry").innerText();
        assert.match(telemetry, /[1-9][\d,]* MiB/);
        await header.screenshot({ path: ".next/chronomorph-polish-live-telemetry.png", animations: "disabled" });
        console.log("live telemetry " + JSON.stringify({ telemetry }));
      }
    } finally {
      await browser.close();
      await host.stop();
    }
  });
}

const percentile = (values, p) => [...values].sort((a, b) => a - b)[Math.ceil(p * values.length) - 1];

async function startPointerScrub(page) {
  const rail = page.locator("#tick-cheek");
  const bounds = await rail.boundingBox();
  assert.ok(bounds && bounds.width > 20, "The test requires a visible cheek slider.");
  const center = bounds.x + bounds.width / 2;
  const y = bounds.y + bounds.height / 2;
  const state = { done: false, interval: [] };
  await page.mouse.move(center, y);
  await page.mouse.down();
  const start = performance.now();
  let previous = start;
  let nextFrame = 0;
  const updating = (async () => {
    while (!state.done) {
      const now = performance.now();
      state.interval.push(now - previous);
      previous = now;
      await page.mouse.move(center + bounds.width * .35 * Math.sin((now - start) / 240), y);
      nextFrame = Math.max(nextFrame + 1, Math.floor((performance.now() - start) * 60 / 1000) + 1);
      await delay(Math.max(1, start + nextFrame * 1000 / 60 - performance.now()));
    }
  })().catch(error => { state.error = error; });
  return async () => {
    state.done = true;
    await updating;
    if (!page.isClosed()) await page.mouse.up();
    if (state.error) throw state.error;
    return state.interval.slice(1);
  };
}

async function collectPresentation(browser, page) {
  const denoising = page.locator(".gallery-footer [aria-live]").filter({ hasText: "Generating local detail" });
  await denoising.waitFor({ timeout: 90_000 });
  await page.bringToFront();
  assert.equal(await page.evaluate(() => document.visibilityState), "visible");
  const cdp = await browser.newBrowserCDPSession();
  const pendingSubmissions = new Map();
  const presentationTimes = [];
  const displayTimes = new Map();
  const beginFrameReasons = new Map();
  const traceViz = process.env.CHRONOMORPH_HD_VIZ === "1";
  let captureStartMs;
  let captureEndMs;
  cdp.on("Tracing.dataCollected", ({ value }) => {
    for (const event of value) {
      if (event.name === "SubmitCompositorFrameToPresentationCompositorFrame" && event.id2) {
        const key = `${event.pid}/${event.tid}/${event.id2.local}`;
        if (event.ph === "b") pendingSubmissions.set(key, event.ts);
        if (event.ph === "e" && pendingSubmissions.has(key)) {
          presentationTimes.push((event.ts - pendingSubmissions.get(key)) / 1000);
          pendingSubmissions.delete(key);
        }
      }
      if (event.name === "Display::FrameDisplayed") {
        const times = displayTimes.get(event.pid) ?? [];
        times.push(event.ts);
        displayTimes.set(event.pid, times);
      }
      if (event.name === "SendBeginFrameDecision" && event.args?.reason) {
        const reason = event.args.reason;
        beginFrameReasons.set(reason, (beginFrameReasons.get(reason) ?? 0) + 1);
      }
    }
  });
  try {
    await cdp.send("Tracing.start", { transferMode: "ReportEvents", traceConfig: {
      includedCategories: traceViz ? ["benchmark", "viz"] : ["benchmark"], traceBufferSizeInKb: 131072,
    } });
    captureStartMs = await page.evaluate(() => performance.now() - window.soakTiming.start);
    await new Promise(resolve => setTimeout(resolve, 12_000));
    captureEndMs = await page.evaluate(() => performance.now() - window.soakTiming.start);
    const [[{ dataLossOccurred }]] = await Promise.all([
      once(cdp, "Tracing.tracingComplete", { signal: AbortSignal.timeout(15_000) }),
      cdp.send("Tracing.end"),
    ]);
    assert.equal(dataLossOccurred, false, "The Chromium presentation trace lost events.");
  } finally {
    await cdp.detach();
  }
  const displayIntervals = [];
  for (const times of displayTimes.values()) {
    const sorted = [...new Set(times)].sort((a, b) => a - b);
    for (let index = 1; index < sorted.length; index++) {
      displayIntervals.push((sorted[index] - sorted[index - 1]) / 1000);
    }
  }
  assert.ok(presentationTimes.length >= 120 && displayIntervals.length >= 120,
    `A visible compositor trace needs enough frames (${presentationTimes.length} submissions, ${displayIntervals.length} displays).`);
  const presentation = {
    captureStartMs: Math.round(captureStartMs),
    captureEndMs: Math.round(captureEndMs),
    submissions: presentationTimes.length,
    p95Ms: percentile(presentationTimes, .95),
    p99Ms: percentile(presentationTimes, .99),
    maxMs: Math.max(...presentationTimes),
    over33Ms: presentationTimes.filter(interval => interval > 33.4).length,
    displayIntervals: displayIntervals.length,
    displayP95Ms: percentile(displayIntervals, .95),
    displayP99Ms: percentile(displayIntervals, .99),
  };
  if (traceViz) presentation.beginFrameReasons = Object.fromEntries(beginFrameReasons);
  assert.ok(presentation.p95Ms <= 33.4, JSON.stringify(presentation));
  return presentation;
}

if (process.env.CHRONOMORPH_HD_SOAK === "1") {
  const runs = Number(process.env.CHRONOMORPH_HD_SOAK_RUNS ?? 50);
  const visible = process.env.CHRONOMORPH_HD_PRESENT === "1";
  const synchronize = !visible || process.env.CHRONOMORPH_HD_SYNC === "1";
  const pointerInput = visible && process.env.CHRONOMORPH_HD_POINTER === "1";
  assert.ok(Number.isInteger(runs) && runs >= 1 && runs <= 50, "The soak run count must be from 1 to 50.");
  test(runs + " consecutive accepted ROCm renders under continuous WebGL2 scrub", { timeout: runs * 170_000 + 30_000 }, async () => {
    const host = await launchHost({ CHRONOMORPH_HD_DIAGNOSTICS: "1" });
    const browser = await chromium.launch({
      channel: visible ? "chrome" : "msedge", headless: !visible,
      args: visible ? [
        "--window-position=48,48", "--window-size=1480,980",
      ] : [],
    });
    const observations = [];
    try {
      const page = await browser.newPage({ viewport: visible ? null : { width: 1440, height: 900 } });
      await connectPage(page, host.proof);
      await page.getByText("Portrait ready · WebGL2", { exact: true }).waitFor();
      if (visible) {
        await page.bringToFront();
        await page.waitForFunction(() => !document.hidden && document.hasFocus(), undefined, { timeout: 90_000 });
        if (process.env.CHRONOMORPH_HD_FLAT === "1") {
          const pageCdp = await page.context().newCDPSession(page);
          await pageCdp.send("Emulation.setEmulatedMedia", {
            features: [{ name: "prefers-reduced-transparency", value: "reduce" }],
          });
        }
        const backdrop = await page.locator(".topbar").evaluate(bar => getComputedStyle(bar).backdropFilter);
        console.log("ROCm soak backdrop " + backdrop);
      }
      const renderer = await page.getByLabel("WebGL2 portrait illustration").evaluate(canvas => {
        const gl = canvas.getContext("webgl2");
        const extension = gl.getExtension("WEBGL_debug_renderer_info");
        return extension ? gl.getParameter(extension.UNMASKED_RENDERER_WEBGL) : "";
      });
      assert.match(renderer, /RX 9070 XT/i);
      const generate = page.getByRole("button", { name: "Generate HD" });
      const output = page.getByLabel("Frozen HD comparison");
      await page.getByText("Skin & Aging", { exact: true }).click();
      for (let index = 0; index < runs; index++) {
        await page.getByRole("spinbutton", { name: "Wrinkles in ticks" }).fill(index % 2 ? "500" : "250");
        const traceIndex = host.traces.length;
        const started = performance.now();
        await generate.click();
        await page.evaluate(({ synchronizeFrames, pointerInput }) => {
          performance.clearMeasures("studio-frame-work");
          const control = document.getElementById("tick-cheek");
          const setValue = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set;
          const timing = { intervals: [], start: performance.now(), previous: 0, request: 0, frame: -1,
            hiddenAtStart: document.hidden, resumedGaps: [], trustedInput: 0 };
          const onInput = event => { if (event.isTrusted) timing.trustedInput++; };
          if (pointerInput) control.addEventListener("input", onInput);
          timing.cleanup = () => control.removeEventListener("input", onInput);
          window.studioSyncProbe = synchronizeFrames;
          window.soakTiming = timing;
          const scrub = now => {
            const frame = Math.floor((now - timing.start) * 60 / 1000);
            if (frame !== timing.frame) {
              if (timing.previous) {
                const interval = now - timing.previous;
                timing.intervals.push(interval);
                if (interval > 250) timing.resumedGaps.push({ interval, elapsedMs: now - timing.start,
                  hidden: document.hidden, focused: document.hasFocus(),
                  phase: document.querySelector(".gallery-footer [aria-live]")?.textContent });
              }
              timing.previous = now;
              timing.frame = frame;
              if (!pointerInput) {
                setValue.call(control, String(Math.round(Math.sin((now - timing.start) / 240) * 700)));
                control.dispatchEvent(new Event("input", { bubbles: true }));
              }
            }
            timing.request = requestAnimationFrame(scrub);
          };
          timing.request = requestAnimationFrame(scrub);
        }, { synchronizeFrames: synchronize, pointerInput });
        const stopPointer = pointerInput ? await startPointerScrub(page) : undefined;
        const presentation = visible ? collectPresentation(browser, page).catch(error => ({ error })) : undefined;
        let pointerIntervals;
        try {
          await generate.waitFor({ timeout: 160_000 });
          await page.waitForFunction(() => ![...document.querySelectorAll("button")]
            .find(button => button.textContent === "Generate HD")?.disabled, undefined, { timeout: 160_000 });
        } finally {
          if (stopPointer) pointerIntervals = await stopPointer();
        }
        const elapsed = performance.now() - started;
        const timing = await page.evaluate(() => {
          const scrub = window.soakTiming;
          cancelAnimationFrame(scrub.request);
          scrub.cleanup();
          window.studioSyncProbe = false;
          window.soakTiming = undefined;
          const work = performance.getEntriesByName("studio-frame-work").map(entry => entry.duration);
          return { work, intervals: scrub.intervals, hiddenAtStart: scrub.hiddenAtStart,
            resumedGaps: scrub.resumedGaps, trustedInput: scrub.trustedInput };
        });
        const label = await page.locator(".hd-result figcaption").textContent();
        const runTraces = host.traces.slice(traceIndex);
        const telemetry = runTraces.find(line => line.startsWith("trace vram="));
        assert.ok(telemetry, "Missing adapter samples for render " + (index + 1) + ". " + label);
        const vram = JSON.parse(telemetry.slice("trace vram=".length));
        const row = { run: index + 1, elapsedMs: Math.round(elapsed), renderer, vram, synchronized: synchronize,
          workP95Ms: percentile(timing.work, .95), workP99Ms: percentile(timing.work, .99),
          rafP95Ms: percentile(timing.intervals, .95), rafP99Ms: percentile(timing.intervals, .99),
          rafIntervalCount: timing.intervals.length,
          rafIntervalsOver33Ms: timing.intervals.filter(interval => interval > 33.4).length,
          verification: runTraces.filter(line => line.startsWith("trace composite")),
        };
        if (pointerIntervals) {
          row.pointerP95Ms = percentile(pointerIntervals, .95);
          row.trustedInput = timing.trustedInput;
          assert.ok(timing.trustedInput > elapsed / 100, "The browser delivered too few trusted slider inputs.");
        }
        if (presentation) {
          row.presentation = await presentation;
          if (row.presentation.error) throw row.presentation.error;
          assert.equal(timing.hiddenAtStart, false, "The visible scrub began in a hidden document.");
          if (timing.resumedGaps.length) row.scheduledGaps = timing.resumedGaps;
        }
        console.log("ROCm soak " + JSON.stringify(row));
        assert.match(label, /Generated HD illustration · local ROCm engineering checks passed/);
        assert.ok(vram.peakMiB <= 13_500);
        assert.equal(vram.torchFinalAllocatedBytes, 0, telemetry);
        assert.equal(vram.torchFinalReservedBytes, 0, telemetry);
        assert.ok(timing.work.length > 0 && timing.intervals.length > 0);
        assert.ok(row.workP95Ms < 16 && row.rafP95Ms <= 33.4,
          JSON.stringify({ ...row, resumedGaps: timing.resumedGaps.slice(0, 5) }));
        const visibleRange = await output.evaluate(canvas => {
          const { data } = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height);
          let min = 255, max = 0;
          for (let offset = 0; offset < data.length; offset += 4) {
            min = Math.min(min, data[offset]);
            max = Math.max(max, data[offset]);
          }
          data.fill(0);
          return max - min;
        });
        assert.ok(visibleRange >= 32, "The frozen frame lacks visible tonal range.");
        observations.push(row);
        await page.getByRole("button", { name: "Reset All" }).click();
      }
      assert.equal(observations.length, runs);
      const summary = {
        count: observations.length,
        peakMiB: Math.max(...observations.map(row => row.vram.peakMiB)),
        meanMiB: observations.reduce((sum, row) => sum + row.vram.meanMiB * row.vram.samples, 0) /
          observations.reduce((sum, row) => sum + row.vram.samples, 0),
        firstBaselineMiB: observations[0].vram.baselineMiB,
        lastBaselineMiB: observations.at(-1).vram.baselineMiB,
        elapsedP95Ms: percentile(observations.map(row => row.elapsedMs), .95),
      };
      if (visible) {
        summary.presentationMaxRunP95Ms = Math.max(...observations.map(row => row.presentation.p95Ms));
        summary.presentationMaxRunP99Ms = Math.max(...observations.map(row => row.presentation.p99Ms));
      }
      console.log("ROCm soak summary " + JSON.stringify(summary));
      if (runs === 50) assert.ok(summary.elapsedP95Ms <= 100_000, "Warm p95 exceeded 100 seconds.");
    } finally {
      await browser.close();
      await host.stop();
    }
  });
}
