import assert from "node:assert/strict";
import { test } from "node:test";
import sharp from "sharp";
import {
  compileAgeTrajectory, fitSitar, monotoneCurve, renderAgeFrame, sitarPeakMonth,
  sitarHeightUncertainty, sitarStature, type PortraitObservation,
} from "../lib/age-trajectory";
import { alignCranial, diagnoseGaze, transformPoint, type Point } from "../lib/cranial-alignment";
import { canonicalizePhoto, sanitizePhoto } from "../lib/photos";
import { dampedRateTransition, maturityRateTransition, reverseGaussianBridge } from "../lib/rate-transition";

const neutral = { jaw: 0, wrinkle: 0, gray: 0 };
const close = (actual: number, expected: number, tolerance = 1e-8) => {
  assert.ok(Math.abs(actual - expected) < tolerance, "expected " + expected + ", received " + actual);
};

test("canonical source pixels are returned by identity and active same-age edits still paint", async () => {
  const photo = await sharp({
    create: { width: 128, height: 192, channels: 3, background: { r: 40, g: 86, b: 127 } },
  }).withExif({ IFD0: { Artist: "Private" }, IFD3: { GPSLatitudeRef: "N" } })
    .withMetadata({ orientation: 6 }).png().toBuffer();
  const source = await canonicalizePhoto(photo, "image/png");
  try {
    assert.equal(source.width, 192);
    assert.equal(source.height, 128);
    assert.deepEqual(source.pixels.subarray(0, 3), Buffer.from([40, 86, 127]));
    const trajectory = compileAgeTrajectory({ referenceMonth: 420 });
    const canonical = source.pixels;
    const render = () => {
      const edited = Buffer.from(canonical);
      edited[0]++;
      return edited;
    };
    const neutralSource = renderAgeFrame({ canonical, trajectory: trajectory.evaluate(420, neutral), hasOtherEdits: false, render });
    assert.equal(neutralSource, canonical);
    assert.deepEqual(neutralSource, canonical);
    const active = trajectory.evaluate(420, { ...neutral, jaw: 300 });
    assert.equal(active.fields.jaw.value, .3);
    assert.notDeepEqual(renderAgeFrame({ canonical, trajectory: active, hasOtherEdits: false, render }), canonical);
    assert.notDeepEqual(renderAgeFrame({ canonical, trajectory: trajectory.evaluate(420), hasOtherEdits: true, render }), canonical);
  } finally {
    source.dispose();
    photo.fill(0);
  }
  assert.equal(source.pixels.some(byte => byte !== 0), false);
});

test("authored knot values stay exact and edited age derivative joins across month 300", () => {
  const path = compileAgeTrajectory({ referenceMonth: 300 });
  const expected = {
    144: [-.28, -.10, -.04], 300: [0, 0, 0], 540: [.08, .16, .12],
    780: [.04, .38, .40], 1020: [0, .55, .65],
  };
  for (const [month, fields] of Object.entries(expected)) {
    assert.deepEqual(Object.values(path.evaluate(+month).fields).map(({ value }) => value), fields);
  }
  assert.throws(() => path.evaluate(143));
  assert.throws(() => path.evaluate(1021));
  assert.throws(() => path.evaluate(420, { ...neutral, gray: 1001 }));
  const step = .0001;
  const edits = { jaw: -475, wrinkle: 250, gray: 500 };
  for (const channel of ["jaw", "wrinkle", "gray"] as const) {
    const left = path.evaluate(300 - step, edits).fields[channel];
    const exact = path.evaluate(300, edits).fields[channel];
    const right = path.evaluate(300 + step, edits).fields[channel];
    close((exact.value - left.value) / step, exact.velocity);
    close((right.value - exact.value) / step, exact.velocity);
    close(left.velocity, right.velocity);
  }
});

test("dated history changes supported channels, overlapping intervals name a reference and breaks restrict pooling", () => {
  const visit = (earliest: number, latest: number, jaw: number, quality = 1, ratio = 1): PortraitObservation => ({
    interval: { earliest, latest }, scale: { id: "planar-reference", ratio }, quality,
    measurements: { jaw, wrinkle: .12, gray: .1 },
  });
  const source = visit(360, 360, .1);
  const history = visit(240, 240, -.1);
  const plain = compileAgeTrajectory({ referenceMonth: 360, source });
  const withHistory = compileAgeTrajectory({ referenceMonth: 360, source, history: [history] });
  const scaled = compileAgeTrajectory({ referenceMonth: 360, source, history: [visit(240, 240, -.1, 1, 2)] });
  const poor = compileAgeTrajectory({ referenceMonth: 360, source, history: [visit(240, 240, -.1, .25)] });
  const broken = compileAgeTrajectory({ referenceMonth: 360, source, history: [history], breaks: [{ earliest: 320, latest: 330 }] });
  const overlap = compileAgeTrajectory({ referenceMonth: 359, source: visit(356, 361, .1), history: [visit(351, 357, -.1)] });
  close(withHistory.evaluate(240).fields.jaw.value, -.2);
  close(scaled.evaluate(240).fields.jaw.value, -.3);
  const uncorrected = plain.evaluate(240).fields.jaw.value;
  close(poor.evaluate(240).fields.jaw.value, uncorrected + .25 * (-.2 - uncorrected));
  assert.deepEqual(broken.evaluate(240), plain.evaluate(240));
  assert.equal(overlap.mode, "overlap-illustration");
  assert.equal(overlap.referenceMonth, 359);
  assert.equal(overlap.evaluate(359).exactSource, true);
  assert.equal(overlap.evaluate(300).regime, "reverse");
  assert.notEqual(overlap.evaluate(300).fields.jaw.value, 0);
  close(withHistory.evaluate(300 - .0001).fields.jaw.velocity, withHistory.evaluate(300 + .0001).fields.jaw.velocity);
});

test("SITAR timing and speed act on the age axis and its derivative", () => {
  const curve = monotoneCurve([[80, 110], [130, 129], [165, 149], [180, 165], [203, 177], [260, 182], [350, 184]]);
  const effects = { sizeCm: 4, timingMonths: 12, logSpeed: .05 };
  const referenceAge = (200 - effects.timingMonths) * Math.exp(effects.logSpeed);
  const reference = curve.evaluate(referenceAge);
  const subject = sitarStature(curve, 200, effects);
  close(subject.heightCm, reference.value + 4);
  close(subject.velocityCmPerMonth, reference.velocity * Math.exp(.05));
  const h = .0001;
  close((sitarStature(curve, 200 + h, effects).heightCm - sitarStature(curve, 200 - h, effects).heightCm) / (2 * h),
    subject.velocityCmPerMonth, 1e-7);
  close(sitarPeakMonth(175, effects), 12 + 175 * Math.exp(-.05));
  const observations = [150, 165, 180, 194, 211, 235, 255].map(month => ({
    month, heightCm: sitarStature(curve, month, effects).heightCm, errorCm: .5,
  }));
  assert.equal(fitSitar(curve, observations.slice(0, 3)), null);
  const fitted = fitSitar(curve, observations);
  assert.ok(fitted);
  close(fitted.parameters.timingMonths, 12, 1e-5);
  close(fitted.parameters.logSpeed, .05, 1e-5);
  close(fitted.parameters.sizeCm, 4, 1e-5);
  const uncertainty = sitarHeightUncertainty(curve, 194, fitted);
  assert.ok(uncertainty.heightStandardErrorCm > 0);
  const observe = (timingMonths: number, logSpeed: number) => observations.map(({ month, errorCm }) => ({
    month, errorCm, heightCm: sitarStature(curve, month, { sizeCm: 4, timingMonths, logSpeed }).heightCm,
  }));
  const offGrid = fitSitar(curve, observe(-9.3, .106));
  assert.ok(offGrid);
  close(offGrid.parameters.timingMonths, -9.3, 1e-5);
  close(offGrid.parameters.logSpeed, .106, 1e-5);
  assert.equal(fitSitar(curve, observe(-26.7, .106)), null);
  assert.equal(fitSitar(curve, observe(36, .05)), null);
});

test("damped-rate covariance is PSD and composes over adjacent intervals", () => {
  const tau = [2, .17];
  const noise = [[.4, .2], [0, .1], [.1, 0], [-.3, .5]];
  const zero = dampedRateTransition(0, tau, noise);
  assert.deepEqual(zero.decay, [1, 1]);
  assert.deepEqual(zero.integrated, [0, 0]);
  assert.ok(zero.covariance.flat().every(value => value === 0));
  const a = dampedRateTransition(.7, tau, noise);
  const b = dampedRateTransition(1.2, tau, noise);
  const total = dampedRateTransition(1.9, tau, noise);
  const analytic = dampedRateTransition(3, [2], [[0], [.4]]);
  close(analytic.covariance[1][1], .16 * (1 - Math.exp(-3)));
  for (let i = 0; i < 2; i++) {
    close(total.decay[i], b.decay[i] * a.decay[i]);
    close(total.integrated[i], a.integrated[i] + b.integrated[i] * a.decay[i]);
  }
  const phi = [[1, 0, b.integrated[0], 0], [0, 1, 0, b.integrated[1]], [0, 0, b.decay[0], 0], [0, 0, 0, b.decay[1]]];
  const vectors = [[1, -2, 3, -4], [-.3, .01, -.9, 2], [0, 0, 0, 1]];
  for (const direction of vectors) {
    let variance = 0;
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        let pushed = 0;
        for (let k = 0; k < 4; k++) {
          for (let l = 0; l < 4; l++) pushed += phi[i][k] * a.covariance[k][l] * phi[j][l];
        }
        close(total.covariance[i][j], pushed + b.covariance[i][j]);
        variance += direction[i] * total.covariance[i][j] * direction[j];
      }
    }
    assert.ok(variance >= 0);
  }
  assert.throws(() => dampedRateTransition(-1, tau, noise));
  close(dampedRateTransition(1e-11, tau, noise).integrated[0], 1e-11, 1e-20);
});

test("maturity-blended transition composes across the growth boundary", () => {
  const profile = { midpoint: 25, width: .8, growthTau: [1], adultTau: [3] };
  const noise = [[.4, .2], [.12, .3]];
  const full = maturityRateTransition(22, 28, profile, noise);
  const before = maturityRateTransition(22, 25, profile, noise);
  const after = maturityRateTransition(25, 28, profile, noise);
  const k = after.integrated[0], a = after.decay[0];
  const q = before.covariance;
  close(full.decay[0], a * before.decay[0]);
  close(full.integrated[0], before.integrated[0] + k * before.decay[0]);
  close(full.covariance[0][0], q[0][0] + 2 * k * q[0][1] + k ** 2 * q[1][1] + after.covariance[0][0]);
  close(full.covariance[0][1], a * (q[0][1] + k * q[1][1]) + after.covariance[0][1]);
  close(full.covariance[1][1], a ** 2 * q[1][1] + after.covariance[1][1]);
});

test("reverse Gaussian bridge uses the joint forward covariance", () => {
  const input = {
    earlierMean: [2], laterMean: [3, 4], observedLater: [5, 3], earlierCovariance: [[4]],
    laterCovariance: [[2, 1], [1, 2]], crossCovariance: [[1, 0]],
  };
  const posterior = reverseGaussianBridge(input);
  close(posterior.mean[0], 11 / 3);
  close(posterior.covariance[0][0], 10 / 3);
  assert.throws(() => reverseGaussianBridge({ ...input, laterCovariance: [[1, 1], [1, 1]] }));
  assert.throws(() => reverseGaussianBridge({ ...input, crossCovariance: [[10, 0]] }));
});

function mesh() {
  const points: Point[] = Array.from({ length: 478 }, () => ({ x: 0, y: 0 }));
  for (const [index, x, y] of [[133, 20, 30], [362, 60, 30], [6, 40, 25], [197, 42, 47],
    [468, 14, 27], [473, 65, 27], [98, 31, 51], [327, 50, 51]]) {
    points[index] = { x, y };
  }
  return points;
}

test("proper held-out Procrustes uses canthal scale and excludes gaze and nostrils", () => {
  const source = mesh();
  const mapping = { cos: Math.cos(.32), sin: Math.sin(.32), scale: 1.4, translation: { x: 7, y: -11 } };
  const target = source.map(point => transformPoint(mapping, point));
  const fit = alignCranial(source, target);
  assert.ok(fit.passes);
  close(fit.rms, 0);
  close(fit.dRef, 40);
  close(fit.transform.scale, 1.4);
  close(fit.transform.cos ** 2 + fit.transform.sin ** 2, 1);
  const metric = alignCranial(source, source.map(point => transformPoint({ ...mapping, scale: 1 }, point)), true);
  assert.equal(metric.transform.scale, 1);
  close(metric.rms, 0);
  target[468].x += 20;
  target[327].y -= 100;
  assert.deepEqual(alignCranial(source, target), fit);
  close(diagnoseGaze(source, target, fit)[0]!, .5);
  target[197].x += 5;
  assert.equal(alignCranial(source, target).passes, false);
  assert.throws(() => alignCranial(source, source.map(point => ({ x: -point.x, y: point.y }))));
  assert.throws(() => alignCranial(source, source.map(point => ({ x: point.x, y: 0 }))));
});

test("canonical decoder rejects pixel bombs, mismatched signatures and aborted work", async () => {
  const oversized = await sharp({ create: { width: 4097, height: 4096, channels: 3, background: "#222" } }).png().toBuffer();
  const still = await sharp({ create: { width: 256, height: 256, channels: 3, background: "#222" } }).png().toBuffer();
  try {
    await assert.rejects(canonicalizePhoto(oversized, "image/png"), { code: "IMAGE_DECODE" });
    await assert.rejects(canonicalizePhoto(still, "image/jpeg"), { code: "PHOTO_TYPE" });
    const controller = new AbortController();
    const decoding = canonicalizePhoto(still, "image/png", { signal: controller.signal });
    controller.abort();
    await assert.rejects(decoding, { name: "AbortError" });
  } finally {
    oversized.fill(0);
    still.fill(0);
  }
});

test("canonical decoder converts tagged Display P3 to sRGB and strips private metadata", async () => {
  const color = { create: { width: 128, height: 128, channels: 3 as const, background: { r: 177, g: 46, b: 91 } } };
  const tagged = await sharp(color).withIccProfile("p3").png().toBuffer();
  const taggedMetadata = await sharp(tagged).metadata();
  assert.ok(taggedMetadata.icc);
  const canonical = await canonicalizePhoto(tagged, "image/png");
  try {
    const pixel = canonical.pixels.subarray(0, 3);
    for (const [channel, target] of [177, 46, 91].entries()) assert.ok(Math.abs(pixel[channel] - target) <= 2);
    const sanitized = await sanitizePhoto(tagged, "image/png");
    try {
      assert.equal((await sharp(sanitized).metadata()).icc, undefined);
    } finally {
      sanitized.fill(0);
    }
  } finally {
    canonical.dispose();
    tagged.fill(0);
  }
});
