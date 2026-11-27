export const cranialProxies = [133, 362, 6, 197] as const;
export const irisDiagnostics = [468, 473] as const;
export const maxCranialRms = .035;

export type Point = { x: number; y: number };
type Similarity = { cos: number; sin: number; scale: number; translation: Point };
type Mesh = readonly Point[];

function finitePoint(point: Point | undefined): point is Point {
  return !!point && Number.isFinite(point.x) && Number.isFinite(point.y) &&
    Math.max(Math.abs(point.x), Math.abs(point.y)) <= 1_000_000;
}

function orientation([left, right, nasion, bridge]: readonly Point[], scale: number) {
  return ((right.x - left.x) * (bridge.y - nasion.y) -
    (right.y - left.y) * (bridge.x - nasion.x)) / scale ** 2;
}

function centroid(points: readonly Point[]) {
  return {
    x: points.reduce((sum, point) => sum + point.x, 0) / points.length,
    y: points.reduce((sum, point) => sum + point.y, 0) / points.length,
  };
}

function singularValues(a: number, b: number, c: number, d: number) {
  const sum = Math.hypot(a + d, b - c);
  const difference = Math.hypot(a - d, b + c);
  const top = (sum + difference) / 2;
  const determinant = a * d - b * c;
  return { top, bottom: Math.abs(determinant) / top, determinant };
}

/** Proper 2D Umeyama estimator using the signed closed form of the 2×2 SVD. */
function fit(before: readonly Point[], after: readonly Point[], dRef: number, metric: boolean): Similarity {
  const p0 = centroid(before);
  const q0 = centroid(after);
  let a = 0, b = 0, c = 0, d = 0;
  let pxx = 0, pxy = 0, pyy = 0, qxx = 0, qxy = 0, qyy = 0;
  for (const [i, point] of before.entries()) {
    const px = (point.x - p0.x) / dRef, py = (point.y - p0.y) / dRef;
    const qx = (after[i].x - q0.x) / dRef, qy = (after[i].y - q0.y) / dRef;
    a += qx * px;
    b += qx * py;
    c += qy * px;
    d += qy * py;
    pxx += px * px;
    pxy += px * py;
    pyy += py * py;
    qxx += qx * qx;
    qxy += qx * qy;
    qyy += qy * qy;
  }
  for (const [xx, xy, yx, yy] of [[a, b, c, d], [pxx, pxy, pxy, pyy], [qxx, qxy, qxy, qyy]]) {
    const { top, bottom } = singularValues(xx, xy, yx, yy);
    if (!Number.isFinite(bottom) || bottom < 1e-6 || top / bottom > 400) {
      throw new RangeError("Cranial proxies are ill-conditioned.");
    }
  }
  const sr = a + d, si = c - b;
  const signedTrace = Math.hypot(sr, si);
  if (signedTrace < 1e-6) throw new RangeError("Cranial fit has no stable proper rotation.");
  const cos = sr / signedTrace, sin = si / signedTrace;
  const scale = metric ? 1 : signedTrace / (pxx + pyy);
  if (!Number.isFinite(scale) || scale < .25 || scale > 4 || cos ** 2 + sin ** 2 < .999999) {
    throw new RangeError("Cranial similarity is outside the supported range.");
  }
  return {
    cos, sin, scale,
    translation: {
      x: q0.x - scale * (cos * p0.x - sin * p0.y),
      y: q0.y - scale * (sin * p0.x + cos * p0.y),
    },
  };
}

export function transformPoint(fit: Similarity, point: Point): Point {
  const { cos, sin, scale, translation } = fit;
  return {
    x: scale * (cos * point.x - sin * point.y) + translation.x,
    y: scale * (sin * point.x + cos * point.y) + translation.y,
  };
}

export function alignCranial(source: Mesh, target: Mesh, metric = false) {
  if (source.length !== 478 || target.length !== 478) throw new RangeError("Expected two 478-point meshes.");
  const before = cranialProxies.map(i => source[i]);
  const after = cranialProxies.map(i => target[i]);
  if (!before.every(finitePoint) || !after.every(finitePoint)) throw new RangeError("Missing optical proxies.");
  const dRef = Math.hypot(before[1].x - before[0].x, before[1].y - before[0].y);
  const dTarget = Math.hypot(after[1].x - after[0].x, after[1].y - after[0].y);
  if (dRef < 1e-3 || dTarget < 1e-3) throw new RangeError("Inner-canthal reference is degenerate.");
  const sourceOrder = orientation(before, dRef);
  const targetOrder = orientation(after, dTarget);
  if (sourceOrder * targetOrder <= 0 || Math.min(Math.abs(sourceOrder), Math.abs(targetOrder)) < .015) {
    throw new RangeError("Cranial laterality is reversed or indeterminate.");
  }
  const transform = fit(before, after, dRef, metric);
  const residuals = before.map((point, heldOut) => {
    const model = fit(before.filter((_, i) => i !== heldOut), after.filter((_, i) => i !== heldOut), dRef, metric);
    const predicted = transformPoint(model, point);
    return Math.hypot(predicted.x - after[heldOut].x, predicted.y - after[heldOut].y) / dRef;
  });
  const rms = Math.hypot(...residuals) / Math.sqrt(residuals.length);
  return { transform, dRef, rms, residuals, passes: rms <= maxCranialRms };
}

/** Separate diagnostic measured after fitting; gaze cannot change the cranial score. */
export function diagnoseGaze(source: Mesh, target: Mesh, fit: ReturnType<typeof alignCranial>) {
  return irisDiagnostics.map(index => {
    const from = source[index], to = target[index];
    if (!finitePoint(from) || !finitePoint(to)) return null;
    const expected = transformPoint(fit.transform, from);
    return Math.hypot(expected.x - to.x, expected.y - to.y) / fit.dRef;
  });
}
