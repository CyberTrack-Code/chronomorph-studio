export const climatePresets = [
  ["Temperate / Balanced", 0, 0, 0],
  ["Subtropical / High-UV", .35, -.15, .10],
  ["Arid / Desert", .28, .45, .05],
  ["Nordic / Cold-Dry", -.20, .35, .18],
  ["High-Altitude", .32, .25, .14],
] as const;

export const extrinsicRecipe = 1;
export type Scenario = Readonly<{ preset: number; uv: number; routine: number }>;
export const neutralScenario: Scenario = Object.freeze({ preset: 0, uv: 0, routine: 0 });
export type Coefficients = readonly [number, number, number, number];
export const zeroExtrinsic: Coefficients = Object.freeze([0, 0, 0, 0]);
export const sat = (x: number) => Math.min(1, Math.max(0, x));
const clip = (x: number) => Math.min(1, Math.max(-1, x));
export const roundHalfAway = (x: number) => (x < 0 ? -1 : 1) * Math.floor(Math.abs(x) + .5) || 0;
export const validScenario = ({ preset, uv, routine }: Scenario) =>
  Number.isInteger(preset) && preset >= 0 && preset < climatePresets.length &&
  Number.isInteger(uv) && Math.abs(uv) <= 1000 && Number.isInteger(routine) && Math.abs(routine) <= 1000;

export function ageResponse(delta: number) {
  const h = sat(Math.abs(delta) / 240);
  return Math.sign(delta) * h * h * (3 - 2 * h);
}

export function compileExtrinsic(source: number, target: number, scenario: Scenario): Coefficients | null {
  if (!validScenario(scenario) || !Number.isInteger(source) || source < 144 || source > 1020 ||
      !Number.isInteger(target) || target < 144 || target > 1020) return null;
  const [, bU, bD, bV] = climatePresets[scenario.preset];
  const u = scenario.uv / 1000, r = scenario.routine / 1000;
  const U = clip(bU + .55 * u - .30 * r);
  const D = clip(bD + .12 * u - .55 * r);
  const V = clip(bV + .30 * U + .18 * D);
  const A = ageResponse(target - source);
  const q15 = (value: number) => roundHalfAway(A * clip(value) * 32767);
  return [q15(.70 * U + .30 * D), q15(U), q15(V), q15(-.32 * U - .48 * D + .20 * r)];
}

export const activeExtrinsic = (q: Coefficients | null): q is Coefficients => q !== null && q.some(Boolean);

export function lentiginesSpots() {
  let state = 0x434d4832;
  const draw = () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return ((state >>> 0) + .5) / 4294967296;
  };
  return Array.from({ length: 24 }, () => ({
    x: -.64 + 1.28 * draw(), y: -.62 + .86 * draw(), sigma: .018 + .027 * draw(),
  }));
}

export const wrinkleSupport = (x: number, y: number) =>
  (y >= -.85 && y <= -.32 && Math.abs(x) <= .70) ||
  (y >= -.42 && y <= .04 && Math.abs(x) >= .47 && Math.abs(x) <= .87);
export const spotSupport = (x: number, y: number) =>
  (y >= -.85 && y <= -.32 && Math.abs(x) <= .70) ||
  (y >= -.25 && y <= .38 && Math.abs(x) >= .24 && Math.abs(x) <= .83);
export const malar = (x: number, y: number) =>
  Math.exp(-(((Math.abs(x) - .52) / .22) ** 2) - ((y - .12) / .21) ** 2);

export function buildExtrinsicAtlas(width: number, height: number, region: readonly [number, number, number, number],
  skin: Uint8Array, hair: Uint8Array, faceOutline?: readonly { x: number; y: number }[]) {
  const atlas = new Uint8Array(width * height * 4);
  const [cx, cy, rx, ry] = region;
  const localX = (x: number) => ((x + .5) / width - cx) / rx;
  const localY = (y: number) => ((y + .5) / height - cy) / ry;
  const edge = new Float64Array(height * 2);
  if (faceOutline) {
    for (let y = 0; y < height; y++) {
      const v = (y + .5) / height;
      let left = 1, right = 0;
      for (let i = 0; i < faceOutline.length; i++) {
        const a = faceOutline[i], b = faceOutline[(i + 1) % faceOutline.length];
        if (!(a.y <= v && b.y > v || b.y <= v && a.y > v)) continue;
        const u = a.x + (v - a.y) * (b.x - a.x) / (b.y - a.y);
        left = Math.min(left, u);
        right = Math.max(right, u);
      }
      edge[y * 2] = left * width - .5;
      edge[y * 2 + 1] = right * width - .5;
    }
  }
  let sum = 0, count = 0, low = 255, high = 0;
  for (let y = 0; y < height; y++) {
    const py = localY(y);
    for (let x = 0; x < width; x++) {
      const i = 4 * (y * width + x);
      // A full 3×3 neighborhood must be skin, outside hair and away from the image edge.
      let allowed = x > 0 && y > 0 && x < width - 1 && y < height - 1;
      for (let row = -1; allowed && row <= 1; row++) {
        if (faceOutline) allowed = x - 1 >= edge[2 * (y + row)] && x + 1 <= edge[2 * (y + row) + 1];
        for (let column = -1; allowed && column <= 1; column++) {
          const neighbor = i + 4 * (row * width + column);
          allowed = skin[neighbor] === 255 && hair[neighbor] === 0;
        }
      }
      atlas[i] = 128;
      if (!allowed) continue;
      atlas[i + 3] = 255;
      const px = localX(x);
      atlas[i + 2] = roundHalfAway(255 * malar(px, py));
      if (!wrinkleSupport(px, py)) continue;
      const wrinkle = skin[i + 1];
      sum += wrinkle;
      count++;
      low = Math.min(low, wrinkle);
      high = Math.max(high, wrinkle);
    }
  }
  edge.fill(0);
  if (count && high > low) {
    const mean = sum / count, extent = Math.max(high - mean, mean - low);
    for (let y = 0; y < height; y++) {
      const py = localY(y);
      for (let x = 0; x < width; x++) {
        const i = 4 * (y * width + x);
        if (atlas[i + 3] && wrinkleSupport(localX(x), py))
          atlas[i] = 128 + roundHalfAway(127 * ((skin[i + 1] - mean) / extent));
      }
    }
  }
  for (const spot of lentiginesSpots()) {
    // Beyond this radius the Gaussian rounds to zero in RGBA8.
    const radius = spot.sigma * Math.sqrt(Math.log(510));
    const minX = Math.max(0, Math.floor((cx + rx * (spot.x - radius)) * width - .5));
    const maxX = Math.min(width - 1, Math.ceil((cx + rx * (spot.x + radius)) * width - .5));
    const minY = Math.max(0, Math.floor((cy + ry * (spot.y - radius)) * height - .5));
    const maxY = Math.min(height - 1, Math.ceil((cy + ry * (spot.y + radius)) * height - .5));
    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        const i = 4 * (y * width + x);
        const px = localX(x), py = localY(y);
        if (!atlas[i + 3] || !spotSupport(px, py)) continue;
        const dx = (px - spot.x) / spot.sigma, dy = (py - spot.y) / spot.sigma;
        atlas[i + 1] = Math.max(atlas[i + 1], roundHalfAway(255 * Math.exp(-dx * dx - dy * dy)));
      }
    }
  }
  return atlas;
}

export function composeExtrinsic(rgb: number[], q: Coefficients, m: number, R: number, P: number, M: number,
  nx: number, ny: number, nz: number, light: number, delta: number[]) {
  if (!m || !activeExtrinsic(q) || !Number.isFinite(m + R + P + M + nx + ny + nz + light +
      q[0] + q[1] + q[2] + q[3] + rgb[0] + rgb[1] + rgb[2]))
    return;
  const length = Math.sqrt(nx * nx + ny * ny + nz * nz);
  if (!length) return;
  const H = sat((nz + .18 * light * nx) / length) ** 6;
  for (let i = 0; i < 3; i++) rgb[i] = sat(rgb[i]);
  const L = .2126 * rgb[0] + .7152 * rgb[1] + .0722 * rgb[2];
  let gain = 1;
  for (let i = 0; i < 3; i++) {
    const b = rgb[i], tint = i === 0 ? 1 : i === 1 ? -.24 : -.565;
    const value = .055 * m * q[0] * R * b - .060 * m * q[1] * P * b * (i === 2 ? 1.15 : 1) +
      .030 * m * q[2] * M * L * tint + .045 * m * q[3] * H * (1 - b);
    delta[i] = Math.max(-.07, Math.min(.07, value));
    const room = delta[i] > 0 ? 1 - b : b, magnitude = Math.abs(delta[i]);
    if (magnitude > room) gain = Math.min(gain, room / magnitude);
  }
  for (let i = 0; i < 3; i++) rgb[i] = sat(rgb[i] + gain * delta[i]);
}
