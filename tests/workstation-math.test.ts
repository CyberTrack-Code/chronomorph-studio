import assert from "node:assert/strict";
import { test } from "node:test";
import { thinPlateSpline } from "../lib/thin-plate";
import { compileFaceMesh, deformFace } from "../lib/workstation-mesh";
import { boundedEdits, editKeys, minimumEdit, neutralEdits } from "../lib/workstation-controls";
import { triangulateGarment } from "../lib/clothed-silhouette";
import { cranialProxies, irisDiagnostics } from "../lib/cranial-alignment";
import { freezeHdFrame, validateHdFrame } from "../lib/workstation-hd";
import { buildAtlases } from "../lib/workstation-atlases";
import { exceedsAdapterBudget } from "../scripts/hd-child";

test("native adapter telemetry aborts above the VRAM ceiling or below admission headroom", () => {
  assert.equal(exceedsAdapterBudget(13_500, 1024), false);
  assert.equal(exceedsAdapterBudget(13_501, 1024), true);
  assert.equal(exceedsAdapterBudget(11_500, 1023), true);
});

test("background blur protects optical features excluded from the skin material mask", () => {
  const width = 101, height = 101;
  const image = { width, height, data: new Uint8ClampedArray(width * height * 4),
    colorSpace: "srgb" } as const;
  const features = [[40, 43], [60, 43], [45, 52], [55, 52], [50, 65]];
  const points = Array.from({ length: 478 }, () => ({ x: .5, y: .5 }));
  [468, 473, 98, 327, 13].forEach((index, i) => {
    points[index] = { x: (features[i][0] + .5) / width, y: (features[i][1] + .5) / height };
  });
  const [skin, hair] = buildAtlases(image, [.5, .5, .25, .35], points, undefined);
  for (const [x, y] of features) {
    const pixel = (y * width + x) * 4;
    assert.equal(skin[pixel], 0);
    assert.equal(hair[pixel + 2], 255);
  }
  assert.equal(hair[2], 0);
});

test("thin-plate systems reproduce affine displacement and refuse a singular control set", () => {
  const points = [{ x: 0, y: 0 }, { x: 1, y: 0 }, { x: 0, y: 1 }, { x: 1, y: 1 }, { x: .2, y: .5 }];
  const affine = ({ x, y }: typeof points[number]) => [2 + 3 * x - y, .2 - x + 5 * y];
  const spline = thinPlateSpline(points, points.map(affine));
  for (const point of [...points, { x: .4, y: .35 }]) {
    for (const [i, n] of spline(point).entries()) assert.ok(Math.abs(n - affine(point)[i]) < 1e-10);
  }
  assert.throws(() => thinPlateSpline([{ x: 0, y: 0 }, { x: .5, y: 0 }, { x: 1, y: 0 }], [[0], [1], [0]], 0));
});

test("full co-edits preserve pinned cranial landmarks and stay within the triangulation domain", () => {
  const points = Array.from({ length: 478 }, (_, i) => {
    const radius = Math.sqrt((i + .5) / 478);
    const angle = i * Math.PI * (3 - Math.sqrt(5));
    return { x: .51 + .35 * Math.cos(angle) * radius, y: .49 + .33 * Math.sin(angle) * radius };
  });
  const mesh = compileFaceMesh(points, 768, 1024);
  const output = new Float32Array(mesh.source.length);
  const offset = [...cranialProxies, ...irisDiagnostics].map(index => {
    const point = points[index];
    for (let i = 0; i < mesh.source.length; i += 2) {
      if (mesh.source[i] === Math.fround(point.x) && mesh.source[i + 1] === Math.fround(point.y)) return i;
    }
    assert.fail("Pinned landmark disappeared from the mesh.");
  });
  for (const ticks of [-1000, -500, -250, 250, 500, 1000]) {
    const values = { ...neutralEdits };
    for (const key of editKeys) values[key] = Math.max(minimumEdit(key), ticks);
    assert.equal(boundedEdits(values), values);
    const gain = deformFace(mesh, values, ticks / 1000, output);
    assert.ok(gain > 0 && gain <= 1);
    for (const i of offset) assert.deepEqual(output.slice(i, i + 2), mesh.source.slice(i, i + 2));
    const area = (positions: Float32Array, a: number, b: number, c: number) =>
      (positions[2 * b] - positions[2 * a]) * (positions[2 * c + 1] - positions[2 * a + 1]) -
      (positions[2 * b + 1] - positions[2 * a + 1]) * (positions[2 * c] - positions[2 * a]);
    for (let j = 0; j < mesh.triangles.length; j += 3) {
      const [a, b, c] = mesh.triangles.subarray(j, j + 3);
      const before = area(mesh.source, a, b, c), after = area(output, a, b, c);
      assert.ok(Math.abs(before) < 1e-11 ? before === after : after / before >= .2);
    }
  }
  assert.throws(() => boundedEdits({ ...neutralEdits, blur: -1 }));
  assert.throws(() => boundedEdits({ ...neutralEdits, jaw: 1001 }));
});

test("garment strips retain a concave limb opening and positive triangle winding", () => {
  const outline = [[10,10],[90,10],[90,80],[60,80],[60,48],[40,48],[40,80],[10,80]].map(([x, y]) => ({ x, y }));
  const triangles = triangulateGarment(outline, 30, 41, 50);
  for (let i = 0; i < triangles.length; i += 7) {
    const [x0, y0, x1, y1, x2, y2, torso] = triangles.subarray(i, i + 7);
    assert.ok((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0) > 0);
    const centerX = (x0 + x1 + x2) / 3, centerY = (y0 + y1 + y2) / 3;
    assert.ok(centerY < 48 || centerX <= 40 || centerX >= 60);
    if (centerY > 48) assert.equal(torso, 0);
  }
});

test("background blur retains its nonnegative range in the frozen HD frame", () => {
  const image = { width: 128, height: 128, data: new Uint8ClampedArray(128 * 128 * 4) } as ImageData;
  const blurSlot = 18 + 2 * editKeys.indexOf("blur");
  for (const blur of [0, 250, 500, 1000]) {
    const frame = freezeHdFrame(image, image, 420, 420, 1, 0, { ...neutralEdits, blur });
    assert.equal(new DataView(frame.buffer).getInt16(blurSlot), blur);
    assert.equal(validateHdFrame(frame).target.byteLength, 128 * 128 * 3);
  }
  for (const blur of [-1, 1001]) {
    const frame = freezeHdFrame(image, image, 420, 420, 1, 0, { ...neutralEdits, blur });
    assert.throws(() => validateHdFrame(frame), /Invalid frozen HD frame/);
  }
});
