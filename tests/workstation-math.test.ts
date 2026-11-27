import assert from "node:assert/strict";
import { test } from "node:test";
import { thinPlateSpline } from "../lib/thin-plate";
import { compileFaceMesh, deformFace } from "../lib/workstation-mesh";
import { boundedEdits, editKeys, minimumEdit, neutralEdits } from "../lib/workstation-controls";
import { triangulateGarment } from "../lib/clothed-silhouette";
import { cranialProxies, irisDiagnostics } from "../lib/cranial-alignment";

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
