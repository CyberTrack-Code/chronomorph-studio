import Delaunator from "delaunator";
import { cranialProxies, irisDiagnostics, type Point } from "./cranial-alignment";
import { thinPlateSpline } from "./thin-plate";
import type { Edits } from "./workstation-controls";

const facialGeometry = ["cheek", "definition", "eyes", "jaw", "lips", "styling"] as const;
export type MorphMesh = {
  source: Float32Array;
  triangles: Uint16Array;
  bases: Float32Array[];
};

const area = (positions: Float32Array, a: number, b: number, c: number) =>
  (positions[2 * b] - positions[2 * a]) * (positions[2 * c + 1] - positions[2 * a + 1]) -
  (positions[2 * b + 1] - positions[2 * a + 1]) * (positions[2 * c] - positions[2 * a]);

export function compileFaceMesh(landmarks: readonly Point[], width: number, height: number): MorphMesh {
  if (landmarks.length !== 478 || landmarks.some(({ x, y }) =>
    !Number.isFinite(x) || !Number.isFinite(y) || x < -.2 || y < -.2 || x > 1.2 || y > 1.2
  ) || !Number.isFinite(width) || !Number.isFinite(height) || Math.min(width, height) < 128) {
    throw new RangeError("A bounded 478-point face mesh is required.");
  }
  const longest = Math.max(width, height), sx = width / longest, sy = height / longest;
  const canthal = Math.hypot((landmarks[133].x - landmarks[362].x) * sx,
    (landmarks[133].y - landmarks[362].y) * sy);
  if (canthal < .02) throw new RangeError("Cranial proxy spacing is too small for a face warp.");
  const faceScale = Math.max(.35, Math.min(1.6, canthal / .085));
  const pin = new Map<number, number[]>();
  const count = facialGeometry.length;
  const empty = () => new Array<number>(count * 2).fill(0);
  function effect(edit: (typeof facialGeometry)[number], index: number, x: number, y: number) {
    const values = pin.get(index) ?? empty();
    const slot = facialGeometry.indexOf(edit) * 2;
    values[slot] += x * sx * faceScale;
    values[slot + 1] += y * sy * faceScale;
    pin.set(index, values);
  }
  effect("cheek", 234, -.018, 0);
  effect("cheek", 454, .018, 0);
  effect("definition", 50, -.011, .005);
  effect("definition", 280, .011, .005);
  effect("eyes", 145, 0, .008);
  effect("eyes", 374, 0, .008);
  effect("jaw", 172, -.018, -.005);
  effect("jaw", 397, .018, -.005);
  effect("jaw", 152, 0, .009);
  effect("lips", 0, 0, -.008);
  effect("lips", 17, 0, .009);
  effect("styling", 10, 0, -.025);
  effect("styling", 109, -.006, -.016);
  effect("styling", 338, .006, -.016);
  const protectedLandmarks = [...cranialProxies, ...irisDiagnostics, 469, 470, 471, 472, 474, 475, 476, 477,
    98, 327, 61, 291, 13, 14];
  for (const index of protectedLandmarks) pin.set(index, empty());

  const frame: Point[] = [];
  for (let i = 0; i <= 8; i++) {
    frame.push({ x: i / 8, y: 0 }, { x: i / 8, y: 1 });
    if (i > 0 && i < 8) frame.push({ x: 0, y: i / 8 }, { x: 1, y: i / 8 });
  }
  const absolute = ({ x, y }: Point) => ({ x: x * sx, y: y * sy });
  const splinePins = [...pin.keys()].map(index => absolute(landmarks[index]));
  splinePins.push(...frame.filter((_, i) => i % 2 === 0).map(absolute));
  const targetRows = [...pin.values(), ...frame.filter((_, i) => i % 2 === 0).map(empty)];
  const sample = thinPlateSpline(splinePins, targetRows);
  const inside = (point: Point) => point.x > 0 && point.x < 1 && point.y > 0 && point.y < 1;
  const vertices = [...frame];
  const included: number[] = [];
  for (const index of protectedLandmarks.concat(landmarks.map((_, i) => i).filter(i => !protectedLandmarks.includes(i)))) {
    const point = landmarks[index];
    if (!inside(point)) continue;
    const existing = vertices.some(other => Math.hypot((point.x - other.x) * width, (point.y - other.y) * height) < .35);
    if (!existing) {
      vertices.push(point);
      included.push(index);
    }
  }
  const source = new Float32Array(vertices.length * 2);
  const bases = facialGeometry.map(() => new Float32Array(source.length));
  for (const [vertex, index] of included.entries()) {
    const point = landmarks[index];
    const offset = 2 * (frame.length + vertex);
    const values = protectedLandmarks.includes(index) ? empty() : sample(absolute(point));
    for (const [i, basis] of bases.entries()) {
      basis[offset] = Math.max(-.04, Math.min(.04, values[i * 2] / sx));
      basis[offset + 1] = Math.max(-.04, Math.min(.04, values[i * 2 + 1] / sy));
    }
  }
  for (const [i, point] of vertices.entries()) {
    source[2 * i] = point.x;
    source[2 * i + 1] = point.y;
  }
  const triangles = Uint16Array.from(Delaunator.from(vertices, point => point.x * sx, point => point.y * sy).triangles);
  if (triangles.length === 0) throw new RangeError("Face topology is empty.");
  for (let i = 0; i < triangles.length; i += 3) {
    const signed = area(source, triangles[i], triangles[i + 1], triangles[i + 2]);
    if (Math.abs(signed) < 1e-11) {
      for (const basis of bases) {
        for (const index of triangles.subarray(i, i + 3)) { basis[index * 2] = 0; basis[index * 2 + 1] = 0; }
      }
    }
  }
  return { source, triangles, bases };
}

export function deformFace(mesh: MorphMesh, ticks: Edits, ageJaw: number, output: Float32Array) {
  const { source, triangles, bases } = mesh;
  if (output.length !== source.length || output === source) throw new RangeError("Expected independent mesh storage.");
  const amounts = facialGeometry.map(edit => edit === "jaw" ? ageJaw : ticks[edit] / 1000);
  for (let gain = 1; gain >= 1 / 32; gain /= 2) {
    for (let i = 0; i < output.length; i++) {
      let shift = 0;
      for (let j = 0; j < amounts.length; j++) shift += amounts[j] * bases[j][i];
      output[i] = source[i] + shift * gain;
    }
    let valid = output.every(value => value >= 0 && value <= 1);
    for (let i = 0; valid && i < triangles.length; i += 3) {
      const a = triangles[i], b = triangles[i + 1], c = triangles[i + 2];
      const original = area(source, a, b, c);
      valid = Math.abs(original) < 1e-11 ? area(output, a, b, c) === original : area(output, a, b, c) / original >= .2;
    }
    if (valid) return gain;
  }
  output.set(source);
  return 0;
}
