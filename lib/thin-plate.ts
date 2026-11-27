import type { Point } from "./cranial-alignment";

const kernel = (distance2: number) => distance2 > 0 ? .5 * distance2 * Math.log(distance2) : 0;
const radial = (a: Point, b: Point) => kernel((a.x - b.x) ** 2 + (a.y - b.y) ** 2);

/** Factor the TPS system once for all displacement channels. */
export function thinPlateSpline(points: readonly Point[], targets: readonly (readonly number[])[], smoothing = 1e-6) {
  const n = points.length, m = n + 3;
  const channels = targets[0]?.length;
  if (n < 3 || n > 64 || !channels || channels > 32 || targets.length !== n ||
      !Number.isFinite(smoothing) || smoothing < 0 ||
      points.some(({ x, y }) => !Number.isFinite(x) || !Number.isFinite(y)) ||
      targets.some(row => row.length !== channels || row.some(value => !Number.isFinite(value)))) {
    throw new RangeError("Invalid spline constraints.");
  }
  const matrix = Array.from({ length: m }, (_, row) => new Float64Array(m + channels));
  for (let row = 0; row < n; row++) {
    for (let col = 0; col < n; col++) matrix[row][col] = radial(points[row], points[col]);
    matrix[row][row] += smoothing;
    const affine = [1, points[row].x, points[row].y];
    for (let i = 0; i < 3; i++) matrix[row][n + i] = matrix[n + i][row] = affine[i];
    matrix[row].set(targets[row], m);
  }
  for (let col = 0; col < m; col++) {
    let pivot = col;
    for (let row = col + 1; row < m; row++) {
      if (Math.abs(matrix[row][col]) > Math.abs(matrix[pivot][col])) pivot = row;
    }
    if (Math.abs(matrix[pivot][col]) < 1e-11) throw new RangeError("Spline constraints are singular.");
    [matrix[pivot], matrix[col]] = [matrix[col], matrix[pivot]];
    const current = matrix[col];
    const diagonal = current[col];
    for (let j = col; j < current.length; j++) current[j] /= diagonal;
    for (let row = 0; row < m; row++) {
      if (row === col) continue;
      const factor = matrix[row][col];
      for (let j = col; j < current.length; j++) matrix[row][j] -= factor * current[j];
    }
  }
  return (point: Point) => {
    const basis = points.map(pin => radial(pin, point));
    basis.push(1, point.x, point.y);
    return Array.from({ length: channels }, (_, channel) =>
      basis.reduce((sum, value, i) => sum + value * matrix[i][m + channel], 0));
  };
}
