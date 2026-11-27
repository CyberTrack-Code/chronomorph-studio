type MeshPoint = { x: number; y: number };
export const limits = { yaw: 15, pitch: 12, roll: 10, innerCanthal: 55 };

export function analyzePose(data: readonly number[], points: readonly MeshPoint[], width: number, height: number) {
  if (data.length !== 16 || !data.every(Number.isFinite) || points.length !== 478 ||
      !Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0 ||
      !points.every(point => Number.isFinite(point.x) && Number.isFinite(point.y)) ||
      Math.abs(data[3]) > 1e-5 || Math.abs(data[7]) > 1e-5 || Math.abs(data[11]) > 1e-5 ||
      Math.abs(data[15] - 1) > 1e-5 || data[14] >= 0) throw Error("Face pose transform is invalid.");
  const a = data.slice(0, 3), b = data.slice(4, 7), c = data.slice(8, 11);
  const norm = (v: number[]) => Math.hypot(...v);
  const product = (u: number[], v: number[]) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  const cross = (u: number[], v: number[]) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  const lengths = [norm(a), norm(b), norm(c)];
  if (Math.min(...lengths) < 1e-6 || Math.max(...lengths) / Math.min(...lengths) > 1.01 ||
      product(a, cross(b, c)) <= 0) throw Error("Face pose is reflected or distorted.");
  const [x, y, z] = [a, b, c].map((axis, i) => axis.map(n => n / lengths[i]));
  if (Math.max(Math.abs(product(x, y)), Math.abs(product(y, z)), Math.abs(product(x, z))) > 0.005) {
    throw Error("Face pose axes are not orthogonal.");
  }
  const deg = 180 / Math.PI;
  const pitch = Math.atan2(y[2], z[2]) * deg;
  const yaw = Math.atan2(-x[2], Math.hypot(y[2], z[2])) * deg;
  const roll = Math.atan2(x[1], x[0]) * deg;
  const scale = Math.min(1, 1280 / Math.max(width, height));
  const ipd = Math.hypot((points[468].x - points[473].x) * width * scale, (points[468].y - points[473].y) * height * scale);
  const innerCanthal = Math.hypot((points[133].x - points[362].x) * width * scale, (points[133].y - points[362].y) * height * scale);
  const warnings = [
    Math.abs(yaw) > limits.yaw && "Turn toward the camera",
    Math.abs(pitch) > limits.pitch && "Look directly at the camera",
    Math.abs(roll) > limits.roll && "Keep your head level",
    innerCanthal < limits.innerCanthal && "Move closer to the camera"
  ].filter(Boolean) as string[];
  return { pitch, yaw, roll, ipd, innerCanthal, warnings };
}
