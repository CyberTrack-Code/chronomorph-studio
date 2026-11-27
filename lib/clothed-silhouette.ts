import type { Point } from "./cranial-alignment";

export type GarmentFrame = {
  image: ImageData;
  cleanPlate: ImageData;
  outline: readonly Point[];
  crown: number;
  floor: number;
  waist: number;
  hip: number;
  center: number;
  triangles: Float32Array;
};

function subdivideOutline(outline: readonly Point[]) {
  return outline.flatMap((a, index) => {
    const b = outline[(index + 1) % outline.length];
    const count = Math.max(1, Math.ceil(Math.hypot(b.x - a.x, b.y - a.y) / 8));
    return Array.from({ length: count }, (_, i) => ({
      x: a.x + (b.x - a.x) * i / count, y: a.y + (b.y - a.y) * i / count,
    }));
  });
}

export function triangulateGarment(outline: readonly Point[], waist: number, hip: number, centerline: number) {
  const points = subdivideOutline(outline);
  const ys = new Set([waist, hip, ...points.map(point => point.y)]);
  const crown = Math.min(...ys), floor = Math.max(...ys);
  for (let y = crown; y < floor; y += 4) ys.add(y);
  const levels = [...ys].sort((a, b) => a - b);
  const triangles: number[] = [];
  const sections = points.map((a, index) => ({ a, b: points[(index + 1) % points.length] }));
  const edgeX = (y: number, { a, b }: { a: Point; b: Point }) => a.x + (y - a.y) * (b.x - a.x) / (b.y - a.y);
  for (let strip = 1; strip < levels.length; strip++) {
    const top = levels[strip - 1], bottom = levels[strip];
    if (bottom - top < 1e-5) continue;
    const center = (top + bottom) / 2;
    const edges = sections.filter(({ a, b }) => Math.min(a.y, b.y) < center && center < Math.max(a.y, b.y))
      .sort((left, right) => edgeX(center, left) - edgeX(center, right));
    if (edges.length % 2) throw new RangeError("Garment contour does not form a closed strip.");
    for (let i = 0; i < edges.length; i += 2) {
      const l0 = edgeX(top, edges[i]), r0 = edgeX(top, edges[i + 1]);
      const l1 = edgeX(bottom, edges[i]), r1 = edgeX(bottom, edges[i + 1]);
      const trunk = Number(centerline > (l0 + l1) / 2 && centerline < (r0 + r1) / 2);
      if (r0 - l0 > 1e-5) triangles.push(l0, top, r0, top, r1, bottom, trunk);
      if (r1 - l1 > 1e-5) triangles.push(l0, top, r1, bottom, l1, bottom, trunk);
      if (triangles.length > 144_000) throw new RangeError("The garment contour mesh is too complex.");
    }
  }
  if (!triangles.length) throw new RangeError("The garment contour mesh is empty.");
  return Float32Array.from(triangles);
}

function rowIntervals(polygon: readonly Point[], y: number) {
  const cuts: number[] = [];
  for (const [index, a] of polygon.entries()) {
    const b = polygon[(index + 1) % polygon.length];
    if ((a.y <= y && b.y > y) || (b.y <= y && a.y > y)) cuts.push(a.x + (y - a.y) / (b.y - a.y) * (b.x - a.x));
  }
  cuts.sort((a, b) => a - b);
  return cuts;
}

export function garmentCapture(image: ImageData, outline: readonly Point[], waist: number, hip: number): GarmentFrame {
  const { width, height } = image;
  if (outline.length < 8 || outline.length > 180 || outline.some(({ x, y }) =>
    !Number.isFinite(x) || !Number.isFinite(y) || x < 2 || x > width - 2 || y < 2 || y > height - 2)) {
    throw new RangeError("Trace at least eight points on a closed contour clear of the image border.");
  }
  const crown = Math.min(...outline.map(point => point.y)), floor = Math.max(...outline.map(point => point.y));
  if (!(crown + 12 < waist && waist + 12 < hip && hip + 12 < floor && floor - crown >= height / 3)) {
    throw new RangeError("Mark waist and hip below the crown and above the visible floor.");
  }
  const orientation = (a: Point, b: Point, c: Point) => (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
  for (const [i, a] of outline.entries()) {
    const b = outline[(i + 1) % outline.length];
    for (let j = i + 2; j < outline.length; j++) {
      if (i === 0 && j === outline.length - 1) continue;
      const c = outline[j], d = outline[(j + 1) % outline.length];
      if (orientation(a, b, c) * orientation(a, b, d) < 0 && orientation(c, d, a) * orientation(c, d, b) < 0) {
        throw new RangeError("The garment outline crosses itself.");
      }
    }
  }

  const edges = rowIntervals(outline, waist);
  if (edges.length < 2) throw new RangeError("The waist is outside the contour.");
  const center = (edges[0] + edges.at(-1)!) / 2;
  const triangles = triangulateGarment(outline, waist, hip, center);
  const cleanPlate = new ImageData(new Uint8ClampedArray(image.data), width, height);
  for (let y = 0; y < height; y++) {
    const cuts = rowIntervals(outline, y + .5);
    for (let i = 1; i < cuts.length; i += 2) {
      const left = Math.ceil(cuts[i - 1] - .5), right = Math.ceil(cuts[i] - .5);
      const a = (y * width + left - 1) * 4, b = (y * width + right) * 4;
      for (let x = left; x < right; x++) {
        const output = (y * width + x) * 4;
        const weight = (x + 1 - left) / (right + 1 - left);
        for (let channel = 0; channel < 3; channel++) {
          cleanPlate.data[output + channel] = (1 - weight) * image.data[a + channel] + weight * image.data[b + channel];
        }
      }
    }
  }
  return { image, cleanPlate, outline: outline.map(point => ({ ...point })), crown, floor, waist, hip, center, triangles };
}

export function paintGarment(frame: GarmentFrame, output: ImageData, stature: number, waist: number, hip: number) {
  const { image, cleanPlate, outline, center, floor, crown, triangles } = frame;
  const { width, height } = image;
  if (output.width !== width || output.height !== height || Object.is(output.data, image.data) ||
      cleanPlate.width !== width || cleanPlate.height !== height ||
      ![stature, waist, hip].every(value => Number.isFinite(value) && Math.abs(value) <= 1) ||
      ![floor, crown, center, frame.waist, frame.hip].every(Number.isFinite) ||
      !(crown < frame.waist && frame.waist < frame.hip && frame.hip < floor)) {
    throw new RangeError("Invalid clothed silhouette or control coordinates.");
  }
  output.data.set(image.data);
  if (stature === 0 && waist === 0 && hip === 0) return;
  const support = Math.max(1, (frame.hip - frame.waist) * .8);
  function scaleAt(row: number) {
    const w = Math.max(0, 1 - Math.abs(row - frame.waist) / support);
    const h = Math.max(0, 1 - Math.abs(row - frame.hip) / support);
    return 1 + .16 * (waist * w * w * (3 - 2 * w) + hip * h * h * (3 - 2 * h));
  }
  for (let y = Math.floor(crown); y < Math.ceil(floor); y++) {
    const cuts = rowIntervals(outline, y + .5);
    for (let i = 1; i < cuts.length; i += 2) {
      const start = (y * width + Math.max(0, Math.ceil(cuts[i - 1] - .5))) * 4;
      const end = (y * width + Math.min(width, Math.ceil(cuts[i] - .5))) * 4;
      output.data.set(cleanPlate.data.subarray(start, end), start);
    }
  }
  const heightScale = Math.min(1 + .12 * stature, (floor - 1) / (floor - crown));
  for (let i = 0; i < triangles.length; i += 7) {
    const sx0 = triangles[i], sy0 = triangles[i + 1], sx1 = triangles[i + 2], sy1 = triangles[i + 3];
    const sx2 = triangles[i + 4], sy2 = triangles[i + 5];
    const trunk = triangles[i + 6] === 1;
    const x0 = trunk ? center + (sx0 - center) * scaleAt(sy0) : sx0, y0 = floor + (sy0 - floor) * heightScale;
    const x1 = trunk ? center + (sx1 - center) * scaleAt(sy1) : sx1, y1 = floor + (sy1 - floor) * heightScale;
    const x2 = trunk ? center + (sx2 - center) * scaleAt(sy2) : sx2, y2 = floor + (sy2 - floor) * heightScale;
    const dx1 = x1 - x0, dx2 = x2 - x0, dy1 = y1 - y0, dy2 = y2 - y0;
    const determinant = dx1 * dy2 - dx2 * dy1;
    if (!(determinant > 1e-8)) continue;
    const minX = Math.max(0, Math.floor(Math.min(x0, x1, x2))), maxX = Math.min(width, Math.ceil(Math.max(x0, x1, x2)));
    const minY = Math.max(0, Math.floor(Math.min(y0, y1, y2))), maxY = Math.min(height, Math.ceil(Math.max(y0, y1, y2)));
    for (let y = minY; y < maxY; y++) {
      for (let x = minX; x < maxX; x++) {
        const dx = x + .5 - x0, dy = y + .5 - y0;
        const b = (dx * dy2 - dy * dx2) / determinant;
        const c = (dy * dx1 - dx * dy1) / determinant;
        if (b < -1e-6 || c < -1e-6 || b + c > 1 + 1e-6) continue;
        const sourceX = sx0 + b * (sx1 - sx0) + c * (sx2 - sx0) - .5;
        const sourceY = sy0 + b * (sy1 - sy0) + c * (sy2 - sy0) - .5;
        const sx = Math.floor(sourceX), sy = Math.floor(sourceY);
        const fx = sourceX - sx, fy = sourceY - sy;
        const from = (sy * width + sx) * 4, to = (y * width + x) * 4;
        for (let channel = 0; channel < 3; channel++) {
          const a0 = image.data[from + channel], a1 = image.data[from + channel + 4];
          const b0 = image.data[from + channel + 4 * width], b1 = image.data[from + channel + 4 * (width + 1)];
          output.data[to + channel] = (a0 + (a1 - a0) * fx) * (1 - fy) + (b0 + (b1 - b0) * fx) * fy;
        }
        output.data[to + 3] = 255;
      }
    }
  }
}
