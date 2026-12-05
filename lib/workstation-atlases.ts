export const luminance = [.2126, .7152, .0722] as const;
export const unitInterval = (value: number) => Math.max(0, Math.min(1, value));
export const bell = (x: number, y: number) => Math.exp(-x * x - y * y);
const faceOval = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
  152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];

export function smoothstep(low: number, high: number, value: number) {
  const t = unitInterval((value - low) / (high - low));
  return t ** 2 * (3 - 2 * t);
}

export function buildAtlases(image: ImageData, region: readonly [number, number, number, number],
  landmarks: readonly Point[], hairOutline: readonly Point[] | undefined) {
  const { width, height } = image;
  const [cx, cy, rx, ry] = region;
  const skin = new Uint8Array(width * height * 4);
  const hair = new Uint8Array(skin.length);
  const normals = new Uint8Array(skin.length);
  const privateSpots = [[468, .32, .17], [473, .32, .17], [98, .16, .12], [327, .16, .12], [13, .40, .15]]
    .map(([index, spreadX, spreadY]) => ({ point: landmarks[index], scaleX: 1 / (rx * spreadX), scaleY: 1 / (ry * spreadY) }));
  for (let y = 0; y < height; y++) {
    const v = (y + .5) / height;
    const hairRuns: number[] = [];
    for (const [index, a] of (hairOutline ?? []).entries()) {
      const b = hairOutline![(index + 1) % hairOutline!.length];
      if ((a.y <= v && b.y > v) || (b.y <= v && a.y > v)) hairRuns.push(a.x + (v - a.y) * (b.x - a.x) / (b.y - a.y));
    }
    hairRuns.sort((a, b) => a - b);
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const u = (x + .5) / width, px = (u - cx) / rx, py = (v - cy) / ry;
      let protectedRegion = 0;
      for (const { point, scaleX, scaleY } of privateSpots) {
        const radius = Math.hypot((u - point.x) * scaleX, (v - point.y) * scaleY);
        protectedRegion = Math.max(protectedRegion, 1 - smoothstep(.72, 1.20, radius));
      }
      const radius = Math.hypot(px, py);
      const visible = (1 - protectedRegion) * (1 - smoothstep(.77, 1.05, radius));
      const wrinkle = bell((Math.abs(px) - .63) * 4, (py + .18) * 4.5) + .5 * bell(px * 1.6, (py + .55) * 6);
      let coverage = 0;
      for (let k = 1; k < hairRuns.length; k += 2) {
        if (u > hairRuns[k - 1] && u < hairRuns[k]) {
          coverage = smoothstep(0, 4 / width, Math.min(u - hairRuns[k - 1], hairRuns[k] - u));
          break;
        }
      }
      skin[i] = Math.round(255 * visible);
      skin[i + 1] = Math.round(255 * unitInterval(visible * wrinkle));
      skin[i + 2] = Math.round(255 * visible * (1 - smoothstep(.2, 1.0, Math.abs(py + .12))));
      skin[i + 3] = Math.round(255 * visible * bell((px - .13) * 2, (py + .16) * 2.65));
      hair[i] = Math.round(255 * coverage);
      hair[i + 1] = Math.round(255 * coverage * (1 - smoothstep(.4, 1.16, Math.abs(px))));
      // Background defocus protects the entire face, including the eyes,
      // nostrils and mouth deliberately excluded from skin material edits.
      hair[i + 2] = Math.round(255 * Math.max(coverage, 1 - smoothstep(1.05, 1.28, radius)));
      const nx = unitInterval(.5 + px * .4) * 2 - 1, ny = unitInterval(.5 + py * .325) * 2 - 1;
      normals[i] = Math.round(127.5 * (nx + 1));
      normals[i + 1] = Math.round(127.5 * (ny + 1));
      normals[i + 2] = Math.round(127.5 * (Math.sqrt(Math.max(0, 1 - nx * nx - ny * ny)) + 1));
      normals[i + 3] = 255;
    }
  }
  return [skin, hair, normals, buildExtrinsicAtlas(width, height, region, skin, hair,
    faceOval.map(index => landmarks[index]))] as const;
}

export const compositorVertex = `#version 300 es
out vec2 position;
void main() {
  position = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(position * 2.0 - 1.0, 0.0, 1.0);
}`;

export const compositorFragment = `#version 300 es
precision highp float;
uniform sampler2D edited;
uniform sampler2D canonical;
uniform vec4 seam;
uniform bool wholeFrame;
uniform bool exact;
in vec2 position;
out vec4 pixel;
vec3 linearRGB(vec3 c) {
  return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
}
vec3 srgb(vec3 c) {
  return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}
void main() {
  if (exact) {
    ivec2 point = ivec2(gl_FragCoord.xy);
    point.y = textureSize(canonical, 0).y - 1 - point.y;
    pixel = texelFetch(canonical, point, 0);
    return;
  }
  vec2 uv = vec2(position.x, 1.0 - position.y);
  vec3 original = texture(canonical, uv).rgb;
  vec3 rendered = texture(edited, position).rgb;
  float support = wholeFrame ? 1.0 : 1.0 - smoothstep(1.0, 1.21, length((uv - seam.xy) / seam.zw));
  if (support == 0.0) pixel = vec4(original, 1.0);
  else if (support == 1.0) pixel = vec4(rendered, 1.0);
  else pixel = vec4(srgb(mix(linearRGB(original), linearRGB(rendered), support)), 1.0);
}`;
import type { Point } from "./cranial-alignment";
import { buildExtrinsicAtlas } from "./extrinsic-aging";
