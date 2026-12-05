import type { Point } from "./cranial-alignment";
import type { MorphMesh } from "./workstation-mesh";
import type { Edits } from "./workstation-controls";
import { buildAtlases, compositorVertex, compositorFragment } from "./workstation-atlases";

const vertexCode = `#version 300 es
in vec2 sourceUV;
in vec2 destination;
uniform vec3 presentation;
uniform float aspect;
out vec2 uv;
void main() {
  uv = sourceUV;
  vec2 p = vec2(destination.x * 2.0 - 1.0, 1.0 - destination.y * 2.0);
  p.x *= aspect;
  p = mat2(presentation.x, presentation.y, -presentation.y, presentation.x) * p * presentation.z;
  p.x /= aspect;
  gl_Position = vec4(p, 0.0, 1.0);
}`;

const fragmentCode = `#version 300 es
precision highp float;
uniform sampler2D portrait;
uniform sampler2D skinAtlas;
uniform sampler2D hairAtlas;
uniform sampler2D normals;
uniform vec2 texel;
uniform vec4 region;
uniform vec4 skin;
uniform vec3 hair;
uniform vec4 studio;
uniform vec3 whiteBalance;
uniform bool neutral;
in vec2 uv;
out vec4 pixel;
vec3 linearRGB(vec3 c) {
  return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
}
vec3 srgb(vec3 c) {
  return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}
vec3 lightAt(vec2 point) { return linearRGB(texture(portrait, point).rgb); }
void main() {
  vec3 source = texture(portrait, uv).rgb;
  if (neutral) { pixel = vec4(source, 1.0); return; }
  vec2 local = (uv - region.xy) / region.zw;
  vec4 masks = texture(skinAtlas, uv);
  vec3 hairSupport = texture(hairAtlas, uv).rgb;
  float face = masks.r;
  vec3 rgb = linearRGB(source);
  vec3 fine = rgb - 0.25 * (lightAt(uv + vec2(texel.x,0)) + lightAt(uv - vec2(texel.x,0)) +
                            lightAt(uv + vec2(0,texel.y)) + lightAt(uv - vec2(0,texel.y)));
  vec3 coarse = rgb - 0.25 * (lightAt(uv + vec2(3.0 * texel.x,0)) + lightAt(uv - vec2(3.0 * texel.x,0)) +
                              lightAt(uv + vec2(0,3.0 * texel.y)) + lightAt(uv - vec2(0,3.0 * texel.y)));
  rgb += skin.x * 0.7 * face * fine + skin.y * .9 * masks.g * coarse;
  float tint = source.r - (source.g + source.b) * .5;
  rgb += masks.b * skin.z * tint * vec3(0.2, -0.1, -0.14);
  rgb += masks.a * skin.w * .075;
  float hairMask = hairSupport.r;
  float gray = dot(rgb, vec3(.2126,.7152,.0722));
  rgb += hairMask * (hair.x * (vec3(gray) - rgb + .16) - .085 * hair.y) + hairSupport.g * .22 * hair.z * fine;
  float blur = studio.x * 6.0;
  if (blur > 0.0 && hairSupport.b < 1.0) {
    vec3 soft = vec3(0.0);
    float total = 0.0;
    for (int y = -2; y <= 2; ++y) {
      for (int x = -2; x <= 2; ++x) {
        vec2 p = vec2(x, y);
        float weight = exp(-0.5 * dot(p, p));
        soft += weight * lightAt(uv + blur * p * texel);
        total += weight;
      }
    }
    soft /= total;
    rgb = mix(rgb, soft, (1.0 - hairSupport.b) * studio.x);
  }
  vec3 proxy = texture(normals, uv).rgb * 2.0 - 1.0;
  rgb *= whiteBalance * studio.w *
    (1.0 + studio.y * .35 * (proxy.x - .12 * proxy.z) * face);
  pixel = vec4(srgb(clamp(rgb, 0.0, 1.0)), 1.0);
}`;

function compile(gl: WebGL2RenderingContext, type: number, source: string) {
  const shader = gl.createShader(type);
  if (!shader) throw Error("Could not create a studio shader.");
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const error = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw Error("Studio shader failed to compile. " + error);
  }
  return shader;
}

function faceRegion(points: readonly Point[]) {
  const left = points[234], right = points[454], forehead = points[10], chin = points[152];
  return [(left.x + right.x) / 2, (forehead.y + chin.y) / 2,
    Math.max(.06, Math.abs(right.x - left.x) * .54), Math.max(.06, Math.abs(chin.y - forehead.y) * .62)] as const;
}

function colorBalance(ticks: number): [number, number, number] {
  const kelvin = 6500 + 1.5 * ticks;
  const colorShift = Math.log(6500 / kelvin);
  return [Math.exp(.55 * colorShift), 1, Math.exp(-.65 * colorShift)];
}

function link(gl: WebGL2RenderingContext, vertexSource: string, fragmentSource: string) {
  const vertex = compile(gl, gl.VERTEX_SHADER, vertexSource);
  const fragment = compile(gl, gl.FRAGMENT_SHADER, fragmentSource);
  const program = gl.createProgram();
  gl.attachShader(program, vertex);
  gl.attachShader(program, fragment);
  gl.linkProgram(program);
  gl.deleteShader(vertex);
  gl.deleteShader(fragment);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    gl.deleteProgram(program);
    throw Error("Could not link the studio shaders.");
  }
  return program;
}

function textureAt(gl: WebGL2RenderingContext, unit: number, width: number, height: number, data: ArrayBufferView<ArrayBuffer> | null) {
  const texture = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
  return texture;
}

export function createPortraitRenderer(canvas: HTMLCanvasElement, image: ImageData, mesh: MorphMesh, points: readonly Point[],
  hairOutline?: readonly Point[]) {
  const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false, stencil: false });
  if (!gl) throw Error("WebGL2 is unavailable.");
  const { width, height } = image;
  canvas.width = width;
  canvas.height = height;
  const program = link(gl, vertexCode, fragmentCode);
  const compositor = link(gl, compositorVertex, compositorFragment);
  gl.useProgram(program);
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const uv = gl.createBuffer(), xy = gl.createBuffer(), index = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, uv);
  gl.bufferData(gl.ARRAY_BUFFER, mesh.source, gl.STATIC_DRAW);
  let attribute = gl.getAttribLocation(program, "sourceUV");
  gl.vertexAttribPointer(attribute, 2, gl.FLOAT, false, 0, 0);
  gl.enableVertexAttribArray(attribute);
  gl.bindBuffer(gl.ARRAY_BUFFER, xy);
  gl.bufferData(gl.ARRAY_BUFFER, mesh.source.byteLength, gl.DYNAMIC_DRAW);
  attribute = gl.getAttribLocation(program, "destination");
  gl.vertexAttribPointer(attribute, 2, gl.FLOAT, false, 0, 0);
  gl.enableVertexAttribArray(attribute);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, index);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.triangles, gl.STATIC_DRAW);
  gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
  const region = faceRegion(points);
  const atlases = buildAtlases(image, region, points, hairOutline);
  const textures = [textureAt(gl, 0, width, height, image.data)];
  for (const [index, atlas] of atlases.entries()) {
    textures.push(textureAt(gl, index + 1, width, height, atlas));
    atlas.fill(0);
  }
  const work = textureAt(gl, 4, width, height, null);
  const surface = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, surface);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, work, 0);
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw Error("WebGL2 work surface is incomplete.");
  gl.viewport(0, 0, width, height);
  const location = (name: string) => gl.getUniformLocation(program, name);
  const presentation = location("presentation"), skin = location("skin"), hair = location("hair");
  const studio = location("studio"), neutral = location("neutral");
  const balance = location("whiteBalance");
  gl.uniform2f(location("texel"), 1 / width, 1 / height);
  gl.uniform4f(location("region"), ...region);
  gl.uniform1f(location("aspect"), width / height);
  for (const [unit, name] of ["portrait", "skinAtlas", "hairAtlas", "normals"].entries()) gl.uniform1i(location(name), unit);
  gl.useProgram(compositor);
  const wholeFrame = gl.getUniformLocation(compositor, "wholeFrame");
  const exact = gl.getUniformLocation(compositor, "exact");
  gl.uniform1i(gl.getUniformLocation(compositor, "canonical"), 0);
  gl.uniform1i(gl.getUniformLocation(compositor, "edited"), 4);
  gl.uniform4f(gl.getUniformLocation(compositor, "seam"),
    region[0], region[1] - .13 * region[3], 1.15 * region[2], 1.53 * region[3]);
  return {
    paint(positions: Float32Array, values: Edits, age: { wrinkle: number; gray: number }, exactSource: boolean) {
      gl.activeTexture(gl.TEXTURE4);
      if (!exactSource) {
        gl.useProgram(program);
        gl.bindVertexArray(vao);
        gl.bindFramebuffer(gl.FRAMEBUFFER, surface);
        gl.bindTexture(gl.TEXTURE_2D, null);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, positions);
        const radians = -values.roll * Math.PI / 18000;
        gl.uniform3f(presentation, Math.cos(radians), Math.sin(radians), 2 ** (values.framing / 2000));
        gl.uniform4f(skin, values.texture / 1000, age.wrinkle, values.pigment / 1000, values.sheen / 1000);
        gl.uniform3f(hair, age.gray, values.density / 1000, values.styling / 1000);
        gl.uniform3f(balance, ...colorBalance(values.whiteBalance));
        gl.uniform4f(studio, values.blur / 1000, Math.sin(values.light * Math.PI / 4000), 0, 2 ** (values.exposure / 1000));
        gl.uniform1i(neutral, 0);
        gl.clearColor(0, 0, 0, 1);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.drawElements(gl.TRIANGLES, mesh.triangles.length, gl.UNSIGNED_SHORT, 0);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.bindTexture(gl.TEXTURE_2D, work);
      gl.useProgram(compositor);
      gl.uniform1i(exact, Number(exactSource));
      gl.uniform1i(wholeFrame, Number(!!(values.blur || values.roll || values.framing ||
        values.light || values.whiteBalance || values.exposure)));
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
    verifyAnchor() {
      const readback = new Uint8Array(image.data.length);
      gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, readback);
      try {
        const row = width * 4;
        for (let y = 0; y < height; y++) {
          const from = y * row, to = (height - y - 1) * row;
          for (let x = 0; x < row; x++) if (readback[from + x] !== image.data[to + x]) return false;
        }
        return true;
      } finally {
        readback.fill(0);
      }
    },
    capture() {
      const rgba = new Uint8Array(image.data.length);
      const frame = new ImageData(width, height);
      gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
      if (gl.isContextLost()) { rgba.fill(0); throw Error("The preview graphics context was lost."); }
      const row = 4 * width;
      for (let y = 0; y < height; y++) {
        frame.data.set(rgba.subarray(y * row, (y + 1) * row), (height - y - 1) * row);
      }
      rgba.fill(0);
      return frame;
    },
    syncFrame() { gl.finish(); },
    dispose() {
      gl.clear(gl.COLOR_BUFFER_BIT);
      for (const texture of textures) gl.deleteTexture(texture);
      gl.deleteTexture(work);
      gl.deleteFramebuffer(surface);
      gl.deleteBuffer(index);
      gl.deleteBuffer(xy);
      gl.deleteBuffer(uv);
      gl.deleteVertexArray(vao);
      gl.deleteProgram(program);
      gl.deleteProgram(compositor);
    },
  };
}

const rgbWeights = [.2126, .7152, .0722];
const rgbLinear = Float32Array.from({ length: 256 }, (_, i) => {
  const value = i / 255;
  return value <= .04045 ? value / 12.92 : ((value + .055) / 1.055) ** 2.4;
});
const unitInterval = (number: number) => Math.min(1, Math.max(0, number));

function paintCanvasMaterials(image: ImageData, graded: ImageData, atlases: ReturnType<typeof buildAtlases>,
  edits: Edits, age: { wrinkle: number; gray: number }) {
  const { width, height, data } = image;
  const [skinAtlas, hairAtlas, normals] = atlases;
  const blur = edits.blur / 1000, blurRadius = Math.round(blur * 6);
  const exposure = 2 ** (edits.exposure / 1000), azimuth = Math.sin(edits.light * Math.PI / 4000);
  const balance = colorBalance(edits.whiteBalance);
  const gaussian = [-2, -1, 0, 1, 2].flatMap(y => [-2, -1, 0, 1, 2].map(x => ({
    x: x * blurRadius, y: y * blurRadius, weight: Math.exp(-.5 * (x * x + y * y)),
  })));
  const gaussianSum = gaussian.reduce((sum, tap) => sum + tap.weight, 0);
  const pigment = [.2, -.1, -.14];
  const sample = (x: number, y: number, channel: number) =>
    rgbLinear[data[(Math.max(0, Math.min(height - 1, y)) * width + Math.max(0, Math.min(width - 1, x))) * 4 + channel]];
  const material = [0, 0, 0], finer = [0, 0, 0];
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const face = skinAtlas[i] / 255, crease = skinAtlas[i + 1] / 255, pigmentMask = skinAtlas[i + 2] / 255;
      const hotspot = skinAtlas[i + 3] / 255;
      const tint = (data[i] - .5 * (data[i + 1] + data[i + 2])) / 255;
      const hairMask = hairAtlas[i] / 255;
      const foreground = hairAtlas[i + 2] / 255;
      const shade = 1 + azimuth * .35 * ((normals[i] / 127.5 - 1) - .12 * (normals[i + 2] / 127.5 - 1)) * face;
      let gray = 0;
      for (let channel = 0; channel < 3; channel++) {
        const initial = rgbLinear[data[i + channel]];
        const fine = initial - .25 * (sample(x + 1, y, channel) + sample(x - 1, y, channel) +
          sample(x, y + 1, channel) + sample(x, y - 1, channel));
        const coarse = initial - .25 * (sample(x + 3, y, channel) + sample(x - 3, y, channel) +
          sample(x, y + 3, channel) + sample(x, y - 3, channel));
        material[channel] = initial + edits.texture / 1000 * .7 * face * fine + age.wrinkle * .9 * crease * coarse +
          edits.pigment / 1000 * tint * pigment[channel] * pigmentMask + edits.sheen / 1000 * .075 * hotspot;
        finer[channel] = fine;
        gray += material[channel] * rgbWeights[channel];
      }
      for (let channel = 0; channel < 3; channel++) {
        let color = material[channel] + hairMask * (age.gray * (gray - material[channel] + .16) -
          .085 * edits.density / 1000) + hairAtlas[i + 1] / 255 * .22 * edits.styling / 1000 * finer[channel];
        if (blurRadius > 0 && foreground < 1) {
          const amount = (1 - foreground) * blur;
          let softened = 0;
          for (const tap of gaussian) softened += tap.weight * sample(x + tap.x, y + tap.y, channel);
          softened /= gaussianSum;
          color = color * (1 - amount) + softened * amount;
        }
        color = unitInterval(color * balance[channel] * exposure * shade);
        graded.data[i + channel] = 255 * (color <= .0031308 ? color * 12.92 : 1.055 * color ** (1 / 2.4) - .055);
      }
      graded.data[i + 3] = 255;
    }
  }
}

export function createCanvasPortraitRenderer(canvas: HTMLCanvasElement, image: ImageData, mesh: MorphMesh, landmarks: readonly Point[],
  hairOutline?: readonly Point[]) {
  const source = document.createElement("canvas");
  const { width, height } = image;
  source.width = canvas.width = width;
  source.height = canvas.height = height;
  const context = canvas.getContext("2d", { alpha: false });
  const original = source.getContext("2d", { alpha: false });
  if (!context || !original) throw Error("Canvas2D is unavailable.");
  const graded = new ImageData(width, height);
  const atlases = buildAtlases(image, faceRegion(landmarks), landmarks, hairOutline);
  return {
    paint(positions: Float32Array, values: Edits, age: { wrinkle: number; gray: number }, exactSource: boolean) {
      if (exactSource) { context.putImageData(image, 0, 0); return; }
      paintCanvasMaterials(image, graded, atlases, values, age);
      original.putImageData(graded, 0, 0);
      context.clearRect(0, 0, width, height);
      context.save();
      context.translate(width / 2, height / 2);
      context.rotate(values.roll * Math.PI / 18000);
      const zoom = 2 ** (values.framing / 2000);
      context.scale(zoom, zoom);
      context.translate(-width / 2, -height / 2);
      const { triangles, source: points } = mesh;
      for (let triangle = 0; triangle < triangles.length; triangle += 3) {
        const a = 2 * triangles[triangle], b = 2 * triangles[triangle + 1], c = 2 * triangles[triangle + 2];
        const dx1 = (points[b] - points[a]) * width, dx2 = (points[c] - points[a]) * width;
        const dy1 = (points[b + 1] - points[a + 1]) * height, dy2 = (points[c + 1] - points[a + 1]) * height;
        const ix1 = (positions[b] - positions[a]) * width, ix2 = (positions[c] - positions[a]) * width;
        const iy1 = (positions[b + 1] - positions[a + 1]) * height, iy2 = (positions[c + 1] - positions[a + 1]) * height;
        const det = dx1 * dy2 - dx2 * dy1;
        if (Math.abs(det) < 1e-8) continue;
        const m00 = (ix1 * dy2 - ix2 * dy1) / det, m01 = (ix2 * dx1 - ix1 * dx2) / det;
        const m10 = (iy1 * dy2 - iy2 * dy1) / det, m11 = (iy2 * dx1 - iy1 * dx2) / det;
        context.save();
        context.beginPath();
        context.moveTo(positions[a] * width, positions[a + 1] * height);
        context.lineTo(positions[b] * width, positions[b + 1] * height);
        context.lineTo(positions[c] * width, positions[c + 1] * height);
        context.closePath();
        context.clip();
        context.transform(m00, m10, m01, m11,
          positions[a] * width - m00 * points[a] * width - m01 * points[a + 1] * height,
          positions[a + 1] * height - m10 * points[a] * width - m11 * points[a + 1] * height);
        context.drawImage(source, 0, 0);
        context.restore();
      }
      context.restore();
    },
    capture() { return context.getImageData(0, 0, width, height); },
    dispose() {
      context.clearRect(0, 0, width, height);
      source.width = 1;
      graded.data.fill(0);
      for (const atlas of atlases) atlas.fill(0);
    },
  };
}
