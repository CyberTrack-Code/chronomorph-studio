import { StrictMode, useCallback, useEffect, useEffectEvent, useRef, useState, type CSSProperties, type PointerEvent } from "react";
import { createRoot } from "react-dom/client";
import { Activity, ChevronDown, ChevronsLeftRight, Cpu, Focus, ImagePlus, ScanFace, SlidersHorizontal, Upload } from "lucide-react";
import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";
import { compileAgeTrajectory, monotoneCurve, sitarStature, FIRST_MONTH, LAST_MONTH,
  type AgeFields, type PortraitObservation } from "../lib/age-trajectory";
import { analyzePose } from "../lib/pose";
import { alignCranial, cranialProxies, irisDiagnostics, type Point } from "../lib/cranial-alignment";
import { defaultSourceMonth, editGroups, editKeys, editLabels, habitKeys, habitLabels, habitTick, minimumEdit, neutralEdits, validSourceMonth,
  type Edit, type Edits } from "../lib/workstation-controls";
import { activeExtrinsic, climatePresets, compileExtrinsic, neutralScenario, zeroExtrinsic,
  type Scenario } from "../lib/extrinsic-aging";
import { compileFaceMesh, deformFace, type MorphMesh } from "../lib/workstation-mesh";
import { createCanvasPortraitRenderer, createPortraitRenderer } from "../lib/workstation-renderer";
import { garmentCapture, paintGarment, type GarmentFrame } from "../lib/clothed-silhouette";
import { garmentExample } from "./garment-example";
import { freezeHdFrame, hdAnchor, hdGarment } from "../lib/workstation-hd";
import "./workstation.css";

type Credentials = { origin: string; bearer: string; csrf: string };
type WebView = {
  postMessage(message: string): void;
  addEventListener(name: "message", listener: (event: MessageEvent) => void): void;
  removeEventListener(name: "message", listener: (event: MessageEvent) => void): void;
};
type Painter = ReturnType<typeof createPortraitRenderer> | ReturnType<typeof createCanvasPortraitRenderer>;
type HdResult = { frame: ImageData; revision: number; label: string };
const hdLabels: Record<string, string> = {
  anchor: "Canonical comparison · no edit",
  garment: "Local parametric HD · garment illustration",
  rocm: "Generated HD illustration · local ROCm engineering checks passed",
  assets: "Local parametric HD · required local model files are missing or invalid · Frozen Tier 1",
  verification: "Local parametric HD · generated detail did not pass verification · Frozen Tier 1",
  memory: "Local parametric HD · GPU memory budget reached · Frozen Tier 1",
  runtime: "Local parametric HD · ROCm worker unavailable · Frozen Tier 1",
  watchdog: "Local parametric HD · ROCm deadline exceeded · Frozen Tier 1",
};
const phaseLabels: Record<string, string> = {
  preparing: "Preparing local HD…", denoising: "Generating local detail…",
  decoding: "Decoding local detail…", verifying: "Checking local detail…",
};
const inspectorGroups = [
  { name: "Cranial & Growth", fields: ["cheek", "definition", "jaw"] },
  { name: "Skin & Aging", fields: ["texture", "wrinkles", "pigment", "sheen", "gray", "density", "styling"] },
  { name: "Expression & Gaze", fields: ["eyes", "lips"] },
  { name: "Relighting & Studio", fields: ["light", "whiteBalance", "exposure", "blur", "roll", "framing"] },
] as const;
const garmentFields = ["stature", "waist", "hip"] as const;
const ageTicks = [12, 20, 30, 40, 50, 60, 70, 80, 85];

type RangeFillStyle = CSSProperties & Record<"--fill-start" | "--fill-end", string>;

function rangeFill(value: number, minimum: number, maximum: number, anchor = minimum): RangeFillStyle {
  const span = maximum - minimum;
  if (!Number.isFinite(span) || span <= 0) return { "--fill-start": "0%", "--fill-end": "0%" };
  const position = (tick: number) => Number.isFinite(tick) ? Math.min(1, Math.max(0, (tick - minimum) / span)) : 0;
  const end = position(value);
  const start = position(anchor);
  return { "--fill-start": Math.min(start, end) * 100 + "%", "--fill-end": Math.max(start, end) * 100 + "%" };
}

function HabitNumber({ name, value, onTick }: {
  name: string; value: number; onTick: (value: number) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  return <span className="tick-readout">
    <input type="number" aria-label={name + " in ticks"} min={-1000} max={1000} step={1}
      value={draft ?? value} onBlur={() => setDraft(null)} onChange={event => {
        const input = event.currentTarget;
        const tick = habitTick(input.valueAsNumber);
        setDraft(tick === null ? input.value : String(tick));
        if (tick !== null) onTick(tick);
      }} onKeyDown={event => { if (event.key === "Enter") event.currentTarget.blur(); }} />
    <span aria-hidden="true">{value > 0 ? "+" + value : value}</span>
  </span>;
}

function ScenarioFields({ scenario, currentHabit, onPreset, onHabit, onReset, id }: {
  scenario: Scenario; onPreset: (preset: number) => void;
  currentHabit: (habit: keyof typeof habitLabels) => number;
  onHabit: (habit: keyof typeof habitLabels, value: number, coalesce?: boolean) => void;
  onReset: () => void; id: "baseline" | "habit";
}) {
  return <div className="environment-fields">
    <label className="climate-preset">Climate preset
      <select value={scenario.preset} onChange={event => onPreset(Number(event.currentTarget.value))}>
        {climatePresets.map(([label], index) => <option key={index} value={index}>{label}</option>)}
      </select>
    </label>
    {habitKeys.map(key => <div className="adjustment" key={key}>
      <label htmlFor={id + "-" + key}>{habitLabels[key]}</label>
      <input id={id + "-" + key} className="studio-range signed" type="range" min={-1000} max={1000} step={1}
        defaultValue={scenario[key]} style={rangeFill(scenario[key], -1000, 1000, 0)}
        ref={field => { if (field && field.valueAsNumber !== currentHabit(key)) field.valueAsNumber = currentHabit(key); }}
        onChange={event => onHabit(key, event.currentTarget.valueAsNumber, id === "habit")} />
      <HabitNumber name={habitLabels[key]} value={scenario[key]} onTick={value => onHabit(key, value)} />
    </div>)}
    <button type="button" onClick={onReset}>Reset scenario</button>
  </div>;
}
const exampleStature = monotoneCurve([[120, 140], [165, 154], [195, 172], [255, 179], [540, 179], [780, 177], [1050, 173]]);
const exampleSitar = { sizeCm: 0, timingMonths: 0, logSpeed: 0 };
const exampleHair = [[382,17],[459,20],[520,38],[567,62],[600,114],[630,180],[633,248],[610,295],[588,339],
  [563,343],[541,279],[520,217],[488,189],[445,189],[403,210],[361,228],[311,242],[264,272],[218,312],
  [187,387],[175,364],[139,321],[126,264],[129,205],[152,148],[207,96],[269,60],[321,44]]
  .map(([x, y]) => ({ x: x / 768, y: y / 1024 }));
type Portrait = {
  image: ImageData;
  mesh: MorphMesh;
  positions: Float32Array;
  points: Point[];
  painter: Painter;
  hair: Point[] | undefined;
  pose: ReturnType<typeof analyzePose>;
};

function opticalMeasurements(image: ImageData, points: readonly Point[]): AgeFields {
  const { width, height, data } = image;
  const length = (a: number, b: number) => Math.hypot((points[a].x - points[b].x) * width, (points[a].y - points[b].y) * height);
  const jaw = Math.min(.65, length(172, 397) / (5 * length(133, 362)));
  const pixel = (x: number, y: number) => {
    const i = 4 * (y * width + x);
    return (data[i] * .2126 + data[i + 1] * .7152 + data[i + 2] * .0722) / 255;
  };
  const brow = points[10], eyes = points[6];
  const patchWidth = Math.max(3, Math.round(length(133, 362) * .24));
  const cx = Math.max(patchWidth + 2, Math.min(width - patchWidth - 2, Math.round(eyes.x * width)));
  const skinY = Math.max(2, Math.min(height - 3, Math.round((brow.y + eyes.y) * height / 2)));
  const hairY = Math.max(2, Math.min(height - 3, Math.round(brow.y * height - patchWidth / 2)));
  let wrinkle = 0, gray = 0, count = 0;
  for (let dx = -patchWidth; dx <= patchWidth; dx++) {
    for (let dy = -1; dy <= 1; dy++) {
      const x = cx + dx;
      wrinkle += Math.abs(pixel(x, skinY + dy - 1) - pixel(x, skinY + dy + 1));
      const i = 4 * ((hairY + dy) * width + x);
      const chroma = Math.max(data[i], data[i + 1], data[i + 2]) - Math.min(data[i], data[i + 1], data[i + 2]);
      gray += chroma <= 12 && pixel(x, hairY + dy) > .25 && pixel(x, hairY + dy) < .8 ? 1 : 0;
      count++;
    }
  }
  return { jaw, wrinkle: wrinkle / count, gray: gray / count };
}

function yearLabel(month: number) {
  const remainder = month % 12;
  return Math.floor(month / 12) + "y" + (remainder === 0 ? "" : " " + remainder + "m");
}

function authorized(credentials: Credentials, path: string, init: RequestInit = {}) {
  const headers = new Headers(init.headers);
  headers.set("Authorization", "Bearer " + credentials.bearer);
  headers.set("X-Studio-CSRF", credentials.csrf);
  return fetch(path, { ...init, method: "POST", headers, cache: "no-store", credentials: "omit", redirect: "error" });
}

function readFrame(buffer: ArrayBuffer) {
  const bytes = new Uint8Array(buffer);
  try {
    if (bytes.length < 8) throw Error("The canonical image header was incomplete.");
    const view = new DataView(buffer);
    const width = view.getUint32(0), height = view.getUint32(4);
    if (Math.min(width, height) < 128 || Math.max(width, height) > 1280 ||
        width * height * 3 + 8 !== buffer.byteLength) throw Error("The canonical image had invalid dimensions.");
    const rgba = new Uint8ClampedArray(width * height * 4);
    for (let i = 8, j = 0; i < bytes.length; i += 3, j += 4) {
      rgba[j] = bytes[i];
      rgba[j + 1] = bytes[i + 1];
      rgba[j + 2] = bytes[i + 2];
      rgba[j + 3] = 255;
    }
    return new ImageData(rgba, width, height);
  } finally {
    bytes.fill(0);
  }
}

function wipePortrait(portrait: Portrait | undefined) {
  if (!portrait) return;
  portrait.painter.dispose();
  portrait.image.data.fill(0);
  portrait.mesh.source.fill(0);
  portrait.mesh.triangles.fill(0);
  for (const basis of portrait.mesh.bases) basis.fill(0);
  portrait.positions.fill(0);
  for (const point of portrait.points) { point.x = 0; point.y = 0; }
}

async function importFrame(proof: Credentials, blob: Blob, signal: AbortSignal) {
  const reply = await authorized(proof, "/intake", { body: blob, headers: { "Content-Type": blob.type }, signal });
  if (!reply.ok) throw Error((await reply.json()).error ?? "Image import was rejected.");
  return readFrame(await reply.arrayBuffer());
}

function App() {
  const workstation = useRef<HTMLElement>(null);
  const scrubPointer = useRef<number | null>(null);
  const credentials = useRef<Credentials | undefined>(undefined);
  const generation = useRef(0);
  const importTask = useRef<AbortController | undefined>(undefined);
  const detector = useRef<Promise<FaceLandmarker> | undefined>(undefined);
  const portrait = useRef<Portrait | undefined>(undefined);
  const body = useRef<{ frame: GarmentFrame; output: ImageData; example: boolean } | undefined>(undefined);
  const draft = useRef<{ frame: ImageData; outline: Point[]; waist?: number } | undefined>(undefined);
  const source = useRef<HTMLCanvasElement>(null);
  const gpu = useRef<HTMLCanvasElement>(null);
  const cpu = useRef<HTMLCanvasElement>(null);
  const garment = useRef<HTMLCanvasElement>(null);
  const marks = useRef<HTMLCanvasElement>(null);
  const loupeBefore = useRef<HTMLCanvasElement>(null);
  const loupeAfter = useRef<HTMLCanvasElement>(null);
  const hdCanvas = useRef<HTMLCanvasElement>(null);
  const hdTask = useRef<AbortController | undefined>(undefined);
  const hdOutput = useRef<HdResult | undefined>(undefined);
  const revision = useRef(0);
  const raf = useRef<number>(0);
  const paintedFrames = useRef(0);
  const portraitUpload = useRef<HTMLInputElement>(null);
  const latestEdits = useRef<Edits>(neutralEdits);
  const latestScenario = useRef<Scenario>(neutralScenario);
  const publishedScenario = useRef<Scenario>(neutralScenario);
  const publishedTargetMonth = useRef(defaultSourceMonth);
  const publishedEdits = useRef<Edits>(neutralEdits);
  const frameState = useRef({ targetMonth: defaultSourceMonth, referenceMonth: defaultSourceMonth, view: "portrait",
    inspect: "edit", x: 50, y: 50, renderer: "empty", useStature: false });
  const path = useRef<ReturnType<typeof compileAgeTrajectory> | undefined>(undefined);
  const [ready, setReady] = useState(false);
  const [hasPortrait, setHasPortrait] = useState(false);
  const [portraitPose, setPortraitPose] = useState<Portrait["pose"] | undefined>(undefined);
  const [garmentKind, setGarmentKind] = useState<"example" | "capture" | undefined>(undefined);
  const [hairAvailable, setHairAvailable] = useState(false);
  const [consent, setConsent] = useState(false);
  const [baselineConfirmed, setBaselineConfirmed] = useState(false);
  const [baselineAge, setBaselineAge] = useState(String(defaultSourceMonth));
  const heading = useRef<HTMLHeadingElement>(null);
  const [view, setView] = useState<"portrait" | "garment">("portrait");
  const [mode, setMode] = useState<"empty" | "webgl2" | "canvas2d">("empty");
  const [inspection, setInspection] = useState<"edit" | "wipe" | "landmarks" | "loupe" | "validity">("edit");
  const [wipe, setWipe] = useState(50);
  const [loupe, setLoupe] = useState({ x: 50, y: 50 });
  const [targetMonth, setTargetMonth] = useState(defaultSourceMonth);
  const [referenceMonth, setReferenceMonth] = useState(defaultSourceMonth);
  const [edits, setEdits] = useState<Edits>(neutralEdits);
  const [scenario, setScenario] = useState<Scenario>(neutralScenario);
  const [status, setStatus] = useState("");
  const [annotation, setAnnotation] = useState<"outline" | "waist" | "hip" | null>(null);
  const [history, setHistory] = useState<PortraitObservation[]>([]);
  const ownedHistory = useRef<PortraitObservation[]>([]);
  const [historyMonth, setHistoryMonth] = useState(360);
  const [historyRadius, setHistoryRadius] = useState(0);
  const [historyScale, setHistoryScale] = useState(1);
  const [historyQuality, setHistoryQuality] = useState(1);
  const [breakMonth, setBreakMonth] = useState<number | null>(null);
  const [ageMode, setAgeMode] = useState("");
  const [useStature, setUseStature] = useState(false);
  const [hdStatus, setHdStatus] = useState("");
  const [shownHd, setShownHd] = useState<{
    revision: number; label: string; scene: string; observations: PortraitObservation[];
  } | undefined>(undefined);
  const [generating, setGenerating] = useState(false);
  const [tier, setTier] = useState<"live" | "hd">("live");
  const [paintRate, setPaintRate] = useState<number | null>(null);
  const [peakVram, setPeakVram] = useState<number | null>(null);
  const stage = !baselineConfirmed ? 1 : hasPortrait || garmentKind || annotation ? 3 : 2;
  const previousStage = useRef(stage);
  useEffect(() => {
    if (stage === previousStage.current) return;
    previousStage.current = stage;
    heading.current?.focus({ preventScroll: true });
  }, [stage]);
  function keyForEdits(values: Edits, environment: Scenario,
    state: { view: string; referenceMonth: number; targetMonth: number; useStature: boolean } =
      { view, referenceMonth, targetMonth, useStature }) {
    const traits = state.view === "portrait" ? [environment.preset, environment.uv, environment.routine] : [];
    return [state.view, state.referenceMonth, state.targetMonth, breakMonth, state.useStature,
      ...editKeys.map(key => values[key]), ...traits].join("/");
  }
  const sceneKey = keyForEdits(edits, scenario);

  const publishEdits = useCallback((values: Edits) => {
    if (publishedEdits.current === values) return;
    publishedEdits.current = values;
    setEdits(values);
  }, []);

  const publishScenario = useCallback((value: Scenario) => {
    if (publishedScenario.current === value) return;
    publishedScenario.current = value;
    setScenario(value);
  }, []);

  const paint = useCallback(() => {
    raf.current = 0;
    const instrument = (window as Window & { studioFrameProbe?: boolean }).studioFrameProbe;
    const started = instrument ? performance.now() : 0;
    const state = frameState.current;
    const values = latestEdits.current;
    const environment = latestScenario.current;
    publishEdits(values);
    publishScenario(environment);
    if (publishedTargetMonth.current !== state.targetMonth) {
      publishedTargetMonth.current = state.targetMonth;
      setTargetMonth(state.targetMonth);
    }
    if (state.view === "garment") {
      const scene = body.current;
      if (scene && garment.current) {
        const base = values.stature / 1000;
        const delta = scene.example && state.useStature
          ? (sitarStature(exampleStature, state.targetMonth, exampleSitar).heightCm -
            sitarStature(exampleStature, state.referenceMonth, exampleSitar).heightCm) / 90 : 0;
        const stature = base + (1 - Math.abs(base)) * delta;
        paintGarment(scene.frame, scene.output, stature, values.waist / 1000, values.hip / 1000);
        garment.current.getContext("2d")?.putImageData(scene.output, 0, 0);
        paintedFrames.current++;
      }
      return;
    }
    const scene = portrait.current;
    if (!scene) return;
    const trajectory = path.current ?? compileAgeTrajectory({ referenceMonth: state.referenceMonth });
    const { fields, exactSource } = trajectory.evaluate(state.targetMonth, {
      jaw: values.jaw, wrinkle: values.wrinkles, gray: values.gray,
    });
    const q = compileExtrinsic(state.referenceMonth, state.targetMonth, environment);
    const intact = !activeExtrinsic(q) && exactSource && editKeys.every(key => key in editGroups.body || values[key] === 0);
    if (intact) scene.positions.set(scene.mesh.source);
    else deformFace(scene.mesh, values, fields.jaw.value, scene.positions);
    scene.painter.paint(scene.positions, values, { wrinkle: fields.wrinkle.value, gray: fields.gray.value }, intact, q ?? zeroExtrinsic);
    paintedFrames.current++;
    if ((window as Window & { studioSyncProbe?: boolean }).studioSyncProbe && "syncFrame" in scene.painter) {
      scene.painter.syncFrame();
    }
    if (instrument && intact && "verifyAnchor" in scene.painter) {
      window.dispatchEvent(new CustomEvent("studio-anchor-probed", { detail: scene.painter.verifyAnchor() }));
    }
    if (state.inspect === "loupe") {
      const viewport = state.renderer === "webgl2" ? gpu.current : cpu.current;
      const side = Math.min(scene.image.width, scene.image.height) / 4;
      const x = (scene.image.width - side) * state.x / 100, y = (scene.image.height - side) * state.y / 100;
      const copies = [[source.current, loupeBefore.current], [viewport, loupeAfter.current]];
      for (const [from, into] of copies) {
        if (from && into) into.getContext("2d")?.drawImage(from, x, y, side, side, 0, 0, into.width, into.height);
      }
    }
    if (instrument) performance.measure("studio-frame-work", { start: started, end: performance.now() });
  }, [publishEdits, publishScenario]);

  const schedulePaint = useCallback(() => {
    if (!raf.current) raf.current = requestAnimationFrame(paint);
  }, [paint]);

  function replaceScenario(value: Scenario) {
    latestScenario.current = value;
    publishScenario(value);
    schedulePaint();
  }

  useEffect(() => {
    function endScrub(event: Event) {
      if (event instanceof PointerEvent && event.pointerId !== scrubPointer.current) return;
      scrubPointer.current = null;
      workstation.current?.removeAttribute("data-scrubbing");
    }
    window.addEventListener("pointerup", endScrub, true);
    window.addEventListener("pointercancel", endScrub, true);
    window.addEventListener("blur", endScrub);
    return () => {
      window.removeEventListener("pointerup", endScrub, true);
      window.removeEventListener("pointercancel", endScrub, true);
      window.removeEventListener("blur", endScrub);
    };
  }, []);

  const replaceEdits = useCallback((values: Edits) => {
    latestEdits.current = values;
    publishEdits(values);
    schedulePaint();
  }, [publishEdits, schedulePaint]);

  useEffect(() => {
    if (!hasPortrait && !garmentKind) return;
    let last = performance.now();
    const timer = setInterval(() => {
      const now = performance.now(), count = paintedFrames.current;
      setPaintRate(count > 1 ? Math.round(count * 1000 / (now - last)) : null);
      paintedFrames.current = 0;
      last = now;
    }, 1000);
    return () => clearInterval(timer);
  }, [hasPortrait, garmentKind]);

  useEffect(() => {
    frameState.current = { targetMonth: frameState.current.targetMonth, referenceMonth, view, inspect: inspection,
      x: loupe.x, y: loupe.y, renderer: mode, useStature };
    schedulePaint();
  }, [referenceMonth, view, inspection, loupe, mode, useStature, schedulePaint]);

  useEffect(() => {
    const initial = portrait.current;
    const source = initial ? {
      interval: { earliest: referenceMonth, latest: referenceMonth },
      scale: { id: "matched", ratio: 1 },
      quality: 1,
      measurements: opticalMeasurements(initial.image, initial.points),
    } : undefined;
    path.current = compileAgeTrajectory({
      source, history, referenceMonth,
      breaks: breakMonth === null ? [] : [{ earliest: breakMonth, latest: breakMonth }],
    });
    setAgeMode(path.current.mode);
    schedulePaint();
  }, [hasPortrait, history, referenceMonth, breakMonth, schedulePaint]);

  function discardHd() {
    hdTask.current?.abort();
    hdTask.current = undefined;
    hdOutput.current?.frame.data.fill(0);
    hdOutput.current = undefined;
    if (hdCanvas.current) { hdCanvas.current.width = 1; hdCanvas.current.height = 1; }
  }

  function replaceHdSource() {
    revision.current++;
    discardHd();
    setGenerating(false);
    setHdStatus("");
    setShownHd(undefined);
    setPeakVram(null);
  }

  async function generateHd() {
    const proof = credentials.current;
    const state = frameState.current;
    const values = latestEdits.current;
    const scene = state.view === "portrait" ? portrait.current : body.current;
    if (!proof || !scene || hdTask.current) return;
    const environment = "painter" in scene ? latestScenario.current : neutralScenario;
    const frozenSceneKey = keyForEdits(values, environment, state);
    const snapshot = ++revision.current;
    const active = new AbortController();
    hdTask.current = active;
    setGenerating(true);
    setHdStatus(phaseLabels.preparing);
    let packet: Uint8Array<ArrayBuffer> | undefined;
    let readback: ImageData | undefined;
    let poll: ReturnType<typeof setInterval> | undefined;
    try {
      cancelAnimationFrame(raf.current);
      paint();
      const original = "painter" in scene ? scene.image : scene.frame.image;
      const target = "painter" in scene ? (readback = scene.painter.capture()) : scene.output;
      const equal = original.data.every((value, i) => value === target.data[i]);
      const flags = equal ? hdAnchor : "painter" in scene ? 0 : hdGarment;
      packet = freezeHdFrame(original, target, state.referenceMonth, state.targetMonth, snapshot, flags, values, environment);
      readback?.data.fill(0);
      const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", packet));
      const digest = Array.from(hash, byte => byte.toString(16).padStart(2, "0")).join("");
      hash.fill(0);
      active.signal.throwIfAborted();
      const reply = authorized(proof, "/hd", {
        body: packet, signal: active.signal, headers: {
          "Content-Type": "application/octet-stream", "X-HD-Digest": digest,
        },
      });
      poll = setInterval(() => {
        void authorized(proof, "/hd/status", { signal: active.signal }).then(async status => {
          if (!status.ok) return;
          const label = phaseLabels[(await status.json()).phase];
          if (label && hdTask.current === active && !active.signal.aborted) setHdStatus(label);
        }).catch(() => {});
      }, 650);
      const response = await reply;
      if (!response.ok) throw Error("The saved HD revision could not be completed.");
      const label = hdLabels[response.headers.get("X-HD-Result") ?? ""];
      const frame = readFrame(await response.arrayBuffer());
      if (active.signal.aborted || hdTask.current !== active ||
          !label || response.headers.get("X-HD-Revision") !== String(snapshot) ||
          response.headers.get("X-HD-Digest") !== digest ||
          scene !== ("painter" in scene ? portrait.current : body.current)) {
        frame.data.fill(0);
        return;
      }
      hdOutput.current?.frame.data.fill(0);
      hdOutput.current = { frame, revision: snapshot, label };
      if (hdCanvas.current) usingFrame(hdCanvas.current, frame);
      const peak = Number(response.headers.get("X-HD-Peak-MiB"));
      setPeakVram(Number.isInteger(peak) && peak > 0 ? peak : null);
      setShownHd({ revision: snapshot, label, scene: frozenSceneKey, observations: history });
      setHdStatus("");
    } catch (error) {
      if (!active.signal.aborted) setHdStatus(error instanceof Error ? error.message : "HD generation failed.");
    } finally {
      if (poll) clearInterval(poll);
      packet?.fill(0);
      readback?.data.fill(0);
      if (hdTask.current === active) {
        hdTask.current = undefined;
        setGenerating(false);
      }
    }
  }

  async function cancelHd() {
    const proof = credentials.current;
    const active = hdTask.current;
    if (!proof || !active) return;
    const epoch = generation.current;
    hdTask.current = undefined;
    active.abort();
    try { await authorized(proof, "/hd/cancel"); }
    catch { /* The aborted generation already fences publication. */ }
    if (!hdTask.current) setGenerating(false);
    if (credentials.current === proof && epoch === generation.current && !hdTask.current) {
      setHdStatus("HD generation cancelled.");
    }
  }

  function wipeLocal() {
    latestScenario.current = neutralScenario;
    publishScenario(neutralScenario);
    scrubPointer.current = null;
    workstation.current?.removeAttribute("data-scrubbing");
    generation.current++;
    importTask.current?.abort();
    importTask.current = undefined;
    const oldHd = hdOutput.current;
    discardHd();
    cancelAnimationFrame(raf.current);
    raf.current = 0;
    const oldPortrait = portrait.current;
    wipePortrait(oldPortrait);
    portrait.current = undefined;
    path.current = undefined;
    for (const canvas of [source.current, gpu.current, cpu.current, garment.current, marks.current, loupeBefore.current, loupeAfter.current]) {
      if (canvas) { canvas.width = 1; canvas.height = 1; }
    }
    const oldBody = body.current;
    oldBody?.frame.image.data.fill(0);
    oldBody?.frame.cleanPlate.data.fill(0);
    oldBody?.output.data.fill(0);
    oldBody?.frame.triangles.fill(0);
    body.current = undefined;
    draft.current?.frame.data.fill(0);
    if (draft.current) for (const point of draft.current.outline) { point.x = 0; point.y = 0; }
    draft.current = undefined;
    const oldDetector = detector.current;
    detector.current = undefined;
    void oldDetector?.then(value => value.close()).catch(() => {});
    clearHistory();
    if ((window as Window & { studioFrameProbe?: boolean }).studioFrameProbe) {
      const zeroed = (data: ArrayLike<number> & { every(test: (value: number) => boolean): boolean }) =>
        data.every(value => value === 0);
      window.dispatchEvent(new CustomEvent("studio-owned-frames-cleared", { detail: {
        hd: !oldHd || zeroed(oldHd.frame.data),
        portrait: !oldPortrait || zeroed(oldPortrait.image.data) && zeroed(oldPortrait.mesh.source) &&
          zeroed(oldPortrait.mesh.triangles) && zeroed(oldPortrait.positions) && oldPortrait.mesh.bases.every(zeroed),
        garment: !oldBody || zeroed(oldBody.frame.image.data) && zeroed(oldBody.frame.cleanPlate.data) &&
          zeroed(oldBody.frame.triangles) && zeroed(oldBody.output.data),
      } }));
    }
  }

  function clearHistory() {
    for (const visit of ownedHistory.current) {
      visit.measurements.jaw = 0;
      visit.measurements.gray = 0;
      visit.measurements.wrinkle = 0;
    }
    ownedHistory.current = [];
  }

  const clearOnPageHide = useEffectEvent(() => {
    const proof = credentials.current;
    if (proof) void authorized(proof, "/session/clear", { keepalive: true }).catch(() => {});
    wipeLocal();
    credentials.current = undefined;
  });

  useEffect(() => {
    const webview = (window as typeof window & { chrome?: { webview?: WebView } }).chrome?.webview;
    if (!webview) return;
    const receive = (event: MessageEvent) => {
      const value = event.data as Partial<Credentials> | null;
      if (credentials.current || !value || value.origin !== location.origin ||
          !/^http:\/\/127\.0\.0\.1:[1-9][0-9]{0,4}$/.test(value.origin) ||
          ![value.bearer, value.csrf].every(item => typeof item === "string" && /^[A-Za-z0-9_-]{43}$/.test(item))) return;
      credentials.current = value as Credentials;
      setReady(true);
      setStatus("");
    };
    const leaving = () => clearOnPageHide();
    webview.addEventListener("message", receive);
    window.addEventListener("pagehide", leaving);
    webview.postMessage("bootstrap-ready");
    return () => {
      webview.removeEventListener("message", receive);
      window.removeEventListener("pagehide", leaving);
    };
  }, []);

  useEffect(() => {
    const canvas = gpu.current;
    if (!canvas) return;
    function recover(event: Event) {
      event.preventDefault();
      const current = portrait.current;
      if (!current || !cpu.current) return;
      current.painter.dispose();
      current.painter = createCanvasPortraitRenderer(cpu.current, current.image, current.mesh, current.points, current.hair);
      setMode("canvas2d");
      setStatus("Graphics context lost · Canvas2D fallback active");
    }
    canvas.addEventListener("webglcontextlost", recover);
    return () => canvas.removeEventListener("webglcontextlost", recover);
  }, []);

  async function openPortrait(file?: File) {
    const proof = credentials.current;
    if (!proof || !baselineConfirmed || (file && !consent)) return;
    const current = ++generation.current;
    importTask.current?.abort();
    const active = new AbortController();
    importTask.current = active;
    setStatus("Preparing portrait…");
    let frame: ImageData | undefined;
    try {
      let blob: Blob;
      if (file) blob = file;
      else {
        const response = await fetch("/portrait.webp", { signal: active.signal, cache: "no-store" });
        if (!response.ok) throw Error("The portrait example is unavailable.");
        blob = await response.blob();
      }
      frame = await importFrame(proof, blob, active.signal);
      if (current !== generation.current) return;
      if (!detector.current) {
        const loading = FilesetResolver.forVisionTasks("/vision").then(files => FaceLandmarker.createFromOptions(files, {
          baseOptions: { modelAssetPath: "/vision/face_landmarker.task", delegate: "CPU" },
          numFaces: 2, runningMode: "IMAGE", outputFacialTransformationMatrixes: true,
        }));
        detector.current = loading;
        void loading.catch(() => { if (detector.current === loading) detector.current = undefined; });
      }
      const faceDetector = await detector.current;
      if (current !== generation.current) return;
      const staging = document.createElement("canvas");
      staging.width = frame.width;
      staging.height = frame.height;
      usingFrame(staging, frame);
      let result: ReturnType<FaceLandmarker["detect"]>;
      try { result = faceDetector.detect(staging); }
      finally { staging.width = 1; staging.height = 1; }
      if (result.faceLandmarks.length !== 1 || result.faceLandmarks[0].length !== 478) {
        throw Error("Use a frontal portrait with exactly one visible face.");
      }
      const matrix = result.facialTransformationMatrixes[0];
      const points = result.faceLandmarks[0].map(({ x, y }) => ({ x, y }));
      const pose = analyzePose(matrix.data, points, frame.width, frame.height);
      if (pose.warnings.length) throw Error(pose.warnings.join(". ") + ".");
      const mesh = compileFaceMesh(points, frame.width, frame.height);
      replaceHdSource();
      wipePortrait(portrait.current);
      portrait.current = undefined;
      let painter: Painter;
      let rendering: "webgl2" | "canvas2d";
      const hair = file ? undefined : exampleHair;
      try {
        painter = createPortraitRenderer(gpu.current!, frame, mesh, points, hair);
        rendering = "webgl2";
      } catch {
        painter = createCanvasPortraitRenderer(cpu.current!, frame, mesh, points, hair);
        rendering = "canvas2d";
      }
      usingFrame(source.current!, frame);
      const overlay = marks.current!;
      overlay.width = frame.width;
      overlay.height = frame.height;
      const plot = overlay.getContext("2d")!;
      for (const [i, point] of points.entries()) {
        const proxy = cranialProxies.some(index => index === i);
        const iris = irisDiagnostics.some(index => index === i);
        plot.fillStyle = proxy ? "#61ffe4" : iris ? "#f5b9ff" : "#f5c079";
        plot.beginPath();
        plot.arc(point.x * frame.width, point.y * frame.height, proxy ? 4 : iris ? 3 : 1.25, 0, Math.PI * 2);
        plot.fill();
      }
      portrait.current = { image: frame, mesh, positions: new Float32Array(mesh.source.length), points, painter, hair, pose };
      frame = undefined;
      setHasPortrait(true);
      setPortraitPose(pose);
      setHairAvailable(!!hair);
      if (!hair) replaceEdits({ ...latestEdits.current, styling: 0, gray: 0, density: 0 });
      clearHistory();
      setHistory([]);
      setView("portrait");
      setMode(rendering);
      setStatus(rendering === "webgl2" ? "Portrait ready · WebGL2" : "Portrait ready · Canvas2D fallback");
      if (!raf.current) raf.current = requestAnimationFrame(paint);
    } catch (error) {
      if (current === generation.current) setStatus(error instanceof Error ? error.message : "Portrait preparation failed.");
    } finally {
      frame?.data.fill(0);
      if (importTask.current === active) importTask.current = undefined;
    }
  }

  function usingFrame(canvas: HTMLCanvasElement, frame: ImageData) {
    canvas.width = frame.width;
    canvas.height = frame.height;
    canvas.getContext("2d", { alpha: false })!.putImageData(frame, 0, 0);
  }

  async function openHistory(file: File) {
    const proof = credentials.current;
    const anchor = portrait.current;
    if (!proof || !anchor || !consent || history.length >= 3) return;
    if (!Number.isInteger(historyMonth) || !Number.isInteger(historyRadius) || historyRadius < 0 || historyRadius > 24 ||
        historyMonth - historyRadius < FIRST_MONTH || historyMonth + historyRadius > LAST_MONTH ||
        !Number.isFinite(historyScale) || historyScale < .75 || historyScale > 1.25 ||
        !Number.isFinite(historyQuality) || historyQuality < 0 || historyQuality > 1) {
      setStatus("Enter valid portrait date, matched optical scale, and capture quality.");
      return;
    }
    const current = ++generation.current;
    importTask.current?.abort();
    const active = new AbortController();
    importTask.current = active;
    let image: ImageData | undefined;
    try {
      image = await importFrame(proof, file, active.signal);
      const face = await detector.current;
      if (!face || generation.current !== current) return;
      const temporary = document.createElement("canvas");
      usingFrame(temporary, image);
      let detected: ReturnType<FaceLandmarker["detect"]>;
      try { detected = face.detect(temporary); }
      finally { temporary.width = 1; temporary.height = 1; }
      if (detected.faceLandmarks.length !== 1) throw Error("Use a comparable frontal portrait with one visible face.");
      const points = detected.faceLandmarks[0];
      const toPixels = (mesh: readonly Point[], frame: ImageData) => mesh.map(({ x, y }) => ({ x: x * frame.width, y: y * frame.height }));
      const fitted = alignCranial(toPixels(anchor.points, anchor.image), toPixels(points, image));
      const measured = opticalMeasurements(image, points);
      const quality = fitted.passes ? historyQuality : 0;
      const observation = {
        interval: { earliest: historyMonth - historyRadius, latest: historyMonth + historyRadius },
        scale: { id: "matched", ratio: historyScale },
        quality, measurements: measured,
      };
      ownedHistory.current = [...ownedHistory.current, observation];
      setHistory(ownedHistory.current);
      setStatus(quality > 0 ? "Dated optical observation added." : "Dated observation has insufficient geometry for conditioning.");
    } catch (error) {
      if (generation.current === current) setStatus(error instanceof Error ? error.message : "The dated observation could not be added.");
    } finally {
      image?.data.fill(0);
      if (importTask.current === active) importTask.current = undefined;
    }
  }

  function openGarment() {
    if (!baselineConfirmed) return;
    draft.current?.frame.data.fill(0);
    draft.current = undefined;
    setAnnotation(null);
    if (!body.current?.example) {
      replaceHdSource();
      body.current?.frame.image.data.fill(0);
      body.current?.frame.cleanPlate.data.fill(0);
      body.current?.frame.triangles.fill(0);
      body.current?.output.data.fill(0);
      const frame = garmentExample();
      body.current = { frame, output: new ImageData(frame.image.width, frame.image.height), example: true };
      setGarmentKind("example");
      usingFrame(garment.current!, frame.image);
    }
    setView("garment");
    setStatus("Independent synthetic garment example · visual units");
    if (!raf.current) raf.current = requestAnimationFrame(paint);
  }

  async function openGarmentCapture(file: File) {
    const proof = credentials.current;
    if (!proof || !baselineConfirmed || !consent) return;
    const current = ++generation.current;
    importTask.current?.abort();
    const active = new AbortController();
    importTask.current = active;
    setStatus("Preparing clothed capture…");
    try {
      const image = await importFrame(proof, file, active.signal);
      if (generation.current !== current) { image.data.fill(0); return; }
      body.current?.frame.image.data.fill(0);
      body.current?.frame.cleanPlate.data.fill(0);
      body.current?.output.data.fill(0);
      body.current?.frame.triangles.fill(0);
      body.current = undefined;
      setGarmentKind(undefined);
      replaceHdSource();
      draft.current?.frame.data.fill(0);
      draft.current = { frame: image, outline: [] };
      usingFrame(garment.current!, image);
      setView("garment");
      setAnnotation("outline");
      setStatus("Click along the visible outline of the clothed figure, including the gap between the feet.");
    } catch (error) {
      if (current === generation.current) setStatus(error instanceof Error ? error.message : "Capture failed.");
    } finally {
      if (importTask.current === active) importTask.current = undefined;
    }
  }

  function annotate(event: PointerEvent<HTMLCanvasElement>) {
    const pending = draft.current;
    if (!pending || !annotation) return;
    const canvas = event.currentTarget;
    const rect = canvas.getBoundingClientRect();
    const scale = Math.min(rect.width / canvas.width, rect.height / canvas.height);
    const x = (event.clientX - rect.left - (rect.width - scale * canvas.width) / 2) / scale;
    const y = (event.clientY - rect.top - (rect.height - scale * canvas.height) / 2) / scale;
    if (x < 2 || y < 2 || x > canvas.width - 2 || y > canvas.height - 2) return;
    if (annotation === "outline") {
      if (pending.outline.length >= 180) return;
      pending.outline.push({ x, y });
      const context = canvas.getContext("2d")!;
      context.strokeStyle = "#aafee0";
      context.fillStyle = "#aafee0";
      const last = pending.outline.at(-2);
      if (last) {
        context.beginPath();
        context.moveTo(last.x, last.y);
        context.lineTo(x, y);
        context.stroke();
      }
      context.fillRect(x - 2, y - 2, 4, 4);
      return;
    }
    if (annotation === "waist") {
      pending.waist = y;
      setAnnotation("hip");
      setStatus("Click the hip level.");
      return;
    }
    try {
      const frame = garmentCapture(pending.frame, pending.outline, pending.waist!, y);
      body.current = { frame, output: new ImageData(frame.image.width, frame.image.height), example: false };
      setGarmentKind("capture");
      draft.current = undefined;
      setAnnotation(null);
      setStatus("Clothed capture ready · visual units");
      if (!raf.current) raf.current = requestAnimationFrame(paint);
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "The outline could not be used.");
    }
  }

  function clear() {
    wipeLocal();
    setGenerating(false);
    setHdStatus("");
    setShownHd(undefined);
    setPeakVram(null);
    setPaintRate(null);
    setTier("live");
    setHasPortrait(false);
    setPortraitPose(undefined);
    setGarmentKind(undefined);
    setHairAvailable(false);
    setView("portrait");
    setMode("empty");
    setAnnotation(null);
    setConsent(false);
    setBaselineConfirmed(false);
    setBaselineAge(String(defaultSourceMonth));
    replaceEdits(neutralEdits);
    setHistory([]);
    setBreakMonth(null);
    setHistoryMonth(360);
    setHistoryRadius(0);
    setHistoryScale(1);
    setHistoryQuality(1);
    setUseStature(false);
    setReferenceMonth(defaultSourceMonth);
    age("target", defaultSourceMonth);
    setWipe(50);
    setLoupe({ x: 50, y: 50 });
    setInspection("edit");
    setStatus("Session cleared.");
    const proof = credentials.current;
    if (proof) void authorized(proof, "/session/clear").catch(() => {});
  }

  function edit(key: Edit, value: number, coalesce = false) {
    if (!Number.isInteger(value) || value < minimumEdit(key) || value > 1000 || latestEdits.current[key] === value) return;
    const next = { ...latestEdits.current, [key]: value };
    if (!coalesce) { replaceEdits(next); return; }
    // Keep the native thumb responsive and publish the most recent ticks on
    // the same animation frame that renders their pixels.
    latestEdits.current = next;
    schedulePaint();
  }

  function changeHabit(key: keyof typeof habitLabels, value: number, coalesce = false) {
    const tick = habitTick(value);
    if (tick === null || latestScenario.current[key] === tick) return;
    const next = { ...latestScenario.current, [key]: tick };
    if (!coalesce) { replaceScenario(next); return; }
    latestScenario.current = next;
    schedulePaint();
  }

  function confirmBaseline(useExample: boolean) {
    const month = useExample ? defaultSourceMonth : Number(baselineAge);
    if (!ready || (!useExample && !consent) || !validSourceMonth(month)) return;
    if (useExample) {
      setBaselineAge(String(month));
      replaceScenario(neutralScenario);
    }
    setReferenceMonth(month);
    age("target", month);
    setBaselineConfirmed(true);
    setStatus("");
  }

  function age(k: "reference" | "target", month: number) {
    if (!validSourceMonth(month)) return;
    if (k === "reference") setReferenceMonth(month);
    else {
      frameState.current.targetMonth = month;
      schedulePaint();
    }
  }

  function renderControls(fields: readonly Edit[]) {
    return fields.filter(key => hairAvailable || !["gray", "density", "styling"].includes(key)).map(key => {
      const name = editLabels[key], value = edits[key], minimum = minimumEdit(key);
      return <div className="adjustment" key={key}>
        <label htmlFor={"tick-" + key}>{name}</label>
        <input id={"tick-" + key} className={"studio-range" + (minimum < 0 ? " signed" : "")} type="range"
          min={minimum} max={1000} step={1} defaultValue={value} style={rangeFill(value, minimum, 1000, 0)}
          ref={field => { if (field && field.valueAsNumber !== latestEdits.current[key]) field.valueAsNumber = latestEdits.current[key]; }}
          onChange={event => edit(key, event.currentTarget.valueAsNumber, true)} onDoubleClick={() => edit(key, 0)} />
        <span className="tick-readout">
          <input aria-label={name + " in ticks"} type="number" min={minimum} max={1000}
            value={value} onChange={event => edit(key, +event.target.value)} />
          <span aria-hidden="true">{value > 0 ? "+" + value : value}</span>
        </span>
      </div>;
    });
  }

  const scenarioFields = {
    scenario,
    currentHabit: (habit: keyof typeof habitLabels) => latestScenario.current[habit],
    onPreset: (preset: number) => replaceScenario({ ...latestScenario.current, preset }),
    onHabit: changeHabit,
    onReset: () => replaceScenario(neutralScenario),
  };
  const consentLabel = <label className="consent"><input type="checkbox" checked={consent} onChange={event => {
    if (stage === 1 || event.target.checked) setConsent(event.target.checked);
    else clear();
  }} />
    I am an adult and explicitly consent to using my own portrait for this non-intimate illustration.</label>;

  return <main className="workstation" ref={workstation} onPointerDownCapture={event => {
    if (!event.isPrimary || event.button !== 0 || !(event.target instanceof HTMLInputElement) ||
        event.target.type !== "range") return;
    scrubPointer.current = event.pointerId;
    event.currentTarget.setAttribute("data-scrubbing", "");
  }}>
    <header className="topbar">
      <div className="brand"><span className="emblem"><ScanFace size={23} aria-hidden="true" /></span>
        <h1>ChronoMorph <span>Studio</span></h1></div>
      <div className="tier-switch" data-tier={tier} role="group" aria-label="Rendering mode">
        <button type="button" aria-pressed={tier === "live"} onClick={() => setTier("live")}>Live 60Hz Preview</button>
        <button type="button" aria-pressed={tier === "hd"} disabled={stage !== 3} onClick={() => setTier("hd")}>HD RX 9070 XT Render</button>
      </div>
      <div className="actions">
        <div className="telemetry">
          <span title="Rendered preview frames per second"><Activity size={13} aria-hidden="true" />{paintRate ?? "—"} FPS</span>
          <span title="Last sampled adapter-wide HD peak"><Cpu size={13} aria-hidden="true" />{peakVram === null ? "— MiB" : peakVram.toLocaleString("en-US") + " MiB"}</span>
        </div>
        <button type="button" className="primary" disabled={!ready || !baselineConfirmed || !consent}
          onClick={() => portraitUpload.current?.click()}><Upload size={15} aria-hidden="true" />Upload Portrait</button>
        <button type="button" className="clear" onClick={clear}>Clear Session</button>
      </div>
    </header>
    {stage === 1 && <section className="onboarding" aria-labelledby="baseline-heading">
      <h2 id="baseline-heading" ref={heading} tabIndex={-1}>Step 1: Scenario &amp; Baseline Setup</h2>
      <p>Set the source age and choose the climate and habits to illustrate.</p>
      <form onSubmit={event => { event.preventDefault(); confirmBaseline(false); }}>
        <label className="baseline-age">Source age in months
          <input type="number" min={FIRST_MONTH} max={LAST_MONTH} step={1} required value={baselineAge}
            onChange={event => setBaselineAge(event.currentTarget.value)} />
        </label>
        <ScenarioFields id="baseline" {...scenarioFields} />
        {consentLabel}
        <div className="onboarding-actions">
          <button type="submit" className="primary" disabled={!ready || !consent || !validSourceMonth(Number(baselineAge))}>Continue to portrait intake</button>
          <button type="button" data-canary-baseline disabled={!ready} onClick={() => confirmBaseline(true)}>Use defaults for the bundled example</button>
        </div>
      </form>
      {(!ready || status) && <p className="status" role="status">{status || "Waiting for the private workstation window."}</p>}
    </section>}
    <div className={"layout" + (stage === 2 ? " intake-layout" : "")} hidden={stage === 1}>
      <aside className="source-panel" aria-label="Images">
        {stage === 2 ? <h2 ref={heading} tabIndex={-1}>Step 2: Portrait Intake</h2> : <h2>Source Library</h2>}
        {stage === 2 && <p className="status">JPEG, PNG or WebP. Intake removes metadata, including geotags.</p>}
        <div className="example-actions">
          <button type="button" data-canary-portrait disabled={!ready || !baselineConfirmed} onClick={() => { setTier("live"); void openPortrait(); }}><ScanFace size={15} aria-hidden="true" />Open portrait example</button>
          <button type="button" disabled={!baselineConfirmed} onClick={() => { setTier("live"); openGarment(); }}><ImagePlus size={15} aria-hidden="true" />Open garment example</button>
        </div>
        {consentLabel}
        <label className="file">Import JPEG, PNG or WebP
          <input ref={portraitUpload} type="file" accept="image/jpeg,image/png,image/webp" disabled={!ready || !baselineConfirmed || !consent}
            onChange={event => { const file = event.target.files?.[0]; event.target.value = ""; if (file) { setTier("live"); void openPortrait(file); } }} />
        </label>
        <label className="file">Import clothed capture
          <input type="file" accept="image/jpeg,image/png,image/webp" disabled={!ready || !baselineConfirmed || !consent}
            onChange={event => { const file = event.target.files?.[0]; event.target.value = ""; if (file) { setTier("live"); void openGarmentCapture(file); } }} />
        </label>
        {stage === 2 && <>
          <button type="button" onClick={() => {
            generation.current++;
            importTask.current?.abort();
            setStatus("");
            setBaselineConfirmed(false);
          }}>Edit baseline</button>
          {status && <p className="status" role="status">{status}</p>}
        </>}
        {hasPortrait && consent && <details>
          <summary>Dated portraits ({history.length}/3)</summary>
          <label>Age in months <input type="number" min={FIRST_MONTH} max={LAST_MONTH} value={historyMonth}
            onChange={event => setHistoryMonth(+event.target.value)} /></label>
          <label>Date uncertainty in months <input type="number" min={0} max={24} value={historyRadius}
            onChange={event => setHistoryRadius(+event.target.value)} /></label>
          <label>Measured scale ratio <input type="number" min={.75} max={1.25} step={.01} value={historyScale}
            onChange={event => setHistoryScale(+event.target.value)} /></label>
          <label>Matched capture quality <input type="number" min={0} max={1} step={.1} value={historyQuality}
            onChange={event => setHistoryQuality(+event.target.value)} /></label>
          <label>Recorded change month <input type="number" min={FIRST_MONTH} max={LAST_MONTH} value={breakMonth ?? ""}
            onChange={event => {
              const value = +event.target.value;
              setBreakMonth(Number.isInteger(value) && value >= FIRST_MONTH && value <= LAST_MONTH ? value : null);
            }} /></label>
          <label className="file">Add an authorized dated portrait
            <input type="file" accept="image/jpeg,image/png,image/webp" disabled={history.length >= 3}
              onChange={event => { const file = event.target.files?.[0]; event.target.value = ""; if (file) void openHistory(file); }} />
          </label>
        </details>}
      </aside>
      <section className="image-panel" aria-label="Comparison" hidden={stage !== 3}>
        <h2 className="playground-heading" ref={stage === 3 ? heading : undefined} tabIndex={-1}>
          {hasPortrait ? "Step 3: Interactive Playground" : "Clothed Silhouette"}</h2>
        <div className="tools view-tools">
          <div><button type="button" aria-pressed={view === "portrait"} disabled={!hasPortrait}
            onClick={() => { setTier("live"); setView("portrait"); }}>Portrait</button>
            <button type="button" aria-pressed={view === "garment"} onClick={() => {
              setTier("live");
              if (body.current || draft.current) setView("garment");
              else openGarment();
            }}>Garment</button></div>
          <div hidden={view === "garment" || tier === "hd"}>
            {(["edit", "wipe", "loupe", "landmarks", "validity"] as const).map(item =>
              <button type="button" key={item} aria-pressed={inspection === item} onClick={() => setInspection(item)}>
                {item === "edit" ? "Edit view" : item === "wipe" ? "Split wipe" : item === "loupe" ? <><Focus size={14} aria-hidden="true" />Loupe</> :
                  item === "validity" ? "Validity" : "Landmarks"}
              </button>)}
          </div>
        </div>
        <div className="gallery">
        <div className="stage">
          <canvas ref={gpu} hidden={tier === "hd" || view !== "portrait" || mode !== "webgl2"} aria-label="WebGL2 portrait illustration" />
          <canvas ref={cpu} hidden={tier === "hd" || view !== "portrait" || mode !== "canvas2d"} aria-label="Canvas2D portrait illustration" />
          <canvas ref={garment} hidden={tier === "hd" || view !== "garment"} onPointerDown={annotate} aria-label="Clothed garment illustration" />
          <canvas ref={source} className="overlay" hidden={tier === "hd" || !hasPortrait || view !== "portrait" || inspection === "edit" || inspection === "loupe"}
            style={{ clipPath: inspection === "wipe" ? "inset(0 " + (100 - wipe) + "% 0 0)" : undefined }} aria-label="Canonical portrait" />
          <canvas ref={marks} className="overlay marks" hidden={tier === "hd" || !hasPortrait || view !== "portrait" || (inspection !== "landmarks" && inspection !== "validity")}
            aria-label="Cranial proxies in cyan and gaze diagnostics in pink" />
          <div className="stage-corners" aria-hidden="true"><i /><i /><i /><i /></div>
          {tier === "live" && hasPortrait && view === "portrait" && inspection === "wipe" &&
            <div className="wipe" style={{ "--split": wipe + "%" } as CSSProperties}>
              <span className="wipe-label before" aria-hidden="true">Before</span>
              <span className="wipe-label after" aria-hidden="true">After</span>
              <span className="wipe-divider" aria-hidden="true"><ChevronsLeftRight size={20} /></span>
              <input type="range" aria-label="Split" min={0} max={100} value={wipe} onChange={event => setWipe(+event.target.value)} />
            </div>}
          {(tier === "live" && !hasPortrait && view === "portrait" || tier === "hd" && !shownHd) && <div className="empty-stage">
            <span className="empty-icon">{tier === "hd" ? <Cpu size={36} aria-hidden="true" /> : <ScanFace size={38} aria-hidden="true" />}</span>
            <h2>{tier === "hd" ? "HD comparison" : "Portrait workspace"}</h2>
            <p>{tier === "hd" ? "Generate HD to compare a frozen edit." : "Open an example or import a portrait."}</p>
          </div>}
        </div>
          <figure className="hd-result" hidden={!shownHd}>
            <canvas ref={hdCanvas} hidden={tier !== "hd"} aria-label="Frozen HD comparison" />
            {shownHd && <figcaption>{shownHd.label} · Revision {shownHd.revision}
              {(shownHd.scene !== sceneKey || shownHd.observations !== history) && " · Earlier edits"}</figcaption>}
          </figure>
        </div>
        {tier === "live" && view === "portrait" && inspection === "validity" && portraitPose && <p className="status">
          Yaw {portraitPose.yaw.toFixed(1)}° · Pitch {portraitPose.pitch.toFixed(1)}° ·
          Roll {portraitPose.roll.toFixed(1)}° · Inner canthi {portraitPose.innerCanthal.toFixed(1)} px
        </p>}
        {view === "garment" && annotation === "outline" && <button type="button" onClick={() => {
          if ((draft.current?.outline.length ?? 0) < 8) { setStatus("Trace at least eight points."); return; }
          setAnnotation("waist");
          setStatus("Click the waist level.");
        }}>Close outline</button>}
        {tier === "live" && hasPortrait && view === "portrait" && inspection === "loupe" && <div className="loupe">
          <figure><canvas ref={loupeBefore} width={192} height={192} aria-label="Source detail" /><figcaption>Source</figcaption></figure>
          <figure><canvas ref={loupeAfter} width={192} height={192} aria-label="Edited detail" /><figcaption>Illustration</figcaption></figure>
          <div>
            <label>Loupe X <input className="studio-range" type="range" min={0} max={100} value={loupe.x} style={rangeFill(loupe.x, 0, 100)}
              onChange={event => setLoupe({ ...loupe, x: +event.target.value })} /></label>
            <label>Loupe Y <input className="studio-range" type="range" min={0} max={100} value={loupe.y} style={rangeFill(loupe.y, 0, 100)}
              onChange={event => setLoupe({ ...loupe, y: +event.target.value })} /></label>
          </div>
        </div>}
        {(view === "portrait" || useStature && garmentKind === "example") && <section className="timeline" aria-label="Age timeline">
          <div className="timeline-head"><h2>Age Timeline</h2>
            <label>Source age <input type="number" min={FIRST_MONTH} max={LAST_MONTH} value={referenceMonth}
              aria-label="Source age in months" onChange={event => age("reference", +event.target.value)} />
              <span>{yearLabel(referenceMonth)}</span></label></div>
          <label className="target-age" htmlFor="target-age">Target age <output htmlFor="target-age">{yearLabel(targetMonth)} · {targetMonth} mo</output></label>
          <input className="studio-range" id="target-age" type="range" min={FIRST_MONTH} max={LAST_MONTH} defaultValue={targetMonth}
            ref={field => { if (field && field.valueAsNumber !== frameState.current.targetMonth)
              field.valueAsNumber = frameState.current.targetMonth; }}
            style={rangeFill(targetMonth, FIRST_MONTH, LAST_MONTH)} aria-valuetext={yearLabel(targetMonth) + ", " + targetMonth + " months"}
            onDoubleClick={() => age("target", referenceMonth)} onChange={event => age("target", +event.target.value)} />
          <div className="age-ticks" aria-hidden="true">{ageTicks.map(year => <span key={year}
            style={{ left: (year * 12 - FIRST_MONTH) / (LAST_MONTH - FIRST_MONTH) * 100 + "%" }}>{year}</span>)}</div>
          <div className="timeline-note"><span>{targetMonth < referenceMonth ? "Reverse illustration" : targetMonth < 300 ? "Growth illustration" : "Remodeling illustration"}</span>
            <span>144–1020 mo</span></div>
          {view === "portrait" && ageMode === "overlap-illustration" && <p className="status">Overlapping dates · reference month {referenceMonth}</p>}
        </section>}
        <div className="gallery-footer">
          <div>{stage === 3 && <p className="status" role="status">{status}</p>}<p className="status" aria-live="polite">{hdStatus}</p></div>
          <div className="tools">
            <button type="button" className={tier === "hd" ? "primary" : undefined} onClick={() => void generateHd()}
              disabled={!ready || generating || (view === "portrait" ? !hasPortrait : !garmentKind || !!annotation)}>Generate HD</button>
            {generating && <button type="button" onClick={() => void cancelHd()}>Cancel HD</button>}
          </div>
        </div>
      </section>
      <aside className="adjustments" aria-label="Adjustments" hidden={stage !== 3}>
        <div className="inspector-head"><h2><SlidersHorizontal size={16} aria-hidden="true" />Control Inspector</h2>
          <button type="button" onClick={() => { replaceEdits(neutralEdits); replaceScenario(neutralScenario);
            age("target", referenceMonth); }}>Reset All</button></div>
        {view === "portrait" && inspectorGroups.map((group, index) => <details className="control-group" key={group.name} open={index === 0}>
          <summary>{group.name}<ChevronDown size={15} aria-hidden="true" /></summary>
          <div className="group-fields">{renderControls(group.fields)}</div>
        </details>)}
        {view === "portrait" && hasPortrait && <details className="control-group">
          <summary>Environment &amp; Habits<ChevronDown size={15} aria-hidden="true" /></summary>
          <div className="group-fields">
            <ScenarioFields id="habit" {...scenarioFields} />
            <p className="status" role="status">{targetMonth === referenceMonth ? "Scenario inactive at equal ages." :
                activeExtrinsic(compileExtrinsic(referenceMonth, targetMonth, scenario)) ?
                  "Scenario active in the facial illustration." : "Scenario has no optical effect."}</p>
          </div>
        </details>}
        <details className="control-group" open={view === "garment"}>
          <summary>Clothed Silhouette<ChevronDown size={15} aria-hidden="true" /></summary>
          <div className="group-fields">{view === "garment" ? <>
            {renderControls(garmentFields)}
            {garmentKind === "example" && <label className="consent"><input type="checkbox"
              checked={useStature} onChange={event => setUseStature(event.target.checked)} />Apply the example stature curve</label>}
          </> : <button type="button" onClick={() => { setTier("live"); openGarment(); }}>Open garment view</button>}</div>
        </details>
      </aside>
    </div>
  </main>;
}

createRoot(document.getElementById("workstation")!).render(<StrictMode><App /></StrictMode>);
