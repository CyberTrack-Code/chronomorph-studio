"use client";

import { useEffect, useRef, useState, type CSSProperties, type ChangeEvent } from "react";
import Link from "next/link";
import { motion, MotionConfig } from "framer-motion";
import { Activity, Aperture, ArrowDownToLine, ChevronsLeftRight, Cloud, Cpu, Crosshair, Focus, ImagePlus, Layers3, LockKeyhole, RotateCcw, ScanFace, SlidersHorizontal, Sparkles, X } from "lucide-react";
import { defaults, type Controls, type Mode } from "../lib/controls";
import { analyzePose } from "../lib/pose";

const sample = { before: "/demo/reference.webp", after: "/demo/projection.webp" };
type Point = { x: number; y: number };
type Photo = { file: File; url: string };
type Budget = { spent: number; held: number; cap: number; estimate: number | null; cloudEnabled: boolean; localEnabled: boolean; proof: string };
type Render = { id: string; status: string; score?: number; geometryPassed?: boolean; estimate?: number; mode: Mode; error?: string };
const asDollars = (micro: number, digits = 3) => "$" + (micro / 1_000_000).toFixed(digits);

function Range({ label, min, max, value, onChange, suffix = "", signed = false, ends }: {
  label: string; min: number; max: number; value: number; onChange: (value: number) => void;
  suffix?: string; signed?: boolean; ends?: [string, string];
}) {
  return <label className="range-field">
    <span className="range-title"><span>{label}</span><output>{signed && value > 0 ? "+" : ""}{value}{suffix}</output></span>
    <input type="range" min={min} max={max} value={value} onChange={event => onChange(+event.target.value)}
      style={{ "--fill": (value - min) / (max - min) * 100 + "%" } as CSSProperties} />
    {ends && <span className="range-ends"><span>{ends[0]}</span><span>{ends[1]}</span></span>}
  </label>;
}

function SelectField({ label, value, values, onChange }: {
  label: string; value: string; values: string[]; onChange: (value: string) => void;
}) {
  return <label className="select-field"><span>{label}</span><select value={value} onChange={event => onChange(event.target.value)}>
    {values.map(option => <option key={option}>{option}</option>)}
  </select></label>;
}

type Landmarker = import("@mediapipe/tasks-vision").FaceLandmarker;
let detector: Promise<Landmarker> | undefined;
async function landmarks(src: string) {
  detector ??= import("@mediapipe/tasks-vision").then(async ({ FaceLandmarker, FilesetResolver }) => {
    const files = await FilesetResolver.forVisionTasks("/vision");
    return FaceLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: "/vision/face_landmarker.task" }, runningMode: "IMAGE", numFaces: 2, outputFacialTransformationMatrixes: true
    });
  }).catch(error => { detector = undefined; throw error; });
  const image = new Image();
  image.src = src;
  await image.decode();
  const instance = await detector;
  const result = instance.detect(image);
  const found = result.faceLandmarks;
  if (found.length !== 1) throw new Error(found.length ? "Use a photo with one face." : "No face found in the reference.");
  const points = found[0];
  const matrix = result.facialTransformationMatrixes[0];
  if (!matrix || matrix.rows !== 4 || matrix.columns !== 4) throw new Error("Face pose is unavailable.");
  return { points, pose: analyzePose(matrix.data, points, image.naturalWidth, image.naturalHeight) };
}

export default function Studio() {
  const [mode, setMode] = useState<Mode>("local");
  const [controls, setControls] = useState(defaults);
  const [settled, setSettled] = useState(defaults);
  const [photos, setPhotos] = useState<Photo[]>([]);
  const [angle, setAngle] = useState(0);
  const [points, setPoints] = useState<Point[]>([]);
  const [mesh, setMesh] = useState(false);
  const [meshStatus, setMeshStatus] = useState("");
  const [pose, setPose] = useState<ReturnType<typeof analyzePose>>();
  const [split, setSplit] = useState(50);
  const [dragging, setDragging] = useState(false);
  const [budget, setBudget] = useState<Budget>();
  const [consent, setConsent] = useState(false);
  const [job, setJob] = useState<Render>();
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [frame, setFrame] = useState({ width: 1, height: 1 });
  const viewport = useRef<HTMLDivElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const urls = useRef(new Set<string>());
  const running = useRef(false);
  const lastJob = useRef<string | undefined>(undefined);
  const submission = useRef<AbortController | undefined>(undefined);
  const changed = settled !== controls;
  const isSample = photos.length === 0;
  const before = photos[0]?.url ?? sample.before;
  const selected = photos[angle]?.url ?? before;
  const after = job?.status === "succeeded" ? "/api/studio/" + job.id + "?photo" : isSample ? sample.after : undefined;

  function update<K extends keyof Controls>(key: K, value: Controls[K]) {
    setControls(current => ({ ...current, [key]: value }));
  }

  async function refreshBudget() {
    try {
      const response = await fetch("/api/studio", { cache: "no-store", headers: { "X-Studio-Intent": "boot" } });
      if (response.ok) setBudget(await response.json());
    } catch { /* Keep the previous snapshot while offline. */ }
  }
  useEffect(() => {
    const first = window.setTimeout(() => void refreshBudget(), 0);
    const timer = window.setInterval(() => void refreshBudget(), 5000);
    return () => { window.clearTimeout(first); window.clearInterval(timer); };
  }, []);
  useEffect(() => {
    const timeout = window.setTimeout(() => setSettled(controls), 160);
    return () => window.clearTimeout(timeout);
  }, [controls]);
  useEffect(() => {
    const objectUrls = urls.current;
    return () => {
      submission.current?.abort();
      for (const url of objectUrls) URL.revokeObjectURL(url);
    };
  }, []);
  useEffect(() => {
    if (!mesh || !viewport.current) return;
    const observer = new ResizeObserver(([entry]) => setFrame({ width: entry.contentRect.width, height: entry.contentRect.height }));
    observer.observe(viewport.current);
    return () => observer.disconnect();
  }, [mesh]);
  const [imageSize, setImageSize] = useState({ width: 1, height: 1 });
  useEffect(() => {
    if (!mesh) return;
    let current = true;
    const image = new Image();
    image.src = selected;
    image.onload = () => { if (current) setImageSize({ width: image.naturalWidth, height: image.naturalHeight }); };
    landmarks(selected).then(value => {
      if (current) { setPoints(value.points); setPose(value.pose); setMeshStatus(value.points.length + " landmarks detected"); }
    }).catch(error => {
      if (current) { setPoints([]); setPose(undefined); setMeshStatus(error instanceof Error ? error.message : "Landmarks unavailable."); }
    });
    return () => { current = false; };
  }, [mesh, selected]);

  function clearResult() {
    if (lastJob.current && budget?.proof) void fetch("/api/studio/" + lastJob.current, {
      method: "DELETE", headers: { "X-Studio-Proof": budget.proof }
    }).catch(() => {});
    lastJob.current = undefined;
    setJob(undefined);
  }

  function addPhotos(files: FileList | File[]) {
    if (running.current) return;
    setNotice("");
    const incoming = [...files];
    const slots = 3 - photos.length;
    if (incoming.length > slots) { setNotice("You can keep up to three reference photos."); return; }
    if (incoming.some(file => !["image/jpeg", "image/png", "image/webp"].includes(file.type) || file.size > 8 * 1024 * 1024)) {
      setNotice("Choose JPEG, PNG, or WebP files up to 8 MB each."); return;
    }
    if (incoming.length === 0) return;
    clearResult();
    const added = incoming.map(file => {
      const url = URL.createObjectURL(file);
      urls.current.add(url);
      return { file, url };
    });
    setPhotos([...photos, ...added]);
    setAngle(photos.length);
    setPoints([]);
    setPose(undefined);
    setMeshStatus("Detecting face…");
    setMesh(true);
  }

  function removePhoto(index: number) {
    clearResult();
    URL.revokeObjectURL(photos[index].url);
    urls.current.delete(photos[index].url);
    setPhotos(photos.filter((_, item) => item !== index));
    setAngle(0);
    setPoints([]);
    setPose(undefined);
    setMeshStatus("Detecting face…");
  }

  async function render() {
    if (running.current || isSample || !budget?.proof || (mode === "cloud" && (!consent || !budget.cloudEnabled))) return;
    running.current = true;
    const controller = new AbortController();
    submission.current = controller;
    clearResult();
    setNotice("");
    setBusy(true);
    const id = crypto.randomUUID();
    const body = new FormData();
    body.set("mode", mode === "local" && !budget.localEnabled ? "demo" : mode);
    body.set("controls", JSON.stringify(controls));
    body.set("consent", consent ? "yes" : "no");
    for (const { file } of photos) body.append("photos", file);
    async function request(path: string, init?: RequestInit) {
      const response = await fetch(path, { ...init, signal: controller.signal, cache: "no-store" });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error ?? "Studio request failed.");
      return data as Render;
    }
    try {
      let result = await request("/api/studio", { method: "POST", body,
        headers: { "X-Studio-Proof": budget.proof, "Idempotency-Key": id } });
      const jobId = result.id;
      lastJob.current = jobId;
      setJob(result);
      await refreshBudget();
      while (result.status === "queued" || result.status === "running") {
        await new Promise(resolve => setTimeout(resolve, 1000));
        result = await request("/api/studio/" + jobId);
        setJob(result);
      }
      if (result.status === "failed") setNotice(result.error ?? "Render failed.");
      if (result.status === "succeeded") { setAngle(0); setMesh(false); setSplit(50); }
    } catch (error) {
      if (!controller.signal.aborted) setNotice(error instanceof Error ? error.message : "Render failed.");
    } finally {
      setBusy(false);
      running.current = false;
      void refreshBudget();
    }
  }

  const score = job?.score === undefined ? "—" : (job.score * 100).toFixed(1) + "%";
  const cost = job?.estimate ?? (mode === "local" ? 0 : budget?.estimate);
  const demo = mode === "local" && !budget?.localEnabled;
  const imageScale = Math.max(frame.width / imageSize.width, frame.height / imageSize.height);
  const meshWidth = imageSize.width * imageScale;
  const meshHeight = imageSize.height * imageScale;

  return <MotionConfig reducedMotion="user">
    <header className="topbar"><div className="top-inner">
      <Link className="brand" href="/" aria-label="ChronoMorph Studio home"><span className="brand-mark"><ScanFace size={21} /></span>
        <span>ChronoMorph<span className="brand-studio"> Studio</span></span></Link>
      <div className="mode-switch" aria-label="Rendering mode">
        <button type="button" className={mode === "local" ? "selected" : ""} aria-pressed={mode === "local"} onClick={() => setMode("local")} disabled={busy}><Cpu size={15} /> Local</button>
        <button type="button" className={mode === "cloud" ? "selected" : ""} aria-pressed={mode === "cloud"} onClick={() => setMode("cloud")} disabled={busy}><Cloud size={16} /> Cloud</button>
      </div>
    </div></header>
    <motion.main className="shell" initial={{ opacity: 0, y: 7 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35 }}>
      <section className="intro">
        <div className="eyebrow"><span></span> IDENTITY-PRESERVING PORTRAIT STUDIO</div>
        <h1>Portrait Studio<span>.</span></h1>
        <p>Explore how time, styling and light could change your portrait.</p>
      </section>
      <div className="workbench">
        <div className="workspace">
          <section className="surface viewer">
            <div className="panel-head">
              <div className="panel-label"><span className="icon-tile"><Layers3 size={17} /></span><div><h2>Comparison viewport</h2><p>{isSample ? "Synthetic sample" : job?.mode === "demo" ? "Deterministic photo preview" : "Reference and prediction"}</p></div></div>
              <button type="button" className={"small-button" + (mesh ? " on" : "")} aria-pressed={mesh} onClick={() => { setMesh(!mesh); setMeshStatus("Detecting face…"); }}>
                <Crosshair size={15} /><span>Face mesh</span>
              </button>
            </div>
            <div className="viewport" ref={viewport}>
              {/* Blob and renderer URLs are private, ephemeral, and intentionally unoptimized. */}
              {/* eslint-disable @next/next/no-img-element */}
              {after && !mesh ? <>
                <img src={after} alt={isSample ? "Synthetic aged portrait" : "Generated portrait"} />
                <img src={before} alt="Reference portrait" style={{ clipPath: "inset(0 " + (100 - split) + "% 0 0)" }} />
                <div className="compare-line" style={{ left: split + "%" }}><span><ChevronsLeftRight size={21} /></span></div>
                <input aria-label="Compare reference and prediction" className="compare-input" type="range" min={0} max={100} value={split} onChange={event => setSplit(+event.target.value)} />
                <span className="image-label before">BEFORE</span><span className="image-label after">AFTER</span>
                <span className="image-caption">{isSample ? "Illustrative age progression" : job?.mode === "demo" ? "Demo color and lighting edit" : "Identity-gated render"}</span>
              </> : <>
                <img src={selected} alt="Selected reference portrait" />
                <span className="image-label before">REFERENCE</span>
                {mesh && <><svg className="mesh-overlay" aria-hidden="true" width={frame.width} height={frame.height}>
                  {points.map((point, index) => <circle key={index} r="1.15" cx={(frame.width - meshWidth) / 2 + point.x * meshWidth}
                    cy={(frame.height - meshHeight) * 0.24 + point.y * meshHeight} />)}
                </svg><span className={"image-caption" + (pose?.warnings.length ? " pose-warning" : "")} role="status">{meshStatus}{pose && <><br />Yaw {pose.yaw.toFixed(0)}° · Pitch {pose.pitch.toFixed(0)}° · Roll {pose.roll.toFixed(0)}° · IPD {pose.ipd.toFixed(0)} px{pose.warnings.length > 0 && <><br />{pose.warnings.join(" · ")}</>}</>}</span></>}
              </>}
              <i className="corner tl" /><i className="corner tr" /><i className="corner bl" /><i className="corner br" />
            </div>
            <div className="viewer-foot">
              <div className="metric"><span className="metric-icon"><LockKeyhole size={17} /></span><div><span>Identity Lock · {job?.geometryPassed ? "Geometry passed" : "Geometry —"}</span><strong>{score}</strong></div></div>
              <div className="metric"><span className="metric-icon teal"><Activity size={18} /></span><div><span>Estimated render cost</span><strong>{cost == null ? "—" : asDollars(cost)}</strong></div></div>
              {job?.status === "succeeded" && <a className="download small-button" download="chronomorph.jpg" href={after}><ArrowDownToLine size={16} /><span>Download</span></a>}
              {isSample && <span className="sample-tag">SAMPLE</span>}
            </div>
          </section>
          <section className="surface references">
            <div className="panel-label"><span className="icon-tile"><Focus size={17} /></span><div><h2>Reference photos</h2><p>Use a front-facing photo first. Add up to two angles.</p></div></div>
            <div className="photo-strip">
              {photos.map((photo, index) => <div className={"thumb" + (index === angle ? " active" : "")} key={photo.url}>
                <button type="button" onClick={() => { setAngle(index); setMesh(true); setPoints([]); setPose(undefined); setMeshStatus("Detecting face…"); }} aria-label={"Inspect reference " + (index + 1)}><img src={photo.url} alt="" /></button>
                <button className="remove" type="button" disabled={busy} aria-label={"Remove reference " + (index + 1)} onClick={() => removePhoto(index)}><X size={13} /></button>
              </div>)}
              {photos.length < 3 && <button className={"drop" + (dragging ? " dragging" : "")} type="button" disabled={busy} onClick={() => fileInput.current?.click()}
                onDragOver={event => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)}
                onDrop={event => { event.preventDefault(); setDragging(false); addPhotos(event.dataTransfer.files); }}>
                <ImagePlus size={20} /><span><strong>Drop photos here or browse</strong><small>JPG, PNG, WebP · Up to 8 MB each</small></span>
              </button>}
              <input hidden ref={fileInput} type="file" accept="image/jpeg,image/png,image/webp" multiple onChange={(event: ChangeEvent<HTMLInputElement>) => {
                if (event.target.files) addPhotos(event.target.files);
                event.target.value = "";
              }} />
            </div>
          </section>
        </div>
        <aside className="surface controls">
          <div className="panel-head">
            <div className="panel-label"><span className="icon-tile"><SlidersHorizontal size={17} /></span><div><h2>Portrait controls</h2><p>Fine-tune your projection</p></div></div>
            <button type="button" className="small-button reset" aria-label="Reset portrait controls" title="Reset portrait controls" disabled={busy} onClick={() => setControls(defaults)}><RotateCcw size={16} /></button>
          </div>
          <fieldset className="control-body" disabled={busy}>
            <legend className="sr-only">Portrait settings</legend>
            <section>
              <h3><Activity size={14} /> AGE &amp; STRUCTURE</h3>
              <Range label="Target age" min={18} max={80} value={controls.age} onChange={value => update("age", value)} suffix=" yrs" ends={["18 years", "80 years"]} />
              <Range label="Facial fullness" min={-30} max={30} value={controls.fullness} onChange={value => update("fullness", value)} suffix="%" signed />
              <Range label="Muscle & jawline" min={0} max={100} value={controls.definition} onChange={value => update("definition", value)} suffix="%" />
            </section>
            <section>
              <h3><Sparkles size={14} /> SKIN &amp; HAIR</h3>
              <Range label="Skin hydration" min={0} max={100} value={controls.hydration} onChange={value => update("hydration", value)} suffix="%" />
              <Range label="Hair length" min={0} max={100} value={controls.hairLength} onChange={value => update("hairLength", value)} suffix="%" />
              <SelectField label="Hair style" value={controls.hairStyle} values={["Natural", "Textured", "Sleek"]} onChange={value => update("hairStyle", value as Controls["hairStyle"])} />
            </section>
            <section>
              <h3><Aperture size={14} /> VIRTUAL CAMERA</h3>
              <div className="camera-options">
                <SelectField label="Lighting" value={controls.lighting} values={["Soft studio", "Daylight", "Dramatic"]} onChange={value => update("lighting", value as Controls["lighting"])} />
                <SelectField label="Lens" value={controls.lens} values={["35 mm", "50 mm", "85 mm"]} onChange={value => update("lens", value as Controls["lens"])} />
              </div>
            </section>
          </fieldset>
          <div className="output-actions">
            <div className="cloud-budget">
              <span>Cloud committed</span><strong>{budget ? asDollars(budget.spent + budget.held, 2) + " / $500.00" : "—"}</strong>
              {mode === "cloud" && (budget?.cloudEnabled ? <label><input type="checkbox" checked={consent} onChange={event => setConsent(event.target.checked)} /> Send these photos to Replicate.</label> : <p>Approved cloud policy and worker are required.</p>)}
            </div>
            {notice && <p className="notice" role="alert">{notice}</p>}
            <button className="render-button" type="button" disabled={busy || changed || isSample || !budget?.proof || (mode === "cloud" && (!consent || !budget?.cloudEnabled))}
              onClick={() => void render()}><Sparkles size={17} />{busy ? (job?.status === "running" ? "Rendering portrait…" : "Preparing render…") : demo ? "Generate lighting preview" : "Generate prediction"}</button>
            <p className="action-note"><LockKeyhole size={12} />{isSample ? "Add a reference photo to generate" : demo ? "Demo · color and light only" : mode === "local" ? "$0 Local ROCm / Diffusers" : "Cloud API · Replicate"}</p>
          </div>
        </aside>
      </div>
      <footer><span>ChronoMorph Studio</span><span>Appearance simulation</span></footer>
    </motion.main>
  </MotionConfig>;
}
