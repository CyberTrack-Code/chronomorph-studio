"use client";

import {useEffect, useRef, useState, type CSSProperties, type FormEvent} from "react";
import {motion, useReducedMotion} from "motion/react";
import {
  Aperture, ArrowDownToLine, AudioLines, Camera, ChevronDown, ChevronsLeftRight, CircleHelp,
  Cloud, Cpu, Fingerprint, Focus, ImagePlus, Layers, LockKeyhole, Plus, RotateCcw,
  ScanFace, ShieldCheck, SlidersHorizontal, Sparkles, X,
} from "lucide-react";
import {defaults, dollars, estimateDefault, maxPhotoBytes, maxPhotos,
  type Settings, type PublicJob, type StudioStatus} from "@/lib/contract";
import Alignment from "./alignment";

type Photo = {file: File; url: string};
const fallback: StudioStatus = {authenticated: false, authConfigured: false, local: false, cloud: false,
  estimate: estimateDefault, ceiling: 0, encumbered: 0, cap: 500_000_000, threshold: 0.8};
const isActive = (job: PublicJob | null) => job?.status === "running" || job?.status === "queued";

async function read<T>(response: Response): Promise<T> {
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The studio request failed.");
  return data as T;
}

type Numeric = Exclude<keyof Settings, "hairStyle" | "lens">;
function Control({name, label, min, max, value, update, suffix = "", signed = false}:
  {name: Numeric; label: string; min: number; max: number; value: number;
    update: (key: Numeric, value: number) => void; suffix?: string; signed?: boolean}) {
  const [display, setDisplay] = useState(value);
  return <label className="slider-control">
    <span className="slider-label"><span>{label}</span><output>{signed && display > 0 ? "+" : ""}{display}{suffix}</output></span>
    <input type="range" min={min} max={max} value={display} aria-label={label}
      style={{"--fill": ((display-min)/(max-min)*100) + "%"} as CSSProperties}
      onChange={event => {
        const next = Number(event.currentTarget.value);
        setDisplay(next);
        update(name, next);
      }} />
  </label>;
}

export default function Studio() {
  const [studio, setStudio] = useState(fallback);
  const [photos, setPhotos] = useState<Photo[]>([]);
  const photoRefs = useRef<Photo[]>([]);
  const [selected, setSelected] = useState(0);
  const [mode, setMode] = useState<"local" | "cloud">("local");
  const [settings, setSettings] = useState(defaults);
  const [resetId, setResetId] = useState(0);
  const [compare, setCompare] = useState(50);
  const [view, setView] = useState<"compare" | "source" | "result">("compare");
  const [overlay, setOverlay] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [consent, setConsent] = useState(false);
  const [approvedCeiling, setApprovedCeiling] = useState<number | null>(null);
  const [job, setJob] = useState<PublicJob | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [notice, setNotice] = useState("");
  const [login, setLogin] = useState(false);
  const [authBusy, setAuthBusy] = useState(false);
  const [info, setInfo] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const settingsRef = useRef(defaults);
  const settingsTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const reduceMotion = useReducedMotion();
  const active = submitting || isActive(job);
  const cloudConsent = approvedCeiling !== null && approvedCeiling === studio.ceiling;
  const sample = photos.length === 0;
  const preferredPhoto = photos[selected];
  const source = sample ? "/samples/reference.webp" : preferredPhoto?.url;
  const result = sample ? "/samples/projection.webp" : job?.result ?? null;
  const showCompare = Boolean(result) && (sample || selected === 0);
  const renderMode = job?.mode ?? mode;

  useEffect(() => {
    const controller = new AbortController();
    fetch("/api/session", {signal: controller.signal}).then(read<StudioStatus>).then(setStudio).catch(() => {});
    return () => {
      controller.abort();
      photoRefs.current.forEach(photo => URL.revokeObjectURL(photo.url));
      if (settingsTimer.current) clearTimeout(settingsTimer.current);
    };
  }, []);

  const jobId = job?.id;
  const polling = isActive(job);
  useEffect(() => {
    if (!jobId || !polling) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    let failures = 0;
    async function poll() {
      try {
        const response = await fetch("/api/jobs/" + jobId, {signal: controller.signal});
        const next = await read<PublicJob>(response);
        if (controller.signal.aborted) return;
        failures = 0;
        setJob(current => current?.id === jobId ? next : current);
        if (isActive(next)) timer = setTimeout(poll, 875);
        else {
          fetch("/api/session").then(read<StudioStatus>).then(setStudio).catch(() => {});
          if (next.result) {setView("compare"); setCompare(50);}
        }
      } catch (error) {
        if (controller.signal.aborted) return;
        if (++failures < 3) {timer = setTimeout(poll, 1000); return;}
        const message = error instanceof Error ? error.message : "Render status unavailable.";
        setJob(current => current && current.id === jobId ? {...current, status: "failed", message} : current);
      }
    }
    timer = setTimeout(poll, 450);
    return () => {controller.abort(); clearTimeout(timer);};
  }, [jobId, polling]);

  function invalidate() {
    if (job) fetch("/api/jobs/" + job.id, {method: "DELETE"}).catch(() => {});
    setJob(null);
    setView("compare");
    setCompare(50);
  }
  function addPhotos(incoming: File[]) {
    if (active) return;
    const previous = photoRefs.current;
    const valid = incoming.filter(file =>
      (["image/jpeg","image/png","image/webp"].includes(file.type)) && file.size > 0 && file.size <= maxPhotoBytes);
    const accepted = valid.slice(0, maxPhotos - previous.length);
    if (!accepted.length || accepted.length !== incoming.length) {
      setNotice("Add up to three JPEG, PNG, or WebP photos, each 6 MB or smaller.");
    } else setNotice("");
    if (!accepted.length) return;
    invalidate();
    const next = [...previous, ...accepted.map(file => ({file, url: URL.createObjectURL(file)}))];
    photoRefs.current = next;
    setPhotos(next);
    if (!previous.length) {setSelected(0); setOverlay(true);}
  }
  function removePhoto(index: number) {
    const previous = photoRefs.current;
    URL.revokeObjectURL(previous[index].url);
    const next = previous.filter((_, i) => index !== i);
    photoRefs.current = next;
    setPhotos(next);
    setSelected(current => Math.max(0, Math.min(index < current ? current - 1 : current, next.length - 1)));
    if (!next.length) {setOverlay(false); setConsent(false); setApprovedCeiling(null);}
    invalidate();
  }
  function updateSetting<K extends keyof Settings>(key: K, value: Settings[K]) {
    settingsRef.current = {...settingsRef.current, [key]: value};
    if (settingsTimer.current) clearTimeout(settingsTimer.current);
    if (key === "hairStyle" || key === "lens") setSettings(settingsRef.current);
    else settingsTimer.current = setTimeout(() => setSettings(settingsRef.current), 120);
  }
  function reset() {
    if (settingsTimer.current) clearTimeout(settingsTimer.current);
    settingsRef.current = defaults;
    setSettings(defaults);
    setResetId(i => i + 1);
    setNotice("");
  }
  async function authenticate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setAuthBusy(true);
    const field = event.currentTarget.elements.namedItem("token") as HTMLInputElement;
    const token = field.value;
    field.value = "";
    try {
      const data = await read<StudioStatus>(await fetch("/api/session", {method:"POST", headers: {"x-studio-token": token}}));
      setStudio(data);
      setLogin(false);
      setNotice("");
    } catch (error) {setNotice((error as Error).message);}
    finally {setAuthBusy(false);}
  }
  async function toggleLock() {
    setNotice("");
    if (!studio.authenticated) {setLogin(true); return;}
    try {
      setStudio(await read<StudioStatus>(await fetch("/api/session", {method:"DELETE"})));
      setJob(null);
    } catch (error) {setNotice((error as Error).message);}
  }
  async function run() {
    if (active) return;
    setNotice("");
    if (sample) {fileInput.current?.click(); return;}
    if (!studio.authConfigured || !studio[mode]) {
      setNotice((mode === "local" ? "Local" : "Cloud") + " rendering needs a configured engine. See Setup in Studio info.");
      return;
    }
    if (!studio.authenticated) {setLogin(true); return;}
    if (!consent || (mode === "cloud" && !cloudConsent)) {setNotice("Confirm photo consent to start the render."); return;}
    setSubmitting(true);
    if (selected !== 0) setSelected(0);
    try {
      if (job) await fetch("/api/jobs/" + job.id, {method: "DELETE"});
      setJob(null);
      const data = new FormData();
      data.append("payload", JSON.stringify({mode, settings: settingsRef.current, consent, cloudConsent,
        approvedCeiling: mode === "cloud" ? approvedCeiling ?? 0 : 0}));
      photos.forEach(photo => data.append("photos", photo.file));
      setJob(await read<PublicJob>(await fetch("/api/jobs", {method: "POST", body: data})));
    } catch (error) {setNotice((error as Error).message);}
    finally {setSubmitting(false);}
  }
  async function cancel() {
    if (!job) return;
    try {
      const response = await fetch("/api/jobs/" + job.id, {method: "DELETE"});
      if (!response.ok && response.status !== 404) await read(response);
      setJob(null);
      setNotice("Render cleared.");
      fetch("/api/session").then(read<StudioStatus>).then(setStudio).catch(() => {});
    } catch (error) {setNotice((error as Error).message);}
  }

  return <div className="shell">
    <header className="topbar">
      <div className="top-inner">
        <div className="brand"><span className="brand-mark"><Aperture size={23}/></span>
          <span>ChronoMorph <strong>Studio</strong></span></div>
        <div className="top-actions">
          <span className="workspace"><span className="status-dot"/> Private workspace</span>
          <button className="icon-btn" type="button" aria-label="Studio info" onClick={() => setInfo(true)}><CircleHelp size={18}/></button>
          {studio.authConfigured && <button className="icon-btn" type="button" disabled={submitting} aria-label={studio.authenticated ? "Lock studio" : "Unlock studio"} onClick={toggleLock}><LockKeyhole size={16}/></button>}
        </div>
      </div>
    </header>
    <main className="main">
      <div className="page-head">
        <div><div className="kicker"><span/> PORTRAIT WORKSPACE</div>
          <h1>Prediction Studio</h1><p>Explore how your appearance could change over time.</p></div>
        <div className="mode-toggle" aria-label="Render mode">
          <button type="button" disabled={active} aria-pressed={mode === "local"} onClick={() => {setMode("local");setNotice("");}}><Cpu size={16}/> Local mode</button>
          <button type="button" disabled={active} aria-pressed={mode === "cloud"} onClick={() => {setMode("cloud");setApprovedCeiling(null);setNotice("");}}><Cloud size={17}/> Cloud mode</button>
        </div>
      </div>

      <div className="studio-grid">
        <aside className="inputs">
          <section className="panel sources">
            <div className="panel-title"><Layers size={18}/><h2>Source photos</h2><span className="panel-counter">{photos.length} / 3</span></div>
            <p className="hint">Start with a straight-on portrait. Add up to two more angles.</p>
            <button type="button" className={"dropzone" + (dragging ? " dragging" : "")}
              disabled={active || photos.length === maxPhotos} onClick={() => fileInput.current?.click()}
              onDragOver={event => {event.preventDefault(); if (!active && photos.length < maxPhotos) setDragging(true);}}
              onDragLeave={() => setDragging(false)}
              onDrop={event => {event.preventDefault();setDragging(false);addPhotos(Array.from(event.dataTransfer.files));}}>
              <span className="upload-icon"><ImagePlus size={23}/></span>
              <strong>{photos.length === maxPhotos ? "Photo slots filled" : "Drop photos here"}</strong>
              <span>or <b>browse files</b></span><small>JPG, PNG, WEBP · 6 MB each</small>
            </button>
            <input ref={fileInput} type="file" hidden multiple accept="image/jpeg,image/png,image/webp"
              onChange={event => {addPhotos(Array.from(event.currentTarget.files ?? [])); event.currentTarget.value = "";}}/>
            <div className="thumbs">
              {Array.from({length:maxPhotos}, (_, i) => photos[i] ? <div className={"thumb uploaded" + (selected === i ? " selected" : "")} key={i}>
                <button type="button" onClick={() => {setSelected(i);setView("compare");}} aria-label={"View source angle " + (i+1)}><img src={photos[i].url} alt=""/></button>
                <button type="button" className="thumb-remove" disabled={active} aria-label={"Remove source angle " + (i+1)} onClick={() => removePhoto(i)}><X size={12}/></button>
              </div> : <button className="thumb" type="button" key={i} disabled={active} onClick={() => fileInput.current?.click()} aria-label="Add another photo"><Plus size={16}/></button>)}
            </div>
            {!sample && <div className="consents">
              <label><input type="checkbox" checked={consent} disabled={active} onChange={event => setConsent(event.target.checked)}/> I have permission to use these photos of an adult.</label>
              {mode === "cloud" && <label><input type="checkbox" checked={cloudConsent} disabled={active || !studio.cloud}
                onChange={event => setApprovedCeiling(event.target.checked ? studio.ceiling : null)}/> Send photos to Replicate and reserve up to {dollars(studio.ceiling, 6)} for this render.</label>}
            </div>}
          </section>

          <section className="panel metrics">
            <div className="panel-title"><Fingerprint size={18}/><h2>Render metrics</h2></div>
            <div className="metric"><span>Identity Lock Score</span><strong>{job?.score == null ? "—" : job.score.toFixed(1) + "%"}</strong></div>
            <div className="score-track"><span style={{width: (job?.score || 0) + "%"}}/></div>
            <p className="metric-hint">{job?.score == null ? "Measured after a render" : "ArcFace cosine similarity"}</p>
            <div className="metric cost"><span>Estimated render cost</span><strong>{dollars(job?.estimatedMicros ?? (mode === "local" ? 0 : studio.estimate))}</strong></div>
            {renderMode === "cloud" && <p className="metric-hint">{dollars(studio.encumbered, 2)} reserved of {dollars(studio.cap, 0)} app cap</p>}
          </section>
          <div className="privacy"><ShieldCheck size={17}/><div><strong>{mode === "local" ? "Private by design" : "Cloud processing"}</strong><span>{mode === "local" ? "Local renders keep photos on the studio host." : "Cloud renders send photos to Replicate."}</span></div></div>
        </aside>

        <section className="panel viewer">
          <div className="viewer-head">
            <div className="panel-title"><Focus size={18}/><h2>Comparison canvas</h2></div>
            <button type="button" title="Toggle face alignment" aria-label="Toggle face alignment" aria-pressed={overlay} disabled={sample}
              className={"icon-btn " + (overlay ? "pressed" : "")} onClick={() => setOverlay(!overlay)}><ScanFace size={18}/></button>
          </div>
          <div className="canvas-pad">
            <motion.div className={"portrait " + (sample ? "sample" : "")}
              initial={reduceMotion ? false : {opacity:0.65}} animate={{opacity:1}} transition={{duration:0.35}}>
              {source && <img className="canvas-image" src={source} alt={sample ? "Illustrative source portrait" : "Source portrait"}/>}
              {result && (view !== "source" && showCompare) && <img className="canvas-image result-image" src={result}
                style={{clipPath:view === "result" ? "none" : "inset(0 0 0 " + compare + "%)"}} alt={sample ? "Illustrative age projection" : "Generated image"}/>}
              {!sample && source && <Alignment src={source} show={overlay && (!showCompare || view !== "result")}
                clip={showCompare && view === "compare" ? compare : null} key={source}/>}
              <span className="frame-corner tl"/><span className="frame-corner tr"/><span className="frame-corner bl"/><span className="frame-corner br"/>
              {(!showCompare || view !== "result") && <div className="canvas-label before"><span/> {sample ? "SOURCE · AGE 32" : "SOURCE"}</div>}
              {showCompare && view !== "source" && <div className="canvas-label after"><span/> {sample ? "PROJECTION · AGE 52" : "PROJECTION"}</div>}
              {showCompare && view === "compare" && <>
                <div className="divider" style={{left: compare + "%"}} aria-hidden="true"><span><ChevronsLeftRight size={19}/></span></div>
                <input className="compare-input" type="range" min={0} max={100} value={compare} aria-label="Source and projection comparison"
                  onChange={event => setCompare(Number(event.currentTarget.value))}/>
              </>}
              {active && <div className="rendering" role="status"><Sparkles size={18}/>{submitting || job?.status === "queued" ? "Preparing render…" : "Rendering and checking identity…"}</div>}
            </motion.div>
          </div>
          <div className="viewer-foot">
            <div className="view-mode" aria-label="Canvas view">
              <button disabled={!showCompare} type="button" aria-pressed={view === "compare"} onClick={() => setView("compare")}><ChevronsLeftRight size={16}/> Split</button>
              <button disabled={!showCompare} type="button" aria-pressed={view === "source"} onClick={() => setView("source")}>Source</button>
              <button disabled={!showCompare} type="button" aria-pressed={view === "result"} onClick={() => setView("result")}>Projection</button>
            </div>
            <div className="viewer-actions">{sample ? <span className="sample-label">SAMPLE PORTRAIT</span> :
              job?.result ? <a className="icon-btn" href={job.result} download="chronomorph-portrait.jpg" aria-label="Download projection"><ArrowDownToLine size={17}/></a> : null}
              {(job || active) && <button type="button" className="icon-btn" onClick={cancel} disabled={!job} aria-label={active ? "Cancel render" : "Clear render"}><X size={17}/></button>}
            </div>
          </div>
        </section>

        <aside className="panel controls">
          <div className="controls-head"><div className="panel-title"><SlidersHorizontal size={18}/><h2>Appearance controls</h2></div>
            <button className="reset-btn" type="button" onClick={reset}><RotateCcw size={13}/> Reset</button></div>
          <div className="controls-body" key={resetId}>
            <div className="control-group"><h3><ScanFace size={15}/> Face &amp; age</h3>
              <Control name="age" label="Target age" min={18} max={80} value={settings.age} update={updateSetting} suffix=" yr"/>
              <Control name="fullness" label="Facial fullness" min={-30} max={30} value={settings.fullness} update={updateSetting} suffix="%" signed/>
              <Control name="definition" label="Muscle &amp; jawline" min={0} max={100} value={settings.definition} update={updateSetting} suffix="%"/>
              <Control name="hydration" label="Skin &amp; hydration" min={0} max={100} value={settings.hydration} update={updateSetting} suffix="%"/>
            </div>
            <div className="control-group"><h3><AudioLines size={15}/> Hair</h3>
              <Control name="hairLength" label="Hair length" min={0} max={100} value={settings.hairLength} update={updateSetting} suffix="%"/>
              <label className="select-control">Hair style <span><select value={settings.hairStyle} onChange={event => updateSetting("hairStyle", event.target.value as Settings["hairStyle"])}>
                <option value="original">Original</option><option value="straight">Straight</option><option value="wavy">Wavy</option><option value="curly">Curly</option>
              </select><ChevronDown size={13}/></span></label>
            </div>
            <div className="control-group"><h3><Camera size={15}/> Studio</h3>
              <Control name="lighting" label="Lighting intensity" min={0} max={100} value={settings.lighting} update={updateSetting} suffix="%"/>
              <label className="select-control">Camera lens <span><select value={settings.lens} onChange={event => updateSetting("lens", event.target.value as Settings["lens"])}>
                <option>35mm</option><option>50mm</option><option>85mm</option>
              </select><ChevronDown size={13}/></span></label>
            </div>
          </div>
          <div className="render-actions">
            {(notice || job?.message) && !login && <p className="notice" role="status">{notice || job?.message}</p>}
            <button className="render-btn" type="button" onClick={run} disabled={active}><Sparkles size={17}/>{active ? "Rendering…" : "Generate prediction"}</button>
            <span><LockKeyhole size={12}/> Identity check on every render</span>
          </div>
        </aside>
      </div>
    </main>
    {info && <Dialog title="Studio info" close={() => setInfo(false)}>
      <p>Upload one to three photos of the same adult. Put the straight-on portrait first, then adjust the appearance controls.</p>
      <p>The sample is an illustration. Real renders show the lowest cosine similarity across the supplied angles and expire five minutes after completion.</p>
      <h3>Setup</h3><p>Configure the loopback Diffusers engine, licensed weights, and operator token using the repository README. Cloud mode also requires a pinned Replicate version and priced ceiling.</p>
    </Dialog>}
    {login && <Dialog title="Unlock studio" close={() => {setLogin(false);setNotice("");}}>
      <form className="login-form" onSubmit={authenticate}>
        <label>Operator token <input name="token" type="password" autoComplete="off" required maxLength={256}/></label>
        {notice && <p className="notice" role="status">{notice}</p>}
        <button className="render-btn" type="submit" disabled={authBusy || !studio.authConfigured}><LockKeyhole size={16}/>{authBusy ? "Unlocking…" : "Unlock studio"}</button>
      </form>
    </Dialog>}
  </div>;
}

function Dialog({title, close, children}: {title: string; close: () => void; children: React.ReactNode}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {dialog.current?.showModal();}, []);
  return <dialog ref={dialog} onCancel={close} aria-label={title}>
    <div className="dialog-body"><div className="dialog-head"><h2>{title}</h2>
      <button className="icon-btn" type="button" aria-label="Close" onClick={close}><X size={18}/></button></div>{children}</div>
  </dialog>;
}
