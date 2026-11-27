"use client";

import {useEffect,useRef,useState,type CSSProperties} from "react";
import {motion,MotionConfig} from "framer-motion";
import {Activity,Aperture,ArrowDownToLine,ChevronDown,Cloud,Cpu,Crosshair,Focus,ImagePlus,Layers3,LockKeyhole,ScanFace,Sparkles,SplitSquareHorizontal,X} from "lucide-react";
import {applyPreset,defaults,display,groups,matrix,normalize,presets,resolveConditioning,type Control,type Controls,type Mode} from "../lib/controls";
import {describeMass,emptyVisit,summarizeIntake,type MassObservation,type Visit} from "../lib/trajectory";
import {inspectPhoto,Viewport,type Analysis,type ViewMode} from "./inspection";

const sample={before:"/demo/reference.webp",after:"/demo/projection.webp"};
type Photo={file:File;url:string;visit:Visit;analysis?:Analysis;stripped?:boolean;problem?:string;mass?:MassObservation};
type Status={spent:number;held:number;cap:number;estimate:number|null;cloudEnabled:boolean;localEnabled:boolean;proof?:string;intakeSession?:string};
type Result={id:string;status:string;mode:Mode;error?:string;referenceIndex?:number;score?:number;geometryRmsPx?:number;geometryPassed?:boolean;baselineAge?:number;estimate?:number};
type Frame={result:Result;before:string;after:string;settings:Controls;time:number};
const dollars=(value:number,precision=2)=>"$"+(value/1_000_000).toFixed(precision);
const expiry=300_000;

function quality(analysis?:Analysis) {
  if (!analysis) return null;
  const {yaw,pitch,roll,ipd,warnings}=analysis.pose;
  return warnings.length ? Math.round(Math.max(0,60-Math.abs(yaw)-Math.abs(pitch)-Math.abs(roll))) :
    Math.round(Math.max(65,100-(Math.abs(yaw)+Math.abs(pitch)+Math.abs(roll))*.9-Math.max(0,140-ipd)*.12));
}
function Slider({field,value,changed,onChange}:{field:Control;value:number;changed:boolean;onChange:(n:number)=>void}) {
  const spec=matrix[field] as {label:string;min:number;max:number;step?:number};
  return <label className="range-field matrix-range"><span className="range-title">
    <span>{spec.label}{changed&&<sup title="Conflict limit applied">·</sup>}</span><output>{display(field,value)}</output>
  </span><input type="range" min={spec.min} max={spec.max} step={spec.step??1} value={value}
    style={{"--fill":(100*(value-spec.min)/(spec.max-spec.min))+"%"} as CSSProperties}
    onChange={e=>onChange(+e.target.value)} aria-valuetext={display(field,value)}/></label>;
}

export default function Studio() {
  const [photos,setPhotos]=useState<Photo[]>([]);
  const [active,setActive]=useState(0);
  const [mode,setMode]=useState<Mode>("demo");
  const [view,setView]=useState<ViewMode>("wipe");
  const [controls,setControls]=useState(defaults);
  const [settled,setSettled]=useState(defaults);
  const [expanded,setExpanded]=useState("age");
  const [status,setStatus]=useState<Status>();
  const [history,setHistory]=useState<Frame[]>([]);
  const [selected,setSelected]=useState("");
  const [busy,setBusy]=useState("");
  const [notice,setNotice]=useState("");
  const [consent,setConsent]=useState(false);
  const [drop,setDrop]=useState(false);
  const [manualAge,setManualAge]=useState<number>();
  const [apparent,setApparent]=useState<number>();
  const [sampleAnalysis,setSampleAnalysis]=useState<Analysis>();
  const [sampleInspection,setSampleInspection]=useState("");
  const [intakeOpen,setIntakeOpen]=useState(false);
  const file=useRef<HTMLInputElement>(null);
  const token=useRef<string|undefined>(undefined);
  const lock=useRef(false);
  const urls=useRef(new Set<string>());
  const request=useRef<AbortController|undefined>(undefined);
  const current=photos[active]??photos[0];
  const frame=history.find(entry=>entry.result.id===selected);
  const timeline=summarizeIntake(photos.map(photo=>photo.visit));
  const attached=photos.some(photo=>photo.visit.ageMonths!==null || photo.visit.capture!=="unknown" || photo.mass!==undefined);
  const rawBaseline=timeline.baseline??manualAge;
  const deltaBaseline=rawBaseline??apparent;
  const ageDelta=deltaBaseline===undefined?null:controls.age-deltaBaseline;
  const normalized=resolveConditioning(normalize(controls));
  const sampleMode=photos.length===0&&!frame;
  const before=view==="mesh"?(current?.url??sample.before):frame?.before??photos[0]?.url??sample.before;
  const after=frame?.after??(sampleMode?sample.after:undefined);
  const comparableMass=timeline.comparable ? describeMass(
    [...photos].filter(x=>x.visit.ageMonths!==null).sort((a,b)=>a.visit.ageMonths!-b.visit.ageMonths!)[0]?.mass,
    timeline.latest===undefined?undefined:photos[timeline.latest].mass
  ):null;

  async function refresh() {
    try {
      const response=await fetch("/api/studio",{cache:"no-store",headers:{"X-Studio-Intent":"boot",...(token.current?{"X-Intake-Session":token.current}:{})}});
      if(response.ok) {
        const data=await response.json() as Status;
        token.current=data.intakeSession;
        setStatus(data);
      }
    } catch { /* Keep the last verified snapshot while offline. */ }
  }
  useEffect(()=>{
    const initial=window.setTimeout(()=>void refresh(),0);
    const timer=window.setInterval(()=>void refresh(),5000);
    return ()=>{window.clearTimeout(initial);window.clearInterval(timer);};
  },[]);
  useEffect(()=>{
    const timer=window.setTimeout(()=>setSettled(controls),150);
    return ()=>window.clearTimeout(timer);
  },[controls]);
  useEffect(()=>{
    const owned=urls.current;
    return ()=>{request.current?.abort();for(const url of owned) URL.revokeObjectURL(url);};
  },[]);
  useEffect(()=>{
    const timer=window.setInterval(()=>setHistory(entries=>entries.filter(entry=>entry.time+expiry>Date.now())),3500);
    return ()=>window.clearInterval(timer);
  },[]);
  useEffect(()=>{
    const referenced=new Set([...photos.map(photo=>photo.url),...history.flatMap(entry=>[entry.before,entry.after])]);
    for(const url of urls.current) if(!referenced.has(url)){URL.revokeObjectURL(url);urls.current.delete(url);}
  },[photos,history]);

  function urlFor(blob:Blob) {
    const url=URL.createObjectURL(blob);
    urls.current.add(url);
    return url;
  }
  function showMesh() {
    setView("mesh");
    if(current||sampleAnalysis)return;
    setSampleInspection("Detecting face…");
    void inspectPhoto(sample.before).then(value=>{
      setSampleAnalysis(value);setSampleInspection(value.points.length+" points · synthetic reference");
    }).catch(error=>setSampleInspection(error instanceof Error?error.message:"Mesh unavailable."));
  }
  function addPhotos(list:FileList) {
    if(lock.current || !list.length)return;
    const incoming=[...list];
    if(photos.length+incoming.length>3){setNotice("Keep up to three reference photos.");return;}
    if(incoming.some(photo=>!["image/jpeg","image/png","image/webp"].includes(photo.type)||photo.size>8*1024*1024)){
      setNotice("Choose a still JPG, PNG, or WebP of up to 8 MB.");return;
    }
    const additions=incoming.map(item=>({file:item,url:urlFor(item),visit:{...emptyVisit}}));
    setPhotos([...photos,...additions]);
    setActive(photos.length);
    setSelected("");
    setApparent(undefined);
    setNotice("");
    for(const addition of additions) void inspectPhoto(addition.url).then(value=>{
      setPhotos(items=>items.map(item=>item.url===addition.url?{...item,analysis:value}:item));
    }).catch(error=>{
      setPhotos(items=>items.map(item=>item.url===addition.url?{...item,problem:error instanceof Error?error.message:"Mesh unavailable."}:item));
    });
  }
  function patchPhoto(index:number,change:(photo:Photo)=>Photo) {
    setPhotos(items=>items.map((photo,i)=>i===index?change(photo):photo));
  }
  function removePhoto(index:number) {
    setPhotos(items=>items.filter((_,i)=>i!==index));setActive(0);setSelected("");setApparent(undefined);
  }
  const headers=()=>({"X-Studio-Proof":status?.proof??"",...(token.current?{"X-Intake-Session":token.current}:{})});

  async function render(inspect=false) {
    if(lock.current||!photos.length||!status?.proof)return;
    if(mode==="cloud"&&attached){setNotice("Clear temporal and measurement context before cloud submission.");return;}
    lock.current=true;
    const controller=new AbortController();
    request.current=controller;setNotice("");setBusy(inspect?"Measuring reference…":"Preparing render…");
    const body=new FormData();
    body.set("mode",inspect?"local":mode);
    body.set("controls",JSON.stringify(controls));
    body.set("consent",consent?"yes":"no");
    if(!inspect&&token.current&&photos.some(photo=>photo.visit.ageMonths!==null || photo.visit.capture==="matched-declared")) {
      body.set("intake",JSON.stringify({version:1,visits:photos.map(photo=>photo.visit)}));
    }
    for(const photo of photos) body.append("photos",photo.file);
    const opts={signal:controller.signal,cache:"no-store" as const};
    const activeHeaders=headers();
    async function read(path:string,init?:RequestInit) {
      const response=await fetch(path,{...opts,...init,headers:{...activeHeaders,...init?.headers}});
      const value=await response.json();
      if(!response.ok)throw new Error(value.error??"Studio request failed.");
      return value;
    }
    try {
      const start=await read("/api/studio"+(inspect?"?inspect=1":""),{method:"POST",body,headers:{"Idempotency-Key":crypto.randomUUID()}});
      setPhotos(items=>items.map(photo=>({...photo,stripped:true})));
      if(inspect){setApparent(start.baselineAge);return;}
      let result=start as Result;
      while(result.status==="queued"||result.status==="running"){
        setBusy(result.status==="queued"?"Preparing render…":"Rendering…");
        await new Promise(resolve=>window.setTimeout(resolve,850));
        result=await read("/api/studio/"+result.id);
      }
      if(result.status!=="succeeded")throw new Error(result.error??"The render did not produce an accepted result.");
      const photo=await fetch("/api/studio/"+result.id+"?photo",{...opts,headers:activeHeaders});
      if(!photo.ok)throw new Error("The output could not be retrieved.");
      const after=urlFor(await photo.blob());
      const source=photos[result.referenceIndex??0]??photos[0];
      setHistory(existing=>[{result,before:source.url,after,settings:controls,time:Date.now()},...existing.filter(x=>x.result.id!==result.id)].slice(0,8));
      setSelected(result.id);setView("wipe");setApparent(result.baselineAge??apparent);
    } catch(error) {
      if(!controller.signal.aborted)setNotice(error instanceof Error?error.message:"Render failed.");
    } finally {lock.current=false;setBusy("");void refresh();}
  }

  async function clearIntake() {
    if(lock.current)return;
    try {
      if(token.current&&status?.proof) {
        const response=await fetch("/api/studio",{method:"DELETE",headers:headers()});
        if(!response.ok)throw new Error("Private history could not be cleared. Try again.");
      }
      setPhotos(items=>items.map(photo=>({...photo,visit:{...emptyVisit},mass:undefined})));
      setManualAge(undefined);setApparent(undefined);setHistory([]);setSelected("");setConsent(false);setNotice("");
    } catch(error) {setNotice(error instanceof Error?error.message:"Could not clear the session.");}
  }

  function download(url:string,name:string) {
    const link=document.createElement("a");link.href=url;link.download=name;link.click();
  }
  async function exportFrame(format:"jpg"|"png"|"json") {
    if(!frame)return;
    let blob:Blob|null=null;
    if(format==="jpg"){download(frame.after,"chronomorph.jpg");return;}
    if(format==="json"){
      blob=new Blob([JSON.stringify({version:2,engine:frame.result.mode,controls:frame.settings,
        conditioning:resolveConditioning(normalize(frame.settings)).effective},null,2)],{type:"application/json"});
    } else {
      const image=new Image();image.src=frame.after;await image.decode();
      const canvas=document.createElement("canvas");canvas.width=image.naturalWidth;canvas.height=image.naturalHeight;
      canvas.getContext("2d")?.drawImage(image,0,0);
      blob=await new Promise(resolve=>canvas.toBlob(resolve,"image/png"));
      canvas.width=0;canvas.height=0;
    }
    if(!blob)return;
    const url=URL.createObjectURL(blob);download(url,"chronomorph."+format);window.setTimeout(()=>URL.revokeObjectURL(url),1200);
  }

  const available=mode==="demo"||(mode==="local"?status?.localEnabled:status?.cloudEnabled&&consent&&!attached);
  const spent=status?(status.spent+status.held):0;
  const estimate=mode==="cloud"?status?.estimate:0;
  const reference=frame?.result.referenceIndex??timeline.latest??0;

  return <MotionConfig reducedMotion="user"><header className="topbar"><div className="top-inner">
    <a className="brand" href="#studio"><span className="brand-mark"><ScanFace size={22}/></span>ChronoMorph<span className="brand-studio">Studio</span></a>
    <div className="engine-select" aria-label="Rendering engine">
      {([{id:"demo",label:"Preview",icon:Aperture},{id:"local",label:"Local RX 9070 XT",icon:Cpu},{id:"cloud",label:"Cloud API",icon:Cloud}] as const).map(option=>
        <button key={option.id} type="button" aria-pressed={mode===option.id} className={mode===option.id?"on":""}
          onClick={()=>{setMode(option.id);setNotice("");}} disabled={Boolean(busy)}><option.icon size={15}/>{option.label}</button>)}
    </div>
  </div></header>
  <motion.main id="studio" className="shell flagship" initial={{opacity:0,y:5}} animate={{opacity:1,y:0}}>
    <section className="intro v2-intro">
      <div><div className="eyebrow"><span/> CHRONOMORPH STUDIO / V2.0</div><h1>Portrait Studio<span>.</span></h1></div>
      <div className="ledger-hud"><div><span>Cloud committed</span><strong>{dollars(spent)} / $500.00</strong></div>
        <progress aria-label="Cloud budget committed" value={Math.min(500_000_000,spent)} max={500_000_000}/>
        <small>{status?dollars(status.held)+" held":"Ledger connecting"}</small></div>
    </section>
    <div className="workbench">
      <div className="workspace">
        <section className="surface viewer">
          <div className="panel-head v2-panel"><div className="panel-label"><span className="icon-tile"><Layers3 size={17}/></span><div>
            <h2>Inspection viewport</h2><p>{sampleMode?"Synthetic example":frame?.result.mode==="demo"?"Deterministic preview":frame?"Verified projection":"Reference preview"}</p>
          </div></div><div className="view-picker">
            <button type="button" aria-pressed={view==="wipe"} className={view==="wipe"?"on":""} onClick={()=>setView("wipe")}><SplitSquareHorizontal size={15}/>Wipe</button>
            <button type="button" aria-pressed={view==="dual"} className={view==="dual"?"on":""} onClick={()=>setView("dual")}><Layers3 size={15}/>Dual</button>
            <button type="button" aria-pressed={view==="mesh"} className={view==="mesh"?"on":""} onClick={showMesh}><Crosshair size={15}/>Mesh</button>
          </div></div>
          <Viewport mode={view} before={before} after={after} analysis={current?.analysis??(sampleMode?sampleAnalysis:undefined)}
            analysisStatus={current?(current.problem??(current.analysis?"478 points · cyan anchors / amber tissue":"Detecting face…")):sampleInspection}/>
          <div className="viewer-foot telemetry">
            <div className="metric"><span className="metric-icon"><LockKeyhole size={17}/></span><div><span>Identity Lock</span>
              <strong>{frame?.result.score===undefined?"—":(100*frame.result.score).toFixed(1)+"%"}</strong></div></div>
            <div className="metric"><span className="metric-icon teal"><Focus size={17}/></span><div><span>Anchor RMS · px</span>
              <strong>{frame?.result.geometryRmsPx===undefined?"—":frame.result.geometryRmsPx.toFixed(2)+" px"}</strong></div></div>
            <div className="metric"><span className="metric-icon"><Activity size={17}/></span><div><span>Estimated render</span>
              <strong>{(frame?.result.estimate??estimate)==null?"—":dollars((frame?.result.estimate??estimate)!,3)}</strong></div></div>
            {frame&&<div className="export-bar" aria-label="Export render">
              <ArrowDownToLine size={15}/>{(["png","jpg","json"] as const).map(type=><button key={type} type="button" onClick={()=>void exportFrame(type).catch(()=>setNotice("Export failed."))}>{type==="jpg"?"JPEG":type.toUpperCase()}</button>)}
            </div>}
          </div>
        </section>
        <section className="surface references v2-references">
          <div className="panel-label"><span className="icon-tile"><Focus size={17}/></span><div><h2>References</h2><p>One to three photos of the same adult</p></div></div>
          <div className="reference-grid">
            {/* Object URLs are private and ephemeral. */}
            {/* eslint-disable @next/next/no-img-element */}
            {photos.map((photo,index)=><div className={"ref-card"+(index===active?" active":"")} key={photo.url}>
              <button type="button" className="ref-open" aria-label={"Inspect reference "+(index+1)} onClick={()=>{setActive(index);setView("mesh");}}>
                <img src={photo.url} alt=""/><span>Ref {index+1}<small>{quality(photo.analysis)===null?"Pose —":"Pose "+quality(photo.analysis)+"/100"}</small></span>
              </button><small>{index===reference?(frame?"100% conditioning":"Primary candidate"):(frame?"Verification":"Secondary")}</small>
              <small>{photo.stripped?"EXIF stripped":"EXIF pending"}</small>
              <button type="button" disabled={Boolean(busy)} className="ref-remove" aria-label={"Remove reference "+(index+1)} onClick={()=>removePhoto(index)}><X size={14}/></button>
            </div>)}
            {photos.length<3&&<button type="button" className={"drop"+(drop?" dragging":"")} disabled={Boolean(busy)}
              onClick={()=>file.current?.click()} onDragOver={e=>{e.preventDefault();setDrop(true);}} onDragLeave={()=>setDrop(false)}
              onDrop={e=>{e.preventDefault();setDrop(false);addPhotos(e.dataTransfer.files);}}><ImagePlus size={19}/><span><strong>Add photos</strong><small>Drop or browse · up to 8 MB each</small></span></button>}
            <input hidden ref={file} type="file" multiple accept="image/jpeg,image/png,image/webp" onChange={event=>{if(event.target.files)addPhotos(event.target.files);event.target.value="";}}/>
          </div>
        </section>
        <section className="surface references"><div className="panel-head compact"><div className="panel-label"><span className="icon-tile"><LockKeyhole size={16}/></span>
          <div><h2>Private timeline</h2><p>Optional adult capture ages and recorded mass</p></div></div>
          <button type="button" className="small-button" aria-expanded={intakeOpen} onClick={()=>setIntakeOpen(!intakeOpen)}>{intakeOpen?"Collapse":"Open timeline"}</button>
        </div>
        {intakeOpen&&<div className="timeline-body">
          {photos.length===0?<p>Add reference photos to enter capture information.</p>:photos.map((photo,index)=><fieldset key={photo.url} disabled={Boolean(busy)}>
            <legend>Reference {index+1}</legend><div className="timeline-grid">
              <label>Age at capture (years)<input type="number" min={18} max={120} step={.1} value={photo.visit.ageMonths===null?"":photo.visit.ageMonths/12}
                onChange={e=>{const n=e.target.valueAsNumber;patchPhoto(index,p=>({...p,visit:{...p.visit,ageMonths:Number.isFinite(n)?Math.round(n*12):null}}));}}/></label>
              <label>Age uncertainty (months)<input type="number" min={0} max={24} step={1} value={photo.visit.uncertaintyMonths}
                onChange={e=>{const n=e.target.valueAsNumber;patchPhoto(index,p=>({...p,visit:{...p.visit,uncertaintyMonths:Number.isFinite(n)?n:0}}));}}/></label>
              <label>Recorded mass (kg)<input type="number" min={25} max={450} step={.1} value={photo.mass?.kg??""}
                onChange={e=>{const n=e.target.valueAsNumber;patchPhoto(index,p=>({...p,mass:Number.isFinite(n)?{kg:n,errorKg:p.mass?.errorKg??.5,source:p.mass?.source??"other"}:undefined}));}}/></label>
              {photo.mass&&<label>Mass uncertainty (kg)<input type="number" min={.1} max={10} step={.1} value={photo.mass.errorKg}
                onChange={e=>{const n=e.target.valueAsNumber;patchPhoto(index,p=>p.mass&&Number.isFinite(n)?{...p,mass:{...p.mass,errorKg:n}}:p);}}/></label>}
              <label className="check-field"><input type="checkbox" checked={photo.visit.capture==="matched-declared"}
                onChange={e=>{const checked=e.target.checked;patchPhoto(index,p=>({...p,visit:{...p.visit,capture:checked?"matched-declared":"unknown"}}));}}/>Matched capture setup</label>
              {photo.mass&&<label className="check-field"><input type="checkbox" checked={photo.mass.source==="same-scale"}
                onChange={e=>{const checked=e.target.checked;patchPhoto(index,p=>p.mass?{...p,mass:{...p.mass,source:checked?"same-scale":"other"}}:p);}}/>Same scale</label>}
            </div>
          </fieldset>)}
          <p>{timeline.comparable?"Declared comparable pair · ≥12 months after uncertainty":"No qualifying declared interval"}{comparableMass?" · Observed mass "+comparableMass:""}</p>
          <p>Mass stays in this browser. Capture ages can select a local reference when operator authentication is configured. These observations do not forecast future changes.</p>
          <button type="button" className="small-button" disabled={Boolean(busy)} onClick={()=>void clearIntake()}>Clear timeline and history</button>
        </div>}</section>
        <section className="surface references history-panel"><div className="panel-label"><span className="icon-tile"><Layers3 size={17}/></span>
          <div><h2>Session renders</h2><p>{history.length?"Select a frame for comparison":"Finished renders appear here for five minutes"}</p></div></div>
          {history.length>0&&<div className="history-strip">{history.map(entry=><button type="button" key={entry.result.id} className={selected===entry.result.id?"active":""}
            onClick={()=>{setSelected(entry.result.id);setView("wipe");}}><img src={entry.after} alt=""/><span>{entry.result.mode} · {entry.settings.age} yrs</span></button>)}</div>}
        </section>
      </div>
      <aside className="surface controls flagship-controls">
        <div className="panel-head"><div className="panel-label"><span className="icon-tile"><Sparkles size={16}/></span><div><h2>Studio Matrix</h2><p>16 appearance controls</p></div></div></div>
        <div className="matrix-presets">{presets.map((preset,index)=><button type="button" key={preset.name} disabled={Boolean(busy)||(preset.years!==undefined&&rawBaseline===undefined)}
          onClick={()=>{const value=applyPreset(index,controls,rawBaseline);if(value)setControls(value);}}>{preset.name}</button>)}</div>
        <div className="baseline-strip"><label>Declared baseline<input type="number" min={18} max={120} value={manualAge??""} placeholder="Age"
          onChange={e=>{const n=e.target.valueAsNumber;setManualAge(n>=18&&n<=120?n:undefined);}}/></label>
          <span>{ageDelta===null?"Δ age —":(ageDelta>=0?"+":"")+ageDelta.toFixed(1)+" yrs"+(rawBaseline===undefined?" vs estimate":"")}</span>
          {status?.localEnabled&&photos.length>0&&<button className="small-button" type="button" disabled={Boolean(busy)} onClick={()=>void render(true)}>Estimate apparent age</button>}
          {apparent!==undefined&&<small>Apparent age ≈ {apparent.toFixed(0)} yrs</small>}
        </div>
        <fieldset className="matrix-body" disabled={Boolean(busy)}><legend className="sr-only">Portrait controls</legend>
          {groups.map(group=><section className="matrix-group" key={group.id}>
            <button type="button" className="group-trigger" aria-expanded={expanded===group.id} onClick={()=>setExpanded(expanded===group.id?"":group.id)}>
              <span>{group.title}</span><span>{group.fields.length}<ChevronDown size={15}/></span></button>
            <div className="group-fields" hidden={expanded!==group.id}>{group.fields.map(field=><Slider key={field} field={field} value={controls[field]}
              changed={normalized.clipped.includes(field)} onChange={n=>setControls({...controls,[field]:n})}/>)}
              {group.id==="optics"&&<small>{normalized.keyFill.toFixed(1)}:1 key-to-fill · {normalized.focalMm} mm virtual focal length</small>}</div>
          </section>)}
        </fieldset>
        <div className="output-actions">
          {normalized.clipped.length>0&&<p className="matrix-warning">Conflict limits: {normalized.clipped.map(field=>matrix[field].label).join(", ")}</p>}
          {mode==="local"&&!status?.localEnabled&&<p className="notice">Approved local Union model and release profile required.</p>}
          {mode==="cloud"&&(attached?<p className="notice">Clear the private timeline before using cloud.</p>:status?.cloudEnabled?
            <label className="check-field"><input type="checkbox" checked={consent} onChange={e=>setConsent(e.target.checked)}/>Send these photos to Replicate</label>
            :<p className="notice">Approved Replicate policy and Union worker required.</p>)}
          {notice&&<p className="notice" role="alert">{notice}</p>}
          <button className="render-button" type="button" onClick={()=>void render()}
            disabled={Boolean(busy)||!photos.length||!status?.proof||!available||settled!==controls}><Sparkles size={17}/>
            {busy|| (mode==="demo"?"Render aesthetic preview":"Render projection")}</button>
          <p className="action-note"><LockKeyhole size={12}/>{mode==="demo"?"Free · deterministic studio preview":mode==="local"?"Local Diffusers · no provider charge":"Pinned cloud adapter"}</p>
        </div>
      </aside>
    </div><footer><span>ChronoMorph Studio</span><span>Appearance scenarios</span></footer>
  </motion.main></MotionConfig>;
}
