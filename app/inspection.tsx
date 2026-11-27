"use client";

import { useState, type PointerEvent } from "react";
import { ChevronsLeftRight, ZoomIn } from "lucide-react";
import { analyzePose } from "../lib/pose";
import { cranialProxies, irisDiagnostics } from "../lib/cranial-alignment";

export type Analysis = {points: {x:number;y:number}[]; width:number;height:number; pose:ReturnType<typeof analyzePose>};
export type ViewMode = "wipe" | "dual" | "mesh";
const stable = new Set<number>(cranialProxies);
const gaze = new Set<number>(irisDiagnostics);
let detector: Promise<import("@mediapipe/tasks-vision").FaceLandmarker> | undefined;

export async function inspectPhoto(src: string): Promise<Analysis> {
  detector ??= import("@mediapipe/tasks-vision").then(async ({FaceLandmarker,FilesetResolver}) =>
    FaceLandmarker.createFromOptions(await FilesetResolver.forVisionTasks("/vision"),{
      baseOptions:{modelAssetPath:"/vision/face_landmarker.task"},runningMode:"IMAGE",numFaces:2,outputFacialTransformationMatrixes:true
    })).catch(error => { detector=undefined; throw error; });
  const image=new Image();
  image.src=src;
  await image.decode();
  const result=(await detector).detect(image);
  if (result.faceLandmarks.length!==1) throw new Error(result.faceLandmarks.length?"Use a reference with exactly one face.":"No face detected.");
  const matrix=result.facialTransformationMatrixes[0];
  if (!matrix || matrix.rows!==4 || matrix.columns!==4) throw new Error("Pose unavailable.");
  const points=result.faceLandmarks[0];
  const width=image.naturalWidth, height=image.naturalHeight;
  return {points,width,height,pose:analyzePose(matrix.data,points,width,height)};
}

export function Viewport({mode,before,after,analysis,analysisStatus}: {
  mode:ViewMode; before:string; after?:string; analysis?:Analysis; analysisStatus:string
}) {
  const [split,setSplit]=useState(50);
  const [zoom,setZoom]=useState(1);
  const [pan,setPan]=useState({x:50,y:50});
  const [pointer,setPointer]=useState({x:50,y:50});
  const normalized = (event:PointerEvent<HTMLDivElement>) => {
    const bounds=event.currentTarget.getBoundingClientRect();
    return {x:100*(event.clientX-bounds.left)/bounds.width,y:100*(event.clientY-bounds.top)/bounds.height};
  };
  const limit = (x:number) => Math.max(0,Math.min(100,x));
  function move(event:PointerEvent<HTMLDivElement>) {
    const next=normalized(event);
    setPointer({x:limit(next.x),y:limit(next.y)});
    if(event.buttons===1) setPan({x:limit(next.x),y:limit(next.y)});
  }
  function tile(src:string|undefined,label:string) {
    return <div className="dual-tile" onPointerMove={move} onPointerDown={event=>{
      event.currentTarget.setPointerCapture(event.pointerId); move(event);
    }}>
      {src ? <div className="dual-photo" style={{backgroundImage:'url("'+src+'")',backgroundPosition:pan.x+"% "+pan.y+"%"}} role="img" aria-label={label}/>
        : <div className="empty-canvas">Render a projection to compare</div>}
      <span className="image-label before">{label}</span>
      {src && zoom>1 && <span className="lens-loupe" aria-hidden="true" style={{
        left:pointer.x+"%",top:pointer.y+"%",backgroundImage:'url("'+src+'")',
        backgroundPosition:pointer.x+"% "+pointer.y+"%",backgroundSize:(zoom*100)+"%"
      }}/>}
    </div>;
  }
  if(mode==="dual") return <div className="dual-wrapper">
    <div className="dual-viewport">{tile(before,"REFERENCE")}{tile(after,"PROJECTION")}</div>
    <div className="zoom-bar"><ZoomIn size={15}/><span>Loupe</span>
      {[1,2,4].map(level=><button key={level} type="button" className={zoom===level?"on":""}
        aria-pressed={zoom===level} onClick={()=>setZoom(level)}>{level}×</button>)}
      <button type="button" onClick={()=>{setPan({x:50,y:50});setPointer({x:50,y:50});}}>Center</button>
      <label className="pan-keyboard">Pan X<input type="range" min={0} max={100} value={pan.x} onChange={e=>setPan({...pan,x:+e.target.value})}/></label>
      <label className="pan-keyboard">Pan Y<input type="range" min={0} max={100} value={pan.y} onChange={e=>setPan({...pan,y:+e.target.value})}/></label>
    </div>
  </div>;
  /* Private object URLs cannot use the optimization endpoint. */
  /* eslint-disable @next/next/no-img-element */
  return <div className={"viewport v2-viewport"+(mode==="mesh"?" showing-mesh":"")}>
    {mode==="wipe" && after ? <>
      <img src={after} alt="Projection portrait"/>
      <img src={before} alt="Reference portrait" style={{clipPath:"inset(0 "+(100-split)+"% 0 0)"}}/>
      <div className="compare-line" style={{left:split+"%"}}><span><ChevronsLeftRight size={22}/></span></div>
      <input type="range" className="compare-input" aria-label="Compare reference and projection" value={split} min={0} max={100} onChange={e=>setSplit(+e.target.value)}/>
      <span className="image-label before">BEFORE</span><span className="image-label after">AFTER</span>
    </> : <>
      <img src={before} alt="Reference portrait"/><span className="image-label before">REFERENCE</span>
      {mode==="mesh" && analysis && <svg className="mesh-overlay v2-mesh" viewBox={"0 0 "+analysis.width+" "+analysis.height} preserveAspectRatio="xMidYMid slice" aria-hidden="true">
        {analysis.points.map((point,index)=><circle className={stable.has(index)?"anchor-dot":"tissue-dot"} key={index}
          r={stable.has(index)?3.8:gaze.has(index)?2.6:1.65} cx={point.x*analysis.width} cy={point.y*analysis.height}/>)}
      </svg>}
      {mode==="mesh" && <div className={"image-caption"+(analysis?.pose.warnings.length?" pose-warning":"")} role="status">
        {analysis && <div className="pose-values">
          <span>Yaw {analysis.pose.yaw.toFixed(1)}°</span><span>Pitch {analysis.pose.pitch.toFixed(1)}°</span>
          <span>Roll {analysis.pose.roll.toFixed(1)}°</span><span>IPD {analysis.pose.ipd.toFixed(0)} px</span>
        </div>}
        {analysisStatus}{analysis?.pose.warnings.length ? <div>{analysis.pose.warnings.join(" · ")}</div> : null}
      </div>}
    </>}
  </div>;
}
