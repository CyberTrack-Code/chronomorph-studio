"use client";

import {useEffect, useRef, useState} from "react";
import type {FaceLandmarker, NormalizedLandmark} from "@mediapipe/tasks-vision";

let model: Promise<FaceLandmarker> | undefined;
function getModel() {
  return model ??= (async () => {
    const {FilesetResolver, FaceLandmarker} = await import("@mediapipe/tasks-vision");
    const fileset = await FilesetResolver.forVisionTasks("/vision/wasm");
    return FaceLandmarker.createFromOptions(fileset, {
      baseOptions: {modelAssetPath: "/vision/face_landmarker.task"},
      runningMode: "IMAGE", numFaces: 2, minFaceDetectionConfidence: 0.6,
    });
  })().catch(error => {model = undefined; throw error;});
}
const contour = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109,10];
function distance(a: NormalizedLandmark, b: NormalizedLandmark, w: number, h: number) {
  return Math.hypot((a.x-b.x)*w, (a.y-b.y)*h);
}
function draw(canvas: HTMLCanvasElement, points: NormalizedLandmark[], w: number, h: number) {
  canvas.width = w;
  canvas.height = h;
  const context = canvas.getContext("2d");
  if (!context) return;
  context.fillStyle = "rgba(110,255,207,.65)";
  context.strokeStyle = "rgba(129,255,215,.67)";
  context.lineWidth = Math.max(1, w / 550);
  context.beginPath();
  contour.forEach((index, i) => {
    const {x,y} = points[index];
    if (!i) context.moveTo(x*w,y*h);
    else context.lineTo(x*w,y*h);
  });
  context.stroke();
  for (const {x,y} of points.slice(0,468)) {
    context.beginPath();
    context.arc(x*w, y*h, Math.max(0.7, w/580), 0, 2*Math.PI);
    context.fill();
  }
}

export default function Alignment({src, show, clip}: {src: string; show: boolean; clip: number | null}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [label, setLabel] = useState("Analyzing portrait…");
  useEffect(() => {
    let canceled = false;
    const target = canvas.current;
    const timer = setTimeout(async () => {
      let scaled: HTMLCanvasElement | undefined;
      try {
        const image = new Image();
        image.src = src;
        await image.decode();
        if (canceled) return;
        const scale = Math.min(1, 768 / Math.max(image.naturalWidth, image.naturalHeight));
        scaled = document.createElement("canvas");
        const w = scaled.width = Math.round(image.naturalWidth * scale);
        const h = scaled.height = Math.round(image.naturalHeight * scale);
        scaled.getContext("2d")?.drawImage(image, 0, 0, w, h);
        const landmarker = await getModel();
        if (canceled) return;
        const {faceLandmarks} = landmarker.detect(scaled);
        if (faceLandmarks.length !== 1 || faceLandmarks[0].length < 468) {
          setLabel("Use a clear photo with one face");
          return;
        }
        const points = faceLandmarks[0];
        const eyeSpan = distance(points[33], points[263], w, h);
        if (eyeSpan < 12) {setLabel("Move closer to the camera"); return;}
        const width = distance(points[234], points[454], w, h) / eyeSpan;
        const lower = distance(points[1], points[152], w, h) / eyeSpan;
        if (target) draw(target, points, w, h);
        setLabel("468 points · Width " + width.toFixed(2) + " · Lower face " + lower.toFixed(2));
      } catch {
        if (!canceled) setLabel("Face overlay unavailable");
      } finally {
        if (scaled) scaled.width = scaled.height = 0;
      }
    }, 140);
    return () => {
      canceled = true;
      clearTimeout(timer);
      if (target) target.width = target.height = 0;
    };
  }, [src]);
  return <>
    <canvas ref={canvas} className="face-canvas" hidden={!show} aria-hidden="true"
      style={clip === null ? undefined : {clipPath:"inset(0 " + (100-clip) + "% 0 0)"}} />
    {show && <span className="alignment-label" role="status">{label}</span>}
  </>;
}
