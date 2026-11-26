"""MediaPipe geometry, ArcFace verification, and SD 1.5 FaceID rendering."""

import json
import os
from hashlib import file_digest
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from contracts import InputError
from PIL import Image


def checked_assets():
    root = Path(os.environ["STUDIO_MODEL_ROOT"]).resolve()
    if os.environ.get("STUDIO_MODEL_RIGHTS") not in {"research", "licensed"}:
        raise RuntimeError("Set the model rights declaration.")
    manifest = json.loads((root / "sha256.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not manifest:
        raise RuntimeError("The model manifest is empty.")
    assets = set(root.glob("**/*"))
    for asset in assets:
        if asset.is_symlink():
            raise RuntimeError("Use an immutable model directory without symlinks.")
    files = {asset.relative_to(root).as_posix() for asset in assets if asset.is_file()}
    if files - {"sha256.json"} != manifest.keys():
        raise RuntimeError("The model manifest must cover every asset.")
    for file, digest in manifest.items():
        with (root / file).open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != digest:
                raise RuntimeError("Model checksum mismatch.")
    return root


def structural_ratios(points):
    eye_span = np.linalg.norm(points[33] - points[263])
    if not np.isfinite(eye_span) or eye_span < 16:
        raise InputError("Face is too small or occluded.")
    width = np.linalg.norm(points[234] - points[454])
    lower = np.linalg.norm(points[1] - points[152])
    return float(width / eye_span), float(lower / eye_span)


class Analyzer:
    def __init__(self, root):
        import mediapipe as mp
        from insightface.app import FaceAnalysis

        self.mp = mp
        path = root / "models" / "arcface"
        if len(list(path.glob("*.onnx"))) != 2:
            raise RuntimeError("The arcface pack must contain one detector and one recognizer.")
        self.arcface = FaceAnalysis(name="arcface", root=str(root),
                                    allowed_modules=["detection", "recognition"],
                                    providers=["CPUExecutionProvider"])
        if set(self.arcface.models) != {"detection", "recognition"}:
            raise RuntimeError("ArcFace detector and recognizer are required.")
        self.arcface.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=0.60)
        self.mesh = mp.tasks.vision.FaceLandmarker.create_from_options(
            mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(root / "face_landmarker.task")),
                num_faces=2, min_face_detection_confidence=0.60,
                min_face_presence_confidence=0.60,
            )
        )

    def inspect(self, image):
        rgb = np.asarray(image)
        faces = self.arcface.get(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), max_num=0)
        mesh = self.mesh.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        if len(faces) != 1 or len(mesh.face_landmarks) != 1 or len(mesh.face_landmarks[0]) < 468:
            raise InputError("Each image requires one clear face.")
        face = faces[0]
        if min(face.bbox[2:] - face.bbox[:2]) < 64:
            raise InputError("The face is too small.")
        vector = np.asarray(face.normed_embedding, dtype=np.float32)
        if vector.shape != (512,) or not np.all(np.isfinite(vector)) or np.linalg.norm(vector) < 0.99:
            raise InputError("The face embedding is invalid.")
        points = np.array([(p.x * image.width, p.y * image.height) for p in mesh.face_landmarks[0][:468]],
                          dtype=np.float32)
        if not np.all(np.isfinite(points)):
            raise InputError("Face geometry is invalid.")
        # The two independent detectors must refer to the same image region.
        x, y = points[1]
        left, top, right, bottom = face.bbox
        if not left <= x <= right or not top <= y <= bottom:
            raise InputError("Face detectors did not agree.")
        return vector, points, structural_ratios(points)


def controls(image, points, ratios, settings):
    rgb = np.asarray(image)
    height, width = rgb.shape[:2]
    y, x = np.mgrid[:height, :width].astype(np.float32)
    nose_x, nose_y = points[1]
    span = max(16.0, float(np.linalg.norm(points[234] - points[454])))
    fullness = settings["fullness"] / 30
    definition = (settings["definition"] - 50) / 50
    hydration = (settings["hydration"] - 50) / 50
    light = (settings["lighting"] - 50) / 50
    cheek = np.exp(-((x - nose_x) / (0.53 * span)) ** 2 -
                   ((y - (nose_y + 0.17 * span)) / (0.40 * span)) ** 2)
    relative_width = float(np.clip(ratios[0] / 1.8, 0.8, 1.2))
    lower_axis = float(np.clip(ratios[1] / 0.65, 0.65, 1.35))
    jaw_weight = np.clip((y - nose_y) / (0.45 * span * lower_axis), 0, 1) * cheek
    map_x = x - (x - nose_x) * (0.20 * fullness * cheek - 0.12 * definition * jaw_weight) / relative_width
    shaped = cv2.remap(rgb, map_x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    mask = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(points.astype(np.int32)), 255)
    soft = cv2.GaussianBlur(mask, (0, 0), max(2, span * 0.035)).astype(np.float32)[:, :, None] / 255
    smooth = cv2.bilateralFilter(shaped, 7, 28, 15).astype(np.float32)
    shaded = shaped.astype(np.float32) + (smooth - shaped) * (0.45 * hydration * soft)
    gradient = 1 + 0.13 * light * (1 + (nose_x - x) / max(width, 1))
    shaded = np.uint8(np.clip(shaded * gradient[:, :, None], 0, 255))
    gray = cv2.cvtColor(shaped, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 65, 140)
    # Keep geometric conditioning focused on the face so hair and lighting remain editable.
    edges = cv2.bitwise_and(edges, cv2.dilate(mask, np.ones((13, 13), np.uint8)))
    return Image.fromarray(shaded), Image.fromarray(cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB))


class Renderer:
    def __init__(self, root, analyzer):
        import torch
        from diffusers import (
            ControlNetModel,
            DDIMScheduler,
            StableDiffusionControlNetImg2ImgPipeline,
        )

        self.analyzer = analyzer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        controlnet = ControlNetModel.from_pretrained(root / "controlnet", torch_dtype=self.dtype,
                                                    local_files_only=True, use_safetensors=True)
        self.pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
            root / "sd15", controlnet=controlnet, torch_dtype=self.dtype,
            local_files_only=True, use_safetensors=True,
        )
        if self.pipe.safety_checker is None:
            raise RuntimeError("The base model must include its safety checker.")
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.load_ip_adapter(str(root / "faceid"), subfolder="", weight_name="faceid.safetensors",
                                  image_encoder_folder=None, local_files_only=True)
        self.pipe.to(self.device)
        self.pipe.set_progress_bar_config(disable=True)

    def render(self, images, settings):
        prepared = []
        for image in images:
            factor = min(1, 768 / max(image.size))
            size = tuple(max(64, round(side * factor / 8) * 8) for side in image.size)
            prepared.append(image.resize(size, Image.Resampling.LANCZOS))
        records = [self.analyzer.inspect(image) for image in prepared]
        try:
            for first, second in combinations(records, 2):
                if float(np.dot(first[0], second[0])) < 0.5:
                    raise InputError("Reference faces differ.")
            mean = np.mean([item[0] for item in records], axis=0)
            mean /= np.linalg.norm(mean)
            vectors = self.torch.from_numpy(mean.copy())[None, None, None, :]
            vectors = self.torch.cat([self.torch.zeros_like(vectors), vectors]).to(self.device, self.dtype)
            mean.fill(0)
            initial, control = controls(prepared[0], records[0][1], records[0][2], settings)
            edit = max(abs(settings["age"] - 40) / 40, abs(settings["fullness"]) / 30,
                       abs(settings["hairLength"] - 50) / 50)
            strength = 0.34 + 0.20 * edit
            self.pipe.set_ip_adapter_scale(0.78 + 0.13 * edit)
            hair_length = "short" if settings["hairLength"] < 33 else "long" if settings["hairLength"] > 66 else "medium length"
            hair = settings["hairStyle"]
            hair = "original texture" if hair == "original" else hair
            light = "soft diffuse" if settings["lighting"] < 34 else "directional studio" if settings["lighting"] > 66 else "balanced studio"
            contrast = "strong jaw and muscle definition" if settings["definition"] > 65 else "natural facial definition"
            skin = "hydrated natural skin texture" if settings["hydration"] > 60 else "natural matte skin texture"
            shape = "lean face" if settings["fullness"] < -10 else "fuller cheeks" if settings["fullness"] > 10 else "natural facial fullness"
            prompt = (f"Photorealistic portrait of the same adult at age {settings['age']}, {shape}, "
                      f"{contrast}, {skin}, {hair_length} hair with {hair}, {light} light, "
                      f"{settings['lens']} portrait lens. Natural face, same person, same pose.")
            with self.torch.inference_mode():
                result = self.pipe(prompt=prompt, image=initial, control_image=control,
                                   ip_adapter_image_embeds=[vectors], strength=strength,
                                   controlnet_conditioning_scale=0.85 - 0.17 * edit,
                                   guidance_scale=5.0, num_inference_steps=32,
                                   negative_prompt="distorted face, extra people, collage, illustration")
            if any(result.nsfw_content_detected or []):
                raise InputError("Generated content failed the model filter.")
            return result.images[0]
        finally:
            for vector, points, _ in records:
                vector.fill(0)
                points.fill(0)
