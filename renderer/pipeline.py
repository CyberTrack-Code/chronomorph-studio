"""Run one pinned SDXL + Canny ControlNet + FaceID render profile."""
import base64
from dataclasses import dataclass
from io import BytesIO
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from conditioning import Controls, conditioning_windows, focal_mm, kelvin, resolve, targets

from math_core import (ANCHORS, MAX_CRANIAL_RMS, FaceError, cosine, edit_gate, identity_allowed,
                       native_pose, reference_separation, shape_metrics, unit)
from release_profile import CONTROLS, load_profile


class RenderInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    images: list[str] = Field(min_length=1, max_length=3)
    controls: Controls
    primaryIndex: int | None = Field(default=None, ge=0, le=2)


@dataclass
class Face:
    points: np.ndarray
    pose: object
    verify: np.ndarray
    condition: np.ndarray | None


def image_from_text(text: str) -> Image.Image:
    if len(text) > 3_400_000:
        raise FaceError("A normalized reference is too large.")
    with Image.open(BytesIO(base64.b64decode(text, validate=True)), formats=["JPEG"]) as source:
        w, h = source.size
        if not 128 <= min(w, h) <= max(w, h) <= 1280 or max(w, h) / min(w, h) > 8:
            raise FaceError("Reference dimensions are invalid.")
        return source.convert("RGB")


def target_frame(image, lens):
    width, height = image.size
    crop_width = min(width, height * .75) / {24: 1.0, 50: 1.06, 85: 1.13, 135: 1.22}[lens]
    crop_height = crop_width / .75
    left, top = (width - crop_width) / 2, (height - crop_height) * .24
    return image.crop((round(left), round(top), round(left + crop_width), round(top + crop_height))).resize((576, 768), Image.Resampling.LANCZOS)


def appearance(v):
    hair = ("buzz cut", "short hair", "medium hair", "long hair", "shoulder-length hair")[round(v.hairLength*4)]
    beard = ("clean shaven", "light stubble", "short beard", "full beard")[round(v.facialHair*3)]
    degree = lambda value, low, high: low if value < -.2 else high if value > .2 else "natural"
    return (
        f"Photographic adult aged {round(18+67*v.age)}, {hair}, {beard}, {round(100*v.silver)} percent silver hair, "
        f"{degree(v.hairDensity,'mature receding hairline','dense hairline')} hair density, "
        f"{degree(v.elasticity,'fine lines and soft skin','supple skin')} texture, "
        f"{degree(v.fullness,'lean','full')} cheeks, {degree(v.definition,'soft','defined')} jaw, "
        f"{degree(v.neck,'soft','toned')} neck, {degree(v.brow,'relaxed','toned')} brow, "
        f"{degree(v.hydration,'matte','hydrated')} pores, {degree(v.tan,'lighter','tanned')} complexion, "
        f"{degree(v.fatigue,'rested','tired')} under eyes, {focal_mm(v)} mm framing, {kelvin(v)} K key light, "
        f"{round(100*v.grain)} percent photographic grain, authentic facial anatomy"
    )


def grade(image, controls, seed):
    pixels = np.asarray(image, dtype=np.float32)
    warm = (5600 - kelvin(controls)) / 4200
    y, x = np.mgrid[:image.height, :image.width].astype(np.float32)
    key = np.clip((.58 - x / image.width) * (.045 + .13 * abs(warm)), -.12, .12)
    cheeks = np.exp(-((x/image.width-.5)/.32)**2 - ((y/image.height-.50)/.34)**2)
    under_eye = np.exp(-((x/image.width-.50)/.24)**2 - ((y/image.height-.42)/.055)**2)
    pixels *= (1 + key + cheeks * (.045*controls.hydration - .085*controls.tan) - under_eye*.055*controls.fatigue)[...,None]
    pixels *= np.array([1+.11*warm, 1., 1-.15*warm], dtype=np.float32)
    if controls.grain:
        rng = np.random.default_rng(seed)
        pixels += rng.normal(0, 5*controls.grain, (image.height,image.width,1)).astype(np.float32)
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def gpu_health():
    import torch
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("AMD HIP device required.")
    props = torch.cuda.get_device_properties(0)
    arch = str(getattr(props, "gcnArchName", "")).split(":")[0]
    if "9070 XT" not in props.name or arch != "gfx1201":
        raise RuntimeError("Unexpected GPU device or architecture.")
    expected_uuid = os.environ.get("STUDIO_GPU_UUID")
    if expected_uuid and str(getattr(props, "uuid", "")) != expected_uuid:
        raise RuntimeError("GPU UUID mismatch.")
    a = torch.ones((256, 256), dtype=torch.float16, device="cuda:0")
    if not bool(torch.isfinite(a @ a).all()):
        raise RuntimeError("AMD HIP canary failed.")
    torch.cuda.synchronize()


class Pipeline:
    def __init__(self, cloud=False):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import cv2
        import mediapipe as mp
        import onnxruntime as ort
        import torch
        from diffusers import ControlNetUnionModel, DDIMScheduler, StableDiffusionXLControlNetUnionImg2ImgPipeline
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        from insightface.app import FaceAnalysis

        if cloud:
            if not torch.cuda.is_available() or torch.version.hip:
                raise RuntimeError("This cloud profile requires NVIDIA CUDA.")
        else:
            gpu_health()
        self.cv2, self.mp, self.torch = cv2, mp, torch
        self.device = "cuda:0"
        root = Path(os.environ["CHRONOMORPH_MODELS"]).resolve()
        self.profile = load_profile(root)
        import diffusers
        runtime = self.profile["runtime"]
        if runtime["diffusers"] != diffusers.__version__ or runtime["torch"] != torch.__version__:
            raise RuntimeError("Signed matrix runtime is incompatible.")
        self.dtype = torch.bfloat16 if runtime["dtype"] == "bfloat16" and torch.cuda.is_bf16_supported() else torch.float16
        if str(self.dtype).split(".")[-1] != runtime["dtype"]:
            raise RuntimeError("Signed GPU dtype is unavailable.")
        self.depth_processor = AutoImageProcessor.from_pretrained(root / "depth", local_files_only=True, trust_remote_code=False)
        self.depth_model = AutoModelForDepthEstimation.from_pretrained(root / "depth", local_files_only=True, trust_remote_code=False, use_safetensors=True).eval()
        if self.profile["backend"] != ("cuda" if cloud else "hip"):
            raise RuntimeError("Release backend mismatch.")
        model_root = root / "insightface"
        provider = ["CPUExecutionProvider"]
        def analysis(name):
            if not (model_root / "models" / name).is_dir():
                raise RuntimeError("InsightFace assets must be provisioned offline.")
            model = FaceAnalysis(name=name, root=str(model_root), providers=provider, allowed_modules=["detection", "recognition"])
            model.prepare(ctx_id=-1, det_size=(640, 640))
            return model

        self.conditioner = analysis(self.profile["conditioner"])
        self.verifier = analysis(self.profile["verifier"])
        self.estimator = ort.InferenceSession(str(root / "fidelity.onnx"), providers=provider)
        self.skin = ort.InferenceSession(str(root / "skin.onnx"), providers=provider)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(root / "face_landmarker.task")),
            num_faces=2, output_facial_transformation_matrixes=True, output_face_blendshapes=True
        )
        self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        controlnet = ControlNetUnionModel.from_pretrained(str(root / "controlnet-union"), torch_dtype=self.dtype,
                                                     local_files_only=True, use_safetensors=True)
        self.pipe = StableDiffusionXLControlNetUnionImg2ImgPipeline.from_pretrained(
            str(root / "sdxl"), controlnet=controlnet, torch_dtype=self.dtype, variant="fp16",
            local_files_only=True, use_safetensors=True
        )
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.load_ip_adapter(str(root / "faceid"), subfolder="", weight_name="adapter.safetensors",
                                  image_encoder_folder=None, local_files_only=True)
        self.pipe.load_lora_weights(str(root / "faceid"), weight_name="lora.safetensors",
                                    local_files_only=True, adapter_name="faceid")
        self.pipe.vae.to(dtype=torch.float32)
        if runtime["offload"] == "model":
            self.pipe.enable_model_cpu_offload(gpu_id=0, device="cuda")
        else:
            self.pipe.to(self.device)
        self.pipe.vae.enable_tiling()
        if (runtime["offload"] == "resident" and next(self.pipe.unet.parameters()).device.type != "cuda") or self.pipe.vae.dtype != torch.float32:
            raise RuntimeError("GPU execution or VAE precision mismatch.")

    def feature_image(self, session, image):
        arr = np.asarray(image.resize((224, 224)), dtype=np.float32) / 255
        return session.run(None, {session.get_inputs()[0].name: arr.transpose(2, 0, 1)[None]})[0]

    def measures(self, image):
        values = self.feature_image(self.estimator, image).reshape(-1)
        if values.shape != (17,) or not np.isfinite(values).all():
            raise FaceError("Invalid fidelity verifier output.")
        metrics = dict(zip(CONTROLS, map(float, values[:16]), strict=True))
        if metrics["age"] - self.profile["ageUncertainty"] < 18 or values[16] < self.profile["minimumContentQuality"]:
            raise FaceError("Age or image quality gate failed.")
        return metrics

    def face(self, image, *, conditioning=False):
        pixels = np.array(image, dtype=np.uint8)
        bgr = self.cv2.cvtColor(pixels, self.cv2.COLOR_RGB2BGR)
        try:
            mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=pixels)
            data = self.landmarker.detect(mp_image)
            matched = self.verifier.get(bgr)
            if len(data.face_landmarks) != 1 or len(matched) != 1 or not data.face_blendshapes:
                raise FaceError("Expected exactly one visible face.")
            points = np.asarray([(p.x * image.width, p.y * image.height) for p in data.face_landmarks[0]])
            pose = native_pose(data.facial_transformation_matrixes[0], points)
            expression = {entry.category_name: entry.score for entry in data.face_blendshapes[0]}
            limits = self.profile["neutrality"]
            for name in ("jawOpen", "cheekPuff", "mouthPucker", "eyeBlinkLeft", "eyeBlinkRight"):
                if not 0 <= expression.get(name, -1) <= limits[name]:
                    raise FaceError("Expression must be neutral.")
            left, right = expression.get("mouthSmileLeft", -1), expression.get("mouthSmileRight", -1)
            if min(left, right) < 0 or abs(left - right) > limits["smileAsymmetry"] or max(left, right) > limits["smile"]:
                raise FaceError("Expression must be neutral.")
            adapted = self.conditioner.get(bgr) if conditioning else []
            if conditioning and len(adapted) != 1:
                raise FaceError("Conditioning face mismatch.")
            return Face(points, pose, unit(matched[0].embedding), unit(adapted[0].embedding) if conditioning else None)
        finally:
            bgr.fill(0)
            pixels.fill(0)

    def references(self, data):
        images = [image_from_text(item) for item in data.images]
        faces = [self.face(image) for image in images]
        for i, first in enumerate(faces):
            if any(cosine(first.verify, second.verify) < self.profile["referenceMin"] for second in faces[i+1:]):
                raise FaceError("Reference identities do not agree.")
        for image in images:
            self.measures(image)
        primary = data.primaryIndex
        if primary is None:
            primary = min(range(len(images)), key=lambda i: (
                abs(faces[i].pose.yaw), abs(faces[i].pose.pitch), -reference_separation(faces[i].points), i
            ))
        if primary >= len(images):
            raise FaceError("Reference slot is outside the submitted photos.")
        return images[primary], faces[primary], primary

    def preflight(self, data):
        self.fresh()
        source, _, _ = self.references(data)
        return {"accepted": True, "profile": self.profile["digest"], "baselineAge": self.measures(source)["age"]}

    def fresh(self):
        if int(time.time()) >= self.profile["expires"]:
            raise FaceError("The signed profile has expired.")

    def relative_depth(self, image):
        torch = self.torch
        inp = self.depth_processor(images=image, return_tensors="pt")
        with torch.inference_mode():
            depth = self.depth_model(**inp).predicted_depth[:,None]
            depth = torch.nn.functional.interpolate(depth, size=image.size[::-1], mode="bicubic", align_corners=False)
        values = depth[0,0].float().cpu().numpy()
        if not np.isfinite(values).all():
            raise FaceError("Invalid depth evidence.")
        low, high = np.percentile(values, [2,98])
        if high-low <= 1e-6:
            raise FaceError("Depth could not be normalized.")
        return Image.fromarray((255*np.clip((values-low)/(high-low),0,1)).astype(np.uint8)).convert("RGB")

    def canny(self, primary, points, ipd, controls):
        cv2 = self.cv2
        image = np.asarray(primary)
        h, w = image.shape[:2]
        y, x = np.mgrid[:h, :w].astype(np.float32)
        center, nose = points[2]
        lateral, vertical = (x-center)/ipd, (y-nose)/ipd
        cheek = np.exp(-((np.abs(lateral)-.51)/.25)**2 - ((vertical-.27)/.29)**2)
        visible = self.feature_image(self.skin, primary).reshape(224, 224)
        if not np.isfinite(visible).all():
            raise FaceError("Invalid visible skin mask.")
        cheek *= cv2.resize(visible, (w, h)) >= self.profile["skinThreshold"]
        for index in ANCHORS:
            ax, ay = points[index]
            cheek[(x-ax)**2+(y-ay)**2 < (.12*ipd)**2] = 0
        neck = np.exp(-((lateral)/.62)**2 - ((vertical-.74)/.24)**2)
        brow = np.exp(-((np.abs(lateral)-.29)/.20)**2 - ((vertical+.48)/.15)**2)
        fixed = np.zeros((h,w), dtype=bool)
        for index in ANCHORS:
            ax, ay = points[index]
            fixed |= (x-ax)**2+(y-ay)**2 < (.14*ipd)**2
        shift = (.10*controls.fullness - .055*controls.definition)*cheek + .04*controls.neck*neck - .025*controls.brow*brow
        shift[fixed] = 0
        warped = cv2.remap(image, (x-shift*(x-center)).astype(np.float32), y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return Image.fromarray(cv2.Canny(cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY), 68, 148)).convert("RGB")

    def run(self, data):
        torch = self.torch
        self.fresh()
        controls = resolve(data.controls)
        source, source_face, reference_index = self.references(data)
        primary = target_frame(source, focal_mm(controls))
        frame_face = self.face(primary, conditioning=True)
        edges = self.canny(primary, frame_face.points, 1.5 * reference_separation(frame_face.points), controls)
        depth = self.relative_depth(primary)
        before = self.measures(primary)
        desired = targets(controls)
        gates = self.profile["fidelityGates"]
        if all(abs(desired[key]-before[key]) < gates[key]["mde"] for key in gates):
            raise FaceError("No requested edit exceeds the minimum detectable effect.")
        embed = torch.from_numpy(frame_face.condition).to(device=self.device, dtype=self.dtype)[None, None, :]
        faceid = torch.cat([torch.zeros_like(embed), embed], dim=0)
        strength = .48 + .10 * abs((targets(controls)["age"] - before["age"])/67) + .04 * abs(controls.fullness)
        identity, geometry_retry = .85, False
        if self.profile["backend"] == "hip" and torch.cuda.mem_get_info()[0] < 1_200_000_000:
            raise FaceError("Insufficient free device memory.")
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            for attempt in range(2 if self.profile["backend"] == "hip" else 1):
                self.pipe.set_ip_adapter_scale(identity)
                output = self.pipe(
                    prompt=appearance(controls), image=primary, control_image=[depth, edges], ip_adapter_image_embeds=[faceid],
                    strength=strength, **conditioning_windows(controls, geometry_retry),
                    num_inference_steps=30, guidance_scale=6.3,
                    negative_prompt="duplicate face, plastic, severe distortion, different person, blur",
                    generator=torch.Generator(device=self.device).manual_seed(138737 + attempt)
                ).images[0]
                if self.profile["backend"] == "hip" and torch.cuda.max_memory_reserved() > 14500 * 1024**2:
                    raise FaceError("The AMD worker exceeded its VRAM envelope.")
                output = grade(output, controls, 3040 + attempt)
                try:
                    candidate = self.face(output)
                    observed = self.measures(output)
                    rms, worst_residual = shape_metrics(frame_face.points, frame_face.pose, candidate.points, candidate.pose,
                                               self.profile["minAnchorSpread"])
                except FaceError:
                    break
                similarity = cosine(source_face.verify, candidate.verify)
                failures = edit_gate(before, observed, desired, gates)
                if not identity_allowed(similarity, self.profile["identityMin"], self.profile["copyMax"]):
                    failures.add("identity" if similarity < self.profile["identityMin"] else "copy")
                if rms > min(MAX_CRANIAL_RMS, self.profile["maxAnchorRms"]) or worst_residual > self.profile["maxHeldOutResidual"]:
                    failures.add("geometry")
                if np.array_equal(np.asarray(primary), np.asarray(output)):
                    failures.add("copy")
                if not failures:
                    with BytesIO() as encoded:
                        output.save(encoded, format="JPEG", quality=91)
                        return {"jpeg": base64.b64encode(encoded.getvalue()).decode("ascii"), "cosine": similarity,
                                "geometryDrift": worst_residual, "geometryRmsPx": rms * reference_separation(frame_face.points),
                                "baselineAge": before["age"], "referenceIndex": reference_index,
                                "geometryPassed": True, "fidelityPassed": True,
                                "profile": self.profile["digest"]}
                if failures == {"identity"}:
                    identity = .95
                elif failures == {"geometry"}:
                    geometry_retry = True
                elif failures == {"under"}:
                    strength = min(.68, strength + .06)
                else:
                    break
        raise FaceError("No candidate passed the release profile gates.")
