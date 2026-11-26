"""Run one pinned SDXL + Canny ControlNet + FaceID render profile."""
import base64
from dataclasses import dataclass
from io import BytesIO
import os
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from math_core import ANCHORS, FaceError, cosine, edit_gate, identity_allowed, native_pose, shape_metrics, unit
from release_profile import CONTROLS, load_profile


class Controls(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    age: float = Field(ge=0, le=1)
    fullness: float = Field(ge=-1, le=1)
    definition: float = Field(ge=0, le=1)
    hydration: float = Field(ge=0, le=1)
    hairLength: float = Field(ge=0, le=1)
    hairStyle: Literal["Natural", "Textured", "Sleek"]
    lighting: Literal["Soft studio", "Daylight", "Dramatic"]
    lens: Literal[35, 50, 85]


class RenderInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    images: list[str] = Field(min_length=1, max_length=3)
    controls: Controls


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


def targets(controls):
    result = controls.model_dump()
    result["age"] = 18 + controls.age * 62
    result["hairStyle"] = ("Natural", "Textured", "Sleek").index(controls.hairStyle)
    result["lighting"] = ("Soft studio", "Daylight", "Dramatic").index(controls.lighting)
    return result


def target_frame(image, lens):
    width, height = image.size
    crop_width = min(width, height * .75) / {35: 1.0, 50: 1.07, 85: 1.14}[lens]
    crop_height = crop_width / .75
    left, top = (width - crop_width) / 2, (height - crop_height) * .24
    return image.crop((round(left), round(top), round(left + crop_width), round(top + crop_height))).resize((576, 768), Image.Resampling.LANCZOS)


def appearance(controls):
    cheeks = "lean cheeks" if controls.fullness < -.3 else "full cheeks" if controls.fullness > .3 else "natural cheek volume"
    hair = "short hair" if controls.hairLength < .30 else "long hair" if controls.hairLength > .70 else "medium length hair"
    texture = "hydrated skin" if controls.hydration >= .52 else "matte skin"
    jaw = "defined jaw muscles" if controls.definition > .64 else "soft natural jaw"
    return (f"Photorealistic head and shoulders portrait, same person, adult age {round(18+62*controls.age)}, "
            f"{cheeks}, {jaw}, {texture}, realistic pores, {controls.hairStyle.lower()} {hair}, "
            f"{controls.lighting.lower()} lighting, {controls.lens} mm portrait photography")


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
        from diffusers import ControlNetModel, DDIMScheduler, StableDiffusionXLControlNetImg2ImgPipeline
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
        controlnet = ControlNetModel.from_pretrained(str(root / "controlnet-canny"), torch_dtype=torch.float16,
                                                     local_files_only=True, use_safetensors=True)
        self.pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            str(root / "sdxl"), controlnet=controlnet, torch_dtype=torch.float16,
            local_files_only=True, use_safetensors=True
        )
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.load_ip_adapter(str(root / "faceid"), subfolder="", weight_name="adapter.safetensors",
                                  image_encoder_folder=None, local_files_only=True)
        self.pipe.load_lora_weights(str(root / "faceid"), weight_name="lora.safetensors",
                                    local_files_only=True, adapter_name="faceid")
        self.pipe.to(self.device)
        self.pipe.vae.to(dtype=torch.float32)
        self.pipe.vae.enable_tiling()
        if next(self.pipe.unet.parameters()).device.type != "cuda" or self.pipe.vae.dtype != torch.float32:
            raise RuntimeError("GPU execution or VAE precision mismatch.")

    def feature_image(self, session, image):
        arr = np.asarray(image.resize((224, 224)), dtype=np.float32) / 255
        return session.run(None, {session.get_inputs()[0].name: arr.transpose(2, 0, 1)[None]})[0]

    def measures(self, image):
        values = self.feature_image(self.estimator, image).reshape(-1)
        if values.shape != (9,) or not np.isfinite(values).all():
            raise FaceError("Invalid fidelity verifier output.")
        metrics = dict(zip(CONTROLS, map(float, values[:8]), strict=True))
        if metrics["age"] - self.profile["ageUncertainty"] < 18 or values[8] < self.profile["minimumContentQuality"]:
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
        primary = min(range(len(images)), key=lambda i: (abs(faces[i].pose.yaw), abs(faces[i].pose.pitch), -faces[i].pose.ipd, i))
        return images[primary], faces[primary]

    def preflight(self, data):
        self.references(data)
        return {"accepted": True, "profile": self.profile["digest"]}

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
        shift = (.10 * controls.fullness - .055 * (controls.definition - .5))*cheek
        warped = cv2.remap(image, (x-shift*(x-center)).astype(np.float32), y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return Image.fromarray(cv2.Canny(cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY), 68, 148)).convert("RGB")

    def run(self, data):
        torch = self.torch
        controls = data.controls
        source, source_face = self.references(data)
        primary = target_frame(source, controls.lens)
        frame_face = self.face(primary, conditioning=True)
        edges = self.canny(primary, frame_face.points, frame_face.pose.ipd, controls)
        before = self.measures(primary)
        desired = targets(controls)
        gates = self.profile["fidelityGates"]
        if all(abs(desired[key]-before[key]) < gates[key]["mde"] for key in gates):
            raise FaceError("No requested edit exceeds the minimum detectable effect.")
        embed = torch.from_numpy(frame_face.condition).to(device=self.device, dtype=torch.float16)[None, None, :]
        faceid = torch.cat([torch.zeros_like(embed), embed], dim=0)
        strength, canny, end, identity = .55, .65, .75, .85
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            for attempt in range(2 if self.profile["backend"] == "hip" else 1):
                self.pipe.set_ip_adapter_scale(identity)
                output = self.pipe(
                    prompt=appearance(controls), image=primary, control_image=edges, ip_adapter_image_embeds=[faceid],
                    strength=strength, controlnet_conditioning_scale=canny, control_guidance_end=end,
                    num_inference_steps=30, guidance_scale=6.3,
                    negative_prompt="duplicate face, plastic, severe distortion, different person, blur",
                    generator=torch.Generator(device=self.device).manual_seed(138737 + attempt)
                ).images[0]
                if self.profile["backend"] == "hip" and torch.cuda.max_memory_reserved() > 14500 * 1024**2:
                    raise FaceError("The AMD worker exceeded its VRAM envelope.")
                try:
                    candidate = self.face(output)
                    observed = self.measures(output)
                    rms, ratio = shape_metrics(frame_face.points, frame_face.pose, candidate.points, candidate.pose,
                                               self.profile["minAnchorSpread"])
                except FaceError:
                    break
                similarity = cosine(source_face.verify, candidate.verify)
                failures = edit_gate(before, observed, desired, gates)
                if not identity_allowed(similarity, self.profile["identityMin"], self.profile["copyMax"]):
                    failures.add("identity" if similarity < self.profile["identityMin"] else "copy")
                if rms > self.profile["maxAnchorRms"] or ratio > self.profile["maxRatioDelta"]:
                    failures.add("geometry")
                if np.array_equal(np.asarray(primary), np.asarray(output)):
                    failures.add("copy")
                if not failures:
                    with BytesIO() as encoded:
                        output.save(encoded, format="JPEG", quality=91)
                        return {"jpeg": base64.b64encode(encoded.getvalue()).decode("ascii"), "cosine": similarity,
                                "geometryDrift": ratio, "geometryPassed": True, "fidelityPassed": True,
                                "profile": self.profile["digest"]}
                if failures == {"identity"}:
                    identity = .95
                elif failures == {"geometry"}:
                    canny, end = .75, .85
                elif failures == {"under"}:
                    strength = min(.68, strength + .06)
                else:
                    break
        raise FaceError("No candidate passed the release profile gates.")
