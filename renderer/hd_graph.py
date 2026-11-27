"""Phased SDXL Union Img2Img on the isolated RX 9070 XT."""
import gc
from contextlib import ExitStack
from pathlib import Path
from threading import Event, Thread

import cv2
import numpy as np
import torch
from diffusers import (AutoencoderKL, ControlNetUnionModel, DPMSolverMultistepScheduler,
                       StableDiffusionXLControlNetUnionImg2ImgPipeline, UNet2DConditionModel)
from diffusers.models.attention_processor import IPAdapterAttnProcessor2_0, SlicedAttnProcessor
from PIL import Image
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer, CLIPVisionModelWithProjection

from .hd_hardware import CEILING, MIB, VideoMemory, VideoMemoryError, hip_identity
from .hd_verify import aligned_crop, landmarks, open_detector, open_sface, verify_detail

GPU = torch.device("cuda:0")
CPU = torch.device("cpu")
FACTOR = .13025
FP16 = torch.float16
FP32 = torch.float32
POSITIVE = "photographic portrait, fine natural skin texture, consistent facial features, natural detail"
NEGATIVE = "illustration, plastic skin, altered facial features, heavy retouching, text, artifacts"
ADAPTER = "ip-adapter-plus-face_sdxl_vit-h.safetensors"


class UnionPipeline(StableDiffusionXLControlNetUnionImg2ImgPipeline):
    @property
    def _execution_device(self):
        # VAE deliberately stays on CPU throughout this pipeline call.
        return self.unet.device


def cfg_branch(value, index):
    if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == 2:
        return value[index:index + 1]
    if isinstance(value, dict):
        return {key: cfg_branch(item, index) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cfg_branch(item, index) for item in value)
    return value


def run_cfg_pair(infer, sample, timestep, kwargs):
    # The pinned pipeline batches negative and positive CFG conditions in that
    # order. Run both with the same weights and solver, while reusing workspace.
    return tuple(infer(sample[index:index + 1], timestep, **cfg_branch(kwargs, index))
                 for index in range(2))


class SequentialCfgUnion(ControlNetUnionModel):
    def forward(self, sample, timestep, **kwargs):
        if sample.shape[0] != 2 or kwargs.get("return_dict") is not False:
            return super().forward(sample, timestep, **kwargs)
        (down_negative, mid_negative), (down_positive, mid_positive) = run_cfg_pair(
            super().forward, sample, timestep, kwargs)
        down = [torch.cat((a, b)) for a, b in zip(down_negative, down_positive, strict=True)]
        mid = torch.cat((mid_negative, mid_positive))
        del down_negative, down_positive, mid_negative, mid_positive
        torch.cuda.empty_cache()
        return down, mid


class SequentialCfgUNet(UNet2DConditionModel):
    def forward(self, sample, timestep, **kwargs):
        if sample.shape[0] != 2 or kwargs.get("return_dict") is not False:
            return super().forward(sample, timestep, **kwargs)
        (negative,), (positive,) = run_cfg_pair(super().forward, sample, timestep, kwargs)
        prediction = torch.cat((negative, positive))
        del negative, positive
        torch.cuda.empty_cache()
        return (prediction,)


def local_model(kind, directory, dtype):
    module = kind.from_pretrained(str(directory), local_files_only=True, use_safetensors=True, torch_dtype=dtype)
    module.eval()
    assert_module(module, CPU, dtype)
    return module


def assert_module(model, device, dtype):
    if any(p.device != device or p.dtype != dtype for p in model.parameters()):
        raise RuntimeError("A component device or dtype differs from the graph profile.")

class CpuFp32Linear(torch.nn.Module):
    """Use the pinned Torch build's oneDNN FP32 kernel for CLIP projections."""
    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.bias = original.bias

    def forward(self, value):
        matrix = value.reshape(-1, value.shape[-1]).to_mkldnn()
        output = torch.ops.aten.mkldnn_linear(matrix, self.weight, self.bias).to_dense()
        return output.reshape(*value.shape[:-1], self.weight.shape[0])


def optimize_cpu_encoder(encoder):
    if not torch.backends.mkldnn.is_available():
        raise RuntimeError("The pinned FP32 CPU encoder requires oneDNN.")
    torch.backends.mkldnn.matmul.fp32_precision = "ieee"
    for parent in tuple(encoder.modules()):
        for name, child in parent.named_children():
            if isinstance(child, torch.nn.Linear):
                setattr(parent, name, CpuFp32Linear(child))
    assert_module(encoder, CPU, FP32)
    return encoder


def text_condition(root):
    hidden = []
    for name, tokenizer, model in (("text_encoder", "tokenizer", CLIPTextModel),
                                   ("text_encoder_2", "tokenizer_2", CLIPTextModelWithProjection)):
        directory = root / tokenizer
        tokenizer = CLIPTokenizer(vocab_file=str(directory / "vocab.json"), merges_file=str(directory / "merges.txt"),
                                  pad_token="!" if name == "text_encoder_2" else "<|endoftext|>")
        ids = tokenizer([NEGATIVE, POSITIVE], max_length=77, padding="max_length",
                        truncation=True, return_tensors="pt").input_ids
        encoder = optimize_cpu_encoder(local_model(model, root / name, FP32))
        result = encoder(ids, output_hidden_states=True)
        hidden.append(result.hidden_states[-2])
        if name == "text_encoder_2":
            pooled = result.text_embeds
        del encoder, result
    return torch.cat(hidden, dim=-1), pooled


def image_condition(root, crop):
    encoder = optimize_cpu_encoder(local_model(CLIPVisionModelWithProjection, root / "vision", FP32))
    processor = CLIPImageProcessor()
    inputs = processor(images=crop, return_tensors="pt").pixel_values
    try:
        states = encoder(torch.cat((torch.zeros_like(inputs), inputs)), output_hidden_states=True).hidden_states[-2]
        if states.shape != (2, 257, 1280):
            raise RuntimeError("The ViT-H adapter features have an unexpected shape.")
        return states.unsqueeze(1).contiguous()
    finally:
        inputs.zero_()


def release_gpu():
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()

def load_vae(directory):
    vae = local_model(AutoencoderKL, directory, FP32)
    if not vae.config.force_upcast or abs(vae.config.scaling_factor - FACTOR) > 1e-8:
        raise RuntimeError("Unexpected FP32 VAE contract.")
    # SDXL's own 1024 px threshold would leave the 1024-square frame untiled.
    vae.enable_tiling()
    vae.tile_sample_min_size = 512
    vae.tile_latent_min_size = 64
    # Avoid the fused SDPA dispatch on ragged FP32 tiles under the Windows HIP build.
    vae.set_attn_processor(SlicedAttnProcessor(slice_size=1))
    return vae


class MemoryMonitor:
    def __init__(self):
        domain, bus, device = hip_identity(torch, 0)["pci"]
        if domain != 0:
            raise RuntimeError("The pinned WDDM adapter must be on PCI domain zero.")
        self.source = VideoMemory((bus, device, 0))
        self.stop = Event()
        self.peak = 0
        self.error = None
        self.thread = None

    def __enter__(self):
        try:
            used, _, headroom = self.source.sample()
            if headroom < 1024 or used >= CEILING:
                raise VideoMemoryError("The adapter has insufficient WDDM headroom.")
            # HIP's own memory limit supplements adapter-wide sampling.
            limit = (CEILING - max(1750, used) - 1200) * MIB
            torch.cuda.set_per_process_memory_fraction(min(.95, limit / torch.cuda.get_device_properties(0).total_memory))
            self.thread = Thread(target=self.poll, daemon=True)
            self.thread.start()
            return self
        except BaseException:
            self.source.close()
            raise

    def poll(self):
        while not self.stop.is_set():
            try:
                used, _, _ = self.source.sample()
                self.peak = max(self.peak, used)
                if self.peak > CEILING:
                    raise VideoMemoryError(f"Adapter-wide usage reached {self.peak} MiB against the {CEILING} MiB ceiling.")
                self.stop.wait(.05)
            except Exception as error:
                self.error = error
                self.stop.set()

    def check(self):
        if self.error:
            raise self.error

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.source.close()


def denoise(root, target, crop, controls, depth, progress, seed):
    sdxl = root / "sdxl"
    tokens, pooled = text_condition(sdxl)
    progress("trace CPU text features ready")
    features = image_condition(root, crop)
    progress("trace CPU ViT-H features ready")
    vae = load_vae(sdxl / "vae")
    h, w = target.shape[:2]
    top, left = (1024 - h) // 2, (1024 - w) // 2
    margins = [(top, 1024 - h - top), (left, 1024 - w - left)]

    with ExitStack() as clear_cpu:
        for tensor in (tokens, pooled, features):
            clear_cpu.callback(tensor.zero_)
        memory = clear_cpu.enter_context(MemoryMonitor())
        def enforce_vae_budget():
            reserved = torch.cuda.max_memory_reserved() // MIB
            progress(f"trace FP32 VAE peak reserved MiB={reserved}")
            if torch.cuda.max_memory_reserved() > 4000 * MIB:
                raise VideoMemoryError("The isolated FP32 VAE exceeded its reservation budget.")
            memory.check()

        torch.cuda.reset_peak_memory_stats()
        vae.to(GPU)
        assert_module(vae, GPU, FP32)
        padded = np.pad(target, [*margins, (0, 0)], mode="edge")
        clear_cpu.callback(padded.fill, 0)
        pixel = torch.from_numpy(padded).permute(2, 0, 1).unsqueeze(0).to(GPU, FP32).div_(127.5).sub_(1)
        scaled = vae.encode(pixel).latent_dist.mode().mul(FACTOR)
        if scaled.shape != (1, 4, 128, 128) or not scaled.isfinite().all().item():
            raise RuntimeError("The FP32 VAE emitted an invalid latent.")
        latent_cpu = scaled.to(CPU, FP16)
        clear_cpu.callback(latent_cpu.zero_)
        pixel.zero_()
        scaled.zero_()
        del pixel, scaled
        enforce_vae_budget()
        progress("trace FP32 VAE encode completed")
        vae.to(CPU)
        release_gpu()

        progress("denoising")
        progress("trace loading FP16 denoising graph")
        unet = local_model(SequentialCfgUNet, sdxl / "unet", FP16)
        union = local_model(SequentialCfgUnion, root / "union", FP16)
        if union.config.num_control_type != 8:
            raise RuntimeError("The ProMax graph must expose eight modes.")
        scheduler = DPMSolverMultistepScheduler.from_pretrained(
            str(sdxl / "scheduler"), local_files_only=True, algorithm_type="dpmsolver++", solver_order=2)
        pipe = UnionPipeline(vae, None, None, None, None, unet, union, scheduler, add_watermarker=False)
        pipe.set_progress_bar_config(disable=True)
        pipe.load_ip_adapter(str(root / "adapter"), subfolder="", weight_name=ADAPTER,
                             image_encoder_folder=None, local_files_only=True)
        pipe.set_ip_adapter_scale(.85)
        # A single head's scores fit under the allocator guard. Keep the
        # learned adapter processors on their short cross-attention contexts.
        union.set_attn_processor(SlicedAttnProcessor(slice_size=1))
        unet.set_attn_processor({
            name: processor if isinstance(processor, IPAdapterAttnProcessor2_0) else SlicedAttnProcessor(slice_size=1)
            for name, processor in unet.attn_processors.items()
        })
        unet.to(GPU)
        union.to(GPU)
        assert_module(unet, GPU, FP16)
        assert_module(union, GPU, FP16)
        assert_module(vae, CPU, FP32)
        release_gpu()
        memory.check()
        progress("trace FP16 graph loaded on gfx1201")
        edges = cv2.Canny(padded, 55, 110)
        clear_cpu.callback(edges.fill, 0)
        maps = [Image.fromarray(cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB))]
        modes = [3]
        if depth is not None:
            maps.append(Image.fromarray(cv2.cvtColor(np.pad(depth, margins, mode="edge"), cv2.COLOR_GRAY2RGB)))
            modes.append(1)
        tokens, pooled, features = (tensor.to(GPU, FP16) for tensor in (tokens, pooled, features))
        steps = []

        def step(_, index, timestep, callback):
            memory.check()
            steps.append(int(timestep.item()))
            if index == 0:
                progress("trace first denoising step completed")
            return callback

        # Keep the high-level schedule narrow. Signed edits reach the graph in warped RGB and Canny.
        geometry = max(abs(controls[i]) for i in (0, 2, 3, 4))
        union_scale = .65 + .05 * geometry
        torch.cuda.reset_peak_memory_stats()
        # The Windows HIP fused SDPA backends rejected the Union tensor. Use
        # the math backend for the remaining short adapter attention contexts.
        with sdpa_kernel(SDPBackend.MATH):
            result = pipe(image=latent_cpu.to(GPU), control_image=maps, control_mode=modes,
                          controlnet_conditioning_scale=union_scale, control_guidance_start=0., control_guidance_end=.75,
                          prompt_embeds=tokens[1:2], negative_prompt_embeds=tokens[0:1],
                          pooled_prompt_embeds=pooled[1:2], negative_pooled_prompt_embeds=pooled[0:1],
                          ip_adapter_image_embeds=[features], width=1024, height=1024,
                          original_size=(1024, 1024), target_size=(1024, 1024), crops_coords_top_left=(0, 0),
                          num_inference_steps=30, strength=.55, guidance_scale=5., output_type="latent",
                          generator=torch.Generator(device=GPU).manual_seed(seed),
                          callback_on_step_end=step, callback_on_step_end_tensor_inputs=[]).images
        if (result.shape != (1, 4, 128, 128) or not result.isfinite().all().item() or len(steps) != 16
                or any(a <= b for a, b in zip(steps, steps[1:]))):
            raise RuntimeError("The denoising phase did not follow the specified finite step sequence.")
        print("trace denoise_steps=" + ",".join(map(str, steps)) +
              " torch_allocated_mib=" + str(torch.cuda.max_memory_allocated() // MIB) +
              " torch_reserved_mib=" + str(torch.cuda.max_memory_reserved() // MIB), flush=True)
        latent_cpu.zero_()
        latent_cpu = result.to(CPU, FP32)
        clear_cpu.callback(latent_cpu.zero_)
        for tensor in (result, tokens, pooled, features):
            tensor.zero_()
        del pipe, unet, union, result, tokens, pooled, features, tensor
        release_gpu()

        progress("decoding")
        torch.cuda.reset_peak_memory_stats()
        vae.to(GPU)
        assert_module(vae, GPU, FP32)
        image = vae.decode(latent_cpu.to(GPU).div_(FACTOR), return_dict=False)[0]
        latent_cpu.zero_()
        if not image.isfinite().all().item():
            raise RuntimeError("The FP32 VAE emitted nonfinite pixels.")
        frame = image[0, :, top:top+h, left:left+w].permute(1, 2, 0).clamp(-1, 1).add_(1).mul_(127.5)
        candidate = frame.round_().to(torch.uint8).cpu().numpy().copy()
        image.zero_()
        frame.zero_()
        del image, frame, vae
        enforce_vae_budget()
        release_gpu()
        print(f"trace adapter={memory.source.luid} sampled_peak_mib={memory.peak}", flush=True)
        memory.check()
    return candidate


@torch.inference_mode()
def render(root: Path, source, target, controls, depth, progress, seed):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with open_detector(root / "face_landmarker.task") as detector:
        geometry = landmarks(detector, source)
        crop = aligned_crop(source, geometry[0])
        try:
            candidate = denoise(root, target, crop, controls, depth, progress, seed)
        finally:
            crop.fill(0)
        try:
            progress("verifying")
            session = open_sface(root / "sface.onnx")
            return verify_detail(source, target, candidate, geometry, detector, session,
                                 round(controls[16] * 1000), round(controls[17] * 1000))
        finally:
            candidate.fill(0)
