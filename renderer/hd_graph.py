"""Phased SDXL Union Img2Img on the isolated RX 9070 XT."""
import gc
import json
import math
from contextlib import ExitStack
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import cv2
import numpy as np
import torch
from accelerate.hooks import ModelHook, add_hook_to_module
from diffusers import (AutoencoderKL, ControlNetUnionModel, DPMSolverMultistepScheduler,
                       StableDiffusionXLControlNetUnionImg2ImgPipeline, UNet2DConditionModel)
from diffusers.models.attention import BasicTransformerBlock
from diffusers.models.attention_processor import IPAdapterAttnProcessor2_0, SlicedAttnProcessor
from PIL import Image
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer, CLIPVisionModelWithProjection
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .hd_hardware import CEILING, MIB, VideoMemory, VideoMemoryError, hip_identity
from .hd_verify import aligned_crop, landmarks, open_detector, open_sface, verify_detail
from .math_core import FaceError

GPU = torch.device("cuda:0")
CPU = torch.device("cpu")
FACTOR = .13025
FP16 = torch.float16
FP32 = torch.float32
POSITIVE = "photographic portrait, fine natural skin texture, consistent facial features, natural detail"
NEGATIVE = "illustration, plastic skin, altered facial features, heavy retouching, text, artifacts"
ADAPTER = "ip-adapter-plus-face_sdxl_vit-h.safetensors"
NOMINAL_STEPS = 30
STRENGTH = .30
LATENT_DETAIL = .25
MIN_RENDER_BUDGET_MIB = 6144


class UnionPipeline(StableDiffusionXLControlNetUnionImg2ImgPipeline):
    @property
    def _execution_device(self):
        # The VAE stays on CPU and the denoisers take turns on the discrete GPU.
        return GPU


class UnetBlockPlacement(ModelHook):
    """Run one spatial UNet block on the adapter while retaining its original CPU weights."""

    def __init__(self, module):
        self.module = module
        self.weights = module.state_dict()
        self.on_gpu = False

    def pre_forward(self, module, *args, **kwargs):
        self.on_gpu = True
        module.to(GPU, non_blocking=True, memory_format=torch.channels_last)
        assert_module(module, GPU, FP16)
        return args, kwargs

    def post_forward(self, _module, output):
        self.release()
        return output

    def release(self):
        if not self.on_gpu:
            return
        # Match the lifetime of this block's borrowed weights to its kernels.
        torch.cuda.synchronize()
        self.module.load_state_dict(self.weights, assign=True)
        self.on_gpu = False
        torch.cuda.empty_cache()


class DenoiserPlacement(ModelHook):
    """Keep at most one denoising model resident on the GPU between forwards."""
    def __init__(self, unet, union):
        self.active = None
        self.unet = unet
        self.cpu_weights = {module: module.state_dict() for module in (unet, union)}
        self.staged = [UnetBlockPlacement(block) for block in (*unet.down_blocks, unet.mid_block, *unet.up_blocks)]
        for stage in self.staged:
            add_hook_to_module(stage.module, stage)
        self.projections = [child for name, child in unet.named_children()
                            if name not in ("down_blocks", "mid_block", "up_blocks")]
        if tuple(unet.parameters(recurse=False)) or tuple(unet.buffers(recurse=False)):
            raise RuntimeError("The pinned UNet has state outside its staged blocks and projections.")

    def pre_forward(self, module, *args, **kwargs):
        if self.active is not module:
            self.release()
            self.active = module
            for resident in self.projections if module is self.unet else (module,):
                resident.to(GPU, non_blocking=True, memory_format=torch.channels_last)
                assert_module(resident, GPU, FP16)
        return args, kwargs

    def release(self):
        if self.active is not None:
            if self.active is self.unet:
                for stage in self.staged:
                    stage.release()
            # Inference leaves the weights unchanged. Restore the CPU tensors
            # directly instead of copying several GiB back across PCIe.
            self.active.load_state_dict(self.cpu_weights[self.active], assign=True)
            self.active.to(CPU)
            self.active = None
            torch.cuda.synchronize()
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()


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
    precision = {"dtype" if kind.__module__.startswith("transformers.") else "torch_dtype": dtype}
    module = kind.from_pretrained(str(directory), local_files_only=True, use_safetensors=True, **precision)
    module.eval()
    assert_module(module, CPU, dtype)
    return module


def assert_module(model, device, dtype):
    if any(p.device != device or p.dtype != dtype for p in model.parameters()) or any(
            b.device != device or (b.is_floating_point() and b.dtype != dtype) for b in model.buffers()):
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


def cpu_vision_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **_):
    if module.training or dropout or attention_mask is not None or any(
            tensor.device != CPU or tensor.dtype != FP32 or tensor.requires_grad for tensor in (query, key, value)):
        raise RuntimeError("ViT-H attention requires unmasked CPU FP32 inference.")
    q, k, v = (tensor.numpy() for tensor in (query, key, value))
    # The Windows ROCm Torch wheel's CPU SDPA is slow for the full ViT-H
    # shape. Batched FP32 GEMMs compute the same scaled softmax attention.
    scores = np.matmul(q, k.swapaxes(-1, -2))
    maxima = normalizer = attended = None
    try:
        scores *= np.float32(scaling)
        maxima = scores.max(axis=-1, keepdims=True)
        scores -= maxima
        np.exp(scores, out=scores)
        normalizer = scores.sum(axis=-1, keepdims=True)
        scores /= normalizer
        attended = np.matmul(scores, v)
        return torch.from_numpy(attended.swapaxes(1, 2).copy()), None
    finally:
        scores.fill(0)
        if maxima is not None:
            maxima.fill(0)
        if normalizer is not None:
            normalizer.fill(0)
        if attended is not None:
            attended.fill(0)


def image_condition(root, crop):
    encoder = optimize_cpu_encoder(local_model(CLIPVisionModelWithProjection, root / "vision", FP32))
    ALL_ATTENTION_FUNCTIONS.register("chronomorph_cpu_fp32", cpu_vision_attention)
    encoder.vision_model.config._attn_implementation = "chronomorph_cpu_fp32"
    processor = CLIPImageProcessor()
    inputs = processor(images=crop, return_tensors="pt").pixel_values
    try:
        states = encoder(torch.cat((torch.zeros_like(inputs), inputs)), output_hidden_states=True).hidden_states[-2]
        if states.shape != (2, 257, 1280):
            raise RuntimeError("The ViT-H adapter features have an unexpected shape.")
        return states.unsqueeze(1).contiguous()
    finally:
        inputs.zero_()


def gpu_condition(tensor):
    if tensor.device != CPU or tensor.dtype != FP32 or tensor.requires_grad:
        raise RuntimeError("Expected detached CPU FP32 conditioning.")
    result = tensor.detach().to(GPU, FP16)
    tensor.zero_()
    return result


def control_images(padded, depth, margins):
    maps = []
    try:
        edges = cv2.Canny(padded, 55, 110)
        try:
            maps.append(Image.fromarray(edges).convert("RGB"))
        finally:
            edges.fill(0)
        if depth is not None:
            measured = np.pad(depth, margins, mode="edge")
            try:
                maps.append(Image.fromarray(measured).convert("RGB"))
            finally:
                measured.fill(0)
        return maps
    except BaseException:
        clear_control_images(maps)
        raise
    finally:
        padded.fill(0)


def clear_control_images(maps):
    for image in maps:
        image.paste(0, (0, 0, *image.size))
        image.close()


def release_gpu(*, clear_blas=False):
    torch.cuda.synchronize()
    gc.collect()
    if clear_blas:
        # In the pinned HIP build, empty_cache does not release BLAS workspace
        # buffers that are still attached to a handle or stream.
        torch._C._cuda_clearCublasWorkspaces()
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


def decode_frame(vae, latent, rectangle):
    top, left, height, width = rectangle
    gpu_latent = latent.to(GPU, memory_format=torch.channels_last)
    latent.zero_()
    try:
        image = vae.decode(gpu_latent, return_dict=False)[0]
    finally:
        gpu_latent.zero_()
        del gpu_latent
    try:
        if not image.isfinite().all().item():
            raise RuntimeError("The FP32 VAE emitted nonfinite pixels.")
        frame = image[0, :, top:top+height, left:left+width].permute(1, 2, 0).clamp(-1, 1).add_(1).mul_(127.5)
        try:
            return frame.round_().to(torch.uint8).cpu().numpy().copy()
        finally:
            frame.zero_()
    finally:
        image.zero_()


class MemoryMonitor:
    def __init__(self, broker_sample):
        self.source = None
        self.broker_sample = broker_sample
        if broker_sample is None:
            domain, bus, device = hip_identity(torch, 0)["pci"]
            if domain != 0:
                raise RuntimeError("The pinned WDDM adapter must be on PCI domain zero.")
            self.source = VideoMemory((bus, device, 0))
        self.stop = Event()
        self.peak = 0
        self.total = 0
        self.count = 0
        self.phase = "encode"
        self.phase_peaks = {}
        self.error = None
        self.thread = None

    def __enter__(self):
        try:
            if self.source is None:
                used, headroom = self.broker_sample
            else:
                used, _, headroom = self.source.sample()
            self.baseline = used
            self.headroom = headroom
            if headroom < 1024 or used >= CEILING:
                raise VideoMemoryError("The adapter has insufficient WDDM headroom.")
            # HIP's own memory limit supplements adapter-wide sampling.
            budget = CEILING - max(1750, used) - 1200
            if budget < MIN_RENDER_BUDGET_MIB:
                raise VideoMemoryError("The adapter has insufficient room for the pinned FP16 denoising graph.")
            limit = budget * MIB
            torch.cuda.set_per_process_memory_fraction(min(.95, limit / torch.cuda.get_device_properties(0).total_memory))
            if self.source is not None:
                self.thread = Thread(target=self.poll, daemon=True)
                self.thread.start()
            return self
        except BaseException:
            if self.source is not None:
                self.source.close()
            raise

    def poll(self):
        while not self.stop.is_set():
            try:
                used, _, _ = self.source.sample()
                self.peak = max(self.peak, used)
                self.phase_peaks[self.phase] = max(used, self.phase_peaks.get(self.phase, 0))
                self.total += used
                self.count += 1
                if self.peak > CEILING:
                    raise VideoMemoryError(f"Adapter-wide usage reached {self.peak} MiB against the {CEILING} MiB ceiling.")
                self.stop.wait(.05)
            except Exception as error:
                self.error = error
                self.stop.set()

    def check(self):
        if self.error:
            raise self.error

    def __exit__(self, failure, *_):
        final = {"torchFinalAllocatedBytes": torch.cuda.memory_allocated(),
                 "torchFinalReservedBytes": torch.cuda.memory_reserved()}
        if self.source is None:
            print("trace torch_final=" + json.dumps(final, separators=(",", ":")), flush=True)
            return
        self.stop.set()
        self.thread.join()
        self.source.close()
        print("trace vram=" + json.dumps({
            "adapter": self.source.luid, "baselineMiB": self.baseline, "admissionHeadroomMiB": self.headroom,
            "peakMiB": self.peak, "meanMiB": round(self.total / self.count, 2) if self.count else None,
            "samples": self.count, "phasePeaksMiB": self.phase_peaks,
            **final,
        }, separators=(",", ":")), flush=True)
        if failure is None:
            self.check()


def denoise(root, target, crop, controls, depth, progress, seed, broker_sample):
    started = perf_counter()
    sdxl = root / "sdxl"
    tokens, pooled = text_condition(sdxl)
    text_finished = perf_counter()
    progress(f"trace CPU text features ready elapsed_s={text_finished - started:.3f}")
    features = image_condition(root, crop)
    progress(f"trace CPU ViT-H features ready elapsed_s={perf_counter() - text_finished:.3f}")
    vae = load_vae(sdxl / "vae")
    h, w = target.shape[:2]
    top, left = (1024 - h) // 2, (1024 - w) // 2
    margins = [(top, 1024 - h - top), (left, 1024 - w - left)]

    with ExitStack() as clear_cpu:
        for tensor in (tokens, pooled, features):
            clear_cpu.callback(tensor.zero_)
        memory = clear_cpu.enter_context(MemoryMonitor(broker_sample))
        def enforce_vae_budget():
            reserved = torch.cuda.max_memory_reserved() // MIB
            progress(f"trace FP32 VAE peak reserved MiB={reserved}")
            if torch.cuda.max_memory_reserved() > 4000 * MIB:
                raise VideoMemoryError("The isolated FP32 VAE exceeded its reservation budget.")
            memory.check()

        torch.cuda.reset_peak_memory_stats()
        vae.to(GPU, memory_format=torch.channels_last)
        assert_module(vae, GPU, FP32)
        padded = np.pad(target, [*margins, (0, 0)], mode="edge")
        clear_cpu.callback(padded.fill, 0)
        pixel = torch.from_numpy(padded).permute(2, 0, 1).unsqueeze(0).to(
            GPU, FP32, memory_format=torch.channels_last).div_(127.5).sub_(1)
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
        release_gpu(clear_blas=True)

        progress("denoising")
        memory.phase = "denoise"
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
        adapter_processors = {
            name: processor for name, processor in unet.attn_processors.items()
            if isinstance(processor, IPAdapterAttnProcessor2_0)
        }
        if not adapter_processors:
            raise RuntimeError("The denoiser is missing its learned IP-Adapter processors.")
        # Diffusers installs generic processors during slicing. Restore the
        # learned adapter projections for the short cross-attention contexts.
        pipe.enable_attention_slicing(1)
        # The 1024-square graph uses spatial sequences divisible by 256.
        # Bound transient feed-forward activations without changing its weights.
        for model in (unet, union):
            for block in model.modules():
                if isinstance(block, BasicTransformerBlock):
                    block.set_chunk_feed_forward(chunk_size=256, dim=1)
        del model, block
        unet.set_attn_processor(unet.attn_processors | adapter_processors)
        installed = unet.attn_processors
        if any(installed.get(name) is not processor for name, processor in adapter_processors.items()):
            raise RuntimeError("Attention slicing did not retain the learned IP-Adapter processors.")
        del installed
        del adapter_processors
        placement = DenoiserPlacement(unet, union)
        add_hook_to_module(unet, placement)
        add_hook_to_module(union, placement)
        assert_module(unet, CPU, FP16)
        assert_module(union, CPU, FP16)
        assert_module(vae, CPU, FP32)
        release_gpu()
        memory.check()
        progress("trace FP16 graph staged for alternating gfx1201 execution")
        maps = control_images(padded, depth, margins)
        modes = [3] if depth is None else [3, 1]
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
        try:
            tokens, pooled, features = (gpu_condition(tensor) for tensor in (tokens, pooled, features))
            with sdpa_kernel(SDPBackend.MATH):
                result = pipe(image=latent_cpu.to(GPU), control_image=maps, control_mode=modes,
                              controlnet_conditioning_scale=union_scale, control_guidance_start=0., control_guidance_end=.75,
                              prompt_embeds=tokens[1:2], negative_prompt_embeds=tokens[0:1],
                              pooled_prompt_embeds=pooled[1:2], negative_pooled_prompt_embeds=pooled[0:1],
                              ip_adapter_image_embeds=[features], width=1024, height=1024,
                              original_size=(1024, 1024), target_size=(1024, 1024), crops_coords_top_left=(0, 0),
                              num_inference_steps=NOMINAL_STEPS, strength=STRENGTH, guidance_scale=5., output_type="latent",
                              generator=torch.Generator(device=GPU).manual_seed(seed),
                              callback_on_step_end=step, callback_on_step_end_tensor_inputs=[]).images
        finally:
            try:
                placement.release()
            finally:
                clear_control_images(maps)
        if (result.shape != (1, 4, 128, 128) or not result.isfinite().all().item()
                or len(steps) != int(NOMINAL_STEPS * STRENGTH)
                or any(a <= b for a, b in zip(steps, steps[1:]))):
            for tensor in (result, tokens, pooled, features):
                tensor.zero_()
            del tensor, pipe, unet, union, placement, scheduler, maps, result, tokens, pooled, features
            release_gpu(clear_blas=True)
            raise RuntimeError("The denoising phase did not follow the specified finite step sequence.")
        print("trace denoise_steps=" + ",".join(map(str, steps)) +
              " torch_allocated_mib=" + str(torch.cuda.max_memory_allocated() // MIB) +
              " torch_reserved_mib=" + str(torch.cuda.max_memory_reserved() // MIB), flush=True)
        # Blend against the exact Tier 1 encoding before decode. The model
        # provides a bounded enhancement while the scene supplies the geometry.
        decode_latent = latent_cpu.to(FP32)
        reference_latent = decode_latent.clone().div_(FACTOR)
        generated_latent = result.detach().to(CPU, FP32)
        decode_latent.lerp_(generated_latent, LATENT_DETAIL).div_(FACTOR)
        generated_latent.zero_()
        latent_cpu.zero_()
        clear_cpu.callback(decode_latent.zero_)
        clear_cpu.callback(reference_latent.zero_)
        for tensor in (result, tokens, pooled, features):
            tensor.zero_()
        del pipe, unet, union, placement, scheduler, maps, result, tokens, pooled, features
        del tensor, latent_cpu, generated_latent
        release_gpu(clear_blas=True)
        if torch.cuda.memory_allocated():
            raise VideoMemoryError("The FP16 conditioning phase retained GPU tensors before FP32 decode.")

        progress("decoding")
        memory.phase = "decode"
        torch.cuda.reset_peak_memory_stats()
        vae.to(GPU, memory_format=torch.channels_last)
        assert_module(vae, GPU, FP32)
        generated = decode_frame(vae, decode_latent, (top, left, h, w))
        clear_cpu.callback(generated.fill, 0)
        release_gpu()
        reconstructed = decode_frame(vae, reference_latent, (top, left, h, w))
        clear_cpu.callback(reconstructed.fill, 0)
        # Cancel VAE reconstruction bias. Only the measured denoising residual,
        # bounded in display space, can change the original Tier 1 pixels.
        delta = generated.astype(np.int16) - reconstructed
        clear_cpu.callback(delta.fill, 0)
        np.clip(delta, -12, 12, out=delta)
        candidate = np.clip(target + delta, 0, 255).astype(np.uint8)
        del vae
        enforce_vae_budget()
        release_gpu(clear_blas=True)
        memory.check()
        progress(f"trace denoise_graph_seconds={perf_counter()-started:.3f}")
    return candidate


@torch.inference_mode()
def render(root: Path, source, target, controls, depth, progress, seed, broker_sample=None, extrinsic=None,
           appearance_probe=False):
    torch.set_num_threads(min(6, torch.get_num_threads()))
    progress("trace opening CPU Face Landmarker")
    with open_detector(root / "face_landmarker.task") as detector:
        progress("trace reading CPU face landmarks")
        geometry = landmarks(detector, source)
        try:
            crop = aligned_crop(source, geometry[0])
            try:
                candidate = denoise(root, target, crop, controls, depth, progress, seed, broker_sample)
            finally:
                crop.fill(0)
            try:
                progress("verifying")
                session = open_sface(root / "sface.onnx")
                roll, framing = round(controls[16] * 1000), round(controls[17] * 1000)
                # Defocus removes background edges used by the denoiser. If
                # the full residual moves facial cues, try smaller portions of
                # the same residual. Every trial runs the same CPU verifier,
                # including its minimum generated-detail gate.
                gains = (1., .5, .25, .125) if controls[15] > 0 else (1.,)
                for gain in gains:
                    trial = candidate if gain == 1 else cv2.addWeighted(candidate, gain, target, 1. - gain, 0.)
                    try:
                        args = (source, target, trial, geometry, detector, session, roll, framing, progress)
                        output = (verify_detail(*args, extrinsic=extrinsic, light=math.sin(controls[18] * math.pi / 4),
                                                appearance_probe=appearance_probe)
                                  if extrinsic is not None or appearance_probe else verify_detail(*args))
                        if gain < 1:
                            progress(f"trace accepted defocus candidate gain={gain:.3f}")
                        return output
                    except FaceError as error:
                        if gain == gains[-1]:
                            raise
                        progress(f"trace rejected defocus candidate gain={gain:.3f}: {error}")
                    finally:
                        if trial is not candidate:
                            trial.fill(0)
            finally:
                candidate.fill(0)
        finally:
            geometry[0].fill(0)
