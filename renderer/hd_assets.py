"""Pinned upstream bytes for the workstation's local SDXL graph."""
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
import stat


@dataclass(frozen=True)
class Asset:
    path: str
    url: str
    size: int
    sha256: str


def hf(repo, revision, source, target, size, digest):
    return Asset(target, f"https://huggingface.co/{repo}/resolve/{revision}/{source}", size, digest)


def base(path, size, digest, target=None):
    return hf("stabilityai/stable-diffusion-xl-base-1.0",
              "462165984030d82259a11f4367a4eed129e94a7b", path, "sdxl/" + (target or path), size, digest)


def adapter(path, target, size, digest):
    return hf("h94/IP-Adapter", "018e402774aeeddd60609b4ecdb7e298259dc729", path, target, size, digest)


ASSETS = (
    Asset("face_landmarker.task", "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task", 3758596,
          "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"),
    Asset("sface.onnx", "https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_recognition_sface/face_recognition_sface_2021dec.onnx", 38696353,
          "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
    base("unet/config.json", 1680, "30ebc70750223e59006f7f2b4e1e6c102570aa19a9c4ae3e1fbe7591332dbae6"),
    base("vae/config.json", 642, "0b331c8ac22ded5f9997a144a575c1d113d6169aff262c353f39015bd24a6264"),
    base("text_encoder/config.json", 565, "39b8b2e4b1949e36969caa425b6c81c68bace99198dd9078ce05d16ad401fe7f"),
    base("text_encoder_2/config.json", 575, "a892d1c3a69a7e9247a24de2bc1d5891e3109a54696e53be20093af671072c34"),
    base("scheduler/scheduler_config.json", 479, "af3e45a949aff8b8341ab8b811429ec03fee857a700a1d9477363e4fff9666e2"),
    base("tokenizer/tokenizer_config.json", 737, "19d7b034cb0cc3ce9766c2231373ab8aa8991fc72e2c8f76558bfaae3de0d563"),
    base("tokenizer_2/tokenizer_config.json", 725, "c9d23941f76a41cbd50eda9290f57be7828f0a7a677939e9ef181f7e12bd1bdf"),
    base("tokenizer/special_tokens_map.json", 472, "c4864a9376a8401918425bed71fc14fc0e81f9b59ec45c1cf96cccb2df508eac"),
    base("tokenizer_2/special_tokens_map.json", 460, "f118ab3a983206e4f32583448de6bd6aae4ee21869135cef1f5848a753cdaab6"),
    *(base(f"{directory}/{name}", size, digest)
      for directory in ("tokenizer", "tokenizer_2")
      for name, size, digest in (
          ("merges.txt", 524619, "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a"),
          ("vocab.json", 1059962, "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349"),
      )),
    hf("OzzyGT/controlnet-union-promax-sdxl-1.0", "9c502a7af8550df72822dfce5686eee8c279aa03",
       "config.json", "union/config.json", 1265, "f4c3071bcb7bf7908e8cf8b0322841cd64859bea0fada69cba3bd2e3a4db0a40"),
    adapter("models/image_encoder/config.json", "vision/config.json", 560,
            "625d37b31afbf2f0792a87846b3654ee23f20568409e35b78a1f795b04e1a7a1"),
    base("unet/diffusion_pytorch_model.fp16.safetensors", 5135149760,
         "83e012a805b84c7ca28e5646747c90a243c65c8ba4f070e2d7ddc9d74661e139", "unet/diffusion_pytorch_model.safetensors"),
    base("text_encoder/model.fp16.safetensors", 246144152,
         "660c6f5b1abae9dc498ac2d21e1347d2abdb0cf6c0c0c8576cd796491d9a6cdd", "text_encoder/model.safetensors"),
    base("text_encoder_2/model.fp16.safetensors", 1389382176,
         "ec310df2af79c318e24d20511b601a591ca8cd4f1fce1d8dff822a356bcdb1f4", "text_encoder_2/model.safetensors"),
    base("vae/diffusion_pytorch_model.safetensors", 334643268,
         "1598f3d24932bcfe6634e8b618ea1e30ab1d57f5aad13a6d2de446d2199f2341"),
    hf("xinsir/controlnet-union-sdxl-1.0", "801a4a3fa3d4c936f4feea95b98607bc6726f80c",
       "diffusion_pytorch_model_promax.safetensors", "union/diffusion_pytorch_model.safetensors", 2513342408,
       "9fae2e50cb431bfcbe05822b59ec2228df545ef27f711dea8949e9f4ed9f7cdc"),
    adapter("models/image_encoder/model.safetensors", "vision/model.safetensors", 2528373448,
            "6ca9667da1ca9e0b0f75e46bb030f7e011f44f86cbfb8d5a36590fcd7507b030"),
    adapter("sdxl_models/ip-adapter-plus-face_sdxl_vit-h.safetensors", "adapter/ip-adapter-plus-face_sdxl_vit-h.safetensors", 847517512,
            "677ad8860204f7d0bfba12d29e6c31ded9beefdf3e4bbd102518357d31a292c1"),
)
DEFAULT_ROOT = Path(__file__).absolute().parent.parent / "model-assets" / "workstation"


def check_path(path, boundary=None):
    if boundary is not None and not path.is_relative_to(boundary):
        raise ValueError("Model entry escaped the mounted runtime.")
    for entry in (*reversed(path.parents), path):
        if boundary is not None and not entry.is_relative_to(boundary):
            continue
        try:
            info = entry.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
            raise ValueError("Model paths must not contain links or reparse points.")


def check_file(path, asset, boundary=None):
    check_path(path, boundary)
    if not path.is_file() or path.stat().st_size != asset.size:
        return False
    with path.open("rb") as content:
        return file_digest(content, "sha256").hexdigest() == asset.sha256


def verify(root, boundary=None):
    for asset in ASSETS:
        if not check_file(root / asset.path, asset, boundary):
            raise ValueError(f"Missing or mismatched local asset: {asset.path}")
