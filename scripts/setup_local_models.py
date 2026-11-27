"""Check ROCm or stage explicitly requested, revision-pinned public model files."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "renderer"))

SNAPSHOTS = {
    "sdxl": ("stabilityai/stable-diffusion-xl-base-1.0", "462165984030d82259a11f4367a4eed129e94a7b", (
        "model_index.json", "scheduler/scheduler_config.json",
        "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
        "text_encoder_2/config.json", "text_encoder_2/model.fp16.safetensors",
        "tokenizer/merges.txt", "tokenizer/special_tokens_map.json", "tokenizer/tokenizer_config.json", "tokenizer/vocab.json",
        "tokenizer_2/merges.txt", "tokenizer_2/special_tokens_map.json", "tokenizer_2/tokenizer_config.json", "tokenizer_2/vocab.json",
        "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors", "vae/config.json",
        "vae/diffusion_pytorch_model.fp16.safetensors"
    )),
    "controlnet-union": ("xinsir/controlnet-union-sdxl-1.0", "801a4a3fa3d4c936f4feea95b98607bc6726f80c",
                         ("config.json", "diffusion_pytorch_model.safetensors")),
    "depth": ("depth-anything/Depth-Anything-V2-Small-hf", "5426e4f0f36572d16453bbda7a8389317b1bef99",
              ("config.json", "model.safetensors", "preprocessor_config.json"))
}


def checksum(path, sibling):
    if sibling.size is not None and path.stat().st_size != sibling.size:
        raise ValueError("Pinned asset size differs: " + sibling.rfilename)
    with path.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    if sibling.lfs:
        if sha256 != sibling.lfs.sha256:
            raise ValueError("Pinned LFS SHA-256 differs: " + sibling.rfilename)
    else:
        git = hashlib.sha1(("blob " + str(path.stat().st_size) + "\0").encode(), usedforsecurity=False)
        with path.open("rb") as stream:
            while chunk := stream.read(256 * 1024):
                git.update(chunk)
        if git.hexdigest() != sibling.blob_id:
            raise ValueError("Pinned git blob differs: " + sibling.rfilename)
    return sha256


def device_check():
    import torch
    from pipeline import gpu_health
    gpu_health()
    info = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    if total < 15_000_000_000:
        raise RuntimeError("This profile expects a 16 GB-class ROCm device.")
    print(json.dumps({"device":info.name,"torch":torch.__version__,"hip":torch.version.hip,
                      "arch":getattr(info,"gcnArchName",""),"vramMiB":total//2**20,
                      "freeMiB":free//2**20,"bf16":torch.cuda.is_bf16_supported()}))


def stage(root):
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    report = {}
    root.mkdir(parents=True, exist_ok=True)
    for folder, (repo, revision, names) in SNAPSHOTS.items():
        info = api.model_info(repo, revision=revision, files_metadata=True)
        if info.sha != revision:
            raise RuntimeError("Provider did not resolve the pinned immutable revision.")
        available = {asset.rfilename: asset for asset in info.siblings}
        for name in names:
            target = root / folder / name
            if not target.resolve().is_relative_to(root):
                raise RuntimeError("Asset path leaves the staging directory.")
            target.parent.mkdir(parents=True, exist_ok=True)
            asset = available[name]
            if target.exists():
                digest = checksum(target, asset)
            else:
                source = Path(hf_hub_download(repo, name, revision=revision))
                digest = checksum(source, asset)
                temp = target.with_suffix(target.suffix + ".partial")
                if temp.exists() or temp.is_symlink():
                    raise RuntimeError("Staging file already exists; inspect and remove it before retrying.")
                with source.open("rb") as original, temp.open("xb") as copy:
                    shutil.copyfileobj(original, copy)
                checksum(temp, asset)
                temp.replace(target)
            report[(Path(folder)/name).as_posix()] = {"revision":revision,"sha256":digest}
    out = root / "staged-assets.json"
    if out.is_symlink():
        raise RuntimeError("Refusing a symlink report path.")
    out.write_text(json.dumps(report,indent=2)+"\n", encoding="utf-8")
    print("Staged public artifacts only. This did not provision release evidence or FaceID/verifier rights.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, help="Download pinned public components after reviewing applicable terms.")
    args = parser.parse_args()
    device_check()
    if args.stage:
        stage(args.stage.resolve())
