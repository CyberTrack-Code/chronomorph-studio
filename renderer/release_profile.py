"""Verify an independently issued release bundle before loading any model."""
import hashlib
import json
import os
from pathlib import Path
import time

from conditioning import FIELDS as CONTROLS


def load_profile(root: Path):
    from cryptography.hazmat.primitives.serialization import load_pem_public_key
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    manifest = root / "profile.json"
    data = manifest.read_bytes()
    if len(data) > 1_000_000:
        raise ValueError("Profile is too large.")
    trust = load_pem_public_key(Path(os.environ["STUDIO_MODEL_VERIFY_KEY"]).read_bytes())
    if not isinstance(trust, Ed25519PublicKey):
        raise ValueError("Ed25519 release key required.")
    trust.verify(manifest.with_suffix(".json.sig").read_bytes(), data)
    profile = json.loads(data)
    now = int(time.time())
    minimum = int(os.environ["STUDIO_MIN_RELEASE_EPOCH"])
    if minimum <= 0 or not minimum <= profile["issued"] <= now < profile["expires"]:
        raise ValueError("Release epoch has expired.")
    runtime = profile["runtime"]
    if (profile.get("matrixVersion") != 2 or runtime["offload"] not in ("resident", "model")
            or runtime["dtype"] not in ("float16", "bfloat16")
            or runtime["diffusers"] != "0.43.0"):
        raise ValueError("An approved v2 Union runtime profile is required.")
    assets = profile["files"]
    observed = {file.relative_to(root).as_posix(): file for file in root.rglob("*") if file.is_file()}
    if set(assets) != set(observed) - {"profile.json", "profile.json.sig"}:
        raise ValueError("Unpinned model asset.")
    for name, expected in assets.items():
        file = observed[name]
        if not file.resolve().is_relative_to(root) or file.is_symlink() or file.suffix in {".bin", ".pkl", ".pth", ".pt", ".ckpt", ".py", ".dll"}:
            raise ValueError("Model bundle contains an unsafe file.")
        with file.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                raise ValueError("Model bundle hash mismatch.")
    required = {"face_landmarker.task", "fidelity.onnx", "skin.onnx", "faceid/adapter.safetensors", "faceid/lora.safetensors",
                "controlnet-union/config.json", "controlnet-union/diffusion_pytorch_model.safetensors",
                "depth/config.json", "depth/preprocessor_config.json", "depth/model.safetensors"}
    if not required <= set(assets) or set(profile["fidelityGates"]) != set(CONTROLS):
        raise ValueError("Incomplete release profile or model bundle.")
    if (profile["conditioner"] == profile["verifier"] or not -1 < profile["identityMin"] < profile["copyMax"] <= 1
            or profile["ageUncertainty"] <= 0 or profile["maxAnchorRms"] <= 0 or profile["maxHeldOutResidual"] <= 0):
        raise ValueError("Unsafe release thresholds.")
    def onnx_digests(role):
        pack = profile[role]
        if not isinstance(pack, str) or not pack.replace("_", "").replace("-", "").isalnum():
            raise ValueError("An InsightFace pack must be a local asset name.")
        return {digest for name, digest in assets.items()
                if name.startswith(f"insightface/models/{pack}/") and name.endswith(".onnx")}
    first, second = onnx_digests("conditioner"), onnx_digests("verifier")
    if (not first or not second or not (first - second) or not (second - first)
            or profile["conditionerFamily"] == profile["verifierFamily"]):
        raise ValueError("A disjoint verifier family and model artifact are required.")
    profile["digest"] = hashlib.sha256(data).hexdigest()
    return profile
