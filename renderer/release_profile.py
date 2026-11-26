"""Verify an independently issued release bundle before loading any model."""
import hashlib
import json
import os
from pathlib import Path
import time

CONTROLS = ("age", "fullness", "definition", "hydration", "hairLength", "hairStyle", "lighting", "lens")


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
    required = {"face_landmarker.task", "fidelity.onnx", "skin.onnx", "faceid/adapter.safetensors", "faceid/lora.safetensors"}
    if not required <= set(assets) or set(profile["fidelityGates"]) != set(CONTROLS):
        raise ValueError("Incomplete release profile or model bundle.")
    if (profile["conditioner"] == profile["verifier"] or not -1 < profile["identityMin"] < profile["copyMax"] <= 1
            or profile["ageUncertainty"] <= 0 or profile["maxAnchorRms"] <= 0 or profile["maxRatioDelta"] <= 0):
        raise ValueError("Unsafe release thresholds.")
    profile["digest"] = hashlib.sha256(data).hexdigest()
    return profile
