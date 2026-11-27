"""Local, pinned Python profile shared by discovery and the render child."""
import os
from pathlib import Path
import sys
from importlib.metadata import version

ROOT = Path(__file__).absolute().parent.parent
PROFILE = {
    "torch": "2.13.0+rocm10.0.0",
    "torchvision": "0.28.0+rocm10.0.0",
    "diffusers": "0.36.0",
    "mediapipe": "0.10.32",
    "transformers": "4.57.6",
    "huggingface-hub": "0.36.0",
    "tokenizers": "0.22.2",
    "safetensors": "0.8.0",
    "accelerate": "1.16.0",
    "numpy": "2.5.5",
    "onnx": "1.23.2",
    "onnxruntime": "1.32.0",
    "opencv-python-headless": "5.1.0.95",
}


def offline_environment():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false", DO_NOT_TRACK="1")
    packages = ROOT / ".runtime" / "hd-packages"
    if packages.is_dir():
        sys.path.insert(0, str(packages))


def assert_profile():
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12):
        raise RuntimeError("This workstation requires Windows x64 CPython 3.12.")
    for package, required in PROFILE.items():
        if version(package) != required:
            raise RuntimeError(f"The pinned local {package} {required} is required.")
