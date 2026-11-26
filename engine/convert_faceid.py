"""Convert an operator-verified official FaceID archive without unrestricted pickle."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
if args.output.exists():
    parser.error("Output already exists.")
state = torch.load(args.source, map_location="cpu", weights_only=True)
if state.keys() != {"image_proj", "ip_adapter"}:
    parser.error("Unexpected FaceID checkpoint layout.")
converted = {f"{section}.{key}": tensor.contiguous() for section, items in state.items()
             for key, tensor in items.items()}
save_file(converted, args.output)
