"""Write checksums for an immutable, operator-verified model directory."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
root = parser.parse_args().directory.resolve()
if not root.is_dir():
    parser.error("Model directory does not exist.")
manifest = {}
for file in sorted(root.rglob("*")):
    if file.is_symlink():
        parser.error(f"Copy the asset into the directory instead of using a symlink: {file}")
    if file.is_file() and file != root / "sha256.json":
        with file.open("rb") as source:
            manifest[file.relative_to(root).as_posix()] = file_digest(source, "sha256").hexdigest()
if not manifest:
    parser.error("No model files found.")
(root / "sha256.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
