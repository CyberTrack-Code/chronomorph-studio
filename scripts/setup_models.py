"""Explicit online provisioning. The workstation itself only reads local assets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import sys

sys.path.insert(0, str(Path(__file__).absolute().parent.parent))
from renderer.hd_assets import ASSETS, DEFAULT_ROOT, check_file, check_path, verify


def provision(root, asset):
    target = root / asset.path
    if check_file(target, asset):
        print(f"Verified {asset.path}", flush=True)
        return
    check_path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256()
    size = 0
    temporary = None
    try:
        with (urlopen(asset.url, timeout=90) as source,
              NamedTemporaryFile(dir=target.parent, prefix=".incoming-", delete=False) as output):
            temporary = Path(output.name)
            if not source.url.startswith("https://"):
                raise ValueError("Model downloads require HTTPS.")
            while chunk := source.read(4 * 1024 * 1024):
                size += len(chunk)
                if size > asset.size:
                    raise ValueError("Download exceeded pinned size.")
                digest.update(chunk)
                output.write(chunk)
        if size != asset.size or digest.hexdigest() != asset.sha256:
            raise ValueError(f"Checksum mismatch: {asset.path}")
        check_path(target)
        temporary.replace(target)
        print(f"Provisioned {asset.path}", flush=True)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--download", action="store_true", help="Fetch pinned public upstream files for local use.")
    args = parser.parse_args()
    root = args.root.absolute()
    if args.download:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda asset: provision(root, asset), ASSETS))
    verify(root)
    print(f"Verified {len(ASSETS)} assets.")


if __name__ == "__main__":
    main()
