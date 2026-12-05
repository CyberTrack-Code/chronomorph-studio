"""Prepare the local development Python and pinned model files for the GPU AppContainer."""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from renderer.hd_assets import ASSETS, DEFAULT_ROOT, verify


def copy_file(source, target):
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        a, b = source.stat(), target.stat()
        if (a.st_size, a.st_mtime_ns) == (b.st_size, b.st_mtime_ns):
            return
    shutil.copy2(source, target)


def stage():
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix:
        raise SystemExit("Run this with the pinned workstation Python 3.12 virtual environment.")
    destination = ROOT / ".runtime" / "hd-offline"
    # The embedded path lists use only paths beneath the AppContainer's read-only root.
    base, python = Path(sys.base_prefix), destination / "python"
    for source in base.glob("*.dll"):
        copy_file(source, python / source.name)
    copy_file(base / "python.exe", python / "python.exe")
    for directory in ("Lib", "DLLs"):
        shutil.copytree(base / directory, python / directory, dirs_exist_ok=True, copy_function=copy_file,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "idlelib", "test", "tests"))
    local_packages = Path(sys.prefix) / "Lib" / "site-packages"
    for source, target in ((local_packages, destination / ".runtime" / "venv-packages"),
                           (ROOT / ".runtime" / "hd-packages", destination / ".runtime" / "hd-packages")):
        shutil.copytree(source, target, dirs_exist_ok=True, copy_function=copy_file,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "test", "tests"))
    (python / "python312._pth").write_text(
        ".\nLib\nDLLs\n..\n../.runtime/hd-packages\n../.runtime/venv-packages\nLib/site-packages\nimport site\n",
        encoding="ascii",
    )
    for source in (ROOT / "renderer").glob("hd_*.py"):
        copy_file(source, destination / "renderer" / source.name)
    copy_file(ROOT / "renderer" / "math_core.py", destination / "renderer" / "math_core.py")
    print("Staged Python. Verifying and staging 24 model assets.", flush=True)
    bundled_assets = destination / "model-assets" / "workstation"
    verify(DEFAULT_ROOT)
    for asset in ASSETS:
        copy_file(DEFAULT_ROOT / asset.path, bundled_assets / asset.path)
    verify(bundled_assets)
    print("Verified offline model assets:", len(ASSETS))


if __name__ == "__main__":
    stage()
