"""Exercise the actual installed native entry point with a disposable signing pin."""
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import pytest

from release.content_policy import payload_digest


@pytest.mark.skipif(sys.platform != "win32", reason="uses the Windows native launcher")
def test_installed_startup_authenticates_every_payload_file(tmp_path):
    root = Path(__file__).resolve().parents[1]
    key = Ed25519PrivateKey.generate()
    pin = tmp_path / "fixture.pub"
    pin.write_bytes(b64encode(key.public_key().public_bytes_raw()))
    artifacts = tmp_path / "build"
    result = subprocess.run([
        "dotnet", "build", str(root / "launcher/ChronoMorph.csproj"), "--nologo", "--configuration", "Release",
        "--artifacts-path", str(artifacts), "-p:NuGetAudit=false",
        "-p:ChronoMorphInstalledBuild=true", f"-p:ChronoMorphReleasePin={pin}",
    ], capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    binary, = (artifacts / "bin").glob("**/ChronoMorph.exe")
    installed = tmp_path / "installed"
    shutil.copytree(binary.parent, installed)

    def entry(file):
        data = file.read_bytes()
        return {"path": file.relative_to(installed).as_posix(), "size": len(data), "sha256": sha256(data).hexdigest()}

    wheel_file = installed / ".runtime/hd-offline/python/Lib/site-packages/fixture.py"
    wheel_file.parent.mkdir(parents=True)
    wheel_file.write_bytes(b"example = True\n")
    inventory = installed / ".runtime/installed-wheel-files.json"
    inventory.write_text(json.dumps([entry(wheel_file)]), encoding="utf-8")
    abi = installed / ".runtime/hd-offline/workstation-abi.json"
    catalog = json.loads((root / "release/wheels.json").read_bytes())
    hardware = next(item["workstation_abi"] for item in catalog if "workstation_abi" in item)
    abi.write_bytes(json.dumps(hardware).encode())
    entry_required = installed / ".runtime/native-entry-required"
    entry_required.write_bytes(b"native")
    workstation = installed / ".next/workstation-host.mjs"
    workstation.parent.mkdir()
    workstation.write_bytes(b"fixture")
    existing = [file for file in installed.rglob("*") if file.is_file() and file != wheel_file]
    assert len(existing) < 2257
    extra = installed / "fixtures"
    extra.mkdir()
    for index in range(2257 - len(existing)):
        file = extra / f"{index:04d}.bin"
        file.write_bytes(index.to_bytes(4, "big"))
        existing.append(file)
    files = [entry(file) for file in existing]
    manifest = json.dumps({"schema": 2, "platform": "win-x64", "epoch": 11, "content_revision": 11,
                           "files": files, "parent_payload_sha256": "a" * 64}).encode()
    (installed / ".installed-manifest.json").write_bytes(manifest)
    signature = installed / ".installed-manifest.ed25519"
    signed = key.sign(manifest)
    signature.write_bytes(signed)
    (installed / ".verified-epoch.json").write_text(json.dumps({
        "epoch": 11, "manifestSha256": sha256(manifest).hexdigest().upper(), "contentRevision": 11,
        "payloadSha256": payload_digest(files),
    }), encoding="utf-8")

    def launch(argument):
        return subprocess.run([installed / "ChronoMorph.exe", argument], cwd=tmp_path,
                              capture_output=True, text=True, timeout=30, check=False)

    passed = launch("--verify-installation")
    assert passed.returncode == 0 and "payload=2257, expanded=1" in passed.stderr, passed.stderr
    assert passed.stderr.splitlines()[0] == "Verifying the ChronoMorph installation"
    with subprocess.Popen([installed / "ChronoMorph.exe"], cwd=tmp_path, text=True,
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as interactive:
        with ThreadPoolExecutor(max_workers=1) as observer:
            try:
                shown = observer.submit(interactive.stderr.readline).result(timeout=10)
                assert shown.strip() == "Verifying the ChronoMorph installation"
            finally:
                if interactive.poll() is None:
                    interactive.terminate()
    victim = extra / "0000.bin"
    original = victim.read_bytes()
    victim.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    tampered = launch("--canary")
    assert tampered.returncode == 2 and "SHA-256 mismatch for fixtures/0000.bin" in tampered.stderr
    victim.unlink()
    missing = launch("--verify-installation")
    assert missing.returncode == 2 and "Missing installed payload file fixtures/0000.bin" in missing.stderr
    victim.write_bytes(original)
    for file in (wheel_file, abi):
        intact = file.read_bytes()
        file.write_bytes(bytes([intact[0] ^ 1]) + intact[1:])
        different = launch("--verify-installation")
        assert different.returncode == 2 and "SHA-256 mismatch for " + entry(file)["path"] in different.stderr
        file.write_bytes(intact)
    unexpected = extra / "unexpected.bin"
    unexpected.write_bytes(b"extra")
    added = launch("--verify-installation")
    assert added.returncode == 2 and "Unexpected installed payload file fixtures/unexpected.bin" in added.stderr
    unexpected.unlink()
    junction = extra / "untrusted-junction"
    destination = tmp_path / "junction-target"
    destination.mkdir()
    result = subprocess.run([
        "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
        "New-Item -ItemType Junction -Path $env:CHRONOMORPH_TEST_JUNCTION -Target $env:CHRONOMORPH_TEST_TARGET | Out-Null",
    ], env={**os.environ, "CHRONOMORPH_TEST_JUNCTION": str(junction), "CHRONOMORPH_TEST_TARGET": str(destination)},
        capture_output=True, text=True, timeout=15, check=False)
    assert result.returncode == 0 and junction.is_junction(), result.stderr
    try:
        redirected = launch("--canary")
        assert redirected.returncode == 2 and "An installed payload entry is a reparse point" in redirected.stderr
    finally:
        junction.rmdir()
    signature.write_bytes(bytes([signed[0] ^ 1]) + signed[1:])
    invalid_signature = launch("--canary")
    assert invalid_signature.returncode == 2 and "Ed25519 signature is invalid" in invalid_signature.stderr
