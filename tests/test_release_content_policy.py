"""Exercise the production offline installer with an ephemeral replacement signer."""
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import pytest

from release.content_policy import payload_digest


@pytest.mark.skipif(sys.platform != "win32", reason="uses the Windows offline installer")
def test_replacement_signer_cannot_launder_revoked_content(tmp_path):
    source = Path(__file__).resolve().parents[1] / "release" / "installer"
    for name in ("ChronoMorphInstaller.csproj", "Program.cs", "ContentPolicy.cs", "ReleaseProof.cs"):
        shutil.copyfile(source / name, tmp_path / name)
    key = Ed25519PrivateKey.generate()
    (tmp_path / "release-signing.pub").write_bytes(b64encode(key.public_key().public_bytes_raw()))

    def files(contents):
        return [{"path": "fixture.bin", "size": len(contents), "sha256": sha256(contents).hexdigest()}]

    revoked, current, next_content = map(files, (b"old bytes", b"verified current bytes", b"verified next bytes"))
    old, approved, later = map(payload_digest, (revoked, current, next_content))
    policy = {"minimum_content_revision": 2, "revoked_payload_sha256": [old], "revisions": [
        {"content_revision": 1, "payload_sha256": old, "parent_payload_sha256": None},
        {"content_revision": 2, "payload_sha256": approved, "parent_payload_sha256": old},
        {"content_revision": 3, "payload_sha256": later, "parent_payload_sha256": approved},
    ]}
    (tmp_path / "release-content-policy.json").write_text(json.dumps(policy), encoding="utf-8")
    build = subprocess.run(["dotnet", "build", "--nologo", "-o", "compiled", "-p:NuGetAudit=false",
                            "-p:ChronoMorphMinimumEpoch=9"],
                           cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False)
    assert build.returncode == 0, build.stdout + build.stderr
    exe = tmp_path / "compiled" / "ChronoMorphInstaller.exe"

    def run(label, entries, bytes_on_disk, revision, parent, recorded_revision=None):
        bundle, store = tmp_path / label, tmp_path / (label + "-store")
        (bundle / "payload").mkdir(parents=True)
        (bundle / "payload" / "fixture.bin").write_bytes(bytes_on_disk)
        manifest = {"schema": 2, "platform": "win-x64", "epoch": 99, "files": entries,
                    "content_revision": revision, "parent_payload_sha256": parent}
        message = json.dumps(manifest).encode()
        signature = key.sign(message)
        key.public_key().verify(signature, message)
        (bundle / "manifest.json").write_bytes(message)
        (bundle / "manifest.ed25519").write_bytes(signature)
        if recorded_revision:
            store.mkdir()
            (store / "epoch.json").write_text(json.dumps({
                "epoch": 12, "manifestSha256": "0" * 64,
                "contentRevision": recorded_revision, "payloadSha256": later,
            }), encoding="utf-8")
        result = subprocess.run([exe, bundle, store], capture_output=True, text=True, timeout=15, check=False)
        assert result.returncode == 1 and not (store / "99").exists() and not (store / ".pending-99").exists()
        print(json.dumps({"case": label, "epoch": 99, "revision": revision, "exit": result.returncode,
                          "storeOpened": store.exists(), "diagnostic": result.stderr.strip()}))
        return result, store

    result, store = run("revoked-new-epoch", revoked, b"old bytes", 3, approved)
    assert "explicitly revoked" in result.stderr and not store.exists()
    result, store = run("wrong-ancestry", current, b"verified current bytes", 2, later)
    assert "approved content revision ancestry" in result.stderr and not store.exists()
    result, store = run("unknown-content", files(b"other"), b"other", 3, approved)
    assert "approved content revision ancestry" in result.stderr and not store.exists()
    result, _ = run("recorded-content-regression", current, b"verified current bytes", 2, old, recorded_revision=3)
    assert "would roll back or replace the recorded epoch" in result.stderr
    result, _ = run("approved-next-revision", next_content, b"verified next bytes", 3, approved)
    assert f"Authorized content revision 3, payload SHA-256 {later}." in result.stdout
    assert "Verified SHA-256 and size of all 1 signed payload files." in result.stdout
    # This tiny fixture deliberately contains no Python runtime or launcher.
