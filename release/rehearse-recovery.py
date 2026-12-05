"""Rehearse offline release recovery with ephemeral keys and a real signed payload."""
import argparse
from base64 import b64encode
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from content_policy import payload_digest


INSTALLER_SOURCE = Path(__file__).resolve().parent / "installer"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def record(event, **details):
    print(json.dumps({"event": event, **details}, sort_keys=True), flush=True)


def make_installer(work, label, key, minimum, policy=None):
    project = work / label
    project.mkdir()
    for name in ("ChronoMorphInstaller.csproj", "Program.cs", "ContentPolicy.cs", "ReleaseProof.cs"):
        shutil.copy2(INSTALLER_SOURCE / name, project / name)
    policy_file = project / "release-content-policy.json"
    if policy is None:
        shutil.copy2(INSTALLER_SOURCE / policy_file.name, policy_file)
    else:
        policy_file.write_text(json.dumps(policy), encoding="utf-8")
    public = key.public_key().public_bytes_raw()
    (project / "release-signing.pub").write_bytes(b64encode(public) + b"\n")
    output = project / "bootstrap"
    subprocess.run([
        "dotnet", "publish", str(project / "ChronoMorphInstaller.csproj"),
        "-c", "Release", "-r", "win-x64", "--self-contained", "true",
        "-p:PublishSingleFile=true", f"-p:ChronoMorphMinimumEpoch={minimum}",
        "-p:DebugType=None", "-p:NuGetAudit=false", "--nologo", "-o", str(output),
    ], check=True, timeout=180)
    installer = output / "ChronoMorphInstaller.exe"
    message = f"{digest(installer)}  {installer.name}\n".encode("ascii")
    proof = key.sign(message)
    key.public_key().verify(proof, message)
    (output / "installer.sha256").write_bytes(message)
    (output / "installer.sha256.ed25519").write_bytes(proof)
    record("verified-replacement-bootstrap", label=label, minimum=minimum,
           installerSha256=digest(installer), pinSha256=sha256(public).hexdigest())
    return installer


def bundle_at(work, label, source, manifest, key, epoch, payload=False):
    bundle = work / label
    bundle.mkdir()
    signed = (json.dumps({**manifest, "epoch": epoch}, sort_keys=True, separators=(",", ":")) + "\n").encode()
    (bundle / "manifest.json").write_bytes(signed)
    (bundle / "manifest.ed25519").write_bytes(key.sign(signed))
    if payload:
        # Link read-only inputs. The production installer copies and verifies,
        # so neither execution nor the destructive test cases touch the source.
        shutil.copytree(source / "payload", bundle / "payload", copy_function=os.link)
    return bundle


def invoke(installer, bundle, store, environment, case, rejection=None):
    result = subprocess.run([str(installer), str(bundle), str(store)], cwd=installer.parent,
                            env=environment, capture_output=True, encoding="utf-8", errors="replace",
                            check=False, timeout=720, creationflags=subprocess.CREATE_NO_WINDOW)
    if rejection:
        assert result.returncode == 1 and rejection in result.stderr, (result.stdout, result.stderr)
        assert not list(store.glob(".pending-*")), "A failed release left a staging directory."
    else:
        assert result.returncode == 0, (result.stdout, result.stderr)
        assert "Signed native startup canary passed before recording the new epoch." in result.stdout
    record(case, exit=result.returncode, diagnostic=result.stderr.strip(),
           installerOutput=result.stdout.strip().replace(str(store), "<isolated-profile>"))


def check_install(profile, bundle, manifest, epoch):
    version = profile / str(epoch)
    state = json.loads((version / ".verified-epoch.json").read_bytes())
    expected = digest(bundle / "manifest.json").upper()
    assert state == {"epoch": epoch, "manifestSha256": expected, "contentRevision": manifest["content_revision"],
                     "payloadSha256": payload_digest(manifest["files"])}
    for entry in manifest["files"]:
        installed = version / entry["path"]
        assert installed.stat().st_size == entry["size"] and digest(installed) == entry["sha256"].lower(), entry["path"]
    assert not list(profile.glob(".pending-*"))
    record("installed-integrity", epoch=epoch, files=len(manifest["files"]),
           bytes=sum(item["size"] for item in manifest["files"]), manifestSha256=expected.lower())


def rehearse(source):
    original = (source / "manifest.json").read_bytes()
    manifest = json.loads(original)
    epoch_a, epoch_b = manifest["epoch"], manifest["epoch"] + 1
    manifest.update(schema=2, content_revision=epoch_a, parent_payload_sha256=None)
    policy = {"minimum_content_revision": epoch_a, "revoked_payload_sha256": [],
              "revisions": [{"content_revision": epoch_a, "payload_sha256": payload_digest(manifest["files"]),
                             "parent_payload_sha256": None}]}
    key_a, key_b = Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()
    local = Path(os.environ["LOCALAPPDATA"]).resolve(strict=True)
    with TemporaryDirectory(prefix="ChronoMorph-recovery-", dir=local) as directory:
        work = Path(directory).resolve(strict=True)
        assert work.parent == local and work.name.startswith("ChronoMorph-recovery-")
        isolated_local = work / "LocalAppData"
        isolated_local.mkdir()
        temporary = work / "Temp"
        temporary.mkdir()
        environment = {**os.environ, "LOCALAPPDATA": str(isolated_local), "TEMP": str(temporary), "TMP": str(temporary)}
        store = isolated_local / "Workstation"
        installer_a = make_installer(work, "installer-a", key_a, epoch_a, policy)
        installer_b = make_installer(work, "installer-b", key_b, epoch_b, policy)
        old = bundle_at(work, "epoch-a", source, manifest, key_a, epoch_a, payload=True)
        renewed = bundle_at(work, "epoch-b", source, manifest, key_b, epoch_b, payload=True)
        revoked_future = bundle_at(work, "revoked-future", source, manifest, key_a, epoch_b + 1)
        replacement_stale = bundle_at(work, "replacement-stale", source, manifest, key_b, epoch_a)
        invoke(installer_a, old, store, environment, "epoch-a-installed-before-revocation")
        old_profile = work / "restored-backup"
        store.rename(old_profile)
        assert not store.exists()
        invoke(installer_b, revoked_future, store, environment, "wiped-profile-rejects-revoked-key",
               "Ed25519 signature is invalid")
        invoke(installer_b, replacement_stale, store, environment, "wiped-profile-rejects-lower-epoch",
               "predates this installer")
        assert not store.exists()
        old_profile.rename(store)
        old_version = store / str(epoch_a)
        assert json.loads((old_version / ".verified-epoch.json").read_bytes())["epoch"] == epoch_a
        invoke(installer_b, revoked_future, store, environment, "restored-profile-rejects-revoked-key",
               "Ed25519 signature is invalid")
        invoke(installer_b, replacement_stale, store, environment, "restored-profile-rejects-lower-epoch",
               "predates this installer")

        (store / "epoch.json").write_text("{}", encoding="ascii")
        invoke(installer_b, renewed, store, environment, "corrupt-state-fails-closed", "epoch state is invalid")
        assert not (store / str(epoch_b)).exists()
        store.rename(work / "quarantined-profile")
        assert not store.exists()
        invoke(installer_b, renewed, store, environment, "fresh-profile-accepts-replacement")
        check_install(store, renewed, manifest, epoch_b)
        assert digest(source / "manifest.json") == sha256(original).hexdigest()
    assert not work.exists()
    record("isolated-rehearsal-pass", temporaryProfileRemoved=True, originalManifestSha256=sha256(original).hexdigest())


def rehearse_bootstrap_transfer(source):
    """Exercise delivery of a replacement pin outside a restored profile."""
    production_pin = (INSTALLER_SOURCE / "release-signing.pub").read_bytes()
    local = Path(os.environ["LOCALAPPDATA"]).resolve(strict=True)
    with TemporaryDirectory(prefix="ChronoMorph-transfer-", dir=local) as directory:
        work = Path(directory).resolve(strict=True)
        assert work.parent == local and work.name.startswith("ChronoMorph-transfer-")
        trusted = work / "authenticated-checkout"
        (trusted / "installer").mkdir(parents=True)
        verifier = trusted / "verify-installer.py"
        shutil.copy2(INSTALLER_SOURCE.parent / verifier.name, verifier)
        pin = trusted / "installer" / "release-signing.pub"

        def check_bootstrap(bundle, case, expected):
            result = subprocess.run([sys.executable, str(verifier), str(bundle), "--bootstrap-only"],
                                    capture_output=True, encoding="utf-8", errors="replace",
                                    check=False, timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
            assert result.returncode == expected, (result.stdout, result.stderr)
            output = result.stdout.strip() if expected == 0 else result.stderr.strip().splitlines()[-1]
            assert ("Verified detached Ed25519" if expected == 0 else "InvalidSignature") in output
            record(case, exit=expected, diagnostic=output)

        pin.write_bytes(production_pin)
        check_bootstrap(source, "original-production-bootstrap-positive-control", 0)

        restored = work / "RestoredLocalAppData"
        profile = restored / "Workstation"
        profile.mkdir(parents=True)
        shutil.copytree(source / "bootstrap", profile / "previous-installer" / "bootstrap")
        (profile / "former-project-pin.pub").write_bytes(production_pin)
        manifest = json.loads((source / "manifest.json").read_bytes())
        epoch = manifest["epoch"]
        (profile / "epoch.json").write_text(json.dumps({
            "epoch": epoch, "manifestSha256": digest(source / "manifest.json").upper(),
        }), encoding="ascii")
        replacement_key = Ed25519PrivateKey.generate()
        installer = make_installer(work, "replacement", replacement_key, epoch + 1)
        replacement_pin = b64encode(replacement_key.public_key().public_bytes_raw()) + b"\n"
        assert replacement_pin.strip() != production_pin.strip()
        # Model re-pinning through a separately authenticated checkout. The
        # consumer gets its pin from there, outside the restored directory.
        pin.write_bytes(replacement_pin)
        check_bootstrap(installer.parent.parent, "replacement-bootstrap-verified-from-delivered-pin", 0)
        check_bootstrap(profile / "previous-installer", "restored-production-bootstrap-rejected-by-replacement-pin", 1)
        environment = {**os.environ, "LOCALAPPDATA": str(restored)}
        invoke(installer, source, profile, environment, "replacement-rejects-original-production-manifest",
               "Ed25519 signature is invalid")
        assert (profile / "former-project-pin.pub").read_bytes() == production_pin
        assert (INSTALLER_SOURCE / "release-signing.pub").read_bytes() == production_pin
    assert not work.exists()
    record("isolated-bootstrap-transfer-pass", productionPinUnchanged=True, temporaryProfileRemoved=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("signed_bundle", type=Path)
    parser.add_argument("--bootstrap-transfer-only", action="store_true")
    args = parser.parse_args()
    bundle = args.signed_bundle.resolve(strict=True)
    if args.bootstrap_transfer_only:
        rehearse_bootstrap_transfer(bundle)
    else:
        rehearse(bundle)
