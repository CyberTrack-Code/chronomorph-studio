"""Assemble and sign an offline Windows release from already provisioned inputs."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import runpy
import shutil
import stat
import subprocess
import sys
from zipfile import ZipFile

from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat, load_pem_private_key
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from renderer.hd_assets import ASSETS, DEFAULT_ROOT, verify
from release.content_policy import content_manifest, payload_digest


def digest(path):
    with path.open('rb') as content:
        return hashlib.file_digest(content, 'sha256').hexdigest()


def release_key(path, initialize):
    pin = ROOT / 'release/installer/release-signing.pub'
    if path.is_relative_to(ROOT):
        raise ValueError('Keep the release signing key outside the repository.')
    if initialize:
        if pin.exists() or path.exists():
            raise ValueError('The release public pin or private key already exists.')
        path.parent.mkdir(parents=True, exist_ok=True)
        key = Ed25519PrivateKey.generate()
        with path.open('xb') as secret:
            secret.write(key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()))
        public = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        with pin.open('xb') as output:
            output.write(base64.b64encode(public) + b'\n')
        print('Release public key SHA-256 ' + hashlib.sha256(public).hexdigest())
        return key
    key = load_pem_private_key(path.read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError('The release key must be Ed25519.')
    public = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    if base64.b64decode(pin.read_bytes().strip(), validate=True) != public:
        raise ValueError('The private signing key does not match the repository release pin.')
    return key


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def wheel_inputs():
    lock = ROOT / 'requirements.lock'
    expected = {}
    for line in lock.read_text(encoding='utf-8').splitlines():
        if not line or line.startswith('#') or line == '--require-hashes':
            continue
        match = re.fullmatch(r'([a-z0-9-]+)==([^ ]+) --hash=sha256:([a-f0-9]{64})', line)
        if not match or match[3] in expected:
            raise ValueError('Each wheel input must have one exact version and a distinct SHA-256.')
        expected[match[3]] = match[1]
    wheelhouse = sorted((ROOT / 'wheelhouse').glob('*.whl'))
    if len(expected) != len(wheelhouse) or not expected:
        raise ValueError('The wheelhouse must match the exact number of locked packages.')
    for wheel in wheelhouse:
        name = expected.pop(digest(wheel), None)
        if name is None or name != wheel.name.split('-', 1)[0].replace('_', '-').lower():
            raise ValueError(f'Wheel is absent from the SHA-256 lock: {wheel.name}')
    return wheelhouse


def workstation_abi(wheels):
    catalog = json.loads((ROOT / 'release/wheels.json').read_bytes())
    by_name = {entry['name']: entry for entry in catalog}
    hardware = by_name['amd-torch-device-gfx1201']['workstation_abi']
    names = ('amd-torch-device-gfx1201', 'amd-torchvision-device-gfx1201', 'rocm-sdk-core',
             'rocm-sdk-device-gfx1201', 'rocm-sdk-libraries', 'torch', 'torchvision')
    paths = {path.name: path for path in wheels}
    for name in names:
        entry = by_name[name]
        path = paths.get(entry['file'])
        if (path is None or digest(path) != entry['sha256'] or not path.name.endswith('-win_amd64.whl')
                or hardware['rocm'] not in entry['version']):
            raise ValueError('The AMD workstation wheel does not match its pinned compatibility record: ' + name)
    return hardware


def manifest_files(payload):
    for path in sorted(payload.rglob('*')):
        info = path.lstat()
        if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f'Payload reparse point: {path.relative_to(payload)}')
        if path.is_file():
            yield {'path': path.relative_to(payload).as_posix(), 'size': info.st_size, 'sha256': digest(path)}


def stage(args, out):
    wheels = wheel_inputs()
    hardware = workstation_abi(wheels)
    verify(DEFAULT_ROOT)
    if not (args.webview / 'msedgewebview2.exe').is_file():
        raise ValueError('Pass the directory containing msedgewebview2.exe as --webview.')
    if out.exists() or not out.is_relative_to(ROOT / '.runtime'):
        raise ValueError('Use a new release directory under .runtime for the bundle.')
    out.mkdir(parents=True)
    payload = out / 'payload'
    shutil.copytree(ROOT / '.next/workstation', payload / '.next/workstation')
    shutil.copytree(args.native, payload, dirs_exist_ok=True, ignore=shutil.ignore_patterns('*.pdb'))
    for path in ('.next/workstation-host.mjs', 'scripts/decode.mjs', 'scripts/preview-matrix.mjs', 'requirements.lock'):
        copy(ROOT / path, payload / path)
    for dependency in ('sharp', 'detect-libc', 'semver', '@img/colour', '@img/sharp-win32-x64'):
        shutil.copytree(ROOT / 'node_modules' / dependency, payload / 'node_modules' / dependency, dirs_exist_ok=True)
    copy(args.node, payload / '.runtime/node/node.exe')
    (payload / '.runtime/native-entry-required').write_text('ChronoMorph Studio native release\n', encoding='ascii')
    if (node_license := args.node.with_name('LICENSE')).is_file():
        copy(node_license, payload / '.runtime/node/LICENSE')
    shutil.copytree(args.webview, payload / '.runtime/webview2')
    copy(ROOT / 'release/install-wheels.py', payload / 'install-wheels.py')
    wheel_inventory = runpy.run_path(str(ROOT / 'release/install-wheels.py'))['installed_wheel_inventory'](wheels)
    (payload / '.runtime/installed-wheel-files.json').write_bytes(
        (json.dumps(wheel_inventory, sort_keys=True, separators=(',', ':')) + '\n').encode('utf-8'))
    for wheel in wheels:
        copy(wheel, payload / 'wheelhouse' / wheel.name)
    gpu = payload / '.runtime/hd-offline'
    gpu.mkdir()
    (gpu / 'workstation-abi.json').write_bytes((json.dumps(hardware, sort_keys=True) + '\n').encode('ascii'))
    interpreter = gpu / 'python'
    if digest(args.python) != '4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3':
        raise ValueError('The Windows x64 Python 3.12.10 embedded distribution hash differs.')
    with ZipFile(args.python) as archive:
        archive.extractall(interpreter)
    (interpreter / 'python312._pth').write_text('python312.zip\n.\nLib/site-packages\n..\nimport site\n', encoding='ascii')
    for path in sorted((ROOT / 'renderer').glob('hd_*.py')) + [ROOT / 'renderer/math_core.py', ROOT / 'renderer/extrinsic_aging.py']:
        copy(path, gpu / 'renderer' / path.name)
    for asset in ASSETS:
        copy(DEFAULT_ROOT / asset.path, gpu / 'model-assets/workstation' / asset.path)


def seal(args, out, key):
    if not out.is_relative_to(ROOT / '.runtime') or not (out / 'payload').is_dir():
        raise ValueError('Use a staged release directory under .runtime.')
    if any((out / name).exists() for name in ('manifest.json', 'manifest.ed25519', 'bootstrap')):
        raise ValueError('Seal an unsigned staging directory.')
    policy = json.loads((ROOT / 'release/installer/release-content-policy.json').read_bytes())
    manifest = content_manifest(list(manifest_files(out / 'payload')), args.epoch, args.content_revision, policy)
    message = (json.dumps(manifest, sort_keys=True, separators=(',', ':')) + '\n').encode('utf-8')
    (out / 'manifest.json').write_bytes(message)
    (out / 'manifest.ed25519').write_bytes(key.sign(message))
    public = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    print(f'Signed epoch {args.epoch}, {len(manifest["files"])} files, manifest SHA-256 {hashlib.sha256(message).hexdigest()}',
          flush=True)
    print('Release public key SHA-256 ' + hashlib.sha256(public).hexdigest(), flush=True)
    subprocess.run(['dotnet', 'publish', str(ROOT / 'release/installer/ChronoMorphInstaller.csproj'),
                    '-c', 'Release', '-r', 'win-x64', '--self-contained', 'true', '-p:PublishSingleFile=true',
                    f'-p:ChronoMorphMinimumEpoch={args.epoch}', '-p:DebugType=None', '--nologo',
                    '-o', str(out / 'bootstrap')], cwd=ROOT, check=True)
    installer = out / 'bootstrap/ChronoMorphInstaller.exe'
    installer_digest = f'{digest(installer)}  {installer.name}\n'.encode('ascii')
    (out / 'bootstrap/installer.sha256').write_bytes(installer_digest)
    (out / 'bootstrap/installer.sha256.ed25519').write_bytes(key.sign(installer_digest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--key', type=Path)
    parser.add_argument('--initialize-key', action='store_true')
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--epoch', type=int)
    parser.add_argument('--content-revision', type=int)
    parser.add_argument('--native', type=Path)
    parser.add_argument('--webview', type=Path)
    parser.add_argument('--python', type=Path)
    parser.add_argument('--node', type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--stage-only', action='store_true', help='Stage input and report its content digest for independent approval.')
    modes.add_argument('--seal-staged', action='store_true', help='Sign a previously staged, independently approved content revision.')
    args = parser.parse_args()
    if not args.stage_only and not args.key:
        parser.error('Key initialization and signing require --key.')
    if args.initialize_key:
        release_key(args.key.resolve(), True)
        return
    if not args.bundle or (not args.seal_staged and not all((args.native, args.webview, args.python, args.node))):
        parser.error('Packaging requires a bundle path and all four runtime inputs unless sealing previously staged input.')
    if not args.stage_only and ((args.epoch or 0) < 1 or (args.content_revision or 0) < 1):
        parser.error('Signing requires a positive epoch and --content-revision.')
    out = args.bundle.resolve()
    key = None if args.stage_only else release_key(args.key.resolve(), False)
    if not args.seal_staged:
        stage(args, out)
    if args.stage_only:
        print('Staged payload SHA-256 ' + payload_digest(list(manifest_files(out / 'payload'))), flush=True)
    else:
        seal(args, out, key)


if __name__ == '__main__':
    main()
