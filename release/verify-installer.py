"""Verify the detached bootstrap proof and fail-closed installer cases."""
import argparse
from base64 import b64decode
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


def expect_failure(installer, bundle, store, expected):
    result = subprocess.run([str(installer), str(bundle), str(store)],
                            capture_output=True, encoding='utf-8', errors='replace', check=False, timeout=30)
    if result.returncode == 0 or expected not in result.stderr:
        raise AssertionError(result.stdout + result.stderr)
    if any(path.is_dir() for path in store.glob('*')):
        raise AssertionError('A failing installer published a directory.')
    print(result.stderr.strip())


def verify_bootstrap(bundle, key):
    bootstrap = bundle / 'bootstrap'
    installer = bootstrap / 'ChronoMorphInstaller.exe'
    message = (bootstrap / 'installer.sha256').read_bytes()
    key.verify((bootstrap / 'installer.sha256.ed25519').read_bytes(), message)
    with installer.open('rb') as stream:
        digest = file_digest(stream, 'sha256').hexdigest()
    assert message == f'{digest}  {installer.name}\n'.encode('ascii')
    print('Verified detached Ed25519 signature and SHA-256 of the installer.')
    return installer


def verify(bundle, previous, key):
    installer = verify_bootstrap(bundle, key)
    original = (bundle / 'manifest.json').read_bytes()
    signature = (bundle / 'manifest.ed25519').read_bytes()
    key.verify(signature, original)
    with TemporaryDirectory(prefix='chronomorph-installer-tests-') as directory:
        work = Path(directory)
        tampered = work / 'tampered'
        tampered.mkdir()
        entry_hash = json.loads(original)['files'][0]['sha256'].encode('ascii')
        replacement = (b'1' if entry_hash.startswith(b'0') else b'0') + entry_hash[1:]
        modified = original.replace(entry_hash, replacement, 1)
        assert len(modified) == len(original) and modified != original
        (tampered / 'manifest.json').write_bytes(modified)
        (tampered / 'manifest.ed25519').write_bytes(signature)
        expect_failure(installer, tampered, work / 'store-1', 'Ed25519 signature is invalid')
        print('Tampered manifest SHA-256 field rejected at unchanged length with no published store.')

        (tampered / 'manifest.json').write_bytes(original)
        candidate = next(entry['path'] for entry in json.loads(original)['files'] if 0 < entry['size'] <= 65536)
        content = bytearray((bundle / 'payload' / candidate).read_bytes())
        content[0] ^= 1
        damaged = tampered / 'payload' / candidate
        damaged.parent.mkdir(parents=True)
        damaged.write_bytes(content)
        expect_failure(installer, tampered, work / 'store-2', 'SHA-256 mismatch for ' + candidate)
        expect_failure(installer, previous, work / 'store-3', 'predates this installer')
        newer_store = work / 'store-4'
        newer_store.mkdir()
        (newer_store / 'epoch.json').write_text(json.dumps({
            'epoch': json.loads(original)['epoch'] + 1, 'manifestSha256': '0' * 64,
        }), encoding='utf-8')
        expect_failure(installer, bundle, newer_store, 'would roll back or replace the recorded epoch')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('previous', type=Path, nargs='?')
    parser.add_argument('--bootstrap-only', action='store_true')
    args = parser.parse_args()
    pin = Path(__file__).with_name('installer') / 'release-signing.pub'
    key = Ed25519PublicKey.from_public_bytes(b64decode(pin.read_bytes().strip(), validate=True))
    if args.bootstrap_only:
        verify_bootstrap(args.bundle.resolve(), key)
    elif args.previous:
        verify(args.bundle.resolve(), args.previous.resolve(), key)
    else:
        parser.error('The installer rejection suite needs a previous signed bundle.')
