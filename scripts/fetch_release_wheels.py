"""Fetch the fixed Windows release wheel inventory during connected provisioning."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import urlopen


root = Path(__file__).resolve().parents[1]
wheelhouse = root / 'wheelhouse'
hosts = {'files.pythonhosted.org', 'stable.repo.amd.com'}


def sha256(path):
    with path.open('rb') as payload:
        return file_digest(payload, 'sha256').hexdigest()


def fetch(url, destination, expected):
    with urlopen(url, timeout=90) as source:
        uri = urlsplit(source.url)
        if uri.scheme != 'https' or uri.hostname not in hosts:
            raise ValueError('Unexpected wheel download host.')
        with destination.open('xb') as output:
            shutil.copyfileobj(source, output, length=1024 * 1024)
    if sha256(destination) != expected:
        raise ValueError(f'Wrong SHA-256 for {destination.name}')


def provision(entry):
    filename = entry['file']
    if filename != Path(filename).name or not filename.endswith('.whl'):
        raise ValueError('Unsafe wheelhouse filename')
    target = wheelhouse / filename
    expected = entry['sha256']
    if target.exists():
        if sha256(target) != expected:
            raise ValueError(f'Lock mismatch for existing {filename}')
        return
    uri = urlsplit(entry['url'])
    if uri.scheme != 'https' or uri.hostname not in hosts:
        raise ValueError('Unexpected wheel source host.')
    with TemporaryDirectory(dir=wheelhouse) as working:
        directory = Path(working)
        output = directory / filename
        if source_hash := entry.get('sourceSha256'):
            source = directory / 'rocm-10.0.0.tar.gz'
            if version('setuptools') != entry['buildSetuptools']:
                raise ValueError('The ROCm metapackage build needs the pinned setuptools version.')
            fetch(entry['url'], source, source_hash)
            environment = dict(os.environ, SOURCE_DATE_EPOCH=str(entry['sourceDateEpoch']))
            subprocess.run([sys.executable, '-m', 'pip', '--isolated', 'wheel', '--no-index', '--no-deps',
                            '--no-build-isolation', '--no-cache-dir', '--disable-pip-version-check',
                            '--wheel-dir', str(directory), str(source)], env=environment, check=True)
            if sha256(output) != expected:
                raise ValueError('The rebuilt ROCm metapackage differs from the wheel lock.')
        else:
            fetch(entry['url'], output, expected)
        output.rename(target)


if __name__ == '__main__':
    if sys.platform != 'win32' or sys.version_info[:2] != (3, 12):
        raise SystemExit('Use Windows CPython 3.12 for release provisioning.')
    wheelhouse.mkdir(exist_ok=True)
    inventory = json.loads((root / 'release/wheels.json').read_text(encoding='utf-8'))
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(provision, inventory))
    print(f'Provisioned and SHA-256 checked {len(inventory)} release wheels.')
