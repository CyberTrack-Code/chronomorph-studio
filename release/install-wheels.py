"""Install the already authenticated wheel inputs into the packaged interpreter."""
from base64 import urlsafe_b64decode, urlsafe_b64encode
import csv
from hashlib import file_digest, sha256
from io import StringIO
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def wheel_members(wheel):
    with ZipFile(wheel) as package:
        record, = (name for name in package.namelist()
                   if name.count('/') == 1 and name.endswith('.dist-info/RECORD'))
        receipt = []
        for name, expected, size in csv.reader(StringIO(package.read(record).decode('utf-8'))):
            if name == record:
                continue
            path = PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts or any(':' in part or '\\' in part for part in path.parts):
                raise ValueError(f'Invalid signed wheel member: {name}')
            parts = path.parts
            if parts[0].endswith('.data'):
                if parts[1] not in ('data', 'purelib', 'platlib'):
                    raise ValueError(f'Unsupported signed wheel member: {name}')
                parts = parts[2:]
            if not expected.startswith('sha256='):
                raise ValueError(f'Missing signed wheel member SHA-256: {name}')
            relative = PurePosixPath(*parts).as_posix()
            receipt.append((relative, expected, size))
    text = StringIO(newline='')
    csv.writer(text).writerows([*receipt, (record, '', '')])
    return receipt, record, text.getvalue().encode('utf-8')


def wheel_destination(name):
    return '.runtime/hd-offline/' + ('.runtime/hd-packages' if name == 'opencv-python-headless'
                                     else 'python/Lib/site-packages')


def installed_wheel_inventory(wheels):
    installed = {}
    for wheel in wheels:
        name = wheel.name.split('-', 1)[0].replace('_', '-').lower()
        prefix = wheel_destination(name)
        members, record, contents = wheel_members(wheel)
        entries = [(path, int(size), urlsafe_b64decode(expected[7:] + '=').hex())
                   for path, expected, size in members]
        entries.append((record, len(contents), sha256(contents).hexdigest()))
        for path, size, digest in entries:
            relative = f'{prefix}/{path}'
            value = {'path': relative, 'size': size, 'sha256': digest}
            previous = installed.setdefault(relative.casefold(), value)
            if (previous['size'], previous['sha256']) != (size, digest):
                raise ValueError(f'Conflicting signed wheel members: {relative}')
    return sorted(installed.values(), key=lambda entry: entry['path'])


def install_verified_tree(wheels, unpacked, destination):
    installed = {}
    for wheel in wheels:
        members, record, contents = wheel_members(wheel)
        for relative, expected, size in members:
            target = destination / relative
            if relative.casefold() not in installed:
                target.parent.mkdir(parents=True, exist_ok=True)
                with (unpacked / relative).open('rb') as source, target.open('xb') as output:
                    shutil.copyfileobj(source, output)
                with target.open('rb') as copied:
                    actual = urlsafe_b64encode(file_digest(copied, 'sha256').digest()).decode('ascii').rstrip('=')
                if expected != 'sha256=' + actual or target.stat().st_size != int(size):
                    raise ValueError(f'Installed file failed its authenticated wheel digest: {relative}')
                installed[relative.casefold()] = (expected, size)
            elif installed[relative.casefold()] != (expected, size):
                raise ValueError(f'Conflicting signed wheel members: {relative}')
        with (destination / record).open('xb') as manifest:
            manifest.write(contents)
    print(f'Verified {len(installed)} copied wheel files against authenticated SHA-256 records.', flush=True)


def install():
    root = Path(__file__).resolve().parent
    wheelhouse = root / 'wheelhouse'
    pip_wheel, = wheelhouse.glob('pip-*.whl')
    wheels = {wheel.name.split('-', 1)[0].replace('_', '-'): wheel for wheel in wheelhouse.glob('*.whl')}
    lines = (root / 'requirements.lock').read_text(encoding='utf-8').splitlines()
    requirements = [line for line in lines if line and not line.startswith(('#', '--'))]
    main = [line for line in requirements if not line.startswith('opencv-python-headless==')]
    headless = [line for line in requirements if line.startswith('opencv-python-headless==')]
    if len(headless) != 1 or not main:
        raise ValueError('The signed lock must contain the OpenCV split and the runtime closure.')
    python = Path(sys.executable).parent
    environment = {key: value for key, value in os.environ.items() if not key.upper().startswith(('PIP_', 'PYTHON'))}
    environment['PIP_CONFIG_FILE'] = os.devnull
    launch_pip = [sys.executable, '-I', '-B', '-c',
                  "import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); runpy.run_module('pip',run_name='__main__')",
                  str(pip_wheel), '--isolated', '--disable-pip-version-check']
    with TemporaryDirectory(prefix='wheel-lock-', dir=root) as working:
        for name, selected, destination in (
            ('runtime', main, root / wheel_destination('runtime')),
            ('headless', headless, root / wheel_destination('opencv-python-headless')),
        ):
            lock = Path(working) / (name + '.lock')
            unpacked = Path(working) / (name + '-unpacked')
            lock.write_text('--require-hashes\n' + '\n'.join(selected) + '\n', encoding='utf-8')
            subprocess.run(launch_pip + [
                'install', '--no-index', '--find-links', str(wheelhouse), '--require-hashes',
                '--only-binary=:all:', '--no-deps', '--no-compile', '--no-cache-dir', '--target',
                str(unpacked), '-r', str(lock),
            ], env=environment, check=True)
            # Windows pip can move ACL-protected scratch directories into its
            # target. Copy into new directories so the AppContainer's
            # inherited read-only grant will reach all package metadata.
            install_verified_tree([wheels[line.split('==', 1)[0]] for line in selected], unpacked, destination)
    subprocess.run(launch_pip + ['check'], env=environment, check=True)
    print(f'Installed {len(requirements)} hash-locked wheel inputs with indexes disabled.', flush=True)


if __name__ == '__main__':
    install()
