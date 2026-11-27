from http.client import HTTPConnection
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys

import cv2
import numpy as np
import pytest

from renderer.hd_assets import ASSETS, DEFAULT_ROOT, check_file
from renderer.hd_verify import detail_composite, descriptor, landmarks, open_detector, open_sface
from renderer.hd_worker import HEADER


def test_frozen_worker_boundary():
    origin = "http://127.0.0.1:34567"
    bearer, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HIP_", "PYTHON"))}
    with subprocess.Popen([sys.executable, "-m", "renderer.hd_worker"], env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        def send(port, headers, body=None):
            connection = HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                connection.request("POST", "/render", body, headers)
                response = connection.getresponse()
                return response.status, response.getheader("X-HD-Result"), response.read()
            finally:
                connection.close()

        try:
            worker.stdin.write(json.dumps(dict(origin=origin, bearer=bearer, csrf=csrf)).encode() + b"\n")
            worker.stdin.flush()
            port = int(worker.stdout.readline())
            assert all(bearer not in arg and csrf not in arg for arg in worker.args)
            headers = dict(Origin=origin, Authorization=f"Bearer {bearer}",
                           **{"X-Worker-CSRF": csrf, "Content-Type": "application/octet-stream"})
            frame = bytes([32, 50, 78]) * (128 ** 2)
            packet = HEADER.pack(b"CMH1", 128, 128, 420, 420, 1, 1, *([0] * 21)) + frame * 2
            for changed in ({"Origin": "http://127.0.0.1:1"}, {"Authorization": f"Bearer {csrf}"},
                            {"Host": "localhost"}, {"X-Worker-CSRF": "invalid"}, {"Transfer-Encoding": "chunked"}):
                assert send(port, headers | changed)[:2] == (403, None)
            assert send(port, headers | {"Expect": "100-continue"})[:2] == (417, None)
            assert send(port, headers, packet) == (200, "anchor", frame)
            assert worker.wait(timeout=5) == 0
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()


def test_detail_composite_preserves_the_background():
    target = np.full((100, 100, 3), 128, dtype=np.uint8)
    generated = target.copy()
    generated[25:75:2] = 141
    valid = np.zeros(target.shape[:2], dtype=bool)
    valid[20:80, 20:80] = True
    composite, support = detail_composite(target, generated, valid)
    assert np.array_equal(composite[~support], target[~support])
    assert np.count_nonzero(composite[support] != target[support]) > 0
    flat, _ = detail_composite(target, target, valid)
    assert np.array_equal(flat, target)


@pytest.mark.skipif(os.environ.get("CHRONOMORPH_LIVE_SFACE") != "1", reason="requires the pinned MediaPipe and SFace model assets")
def test_pinned_sface_cpu_on_the_synthetic_fixture():
    from renderer.hd_runtime import offline_environment
    offline_environment()
    for asset in ASSETS[:2]:
        assert check_file(DEFAULT_ROOT / asset.path, asset)
    path = Path(__file__).resolve().parent.parent / "public" / "demo" / "reference.webp"
    image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    with open_detector(DEFAULT_ROOT / "face_landmarker.task") as detector:
        points, _ = landmarks(detector, image)
    session = open_sface(DEFAULT_ROOT / "sface.onnx")
    first, second = (descriptor(session, image, points) for _ in range(2))
    assert session.get_providers() == ["CPUExecutionProvider"]
    assert first.shape == (128,)
    assert first @ second == pytest.approx(1)
