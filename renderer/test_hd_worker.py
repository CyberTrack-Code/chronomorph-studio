from contextlib import nullcontext
from http.client import HTTPConnection
from hashlib import file_digest
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np
import pytest

from renderer import hd_hardware, hd_verify, hd_worker
from renderer.hd_assets import ASSETS, DEFAULT_ROOT, check_file
from renderer.hd_verify import (
    SFACE_MINIMUM, detail_composite, descriptor, geometry_drift, landmarks, open_detector, open_sface,
    verify_detail,
)
from renderer.hd_worker import HEADER
from renderer.math_core import MAX_CRANIAL_RMS, FaceError, reference_separation


@pytest.mark.parametrize("gain_index", range(7))
@pytest.mark.parametrize("fixture", range(20))
def test_verifier_detail_gain_search_clears_discarded_rasters(monkeypatch, gain_index, fixture):
    """Exercise gain selection and ownership at known controlled geometry residuals."""
    shape = (8, 12, 3)
    source = np.full(shape, 30 + fixture, dtype=np.uint8)
    target = np.full(shape, 80 + fixture, dtype=np.uint8)
    candidate = np.full(shape, 175 + fixture, dtype=np.uint8)
    support = np.ones(shape[:2], dtype=bool)
    points = np.zeros((478, 2), dtype=np.float32)
    points[133] = (2, 3)
    points[362] = (9, 3)
    pose = None
    gains = (1., .6, .36, .22, .13, .08)
    fallback = gain_index == len(gains)
    preferred = hd_verify.PREFERRED_COMPOSITE_RMS - (fixture + 1) * .00001
    marginal = MAX_CRANIAL_RMS - (fixture + 1) * .00001
    rejected = MAX_CRANIAL_RMS + (fixture + 1) * .00001
    # Candidate passes. When the first trial misses the preferred limit, keep
    # it while testing lower gains. The final case exercises marginal return.
    residuals = iter([preferred] + [
        preferred if index == gain_index else marginal if index == 0 else rejected
        for index in range(len(gains))
    ])
    monkeypatch.setattr(hd_verify, "landmarks", lambda *_: (points.copy(), pose))
    monkeypatch.setattr(hd_verify, "transform", lambda *_: np.eye(2, 3))
    monkeypatch.setattr(hd_verify, "geometry_drift", lambda *_: next(residuals))
    monkeypatch.setattr(hd_verify, "descriptor", lambda *_: np.ones(1, dtype=np.float32))
    monkeypatch.setattr(hd_verify, "detail_composite", lambda *_: (candidate.copy(), support))
    monkeypatch.setattr(hd_verify, "regional_checks", lambda *_: .001)

    warp_affine = cv2.warpAffine
    trials = []

    def observe_trials(image, *args, **kwargs):
        if image.shape == shape and image is not target and image is not candidate:
            trials.append(image)
        return warp_affine(image, *args, **kwargs)

    monkeypatch.setattr(cv2, "warpAffine", observe_trials)
    progress = []
    result = verify_detail(source, target, candidate, (points, pose), None, None, 0, 0, progress.append)
    accepted_gain = 1. if fallback else gains[gain_index]
    expected = hd_verify.linear_to_srgb(hd_verify.srgb_to_linear(candidate) * accepted_gain
                                       + hd_verify.srgb_to_linear(target) * (1. - accepted_gain))
    np.testing.assert_array_equal(result, expected)
    assert progress[-1].endswith(f"gain={accepted_gain:.2f}")
    assert len(trials) == (len(gains) if fallback else gain_index + 1)
    assert all(not np.any(trial) for trial in trials if trial is not result)
    assert sum(trial is result for trial in trials) == int(not fallback)


class OutOfMemoryError(Exception):
    """Match the Torch exception type name without allocating GPU memory."""


@pytest.mark.parametrize("error_type", (hd_worker.VideoMemoryError, OutOfMemoryError))
def test_worker_memory_failure_keeps_exact_parametric_target(monkeypatch, error_type):
    pixels = 128 ** 2
    source = bytes((32, 50, 78)) * pixels
    target = bytes((33, 50, 78)) * pixels
    packet = HEADER.pack(b"CMH1", 128, 128, 420, 421, 1, 0, *([0] * 21)) + source + target
    graph = ModuleType("renderer.hd_graph")

    def memory_failure(*_):
        raise error_type("Simulated allocation limit.")

    graph.render = memory_failure
    monkeypatch.setitem(sys.modules, "renderer.hd_graph", graph)
    monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))
    monkeypatch.setattr(hd_worker, "pinned_files", lambda *_: nullcontext())
    monkeypatch.setattr(hd_worker, "assert_profile", lambda: None)
    raster, outcome = hd_worker.run_job(packet, None, adapter_checked=True)
    assert outcome == "memory"
    assert raster == target


def test_worker_rejects_a_changed_discrete_adapter_before_allocation(monkeypatch):
    previous = {"name": hd_hardware.ADAPTER, "arch": hd_hardware.ARCH, "pci": [0, 3, 0], "vram": 16304}
    monkeypatch.setattr(hd_hardware, "hip_identity", lambda *_: previous | {"pci": [0, 4, 0]})
    torch = SimpleNamespace(version=SimpleNamespace(hip=hd_hardware.HIP_ABI, rocm=hd_hardware.ROCM_ABI),
                            cuda=SimpleNamespace(device_count=lambda: 1))
    with pytest.raises(RuntimeError, match="adapter differs"):
        hd_hardware.assert_isolated(torch, previous)


def test_worker_socket_audit_blocks_live_listener():
    probe = subprocess.run([sys.executable, "-c", """
import socket
import sys
from renderer.hd_worker import prevent_network

with socket.socket() as listener:
    listener.bind(('127.0.0.1', 0))
    listener.listen(1)
    address = listener.getsockname()
    with socket.create_connection(address, timeout=1), listener.accept()[0]:
        pass
    sys.addaudithook(prevent_network)
    try:
        socket.create_connection(address, timeout=1)
    except PermissionError as error:
        print(error)
    else:
        raise AssertionError('The audit hook allowed a real socket connection')
"""], check=True, text=True, capture_output=True, timeout=10)
    output = probe.stdout.strip()
    assert output == "Outbound Python networking is disabled in the render worker."
    print("Socket audit positive control: " + output)


if os.environ.get("CHRONOMORPH_LIVE_GPU_FAULT") == "1":
    def test_gpu_fault_rejects_nonfinite_denoising_result(monkeypatch, capsys):
        from renderer.hd_runtime import offline_environment
        offline_environment()
        import torch
        from renderer.hd_graph import UnionPipeline, render
        from renderer.hd_hardware import assert_isolated, discover

        discovery = discover(torch)
        assert discovery["ordinal"] == 0
        assert_isolated(torch, discovery["identity"])
        original = UnionPipeline.__call__

        def poison(pipeline, *args, **kwargs):
            output = original(pipeline, *args, **kwargs)
            assert output.images.device == torch.device("cuda:0")
            assert output.images.isfinite().all().item()
            output.images[0, 0, 0, 0] = float("nan")
            return output

        monkeypatch.setattr(UnionPipeline, "__call__", poison)
        root = Path(__file__).resolve().parent.parent / "public" / "demo"
        source, target = (cv2.cvtColor(cv2.imread(str(root / name)), cv2.COLOR_BGR2RGB)
                          for name in ("reference.webp", "projection.webp"))
        states = []
        with pytest.raises(RuntimeError, match="did not follow the specified finite step sequence") as rejection:
            render(DEFAULT_ROOT, source, target, [0] * 21, None, states.append, 210611)
        assert "trace first denoising step completed" in states
        assert "decoding" not in states
        output = capsys.readouterr().out
        prefix = "trace vram="
        report = next(line for line in output.splitlines() if line.startswith(prefix))
        memory = json.loads(report.removeprefix(prefix))
        assert memory["torchFinalAllocatedBytes"] == memory["torchFinalReservedBytes"] == 0
        print(report)
        print("Live RX 9070 XT fault injection: " + str(rejection.value))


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


def test_detail_composite_preserves_a_patterned_boundary():
    rows, columns = np.indices((96, 96))
    stripes = np.where((columns // 2 + rows // 2) % 2, 154, 108).astype(np.uint8)
    target = np.repeat(stripes[..., None], 3, axis=2)
    generated = np.roll(target, 1, axis=1)
    valid = columns >= 36
    boundary = np.array([[36, 12], [46, 12], [46, 83], [36, 83]])
    composite, support = detail_composite(target, generated, valid, (boundary,))
    assert np.array_equal(composite[:, :36], target[:, :36])
    assert np.array_equal(composite[12:84, 36:47], target[12:84, 36:47])
    assert np.any(composite[support] != target[support])


def test_inherited_worker_frame_reports_zero_python_socket_attempts():
    frame = bytes((32, 50, 78)) * (128 ** 2)
    packet = HEADER.pack(b"CMH1", 128, 128, 420, 420, 1, 1, *([0] * 21)) + frame * 2
    with subprocess.Popen([sys.executable, "-E", "-s", "-B", "-m", "renderer.hd_worker", "--pipe"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as worker:
        try:
            worker.stdin.write(json.dumps({"identity": None, "length": len(packet)}).encode() + b"\n" + packet)
            worker.stdin.flush()
            assert worker.stdout.read(len(frame) + 1) == b"\0" + frame
            assert worker.wait(timeout=5) == 0
            assert worker.stderr.read().strip() == b"trace restricted_socket_attempts=0"
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()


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


@pytest.mark.skipif(os.environ.get("CHRONOMORPH_LIVE_SFACE") != "1", reason="requires the pinned MediaPipe and SFace model assets")
def test_deterministic_verification_matrix(monkeypatch):
    from renderer.hd_runtime import offline_environment
    offline_environment()
    repository = Path(__file__).resolve().parent.parent
    negative_path = repository / "tests" / "fixtures" / "sface-identity-negative.png"
    with negative_path.open("rb") as fixture:
        assert file_digest(fixture, "sha256").hexdigest() == "88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5"

    def rgb(path):
        return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)

    source = rgb(repository / "public/demo/reference.webp")
    age_target = rgb(repository / "public/demo/projection.webp")
    impostor = cv2.resize(rgb(negative_path)[35:235, 120:350], (768, 668))
    transformed = []
    warp_affine = cv2.warpAffine

    def observe_owned_frames(*args, **kwargs):
        output = warp_affine(*args, **kwargs)
        if output.shape == source.shape:
            transformed.append(output)
        return output

    monkeypatch.setattr(cv2, "warpAffine", observe_owned_frames)
    session = open_sface(DEFAULT_ROOT / "sface.onnx")
    with open_detector(DEFAULT_ROOT / "face_landmarker.task") as detector:
        source_geometry = landmarks(detector, source)
        points, pose = source_geometry
        separation = reference_separation(points)
        y, x = np.indices(source.shape[:2], dtype=np.float32)
        lip_x, lip_y = points[13]
        influence = np.exp(-((x - lip_x) / 60) ** 4 - ((y - lip_y) / 26) ** 4)
        expression_target = cv2.remap(source, x, (y + 4 * influence).astype(np.float32), interpolation=cv2.INTER_LINEAR)
        assert not np.array_equal(expression_target, source)

        accepted = []
        for case, target in (("age illustration", age_target), ("local expression deformation", expression_target)):
            candidate = target.astype(np.int16)
            # Confine known synthetic detail to the cheeks and keep the optical anchors untouched.
            target_points, _ = landmarks(detector, target)
            cheek_x, cheek_y = target_points[[116, 123, 147, 187, 205]].mean(axis=0)
            envelope = np.exp(-((x - cheek_x) / 26) ** 2 - ((y - cheek_y) / 25) ** 2)
            patch = (envelope * np.sin(x * .58) * np.sin(y * .63) * 12).astype(np.int16)
            candidate = np.clip(candidate + patch[..., None], 0, 255).astype(np.uint8)
            measured = []
            output = verify_detail(source, target, candidate, source_geometry, detector, session, 0, 0, measured.append)
            assert not np.array_equal(output, target)
            accepted.append(case)
            print(case, *measured, sep="\n")

        reference = descriptor(session, source, points)
        impostor_points, _ = landmarks(detector, impostor)
        identity_swap = descriptor(session, impostor, impostor_points)
        score = float(reference @ identity_swap)
        # Matching the two impostor frames lets geometry pass so the source
        # identity is what rejects this candidate through the complete verifier.
        with pytest.raises(FaceError, match="SFace similarity"):
            verify_detail(source, impostor, impostor, source_geometry, detector, session, 0, 0)
        anchors = [133, 362, 197]
        alignment = cv2.getAffineTransform(impostor_points[anchors].astype(np.float32), points[anchors].astype(np.float32))
        registered_impostor = cv2.warpAffine(impostor, alignment, (source.shape[1], source.shape[0]), borderMode=cv2.BORDER_REFLECT)
        blended_impostor = cv2.addWeighted(source, .587, registered_impostor, .413, 0)
        registered_impostor.fill(0)
        mixed_descriptor = descriptor(session, blended_impostor, landmarks(detector, blended_impostor)[0])
        borderline = float(reference @ mixed_descriptor)
        assert SFACE_MINIMUM - .025 < borderline < SFACE_MINIMUM
        with pytest.raises(FaceError, match="SFace similarity"):
            verify_detail(source, blended_impostor, blended_impostor, source_geometry, detector, session, 0, 0)
        print(f"Aligned cross-identity mixture rejected at SFace {borderline:.6f}")
        warped = points.copy()
        warped[197] += [7, 7]
        drift = geometry_drift(points, pose, warped, pose, separation)
        assert drift > MAX_CRANIAL_RMS
        bridge_x, bridge_y = landmarks(detector, age_target)[0][197]
        bridge = np.exp(-((x - bridge_x) / 70) ** 4 - ((y - bridge_y) / 70) ** 4)
        warped_image = cv2.remap(age_target, (x + 28 * bridge).astype(np.float32),
                                 (y + 40 * bridge).astype(np.float32), interpolation=cv2.INTER_LINEAR)
        with pytest.raises(FaceError, match="candidate cranial drift") as warped_rejection:
            verify_detail(source, age_target, warped_image, source_geometry, detector, session, 0, 0)
        print(warped_rejection.value)
        with pytest.raises(FaceError, match="contribution"):
            verify_detail(source, age_target, age_target, source_geometry, detector, session, 0, 0)
        assert transformed and all(not np.any(frame) for frame in transformed)
        print(f"{len(transformed)} verifier-owned raster copies zeroed after acceptance and rejection")
        print(f"identity swap similarity={score:.6f}, corrupted-anchor normalized RMS={drift:.6f}")
        print(json.dumps({"fixtureConfusionMatrix": {"TP": len(accepted), "TN": 4, "FP": 0, "FN": 0}}))
def test_v2_appearance_verification_checks_alignment_support_and_causal_direction():
    from renderer.hd_verify import appearance_features, qualification_appearance, require_appearance
    from renderer.math_core import FaceError

    goal = np.full((256, 256, 3), 128, dtype=np.uint8)
    candidate = goal.copy()
    eligible = np.ones(goal.shape[:2], dtype=bool)
    points = np.zeros((478, 2), dtype=np.float64)
    points[[234, 454, 10, 152]] = ((20, 128), (236, 128), (128, 20), (128, 236))
    q = (32000, 30000, 31000, 32767)
    wanted, final = appearance_features(goal, candidate, points, eligible, q, 0.)
    require_appearance(wanted, final, q)
    candidate[::2] = 192
    wanted, final = appearance_features(goal, candidate, points, eligible, q, 0.)
    with pytest.raises(FaceError, match="diverges"):
        require_appearance(wanted, final, q)
    with pytest.raises(FaceError, match="support"):
        appearance_features(goal, candidate, points, eligible & False, q, 0.)
    with pytest.raises(FaceError, match="invalid"):
        appearance_features(goal, candidate, points, eligible, q, float("inf"))
    zero = (0., 0., 0., 0.)
    changes = (.005, -.008, 0., .004)
    assert qualification_appearance(zero, changes, zero, changes, q) == (2,)
    with pytest.raises(FaceError, match="direction"):
        qualification_appearance(zero, changes, zero, (.005, .008, 0., .004), q)
