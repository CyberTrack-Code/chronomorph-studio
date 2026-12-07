"""Single-generation, authenticated numeric loopback worker."""
import base64
from contextlib import contextmanager, redirect_stdout
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import re
import socket
from struct import Struct
import sys
from threading import Thread
from time import sleep

from .hd_assets import ASSETS, DEFAULT_ROOT, check_path, verify
from .hd_hardware import VideoMemoryError
from .hd_runtime import ROOT, assert_profile, offline_environment
from .extrinsic_aging import RECIPE, Scenario, compile_extrinsic

HEADER = Struct(">4sHHHHIH21h")
SCENARIO = Struct(">BBhhH")
MIN_PACKET = HEADER.size + 6 * 128 ** 2
MAX_PACKET = HEADER.size + SCENARIO.size + 7 * 1024 ** 2
BOOT_LIMIT = 1024
PIPE_OUTCOMES = ("anchor", "garment", "rocm", "assets", "verification", "memory", "runtime")
SECURITY_HEADERS = {"host", "origin", "authorization", "x-worker-csrf", "content-length", "content-type"}
DENIED_HEADERS = {"expect", "transfer-encoding", "upgrade", "forwarded", "x-forwarded-for", "x-forwarded-host"}
TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")
ORIGIN = re.compile(r"http://127\.0\.0\.1:[1-9][0-9]{0,4}")


def frame_header(packet, length):
    if len(packet) < HEADER.size:
        raise ValueError("The HD frame header ended early.")
    magic, width, height, reference, target, revision, flags, *ticks = HEADER.unpack_from(packet)
    depth = bool(flags & 4)
    pixels = width * height
    size = HEADER.size
    scenario = Scenario()
    if magic == b"CMH2" and len(packet) >= HEADER.size + SCENARIO.size:
        preset, recipe, uv, routine, reserved = SCENARIO.unpack_from(packet, HEADER.size)
        if recipe != RECIPE or reserved or (flags & 2 and (preset or uv or routine)):
            raise ValueError("The HD recipe is invalid.")
        scenario = Scenario(preset, uv, routine)
        size += SCENARIO.size
    elif magic != b"CMH1":
        raise ValueError("The HD frame version is invalid.")
    q = compile_extrinsic(reference, target, scenario)
    if (q is None or not 128 <= min(width, height) <= max(width, height) <= 1024
            or not 144 <= reference <= 1020 or not 144 <= target <= 1020 or revision == 0 or flags & ~7
            or not all(-1000 <= tick <= 1000 for tick in ticks) or ticks[15] < 0
            or length != size + (7 if depth else 6) * pixels
            or (depth and flags & 3)):
        raise ValueError("The HD frame header is invalid.")
    return width, height, revision, flags, [tick / 1000 for tick in ticks], size, q


def unpack(packet):
    return frame_header(packet, len(packet))[:5]


def wipe_packet(packet):
    zero = bytes(65536)
    view = memoryview(packet)
    for offset in range(0, len(view), len(zero)):
        end = min(len(view), offset + len(zero))
        view[offset:end] = zero[:end - offset]


def read_frame(stream, length):
    prefix = bytearray(HEADER.size + SCENARIO.size)
    packet = None
    try:
        if stream.readinto(prefix) != len(prefix):
            raise ValueError("The HD header ended early.")
        frame_header(prefix, length)
        packet = bytearray(length)
        packet[:len(prefix)] = prefix
        if stream.readinto(memoryview(packet)[len(prefix):]) != length - len(prefix):
            raise ValueError("The HD frame ended early.")
        return packet
    except BaseException:
        if packet is not None:
            wipe_packet(packet)
        raise
    finally:
        wipe_packet(prefix)


def token_bytes(value):
    if not isinstance(value, str) or not TOKEN.fullmatch(value):
        raise ValueError("Invalid private handoff.")
    raw = base64.urlsafe_b64decode(value + "=")
    if base64.urlsafe_b64encode(raw).decode()[:-1] != value:
        raise ValueError("Noncanonical private handoff.")
    return raw


def matches(value, expected):
    try:
        return hmac.compare_digest(token_bytes(value), expected)
    except ValueError:
        return False


def progress(stage):
    print(stage, flush=True)


@contextmanager
def pinned_files(root, boundary=None):
    # Share-read-only handles prevent file replacement or writes through the native parsers' reopen.
    import ctypes as c
    from ctypes import wintypes as w

    kernel = c.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.restype = w.HANDLE
    create.argtypes = (w.LPCWSTR, w.DWORD, w.DWORD, c.c_void_p, w.DWORD, w.DWORD, w.HANDLE)
    close = kernel.CloseHandle
    close.argtypes = (w.HANDLE,)
    handles = []
    try:
        paths = [root / asset.path for asset in ASSETS]
        directories = {directory for path in paths for directory in path.parents if directory == root or root in directory.parents}
        for path in (*sorted(directories, key=lambda p: len(p.parts)), *paths):
            check_path(path, boundary)
            handle = create(str(path), 0x80000000, 1, None, 3, 0x02200000, None)
            if handle == c.c_void_p(-1).value:
                raise ValueError(f"Could not pin the local model entry: {path.name}")
            handles.append(handle)
        verify(root, boundary)
        yield
    finally:
        for handle in reversed(handles):
            close(handle)


def run_job(packet, identity, boundary=None, adapter_checked=False, broker_sample=None, appearance_probe=False):
    width, height, _, flags, controls, header_size, q = frame_header(packet, len(packet))
    pixels = width * height
    target_start = header_size + 3 * pixels
    target_bytes = memoryview(packet)[target_start:target_start + 3 * pixels]
    if flags & 1:
        if memoryview(packet)[header_size:target_start] != target_bytes:
            raise ValueError("The declared no-edit frame differs from the source.")
        return target_bytes, "anchor"
    if flags & 2:
        return target_bytes, "garment"
    progress("trace render frame accepted")
    assets_ready = False
    try:
        with pinned_files(DEFAULT_ROOT, boundary):
            assets_ready = True
            progress("trace model files pinned and verified")
            assert_profile()
            import numpy as np
            import torch
            from .hd_hardware import assert_isolated
            from .hd_graph import render
            progress("trace render graph imported")

            if not adapter_checked:
                assert_isolated(torch, identity)
                progress("trace isolated HIP numeric canary passed")
            source = np.frombuffer(packet, dtype=np.uint8, count=3 * pixels,
                                   offset=header_size).reshape(height, width, 3)
            target = np.frombuffer(target_bytes, dtype=np.uint8).reshape(height, width, 3)
            depth = (np.frombuffer(packet, dtype=np.uint8, count=pixels,
                                   offset=target_start + 3 * pixels).reshape(height, width) if flags & 4 else None)
            args = (DEFAULT_ROOT, source, target, controls, depth, progress, 210611, broker_sample)
            if appearance_probe:
                return render(*args, extrinsic=q if any(q) else None, appearance_probe=True), "rocm"
            return (render(*args, extrinsic=q) if any(q) else render(*args)), "rocm"
    except (OSError, ValueError) as error:
        progress("trace " + type(error).__name__ + ": " + str(error).replace("\n", " ")[:200])
        return target_bytes, "verification" if assets_ready else "assets"
    except VideoMemoryError as error:
        progress("trace " + str(error))
        return target_bytes, "memory"
    except Exception as error:
        progress("trace " + type(error).__name__ + ": " + str(error).replace("\n", " ")[:200])
        return target_bytes, "memory" if type(error).__name__ == "OutOfMemoryError" else "runtime"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        self.request.settimeout(12)
        super().setup()

    def log_message(self, *_):
        pass

    def reject(self, status):
        self.close_connection = True
        self.send_response_only(status)
        self.send_header("Connection", "close")
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def handle_expect_100(self):
        self.reject(417)
        return False

    def do_POST(self):
        seen = set()
        for name, _ in self.headers.raw_items():
            name = name.lower()
            if name in DENIED_HEADERS or (name in SECURITY_HEADERS and name in seen):
                self.reject(403)
                return
            seen.add(name)
        if (self.path != "/render" or self.request_version != "HTTP/1.1" or self.client_address[0] != "127.0.0.1"
                or self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}"
                or self.headers.get("Origin") != self.server.origin
                or not matches(self.headers.get("Authorization", "").removeprefix("Bearer ")
                               if self.headers.get("Authorization", "").startswith("Bearer ") else None,
                               self.server.bearer)
                or not matches(self.headers.get("X-Worker-CSRF"), self.server.csrf)):
            self.reject(403)
            return
        length = self.headers.get("Content-Length", "")
        if not re.fullmatch(r"[1-9][0-9]{0,6}", length) or not MIN_PACKET <= int(length) <= MAX_PACKET:
            self.reject(413)
            return
        if self.headers.get("Content-Type") != "application/octet-stream":
            self.reject(415)
            return
        if self.server.used:
            self.reject(409)
            return
        self.server.used = True
        packet = result = None
        try:
            try:
                packet = read_frame(self.rfile, int(length))
                result, kind = run_job(packet, self.server.identity)
            except (ValueError, TypeError):
                self.reject(400)
                return
            self.close_connection = True
            self.send_response_only(200)
            self.send_header("Content-Length", str(memoryview(result).nbytes))
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-HD-Result", kind)
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(memoryview(result).cast("B"))
        finally:
            if result is not None and not isinstance(result, memoryview):
                result.fill(0)
            if packet is not None:
                wipe_packet(packet)

    def __getattr__(self, name):
        if name.startswith("do_"):
            return lambda: self.reject(405)
        raise AttributeError(name)


def prevent_network(event, _args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr", "socket.sendto"}:
        raise PermissionError("Outbound Python networking is disabled in the render worker.")

def watch_parent():
    if sys.platform != "win32":
        descriptor = sys.stdin.fileno()
        Thread(target=lambda: (os.read(descriptor, 1), os._exit(0)), daemon=True).start()
        return
    import ctypes as c
    import msvcrt

    pipe = c.c_void_p(msvcrt.get_osfhandle(sys.stdin.fileno()))
    peek = c.WinDLL("kernel32").PeekNamedPipe

    def monitor():
        while peek(pipe, None, 0, None, None, None):
            sleep(.1)
        os._exit(0)

    Thread(target=monitor, daemon=True).start()


class LocalServer(HTTPServer):
    def server_bind(self):
        # HTTPServer.server_bind otherwise performs reverse DNS on its bind address.
        socket.socket.bind(self.socket, self.server_address)
        self.server_address = self.socket.getsockname()
        self.server_name, self.server_port = self.server_address


def listen():
    raw = sys.stdin.buffer.readline(1024)
    boot = json.loads(raw)
    if not ORIGIN.fullmatch(boot["origin"]):
        raise ValueError("Unexpected host origin.")
    with LocalServer(("127.0.0.1", 0), Handler) as server:
        server.origin = boot["origin"]
        server.bearer = token_bytes(boot["bearer"])
        server.csrf = token_bytes(boot["csrf"])
        server.identity = boot.get("identity")
        server.used = False
        server.timeout = 150
        del boot, raw
        watch_parent()
        sys.addaudithook(prevent_network)
        print(server.server_port, flush=True)
        while not server.used:
            server.handle_request()


def sandbox_check(port):
    import ctypes as c
    from pathlib import Path
    import subprocess
    from tempfile import TemporaryFile

    # Connect to a known listening parent port before installing the Python
    # socket audit hook so this denial comes from the Windows token boundary.
    network_denial = None
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            raise RuntimeError("The AppContainer reached its parent listener.")
    except TimeoutError:
        network_denial = "timeout to confirmed listener"
    except OSError as error:
        if getattr(error, "winerror", None) != 10013:
            raise
        network_denial = "WSAEACCES"
    try:
        child = subprocess.run([sys.executable, "-B", "-c", "raise SystemExit(0)"],
                               capture_output=True, timeout=2, check=False)
        if child.returncode == 0:
            raise RuntimeError("The AppContainer created a second active process.")
    except OSError as error:
        if getattr(error, "winerror", None) not in (5, 1816):
            raise
    for key in ("TEMP", "AMD_COMGR_CACHE_DIR"):
        with TemporaryFile(dir=os.environ[key]) as probe:
            probe.write(b"ChronoMorph cache probe")
            probe.seek(0)
            if probe.read() != b"ChronoMorph cache probe":
                raise RuntimeError("The GPU AppContainer cache probe read invalid data.")
    assert_profile()
    with pinned_files(DEFAULT_ROOT, ROOT):
        print(json.dumps({"networkDenial": network_denial, "secondProcessDenied": True,
                          "privateCacheWritable": True, "verifiedAssets": len(ASSETS)}), flush=True)
    import torch
    from .hd_hardware import discover

    result = discover(torch)
    print(json.dumps(result), flush=True)
    ordinal = result["ordinal"]
    if ordinal != 0 or torch.cuda.device_count() != 1:
        raise RuntimeError("The isolated AppContainer exposed an unexpected GPU set.")
    pack = Path(torch.__file__).parent / ".kpack" / "torch_gfx1201.kpack"
    with pack.open("rb") as kernels:
        if not kernels.read(16):
            raise RuntimeError("The exact-architecture Torch kernel pack is empty.")
    print("GPU sandbox: exact gfx1201 Torch kernel pack is readable", flush=True)
    print("GPU sandbox: initializing HIP", flush=True)
    torch.cuda.init()
    kernel = c.WinDLL("kernel32")
    module = kernel.GetModuleHandleW
    module.argtypes = [c.c_wchar_p]
    module.restype = c.c_void_p
    handle = module("amdhip64_7.dll")
    if not handle:
        raise RuntimeError("The pinned HIP module is missing from the process.")
    hip = c.WinDLL("amdhip64_7.dll", handle=handle)
    allocate, free = hip.hipMalloc, hip.hipFree
    allocate.argtypes, free.argtypes = [c.POINTER(c.c_void_p), c.c_size_t], [c.c_void_p]
    raw = c.c_void_p()
    print("GPU sandbox: calling HIP allocation directly", flush=True)
    status = allocate(c.byref(raw), 128 * 1024)
    if status != 0 or not raw:
        raise RuntimeError(f"The AppContainer HIP allocation returned status {status}.")
    if free(raw) != 0:
        raise RuntimeError("The AppContainer HIP allocation could not be freed.")
    print("GPU sandbox: allocating FP16 storage", flush=True)
    a = torch.empty((256, 256), device=f"cuda:{ordinal}", dtype=torch.float16)
    print("GPU sandbox: launching FP16 fill", flush=True)
    a.fill_(.125)
    torch.cuda.synchronize()
    print("GPU sandbox: executing FP16 matrix multiplication", flush=True)
    if not (a @ a).eq(4).all().item():
        raise RuntimeError("The AppContainer's FP16 numerical probe failed.")
    print(json.dumps({"finiteFP16": True, "pci": result["identity"]["pci"]}), flush=True)
    print("GPU sandbox: importing CPU verifiers", flush=True)
    from .hd_verify import open_detector, open_sface

    print("GPU sandbox: initializing the CPU Face Landmarker", flush=True)
    with open_detector(DEFAULT_ROOT / "face_landmarker.task"):
        print("GPU sandbox: CPU Face Landmarker ready", flush=True)
    print("GPU sandbox: initializing CPU SFace", flush=True)
    open_sface(DEFAULT_ROOT / "sface.onnx")
    print("GPU sandbox: CPU SFace ready", flush=True)
    from . import hd_graph

    assert hd_graph.GPU == torch.device("cuda:0")
    print("GPU sandbox: diffusion graph imports complete", flush=True)


def meter():
    from .hd_hardware import VideoMemory, assert_native_abi

    assert_native_abi(ROOT)
    bus, device, function = json.loads(sys.stdin.buffer.readline(128))
    if not all(type(n) is int and 0 <= n <= limit for n, limit in zip((bus, device, function), (255, 31, 7))):
        raise ValueError("The GPU meter requires a local PCI address.")
    source = VideoMemory((bus, device, function))
    try:
        watch_parent()
        while True:
            used, _, headroom = source.sample()
            print(json.dumps([source.luid, used, headroom], separators=(",", ":")), flush=True)
            sleep(.05)
    finally:
        source.close()


def read_boot(stream):
    line = stream.readline(BOOT_LIMIT)
    if not line.endswith(b"\n"):
        raise ValueError("The inherited boot record is incomplete or exceeds its limit.")
    boot = json.loads(line)
    if (not isinstance(boot, dict) or set(boot) - {"length", "identity", "adapterMemory", "appearanceProbe"}
            or ("appearanceProbe" in boot and (boot["appearanceProbe"] is not True or not boot.get("identity")))):
        raise ValueError("The inherited boot record is invalid.")
    length = boot.get("length")
    if type(length) is not int or not MIN_PACKET <= length <= MAX_PACKET:
        raise ValueError("The inherited frame length is invalid.")
    return boot


def pipe_job():
    # The parent transfers the frame through the restricted inherited handle.
    # The OS capability replaces the development worker's loopback transport.
    stream = sys.stdin.buffer
    boot = read_boot(stream)
    length = boot["length"]
    identity = boot.get("identity")
    adapter_checked = identity is not None
    broker_sample = None
    packet = result = None
    denied_requests = 0

    def audit(event, args):
        nonlocal denied_requests
        try:
            prevent_network(event, args)
        except PermissionError:
            denied_requests += 1
            raise

    watch_parent()
    sys.addaudithook(audit)
    if adapter_checked:
        broker_sample = boot.get("adapterMemory")
        if (not isinstance(broker_sample, list) or len(broker_sample) != 2
                or not all(type(item) is int and 0 <= item <= 65536 for item in broker_sample)):
            raise ValueError("The native GPU render requires a local adapter sample.")
        if broker_sample[0] > 13500 or broker_sample[1] < 1024:
            raise VideoMemoryError("The native adapter sample is outside admission limits.")
        assert_profile()
        import torch
        from .hd_hardware import assert_isolated

        assert_isolated(torch, identity)
        print("trace native_gpu_ready", file=sys.stderr, flush=True)
    response = sys.stdout.buffer
    try:
        packet = read_frame(stream, length)
        with redirect_stdout(sys.stderr):
            result, kind = run_job(packet, identity, ROOT, adapter_checked, broker_sample,
                                   appearance_probe=boot.get("appearanceProbe", False))
        response.write(bytes((PIPE_OUTCOMES.index(kind),)))
        response.write(memoryview(result).cast("B"))
        response.flush()
    finally:
        if result is not None and not isinstance(result, memoryview):
            result.fill(0)
        if packet is not None:
            wipe_packet(packet)
        if adapter_checked:
            torch.cuda.synchronize()
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
            final = {"torchFinalAllocatedBytes": torch.cuda.memory_allocated(),
                     "torchFinalReservedBytes": torch.cuda.memory_reserved()}
            print("trace torch_exit=" + json.dumps(final, separators=(",", ":")), file=sys.stderr, flush=True)
            if any(final.values()):
                raise VideoMemoryError("The restricted GPU worker retained Torch memory.")
        print(f"trace restricted_socket_attempts={denied_requests}", file=sys.stderr, flush=True)


def main():
    offline_environment()
    if sys.argv[1:] == ["--probe"]:
        watch_parent()
        from .hd_hardware import discover
        import torch

        print(json.dumps(discover(torch)), flush=True)
    elif len(sys.argv) == 3 and sys.argv[1] == "--sandbox-check":
        sandbox_check(int(sys.argv[2]))
    elif sys.argv[1:] == ["--pipe"]:
        pipe_job()
    elif sys.argv[1:] == ["--meter"]:
        meter()
    elif not sys.argv[1:]:
        listen()
    else:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
