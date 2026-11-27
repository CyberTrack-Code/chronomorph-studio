"""Single-generation, authenticated numeric loopback worker."""
import base64
from contextlib import contextmanager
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
from .hd_runtime import assert_profile, offline_environment

HEADER = Struct(">4sHHHHIH21h")
MAX_PACKET = HEADER.size + 7 * 1024 ** 2
SECURITY_HEADERS = {"host", "origin", "authorization", "x-worker-csrf", "content-length", "content-type"}
DENIED_HEADERS = {"expect", "transfer-encoding", "upgrade", "forwarded", "x-forwarded-for", "x-forwarded-host"}
TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")
ORIGIN = re.compile(r"http://127\.0\.0\.1:[1-9][0-9]{0,4}")


def unpack(packet):
    magic, width, height, reference, target, revision, flags, *ticks = HEADER.unpack_from(packet)
    depth = bool(flags & 4)
    pixels = width * height
    if (magic != b"CMH1" or not 128 <= min(width, height) <= max(width, height) <= 1024
            or not 144 <= reference <= 1020 or not 144 <= target <= 1020 or revision == 0 or flags & ~7
            or not all(-1000 <= tick <= 1000 for tick in ticks) or ticks[15] < 0
            or len(packet) != HEADER.size + (7 if depth else 6) * pixels
            or (depth and flags & 3)):
        raise ValueError("The HD frame header is invalid.")
    return width, height, revision, flags, [tick / 1000 for tick in ticks]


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
def pinned_files(root):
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
            check_path(path)
            handle = create(str(path), 0x80000000, 1, None, 3, 0x02200000, None)
            if handle == c.c_void_p(-1).value:
                raise ValueError(f"Could not pin the local model entry: {path.name}")
            handles.append(handle)
        verify(root)
        yield
    finally:
        for handle in reversed(handles):
            close(handle)


def run_job(packet, identity):
    width, height, _, flags, controls = unpack(packet)
    pixels = width * height
    target_start = HEADER.size + 3 * pixels
    target_bytes = memoryview(packet)[target_start:target_start + 3 * pixels]
    if flags & 1:
        if memoryview(packet)[HEADER.size:target_start] != target_bytes:
            raise ValueError("The declared no-edit frame differs from the source.")
        return target_bytes, "anchor"
    if flags & 2:
        return target_bytes, "garment"
    progress("trace render frame accepted")
    assets_ready = False
    try:
        with pinned_files(DEFAULT_ROOT):
            assets_ready = True
            progress("trace model files pinned and verified")
            assert_profile()
            import numpy as np
            import torch
            from .hd_hardware import assert_isolated
            from .hd_graph import render

            assert_isolated(torch, identity)
            progress("trace isolated HIP numeric canary passed")
            source = np.frombuffer(packet, dtype=np.uint8, count=3 * pixels,
                                   offset=HEADER.size).reshape(height, width, 3)
            target = np.frombuffer(target_bytes, dtype=np.uint8).reshape(height, width, 3)
            depth = (np.frombuffer(packet, dtype=np.uint8, count=pixels,
                                   offset=target_start + 3 * pixels).reshape(height, width) if flags & 4 else None)
            return render(DEFAULT_ROOT, source, target, controls, depth, progress, 210611), "rocm"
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
        if not re.fullmatch(r"[1-9][0-9]{0,6}", length) or not HEADER.size <= int(length) <= MAX_PACKET:
            self.reject(413)
            return
        if self.headers.get("Content-Type") != "application/octet-stream":
            self.reject(415)
            return
        if self.server.used:
            self.reject(409)
            return
        self.server.used = True
        packet = bytearray(int(length))
        result = None
        try:
            if self.rfile.readinto(packet) != len(packet):
                self.reject(400)
                return
            try:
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
            packet[:] = bytearray(len(packet))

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


def main():
    offline_environment()
    if sys.argv[1:] == ["--probe"]:
        watch_parent()
        from .hd_hardware import discover
        import torch

        print(json.dumps(discover(torch)), flush=True)
    elif not sys.argv[1:]:
        listen()
    else:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
