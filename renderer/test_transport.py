import datetime
import http.client
import ipaddress
import io
import json
import os
from pathlib import Path
import socket
import ssl
import subprocess
import sys
import tempfile
import time
import unittest

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from renderer import hd_worker


def test_cmh_wire_exact_boundaries():
    fixture = Path(__file__).resolve().parents[1] / "tests/fixtures/extrinsic-v1.json"
    wire = json.loads(fixture.read_bytes())["wire"]
    old, new, old_rgb, new_rgb, old_depth, new_depth, boot, relay = wire
    assert (hd_worker.HEADER.size, hd_worker.HEADER.size + hd_worker.SCENARIO.size) == (old, new)
    assert (hd_worker.MAX_PACKET, hd_worker.BOOT_LIMIT, hd_worker.MAX_PACKET + hd_worker.BOOT_LIMIT) == (new_depth, boot, relay)
    for version, rgb, depth in ((b"CMH1", old_rgb, old_depth), (b"CMH2", new_rgb, new_depth)):
        for flags, length in ((0, rgb), (4, depth)):
            header = hd_worker.HEADER.pack(version, 1024, 1024, 144, 1020, 1, flags, *[0] * 21)
            if version == b"CMH2":
                header += hd_worker.SCENARIO.pack(4, 1, 1000, -1000, 0)
            assert hd_worker.frame_header(header, length)[5] == len(header)
            for invalid, size in ((header[:-1], length), (header, length - 1), (header, length + 1)):
                with pytest.raises(ValueError):
                    hd_worker.frame_header(invalid, size)
    prefix = json.dumps({"length": new_depth}).encode()
    for length in (boot, boot + 1):
        record = io.BytesIO(prefix.ljust(length - 1, b" ") + b"\n")
        if length == boot:
            assert hd_worker.read_boot(record)["length"] == new_depth
        else:
            with pytest.raises(ValueError):
                hd_worker.read_boot(record)


def test_cmh2_ingress_guards_and_owned_buffers(monkeypatch):
    size = 68 + 6 * 128 ** 2
    base = hd_worker.HEADER.pack(b"CMH2", 128, 128, 300, 600, 1, 0, *[0] * 21)
    valid = hd_worker.SCENARIO.pack(4, 1, 1000, -1000, 0)
    for scenario in ((5, 1, 0, 0, 0), (1, 0, 0, 0, 0), (1, 1, -32768, 0, 0),
                     (1, 1, 0, 32767, 0), (1, 1, 0, 0, 1)):
        with pytest.raises(ValueError):
            hd_worker.frame_header(base + hd_worker.SCENARIO.pack(*scenario), size)
    wipes = []
    wipe = hd_worker.wipe_packet

    def observe(buf):
        wipe(buf)
        wipes.append((len(buf), not any(buf)))

    monkeypatch.setattr(hd_worker, "wipe_packet", observe)
    with pytest.raises(ValueError):
        hd_worker.read_frame(io.BytesIO(base + valid + b"secret sentinel"), size)
    assert wipes == [(size, True), (68, True)]


class TransportTest(unittest.TestCase):
    def test_only_client_certificate_can_reach_worker_guard(self):
        now = datetime.datetime.now(datetime.timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)

            def issue(name, issuer=None, usage=None):
                key = ec.generate_private_key(ec.SECP256R1())
                subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
                built = (x509.CertificateBuilder().subject_name(subject)
                         .issuer_name(issuer[1].subject if issuer else subject)
                         .public_key(key.public_key()).serial_number(x509.random_serial_number())
                         .not_valid_before(now - datetime.timedelta(minutes=1))
                         .not_valid_after(now + datetime.timedelta(hours=1))
                         .add_extension(x509.BasicConstraints(ca=issuer is None, path_length=None), True))
                if usage:
                    built = built.add_extension(x509.ExtendedKeyUsage([usage]), True)
                if usage == ExtendedKeyUsageOID.SERVER_AUTH:
                    built = built.add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), False)
                cert = built.sign(issuer[0] if issuer else key, hashes.SHA256())
                (directory / (name + ".pem")).write_bytes(cert.public_bytes(serialization.Encoding.PEM))
                (directory / (name + ".key")).write_bytes(key.private_bytes(
                    serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
                return key, cert

            ca = issue("ca")
            issue("server", ca, ExtendedKeyUsageOID.SERVER_AUTH)
            issue("client", ca, ExtendedKeyUsageOID.CLIENT_AUTH)
            with socket.socket() as free:
                free.bind(("127.0.0.1", 0))
                port = free.getsockname()[1]
            env = {**os.environ, "STUDIO_WORKER_PORT": str(port), "STUDIO_GPU_LOCK": str(directory / "controller.lock"),
                   "STUDIO_WORKER_TOKEN": "t" * 32, "STUDIO_WORKER_SERVER_CERT": str(directory / "server.pem"),
                   "STUDIO_WORKER_SERVER_KEY": str(directory / "server.key"), "STUDIO_WORKER_CA": str(directory / "ca.pem")}
            env.pop("CHRONOMORPH_MODELS", None)
            worker = subprocess.Popen([sys.executable, str(Path(__file__).with_name("service.py"))],
                                      env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                for _ in range(70):
                    if worker.poll() is not None:
                        self.fail("Loopback controller exited before binding.")
                    try:
                        with socket.create_connection(("127.0.0.1", port), timeout=.15):
                            break
                    except OSError:
                        time.sleep(.07)
                else:
                    self.fail("Loopback controller did not bind.")
                trust = ssl.create_default_context(cafile=str(directory / "ca.pem"))

                def call(context):
                    conn = http.client.HTTPSConnection("127.0.0.1", port, context=context, timeout=3)
                    try:
                        conn.request("POST", "/predict", "{}", {"Content-Type": "application/json", "X-Worker-Auth": "wrong"})
                        return conn.getresponse().status
                    finally:
                        conn.close()

                with self.assertRaises((OSError, http.client.RemoteDisconnected)):
                    call(trust)
                trust.load_cert_chain(directory / "client.pem", directory / "client.key")
                self.assertEqual(call(trust), 403)
            finally:
                worker.terminate()
                worker.wait(timeout=8)
                lock = directory / "controller.lock"
                for attempt in range(40):
                    try:
                        lock.unlink(missing_ok=True)
                        break
                    except PermissionError:
                        if attempt == 39:
                            raise
                        time.sleep(.05)
