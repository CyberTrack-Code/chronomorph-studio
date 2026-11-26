"""Loopback model sidecar. No multipart spooling or persistent photo store."""

import hmac
import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from threading import BoundedSemaphore

from contracts import InputError, decode_photo, settings_from
from pipeline import Analyzer, Renderer, checked_assets

MAX_BODY = 3_050_000
WORKER = BoundedSemaphore(1)
ANALYZER = None
RENDERER = None
TOKEN = ""


def reject_duplicates(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise InputError("Duplicate request field.")
    return value


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(5.0)
        super().setup()

    def log_message(self, *_args):
        return

    def send_bytes(self, status, body, mime="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        try:
            self.process_request()
        except (BrokenPipeError, ConnectionResetError):
            return

    def process_request(self):
        headers = self.headers
        auth = headers.get("Authorization", "")
        if (headers.get("Host") != f"127.0.0.1:{self.server.server_port}"
                or headers.get("Origin") is not None or not auth.isascii()
                or not hmac.compare_digest(auth, "Bearer " + TOKEN)):
            return self.send_bytes(403, b'{"error":"Request denied."}')
        if self.path not in {"/v1/embeddings", "/v1/render"}:
            return self.send_bytes(404, b'{"error":"Route unavailable."}')
        length = headers.get("Content-Length", "")
        if (headers.get("Transfer-Encoding") or headers.get("Content-Type") != "application/json"
                or len(headers.get_all("Content-Length", [])) != 1
                or not re.fullmatch(r"[0-9]{1,8}", length) or not 1 <= int(length) <= MAX_BODY):
            return self.send_bytes(400, b'{"error":"Invalid request size or type."}')
        if not WORKER.acquire(blocking=False):
            return self.send_bytes(429, b'{"error":"Engine is busy."}')
        batch = []
        try:
            expected = {"photos", "settings"} if self.path == "/v1/render" else {"photos"}
            raw = self.rfile.read(int(length))
            if len(raw) != int(length):
                raise InputError("Truncated body.")
            body = json.loads(raw, object_pairs_hook=reject_duplicates)
            del raw
            if (type(body) is not dict or body.keys() != expected or type(body["photos"]) is not list
                    or not 1 <= len(body["photos"]) <= 3):
                raise InputError("Invalid request.")
            settings = settings_from(body["settings"]) if self.path == "/v1/render" else None
            for encoded in body["photos"]:
                batch.append(decode_photo(encoded))
            del body, encoded
            mime = "application/json"
            if settings is None:
                vectors = []
                for image in batch:
                    vector, points, _ = ANALYZER.inspect(image)
                    vectors.append(vector.tolist())
                    vector.fill(0)
                    points.fill(0)
                status, result = 200, json.dumps({"embeddings": vectors}).encode()
            elif RENDERER is None:
                status, result = 503, b'{"error":"Rendering is disabled."}'
            else:
                with RENDERER.render(batch, settings) as output, BytesIO() as stream:
                    output.save(stream, format="JPEG", quality=90)
                    status, result, mime = 200, stream.getvalue(), "image/jpeg"
        except (InputError, json.JSONDecodeError, UnicodeDecodeError):
            status, result, mime = 422, b'{"error":"Invalid image or face."}', "application/json"
        except (TimeoutError, ConnectionError):
            return
        except Exception:  # noqa: BLE001 - do not expose exceptions or payloads from model runtimes
            status, result, mime = 500, b'{"error":"Inference failed."}', "application/json"
        finally:
            for image in batch:
                image.close()
            WORKER.release()
        self.send_bytes(status, result, mime)


def main():
    global ANALYZER, RENDERER, TOKEN
    TOKEN = os.environ.get("STUDIO_ENGINE_TOKEN", "")
    if len(TOKEN) < 32 or not TOKEN.isascii():
        raise RuntimeError("Configure a high-entropy engine token.")
    with ThreadingHTTPServer(("127.0.0.1", int(os.environ.get("STUDIO_ENGINE_PORT", "7010"))), Handler) as server:
        root = checked_assets()
        ANALYZER = Analyzer(root)
        if os.environ.get("STUDIO_LOCAL_RENDER", "1") != "0":
            RENDERER = Renderer(root, ANALYZER)
        print(f"ChronoMorph engine listening on 127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
