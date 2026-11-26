"""Single FastAPI controller for a killable, offline GPU child process."""
import asyncio
from contextlib import asynccontextmanager
import hashlib
import hmac
import json
import multiprocessing
import os
from pathlib import Path
import ssl
import threading

from fastapi import FastAPI, HTTPException, Request

MAX_BODY = 11_000_000
MAX_RESULT = 4_000_000


def child_main(pipe):
    from pipeline import FaceError, Pipeline, RenderInput
    try:
        if pipe.recv_bytes(16) != b"start":
            return
        pipeline = Pipeline()
        pipe.send_bytes(b"ready")
        while True:
            message = json.loads(pipe.recv_bytes(MAX_BODY + 32))
            try:
                data = RenderInput.model_validate(message["render"])
                value = pipeline.preflight(data) if message["action"] == "preflight" else pipeline.run(data)
                answer = {"value": value}
            except (FaceError, ValueError, OSError):
                answer = {"rejected": True}
            encoded = json.dumps(answer, separators=(",", ":")).encode()
            if len(encoded) > MAX_RESULT:
                raise ValueError("Result too large")
            pipe.send_bytes(encoded)
    except (EOFError, OSError):
        return
    finally:
        pipe.close()


class Supervisor:
    def __init__(self):
        self.child = self.pipe = self.job = None

    def stop(self):
        if self.job is not None:
            import win32job
            win32job.TerminateJobObject(self.job, 1)
            self.job.Close()
        if self.child is not None:
            if self.child.is_alive():
                self.child.kill()
            self.child.join(timeout=3)
        if self.pipe is not None:
            self.pipe.close()
        self.child = self.pipe = self.job = None

    def exchange(self, body, action):
        try:
            if self.child is None:
                context = multiprocessing.get_context("spawn")
                self.pipe, remote = context.Pipe()
                self.child = context.Process(target=child_main, args=(remote,), daemon=True)
                self.child.start()
                remote.close()
                if os.name == "nt":
                    import win32api
                    import win32con
                    import win32job
                    self.job = win32job.CreateJobObject(None, "")
                    info = win32job.QueryInformationJobObject(self.job, win32job.JobObjectExtendedLimitInformation)
                    info["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                    win32job.SetInformationJobObject(self.job, win32job.JobObjectExtendedLimitInformation, info)
                    process = win32api.OpenProcess(win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE, False, self.child.pid)
                    try:
                        win32job.AssignProcessToJobObject(self.job, process)
                    finally:
                        process.Close()
                self.pipe.send_bytes(b"start")
                if not self.pipe.poll(100) or self.pipe.recv_bytes(16) != b"ready":
                    raise TimeoutError("GPU smoke check or model initialization failed")
            envelope = b'{"action":"' + action.encode() + b'","render":' + body + b'}'
            budget = 210 if action == "predict" else 25
            target, job = self.child, self.job

            def terminate_stall():
                try:
                    if job is not None:
                        import win32job
                        win32job.TerminateJobObject(job, 1)
                    elif target.is_alive():
                        target.kill()
                except OSError:
                    pass

            watchdog = threading.Timer(budget, terminate_stall)
            watchdog.daemon = True
            watchdog.start()
            try:
                self.pipe.send_bytes(envelope)
                if not self.pipe.poll(budget):
                    raise TimeoutError("GPU deadline")
                return json.loads(self.pipe.recv_bytes(MAX_RESULT))
            finally:
                watchdog.cancel()
                watchdog.join()
        except BaseException:
            self.stop()
            raise


@asynccontextmanager
async def startup(app):
    location = Path(os.environ.get("STUDIO_GPU_LOCK", ".studio/gpu.lock")).resolve()
    location.parent.mkdir(parents=True, exist_ok=True)
    with location.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        app.state.supervisor = Supervisor()
        app.state.busy = False
        try:
            yield
        finally:
            await asyncio.to_thread(app.state.supervisor.stop)


api = FastAPI(lifespan=startup, docs_url=None, redoc_url=None, openapi_url=None)


@api.post("/preflight")
@api.post("/predict")
async def render_request(request: Request):
    if api.state.busy:
        raise HTTPException(429, "Local renderer is busy.")
    api.state.busy = True
    body = bytearray()
    try:
        async for chunk in request.stream():
            body.extend(chunk)
        action = "preflight" if request.url.path == "/preflight" else "predict"
        submitted = asyncio.create_task(asyncio.to_thread(api.state.supervisor.exchange, body, action))
        try:
            answer = await asyncio.shield(submitted)
        except asyncio.CancelledError:
            await submitted
            raise
        if answer.get("rejected"):
            raise HTTPException(422, "Reference or candidate failed the release profile gates.")
        return answer["value"]
    except (RuntimeError, TimeoutError, OSError, EOFError):
        raise HTTPException(503, "GPU worker is unavailable.") from None
    finally:
        body[:] = b"\0" * len(body)
        body.clear()
        api.state.busy = False


class Ingress:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = scope["headers"]
        fixed = dict(headers)
        auth = fixed.get(b"x-worker-auth", b"")
        secret = os.environ.get("STUDIO_WORKER_TOKEN", "").encode()
        expected = f"127.0.0.1:{os.environ.get('STUDIO_WORKER_PORT', '8123')}".encode()
        matches = hmac.compare_digest(hashlib.sha256(auth).digest(), hashlib.sha256(secret).digest())
        unique = all(sum(key == needed for key, _ in headers) == 1 for needed in
                     (b"host", b"content-type", b"content-length", b"x-worker-auth"))
        stated = fixed.get(b"content-length", b"")
        authorized = (
            unique and len(secret) >= 32 and matches and fixed.get(b"host") == expected
            and fixed.get(b"content-type") == b"application/json"
            and stated.isdigit() and len(stated) <= 8 and 0 < int(stated) <= MAX_BODY
            and scope["method"] == "POST" and scope["path"] in ("/predict", "/preflight")
        )
        if not authorized:
            await send({"type": "http.response.start", "status": 403, "headers": []})
            await send({"type": "http.response.body", "body": b"Denied"})
            return
        total = 0
        deadline = asyncio.get_running_loop().time() + 10

        async def bounded():
            nonlocal total
            try:
                remaining = deadline - asyncio.get_running_loop().time()
                packet = await asyncio.wait_for(receive(), timeout=remaining)
            except asyncio.TimeoutError:
                raise HTTPException(408, "Request deadline.") from None
            total += len(packet.get("body", b""))
            if total > MAX_BODY or total > int(stated):
                raise HTTPException(413, "Request exceeds the byte limit.")
            return packet

        await self.app(scope, bounded, send)


app = Ingress(api)

if __name__ == "__main__":
    import uvicorn
    config = uvicorn.Config(app, host="127.0.0.1", port=int(os.environ.get("STUDIO_WORKER_PORT", "8123")),
                            workers=1, access_log=False, proxy_headers=False,
                            ssl_certfile=os.environ["STUDIO_WORKER_SERVER_CERT"], ssl_keyfile=os.environ["STUDIO_WORKER_SERVER_KEY"],
                            ssl_ca_certs=os.environ["STUDIO_WORKER_CA"], ssl_cert_reqs=ssl.CERT_REQUIRED,
                            ssl_version=ssl.PROTOCOL_TLS_SERVER)
    config.load()
    config.ssl.minimum_version = ssl.TLSVersion.TLSv1_3
    uvicorn.Server(config).run()
