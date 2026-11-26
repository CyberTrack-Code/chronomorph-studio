import asyncio
import os
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from service import Ingress


class IngressTests(unittest.IsolatedAsyncioTestCase):
    async def invoke(self, headers, packet=None, timeout=False):
        called = []
        sent = []

        async def receive():
            called.append(True)
            if timeout:
                await asyncio.sleep(0)
                raise asyncio.TimeoutError()
            return packet or {"type": "http.request", "body": b"{}", "more_body": False}

        async def send(message):
            sent.append(message)

        async def target(scope, next_packet, send_packet):
            await next_packet()

        guard = Ingress(target)
        scope = {"type": "http", "method": "POST", "path": "/predict", "headers": headers}
        with patch.dict(os.environ, {"STUDIO_WORKER_TOKEN": "k" * 32}):
            await guard(scope, receive, send)
        return called, sent

    def headers(self, token=b"k" * 32):
        return [(b"host", b"127.0.0.1:8123"), (b"x-worker-auth", token),
                (b"content-type", b"application/json"), (b"content-length", b"2")]

    async def test_reject_before_reading(self):
        called, sent = await self.invoke(self.headers(b"wrong"))
        self.assertEqual(called, [])
        self.assertEqual(sent[0]["status"], 403)
        called, sent = await self.invoke(self.headers() + [(b"host", b"127.0.0.1:8123")])
        self.assertEqual(called, [])
        self.assertEqual(sent[0]["status"], 403)

    async def test_exact_ingress_and_limits(self):
        called, _ = await self.invoke(self.headers())
        self.assertEqual(called, [True])
        with self.assertRaises(HTTPException) as oversized:
            await self.invoke(self.headers(), {"type": "http.request", "body": b"abc"})
        self.assertEqual(oversized.exception.status_code, 413)
        with self.assertRaises(HTTPException) as slow:
            await self.invoke(self.headers(), timeout=True)
        self.assertEqual(slow.exception.status_code, 408)
