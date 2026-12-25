"""T3.12 unit tests for Speech MCP D4 operator forwarding (indextts2.synthesize, cosyvoice3.synthesize)."""
from __future__ import annotations

import asyncio
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import threading
import unittest
from unittest.mock import AsyncMock, patch

from speech_mcp.domain import Failure, digest, new_id
from speech_mcp.server import applications
from speech_mcp.service import Service
import httpx


class _MockSpeechOperatorHandler(BaseHTTPRequestHandler):
    calls: list[dict] = []
    stopped: bool = False

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        payload = json.loads(raw.decode("utf-8"))
        type(self).calls.append({
            "headers": {k.lower(): v for k, v in self.headers.items()},
            "payload": payload,
        })
        if type(self).stopped:
            self.send_response(409)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({
                "jsonrpc": "2.0",
                "id": payload.get("id"),
                "error": {"code": -32002, "message": "APP_STOPPED"},
            }).encode("utf-8"))
            return
        tool_name = (payload.get("params") or {}).get("name", "")
        args = (payload.get("params") or {}).get("arguments") or {}
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({
            "jsonrpc": "2.0",
            "id": payload.get("id"),
            "result": {
                "task_id": f"op-{tool_name}-task-1",
                "project_id": args.get("project_id", ""),
                "status": "queued",
            },
        }).encode("utf-8"))


class _ZeroQueueStore:
    def healthy(self) -> None:
        return None

    def create(self, *args, **kwargs):
        raise AssertionError("speech-mcp must NOT enqueue locally when forwarding to operator")


class _StubPeers:
    def __init__(self) -> None:
        self.open = AsyncMock(return_value={"files": []})
        self.close = AsyncMock()
        self.runtime = None


class TestSpeechOperatorForwardingT312(unittest.TestCase):
    def setUp(self) -> None:
        _MockSpeechOperatorHandler.calls = []
        _MockSpeechOperatorHandler.stopped = False
        self.httpd = HTTPServer(("127.0.0.1", 0), _MockSpeechOperatorHandler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.mcp_url = f"http://127.0.0.1:{self.port}/mcp"

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_indextts2_and_cosyvoice3_forwarding_zero_lease_and_app_stopped(self) -> None:
        env = {
            "INDEXTTS2_OPERATOR_MCP_URL": self.mcp_url,
            "COSYVOICE3_OPERATOR_MCP_URL": self.mcp_url,
        }
        with patch.dict(os.environ, env):
            svc = Service(_ZeroQueueStore(), _StubPeers(), "a" * 64, cosyvoice3_model_hash="b" * 64)
            self.assertFalse(svc.gpu.enabled)
            self.assertFalse(svc.scheduler.enabled)

            p = {"organization_id": new_id(), "subject_id": new_id(), "request_id": new_id()}
            ref = {"store_id": new_id(), "artifact_id": new_id(), "version_id": new_id()}
            pid = new_id()
            rev = new_id()
            svc.peers.open.return_value = dict(project_id=pid, revision_id=rev,
                                               manifest={"files": [{"content_ref": ref}]})
            fixed = "vfa1_" + ref["version_id"]
            svc.peers.profile = AsyncMock(return_value=(
                {"engine": "indextts2", "model_manifest_sha256": "a" * 64,
                 "reference": {"content_ref": ref, "sha256": digest(b"audio")}}, "c" * 64))
            svc.peers.content = AsyncMock(return_value=(b"audio", {"mime": "audio/wav"}))

            # 1. indextts2 -> indextts2.synthesize
            res_idx = asyncio.run(
                svc.call(
                    "speech.create",
                    {
                        "project_id": pid,
                        "revision_id": rev,
                        "voice_profile": fixed,
                        "idempotency_key": "take-idx-1",
                        "utterance_id": "U01",
                        "text": "今晚月色很好。",
                        "language": "zh-CN",
                    },
                    p,
                )
            )
            self.assertEqual(_MockSpeechOperatorHandler.calls[0]["payload"]["params"]["arguments"]["voice_profile"], fixed)
            self.assertTrue(res_idx["deprecated_alias"])
            self.assertEqual(res_idx["canonical_tool"], "indextts2.synthesize")
            self.assertEqual(res_idx["operator_app_id"], "speech-indextts2")
            self.assertEqual(_MockSpeechOperatorHandler.calls[0]["headers"]["x-organization-id"], p["organization_id"])
            self.assertEqual(_MockSpeechOperatorHandler.calls[0]["headers"]["x-user-id"], p["subject_id"])

            # 2. cosyvoice3 -> cosyvoice3.synthesize
            profile, sha = svc.peers.profile.return_value
            svc.peers.profile.return_value = (profile | {"engine": "cosyvoice3", "model_manifest_sha256": "b" * 64}, sha)
            res_cosy = asyncio.run(
                svc.call(
                    "speech.create",
                    {
                        "project_id": pid,
                        "revision_id": rev,
                        "voice_profile": fixed,
                        "idempotency_key": "take-cosy-1",
                        "utterance_id": "U02",
                        "text": "おはようございます。",
                        "language": "ja-JP",
                        "engine": "cosyvoice3",
                    },
                    p,
                )
            )
            self.assertTrue(res_cosy["deprecated_alias"])
            self.assertEqual(res_cosy["canonical_tool"], "cosyvoice3.synthesize")
            self.assertEqual(res_cosy["operator_app_id"], "speech-cosyvoice3")

            # 3. APP_STOPPED propagation via FastAPI /mcp JSON-RPC endpoint
            svc.peers.profile.return_value = (profile, sha)
            _MockSpeechOperatorHandler.stopped = True
            token = "t" * 36
            app = applications(svc, token, start_worker=False)

            async def _rpc_call():
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://speech.local") as client:
                    return await client.post(
                        "/mcp",
                        headers={
                            "Authorization": f"Bearer {token}",
                            "Content-Type": "application/json",
                            "X-Organization-Id": p["organization_id"],
                            "X-User-Id": p["subject_id"],
                            "X-Request-Id": p["request_id"],
                            "X-Project-Id": pid,
                        },
                        content=json.dumps({
                            "jsonrpc": "2.0",
                            "id": p["request_id"],
                            "method": "tools/call",
                            "params": {
                                "name": "speech.create",
                                "arguments": {
                                    "project_id": pid,
                                    "revision_id": rev,
                                    "voice_profile": fixed,
                                    "idempotency_key": "take-idx-stop",
                                    "utterance_id": "U03",
                                    "text": "测试停止门禁。",
                                    "language": "zh-CN",
                                },
                            },
                        }).encode("utf-8"),
                    )

            resp = asyncio.run(_rpc_call())
            self.assertEqual(resp.status_code, 200)
            rpc_res = resp.json()["result"]
            self.assertTrue(rpc_res["isError"])
            self.assertEqual(rpc_res["structuredContent"]["error"]["code"], "APP_STOPPED")
            self.assertTrue(rpc_res["structuredContent"]["deprecated_alias"])
            self.assertEqual(rpc_res["structuredContent"]["canonical_tool"], "indextts2.synthesize")
