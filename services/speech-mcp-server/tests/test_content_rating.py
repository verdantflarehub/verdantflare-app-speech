from __future__ import annotations

import copy
from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock

import httpx

_TESTS_DIR = Path(__file__).resolve().parent
_SRC_DIR = _TESTS_DIR.parent / "src"
for _p in (str(_SRC_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from speech_mcp.content_rating import ContentRatingError, ContentRatingStore
from speech_mcp.domain import (
    SPEECH_TOOLS_SCHEMA,
    Failure,
    TaskNotFound,
    build_text_record,
    compute_input_digest,
    digest,
    new_id,
)
from speech_mcp.server import applications
from speech_mcp.service import Service

try:
    from tests.test_speech import MemoryStore
except ModuleNotFoundError:
    from test_speech import MemoryStore


def _make_speech_task(p: dict[str, str], project_id: str, revision_id: str, utterance_id: str, text: str):
    voice_ref = {k: new_id() for k in ("store_id", "artifact_id", "version_id")}
    orig_ref = {k: new_id() for k in ("store_id", "artifact_id", "version_id")}
    edit_ref = {k: new_id() for k in ("store_id", "artifact_id", "version_id")}
    req = {
        "project_id": project_id,
        "revision_id": revision_id,
        "voice_profile": voice_ref,
        "idempotency_key": f"idem-{utterance_id}",
        "utterance_id": utterance_id,
        "text": text,
        "language": "zh-CN",
    }
    profile = {
        "schema_version": 1,
        "voice_id": "xie_xiaoe",
        "label": "谢小娥",
        "engine": "indextts2",
        "model_manifest_sha256": "a" * 64,
        "reference": {"content_ref": voice_ref, "sha256": digest(b"audio")},
        "candidate_state": "candidate",
        "listening_review": "pending",
    }
    voice_source = {"kind": "project_candidate", "voice_profile": voice_ref, "profile_sha256": "b" * 64}
    text_record = build_text_record(text)
    input_digest = compute_input_digest(text_record["sent"], voice_source, "a" * 64, req)
    outputs = [
        {
            "name": "original.wav",
            "content_ref": orig_ref,
            "sha256": digest(b"orig"),
            "size": 4,
            "mime": "audio/wav",
        },
        {
            "name": "editing.wav",
            "content_ref": edit_ref,
            "sha256": digest(b"edit"),
            "size": 4,
            "mime": "audio/wav",
        },
    ]
    now = datetime.now(timezone.utc)
    row = {
        "task_id": new_id(),
        "project_id": project_id,
        "request": req,
        "principal": copy.deepcopy(p),
        "state": {
            "profile": profile,
            "profile_sha256": "b" * 64,
            "voice_source": voice_source,
            "text": text_record,
            "input_digest": input_digest,
            "timings": {"queue_seconds": 0.1, "load_seconds": 0.2, "inference_seconds": 1.2},
            "capabilities": {"ready": True},
            "outputs": outputs,
        },
        "phase": "complete",
        "status": "succeeded",
        "created_at": now,
        "updated_at": now,
        "lease_token": None,
    }
    return row, edit_ref


class TestContentRatingStore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "speech_ratings.db"
        self.store = ContentRatingStore(self.db_path, domain="speech")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_add_only_and_human_override_lifecycle(self) -> None:
        self.assertEqual(self.store.domain, "speech")

        # 1. Rate general
        r1 = self.store.rate_content(
            version_id="ver-1",
            project_id="proj-1",
            rating="general",
            reason="clean narration line",
            rubric_version="rubric v1.0",
        )
        self.assertEqual(r1["rating"], "general")
        self.assertFalse(r1["ignored"])

        # 2. Upgrade general -> nsfw
        r2 = self.store.rate_content(
            version_id="ver-1",
            project_id="proj-1",
            rating="nsfw",
            reason="explicit_sexual_audio",
            rubric_version="rubric v1.0",
        )
        self.assertEqual(r2["rating"], "nsfw")
        self.assertFalse(r2["ignored"])
        self.assertTrue(self.store.is_nsfw("ver-1"))

        # 3. Attempt to downgrade nsfw -> general via MCP (must be ignored)
        r3 = self.store.rate_content(
            version_id="ver-1",
            project_id="proj-1",
            rating="general",
            reason="attempt to downgrade via mcp",
            rubric_version="rubric v1.0",
        )
        self.assertEqual(r3["rating"], "nsfw")
        self.assertTrue(r3["ignored"])
        self.assertTrue(self.store.is_nsfw("ver-1"))

        # 4. Clear by human
        r4 = self.store.clear_rating(
            version_id="ver-1",
            project_id="proj-1",
            actor_user_id="user-admin",
            note="false positive dramatic sigh",
        )
        self.assertEqual(r4["rating"], "general")
        self.assertEqual(r4["source"], "human")
        self.assertTrue(r4["human_cleared"])
        self.assertFalse(self.store.is_nsfw("ver-1"))

        # 4b. AI attempts to re-rate nsfw after human clear -> ignored!
        r4b = self.store.rate_content(
            version_id="ver-1",
            project_id="proj-1",
            rating="nsfw",
            reason="ai re-rate attempt",
            rubric_version="rubric v1.0",
        )
        self.assertEqual(r4b["rating"], "general")
        self.assertTrue(r4b["ignored"])
        self.assertFalse(self.store.is_nsfw("ver-1"))

        # 5. Mark by human
        r5 = self.store.mark_rating(
            version_id="ver-1",
            project_id="proj-1",
            actor_user_id="user-admin",
            reason="manual 18+ mark",
        )
        self.assertEqual(r5["rating"], "nsfw")
        self.assertEqual(r5["source"], "human")
        self.assertTrue(self.store.is_nsfw("ver-1"))

        events = self.store.list_events("ver-1")
        self.assertEqual(
            [e["event_type"] for e in events],
            ["rate", "rate", "rate", "clear", "ignored_after_clear", "rate"],
        )

    def test_validation_rejects_invalid_rating_or_reason(self) -> None:
        with self.assertRaises(ContentRatingError) as ctx_clear:
            self.store.rate_content(
                version_id="ver-1",
                project_id="proj-1",
                rating="unrated",
                reason="attempt clear",
            )
        self.assertEqual(ctx_clear.exception.error_code, "RATING_CLEAR_FORBIDDEN")

        with self.assertRaises(ContentRatingError):
            self.store.rate_content(
                version_id="ver-1",
                project_id="proj-1",
                rating="r18",
                reason="bad enum",
            )
        with self.assertRaises(ContentRatingError):
            self.store.rate_content(
                version_id="ver-1",
                project_id="proj-1",
                rating="nsfw",
                reason="   ",
            )


class TestSpeechMcpAndHttpContentRating(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "speech_ratings.db"
        self.ratings = ContentRatingStore(self.db_path, domain="speech")
        self.p = {k: new_id() for k in ("organization_id", "subject_id", "request_id")}
        self.project_id = new_id()
        self.revision_id = new_id()

        self.row_gen, self.ref_gen = _make_speech_task(
            self.p, self.project_id, self.revision_id, "U01", "风停了，东市的人声却还没散。"
        )
        self.row_nsfw, self.ref_nsfw = _make_speech_task(
            self.p, self.project_id, self.revision_id, "U02", "成人向台词测试样本。"
        )

        self.store = MemoryStore(self.row_gen)
        self.store.rows[self.row_nsfw["task_id"]] = self.row_nsfw
        self.peers = AsyncMock()
        self.peers.open.return_value = {"project_id": self.project_id, "head_revision_id": self.revision_id, "can_write": True}
        self.peers.runtime.json.return_value = {"ready": True, "model_manifest_sha256": "a" * 64}
        self.valid_wav = (
            b"RIFF\x2c\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
            b"\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x08\x00\x00\x00"
            b"\x00\x00\x01\x00\xff\xff\x00\x00"
        )
        self.peers.task_output_content.return_value = (self.valid_wav, {"mime": "audio/wav"})
        for row in (self.row_gen, self.row_nsfw):
            row["state"]["outputs"][1].update(size=len(self.valid_wav), sha256=digest(self.valid_wav))
        self.svc = Service(self.store, self.peers, "a" * 64, ratings=self.ratings)
        self.token = "s" * 32
        self.app = applications(self.svc, self.token, start_worker=False)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    async def test_capabilities_and_tools_include_rate_content(self) -> None:
        tool_names = {t["name"] for t in SPEECH_TOOLS_SCHEMA}
        self.assertIn("speech.rate_content", tool_names)
        self.assertIn("speech.list", tool_names)

        caps = await self.svc.call("speech.capabilities", {}, self.p)
        self.assertIn("content_rating", caps)
        self.assertTrue(caps["content_rating"]["supported"])
        self.assertEqual(caps["content_rating"]["tool"], "speech.rate_content")
        self.assertFalse(caps["content_rating"]["mcp_clear_supported"])

    async def test_rating_scope_and_quote_cannot_use_task_or_logical_ids(self):
        fixed = "vfa1_" + self.ref_gen["version_id"]
        args = dict(project_id=self.project_id, artifact_id=fixed, rating="nsfw", reason="test")
        quote = {"tool": "speech.rate_content", "arguments": args}
        self.assertEqual((await self.svc.call("speech.budget", quote, self.p))["status"], "free")
        self.peers.budget_access.assert_awaited_once_with(self.p, self.project_id, write=True)
        self.peers.open.assert_not_awaited()
        for patch in ({"task_id": self.row_gen["task_id"]}, {"content_ref": self.ref_gen},
                      {"version_id": self.ref_gen["version_id"]}, {"artifact_id": self.ref_gen["artifact_id"]},
                      {"artifact_id": "vfa1_" + self.ref_gen["artifact_id"]}, {"project_id": new_id()}):
            with self.assertRaises(Failure):
                await self.svc.call("speech.rate_content", args | patch, self.p)
        for key in ("subject_id", "organization_id"):
            with self.assertRaises(TaskNotFound):
                await self.svc.call("speech.rate_content", args, self.p | {key: new_id()})
        self.peers.open.return_value["can_write"] = False
        with self.assertRaisesRegex(Failure, "permission_denied"):
            await self.svc.call("speech.rate_content", args, self.p)
        self.assertFalse(self.svc.is_row_nsfw(self.row_gen))
        self.peers.open.return_value["can_write"] = True
        output = self.row_gen["state"]["outputs"][1]
        output["mime"] = "application/json"
        with self.assertRaises(TaskNotFound):
            await self.svc.call("speech.rate_content", args, self.p)
        output["mime"] = "audio/wav"
        reply = await self.svc.call("speech.rate_content", args, self.p)
        self.assertEqual(reply["artifact_id"], fixed)
        self.assertNotIn("version_id", reply)
        self.assertNotIn("content_ref", reply)
        self.assertTrue(self.svc.is_row_nsfw(self.row_gen))
        self.assertEqual(self.ratings.get(self.ref_gen["artifact_id"])["rating"], "unrated")
        self.peers.archive.assert_not_called()

    async def test_mcp_rate_content_hides_from_mcp_and_http_supports_local_switch_and_clear(self) -> None:
        # 1. Initially both tasks are visible in MCP speech.list
        initial_list = await self.svc.call("speech.list", {"project_id": self.project_id}, self.p)
        self.assertEqual(initial_list["total"], 2)

        # 2. Rate second speech take as nsfw via MCP speech.rate_content
        rate_res = await self.svc.call(
            "speech.rate_content",
            {
                "artifact_id": "vfa1_" + self.ref_nsfw["version_id"],
                "project_id": self.project_id,
                "rating": "nsfw",
                "reason": "explicit_adult_dialogue",
                "rubric_version": "rubric v1.0",
            },
            self.p,
        )
        self.assertEqual(rate_res["rating"], "nsfw")
        self.assertFalse(rate_res["ignored"])

        # 3. Attempting to downgrade via MCP general must not clear nsfw
        downgrade_res = await self.svc.call(
            "speech.rate_content",
            {
                "artifact_id": "vfa1_" + self.ref_nsfw["version_id"],
                "project_id": self.project_id,
                "rating": "general",
                "reason": "try downgrade",
                "rubric_version": "rubric v1.0",
            },
            self.p,
        )
        self.assertEqual(downgrade_res["rating"], "nsfw")
        self.assertTrue(downgrade_res["ignored"])

        # 4. MCP list now hides the nsfw task and decrements total (no placeholder)
        after_list = await self.svc.call("speech.list", {"project_id": self.project_id}, self.p)
        self.assertEqual(after_list["total"], 1)
        self.assertEqual([t["task_id"] for t in after_list["tasks"]], [self.row_gen["task_id"]])

        # 5. MCP status and result raise TaskNotFound for the nsfw task
        with self.assertRaises(TaskNotFound):
            await self.svc.call(
                "speech.status",
                {"project_id": self.project_id, "task_id": self.row_nsfw["task_id"]},
                self.p,
            )
        with self.assertRaises(TaskNotFound):
            await self.svc.call(
                "speech.result",
                {"project_id": self.project_id, "task_id": self.row_nsfw["task_id"]},
                self.p,
            )

        # 6. Unknown or cross-project version_id raises TaskNotFound
        with self.assertRaises(TaskNotFound):
            await self.svc.call(
                "speech.rate_content",
                {"artifact_id": "vfa1_" + new_id(), "project_id": self.project_id, "rating": "general", "reason": "missing"},
                self.p,
            )
        with self.assertRaises(TaskNotFound):
            await self.svc.call(
                "speech.rate_content",
                {
                    "artifact_id": "vfa1_" + self.ref_nsfw["version_id"],
                    "rating": "general",
                    "reason": "wrong project",
                    "project_id": new_id(),
                },
                self.p,
            )

        headers = {
            "Authorization": f"Bearer {self.token}",
            "X-Organization-Id": self.p["organization_id"],
            "X-User-Id": self.p["subject_id"],
            "X-Request-Id": self.p["request_id"],
        }

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="https://test",
        ) as client:
            # HTTP /api/tasks and /speech/api/tasks without X-VF-Include-NSFW hide the nsfw task
            resp_default = await client.get(f"/api/tasks?project_id={self.project_id}", headers=headers)
            self.assertEqual(resp_default.status_code, 200)
            self.assertEqual(resp_default.json()["total"], 1)

            resp_prefixed = await client.get(f"/speech/api/tasks?project_id={self.project_id}", headers=headers)
            self.assertEqual(resp_prefixed.status_code, 200)
            self.assertEqual(resp_prefixed.json()["total"], 1)

            # HTTP /api/tasks/stats and /speech/api/tasks/stats without X-VF-Include-NSFW exclude nsfw
            resp_stats = await client.get("/api/tasks/stats", headers=headers)
            self.assertEqual(resp_stats.status_code, 200)
            self.assertEqual(resp_stats.json()["total"], 1)

            resp_stats_pref = await client.get("/speech/api/tasks/stats", headers=headers)
            self.assertEqual(resp_stats_pref.status_code, 200)
            self.assertEqual(resp_stats_pref.json()["total"], 1)

            # HTTP /artifacts/{id}/content and /speech/artifacts/{id}/content without X-VF-Include-NSFW return 404
            resp_art_hidden = await client.get(f"/artifacts/{self.ref_nsfw['version_id']}/content", headers=headers)
            self.assertEqual(resp_art_hidden.status_code, 404)
            resp_art_hidden_pref = await client.get(f"/speech/artifacts/{self.ref_nsfw['version_id']}/content", headers=headers)
            self.assertEqual(resp_art_hidden_pref.status_code, 404)

            # HTTP /api/tasks with X-VF-Include-NSFW: 1 includes the nsfw task with UI fields
            resp_inc = await client.get(
                f"/api/tasks?project_id={self.project_id}",
                headers={**headers, "X-VF-Include-NSFW": "1"},
            )
            self.assertEqual(resp_inc.status_code, 200)
            inc_data = resp_inc.json()
            self.assertEqual(inc_data["total"], 2)
            nsfw_item = next(t for t in inc_data["tasks"] if t["task_id"] == self.row_nsfw["task_id"])
            self.assertEqual(nsfw_item["content_rating"], "nsfw")
            self.assertEqual(nsfw_item["content_rating_detail"]["rating"], "nsfw")
            self.assertTrue(nsfw_item["can_clear_rating"])
            self.assertFalse(nsfw_item["can_mark_rating"])

            # HTTP /api/tasks/stats with X-VF-Include-NSFW: 1 includes the nsfw task
            resp_stats_inc = await client.get(
                "/api/tasks/stats",
                headers={**headers, "X-VF-Include-NSFW": "1"},
            )
            self.assertEqual(resp_stats_inc.status_code, 200)
            self.assertEqual(resp_stats_inc.json()["total"], 2)

            hidden = await client.get(f"/artifacts/vfa1_{self.ref_nsfw['version_id']}/content", headers=headers)
            self.assertEqual(hidden.status_code, 404)
            # HTTP /artifacts/{id}/content with X-VF-Include-NSFW: 1 returns 200
            resp_art_shown = await client.get(
                f"/artifacts/{self.ref_nsfw['version_id']}/content",
                headers={**headers, "X-VF-Include-NSFW": "1"},
            )
            self.assertEqual(resp_art_shown.status_code, 200)

            # MCP JSON-RPC endpoint ignores X-VF-Include-NSFW: 1 and still hides nsfw task
            mcp_rpc = await client.post(
                "/mcp",
                headers={
                    **headers,
                    "X-Project-Id": self.project_id,
                    "X-VF-Include-NSFW": "1",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": self.p["request_id"],
                    "method": "tools/call",
                    "params": {
                        "name": "speech.status",
                        "arguments": {
                            "project_id": self.project_id,
                            "task_id": self.row_nsfw["task_id"],
                        },
                    },
                },
            )
            self.assertEqual(mcp_rpc.status_code, 200)
            self.assertTrue(mcp_rpc.json()["result"]["isError"])
            self.assertEqual(mcp_rpc.json()["result"]["structuredContent"]["error"]["code"], "task_not_found")

            # Unauthenticated call to internal clear endpoint returns 401
            resp_unauth = await client.post(
                f"/internal/content-ratings/{self.ref_nsfw['version_id']}/clear",
                json={"note": "unauthorized attempt"},
            )
            self.assertEqual(resp_unauth.status_code, 401)

            # Internal human clear endpoint restores general visibility
            resp_clear = await client.post(
                f"/internal/content-ratings/{self.ref_nsfw['version_id']}/clear",
                json={"note": "误标撤销"},
                headers=headers,
            )
            self.assertEqual(resp_clear.status_code, 200)
            self.assertEqual(resp_clear.json()["rating"], "general")
            self.assertEqual(resp_clear.json()["source"], "human")
            self.assertTrue(resp_clear.json()["human_cleared"])

            # Now MCP list and status see both tasks again
            restored_list = await self.svc.call("speech.list", {"project_id": self.project_id}, self.p)
            self.assertEqual(restored_list["total"], 2)
            status_res = await self.svc.call(
                "speech.status",
                {"project_id": self.project_id, "task_id": self.row_nsfw["task_id"]},
                self.p,
            )
            self.assertEqual(status_res["status"], "succeeded")

            # Internal human mark endpoint (/speech/internal/...) marks nsfw again
            resp_mark = await client.post(
                f"/speech/internal/content-ratings/{self.ref_nsfw['version_id']}/mark",
                json={"reason": "人工复核确认 18+"},
                headers=headers,
            )
            self.assertEqual(resp_mark.status_code, 200)
            self.assertEqual(resp_mark.json()["rating"], "nsfw")
            self.assertEqual(resp_mark.json()["source"], "human")

            marked_list = await self.svc.call("speech.list", {"project_id": self.project_id}, self.p)
            self.assertEqual(marked_list["total"], 1)

    async def test_organization_detail_only_exposes_finished_audio(self):
        from speech_mcp.dashboard import DashboardAPI
        api = DashboardAPI(self.svc)
        peer = dict(self.p, subject_id=new_id())
        row = self.row_gen
        row["state"]["profile"]["label"] = "private-voice"
        row["request"]["emotion_reference"] = {"name": "private-emotion"}
        row["state"]["outputs"].append(dict(row["state"]["outputs"][0], name="report.json", mime="application/json"))
        row["state"]["review_note"] = "private-note"
        listing = await api.query_tasks(peer)
        self.assertEqual(listing["total"], (await api.task_stats(peer))["total"])
        detail = await api.task_detail(peer, row["task_id"])
        self.assertFalse(detail["can_write"])
        self.assertEqual([item["name"] for item in detail["task"]["outputs"]], ["original.wav", "editing.wav"])
        self.assertEqual(detail["task"]["outputs"][1]["artifact_id"], "vfa1_" + self.ref_gen["version_id"])
        self.assertNotIn("private-", str((listing, detail)))
        self.assertNotIn(row["request"]["voice_profile"]["version_id"], str(detail))
        self.peers.task_output_content.assert_not_awaited()
        self.assertEqual((await api.query_tasks(dict(peer, organization_id=new_id())))["total"], 0)

    async def test_dashboard_card_actions_title_rating_and_delete(self) -> None:
        headers = {
            "Authorization": f"Bearer {self.token}",
            "X-Organization-Id": self.p["organization_id"],
            "X-User-Id": self.p["subject_id"],
            "X-Request-Id": self.p["request_id"],
        }
        tid = self.row_gen["task_id"]

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="https://test",
        ) as client:
            # 1. Verify dashboard assets include the 3-dot card action menu and NSFW badge
            mjs_resp = await client.get("/internal/dashboard/assets/dashboard.mjs", headers=headers)
            self.assertEqual(mjs_resp.status_code, 200)
            mjs_text = mjs_resp.text
            self.assertIn("card-more-btn", mjs_text)
            self.assertIn("card-action-menu", mjs_text)
            self.assertIn('data-task-action="edit"', mjs_text)
            self.assertIn('data-task-action="toggle-nsfw"', mjs_text)
            self.assertIn('data-task-action="delete"', mjs_text)
            self.assertIn("nsfw-badge", mjs_text)

            # 2. Rename task via POST /api/tasks/{task_id}/title
            rename_resp = await client.post(
                f"/api/tasks/{tid}/title",
                headers=headers,
                json={"title": "  谢小娥 · 东市重逢  "},
            )
            self.assertEqual(rename_resp.status_code, 200)
            self.assertEqual(rename_resp.json()["title"], "谢小娥 · 东市重逢")

            # Empty title rejected with 400
            bad_title = await client.post(
                f"/speech/api/tasks/{tid}/title",
                headers=headers,
                json={"title": "   "},
            )
            self.assertEqual(bad_title.status_code, 400)

            # Verify updated title appears in overview, tasks list, and detail
            ov = (await client.get("/api/overview", headers=headers)).json()
            item_ov = next(t for t in ov["recent_tasks"] if t["task_id"] == tid)
            self.assertEqual(item_ov["title"], "谢小娥 · 东市重逢")

            detail = (await client.get(f"/api/tasks/{tid}", headers=headers)).json()
            self.assertEqual(detail["title"], "谢小娥 · 东市重逢")
            self.assertEqual(detail["summary"]["title"], "谢小娥 · 东市重逢")

            # 3. Mark NSFW via POST /api/tasks/{task_id}/content-rating
            mark_resp = await client.post(
                f"/api/tasks/{tid}/content-rating",
                headers=headers,
                json={"action": "mark", "reason": "manual mark from card menu"},
            )
            self.assertEqual(mark_resp.status_code, 200)
            self.assertEqual(mark_resp.json()["content_rating"], "nsfw")

            # Hidden by default, visible with X-VF-Include-NSFW: 1
            tasks_hidden = (await client.get("/api/tasks", headers=headers)).json()
            self.assertNotIn(tid, [t["task_id"] for t in tasks_hidden["items"]])

            tasks_shown = (
                await client.get("/api/tasks", headers={**headers, "X-VF-Include-NSFW": "1"})
            ).json()
            shown_item = next(t for t in tasks_shown["items"] if t["task_id"] == tid)
            self.assertEqual(shown_item["content_rating"], "nsfw")

            # Clear NSFW via POST /speech/api/tasks/{task_id}/content-rating
            clear_resp = await client.post(
                f"/speech/api/tasks/{tid}/content-rating",
                headers=headers,
                json={"action": "clear", "reason": "manual clear from card menu"},
            )
            self.assertEqual(clear_resp.status_code, 200)
            self.assertEqual(clear_resp.json()["content_rating"], "general")
            self.assertTrue(clear_resp.json()["human_cleared"])

            # 4. Delete task via POST /api/tasks/{task_id}/delete and DELETE /speech/api/tasks/{task_id}
            del_resp = await client.post(f"/api/tasks/{tid}/delete", headers=headers, json={})
            self.assertEqual(del_resp.status_code, 200)
            self.assertEqual(del_resp.json(), {"status": "deleted", "task_id": tid})

            # Deleting again returns 404
            del_again = await client.delete(f"/speech/api/tasks/{tid}", headers=headers)
            self.assertEqual(del_again.status_code, 404)

            # Delete second task via DELETE /api/tasks/{task_id}
            tid2 = self.row_nsfw["task_id"]
            del2 = await client.delete(f"/api/tasks/{tid2}", headers=headers)
            self.assertEqual(del2.status_code, 200)
            self.assertEqual(del2.json(), {"status": "deleted", "task_id": tid2})

    def test_public_output_receipts_preserve_review_and_internal_references(self):
        from speech_mcp.domain import public
        row = self.row_gen
        before = copy.deepcopy(row)
        result = public(row)
        self.assertEqual(result["listening_review"], "pending")
        self.assertEqual([item["name"] for item in result["outputs"]], ["original.wav", "editing.wav"])
        for item, entry in zip(result["outputs"], row["state"]["outputs"], strict=True):
            self.assertEqual(item, {k: entry[k] for k in ("name", "sha256", "size", "mime")} |
                             {"artifact_id": "vfa1_" + entry["content_ref"]["version_id"]})
        self.assertEqual(row, before)
        self.peers.archive.assert_not_called()

    async def test_artifact_content_returns_real_wav_or_explicit_http_errors(self) -> None:
        auth_headers = {"Authorization": f"Bearer {self.token}"}
        forged_headers = {
            "X-Organization-Id": self.p["organization_id"],
            "X-User-Id": self.p["subject_id"],
            "X-Request-Id": self.p["request_id"],
            "X-VF-Include-NSFW": "1",
        }
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="https://test",
        ) as client:
            # 0. In-cluster calls without internal Bearer token are strictly rejected (401)
            for unauth_path in (
                "/api/tasks",
                f"/api/tasks/{self.row_gen['task_id']}",
                f"/api/tasks/{self.row_gen['task_id']}/audio/editing",
                f"/artifacts/{self.ref_gen['version_id']}/content",
                f"/speech/artifacts/{self.ref_gen['version_id']}/content",
                "/internal/dashboard-declaration",
            ):
                self.assertEqual((await client.get(unauth_path)).status_code, 401, unauth_path)
                self.assertEqual((await client.get(unauth_path, headers=forged_headers)).status_code, 401, unauth_path)

            path = f"/artifacts/{self.ref_gen['version_id']}/content"
            self.assertEqual((await client.get(path, headers=auth_headers)).status_code, 403)
            auth_headers.update({k: v for k, v in forged_headers.items() if k != "X-VF-Include-NSFW"})
            for header in ("X-User-Id", "X-Organization-Id", "X-Project-Id"):
                self.assertEqual((await client.get(path, headers=auth_headers | {header: new_id()})).status_code, 404)
            self.peers.task_output_content.assert_not_called()
            for key in ["vfa1_" + self.ref_gen["version_id"], self.ref_gen["artifact_id"]]:
                resp = await client.get(f"/artifacts/{key}/content", headers=auth_headers)
                self.assertEqual(resp.content, self.valid_wav)
            self.peers.archive.assert_not_called()
            # 1. Valid artifact with authenticated principal returns full WAV bytes
            ok_resp = await client.get(f"/artifacts/{self.ref_gen['version_id']}/content", headers=auth_headers)
            self.assertEqual(ok_resp.status_code, 200)
            self.assertEqual(ok_resp.content, self.valid_wav)
            self.assertEqual(ok_resp.headers["content-type"], "audio/wav")

            fixed_path = f"/speech/artifacts/vfa1_{self.ref_gen['version_id']}/content"
            self.peers.open.side_effect = Failure("permission_denied", 403)
            before = self.peers.task_output_content.call_count
            self.assertEqual((await client.get(fixed_path, headers=auth_headers)).status_code, 403)
            self.assertEqual(self.peers.task_output_content.call_count, before)
            self.peers.open.side_effect = None
            self.peers.task_output_content.return_value = (b"wrong", {"mime": "audio/wav"})
            self.assertEqual((await client.get(fixed_path, headers=auth_headers)).status_code, 502)
            self.peers.task_output_content.return_value = (self.valid_wav, {"mime": "audio/wav"})

            # 2. Unknown artifact returns 404
            missing_resp = await client.get(f"/artifacts/{new_id()}/content", headers=auth_headers)
            self.assertEqual(missing_resp.status_code, 404)
            self.assertEqual(missing_resp.json()["code"], "NOT_FOUND")

            # 3. Upstream Failure(503) or unexpected Exception returns 502 instead of fake 16-byte WAV header
            self.peers.task_output_content.side_effect = Failure("dependency_unavailable", 503, True)
            err_502 = await client.get(f"/artifacts/{self.ref_gen['version_id']}/content", headers=auth_headers)
            self.assertEqual(err_502.status_code, 502)
            self.assertEqual(err_502.json(), {"code": "UPSTREAM_ERROR", "error": "artifact_read_failed"})

            self.peers.task_output_content.side_effect = RuntimeError("storage timeout")
            err_exc = await client.get(f"/speech/artifacts/{self.ref_gen['version_id']}/content", headers=auth_headers)
            self.assertEqual(err_exc.status_code, 502)
            self.assertEqual(err_exc.json(), {"code": "UPSTREAM_ERROR", "error": "artifact_read_failed"})

            # 4. Upstream Failure(403) or Failure(404) preserves status code
            self.peers.task_output_content.side_effect = Failure("permission_denied", 403)
            err_403 = await client.get(f"/artifacts/{self.ref_gen['version_id']}/content", headers=auth_headers)
            self.assertEqual(err_403.status_code, 403)
            self.assertEqual(err_403.json()["code"], "PERMISSION_DENIED")

            # 5. Entry with missing content_ref returns 404
            self.peers.task_output_content.side_effect = None
            self.peers.task_output_content.return_value = (self.valid_wav, {"mime": "audio/wav"})
            no_ref_vid = new_id()
            self.row_gen["state"]["outputs"].append(
                {"name": "broken.wav", "version_id": no_ref_vid, "mime": "audio/wav"}
            )
            no_ref_resp = await client.get(f"/artifacts/{no_ref_vid}/content", headers=auth_headers)
            self.assertEqual(no_ref_resp.status_code, 404)
            self.assertEqual(no_ref_resp.json(), {"code": "NOT_FOUND", "error": "artifact_not_found"})

    async def test_dashboard_models_and_mcp_catalog_alignment(self) -> None:
        headers = {
            "Authorization": f"Bearer {self.token}",
            "X-Organization-Id": self.p["organization_id"],
            "X-User-Id": self.p["subject_id"],
            "X-Request-Id": self.p["request_id"],
        }
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="https://test",
        ) as client:
            html_resp = await client.get("/internal/dashboard/assets/index.html", headers=headers)
            self.assertEqual(html_resp.status_code, 200)
            html_text = html_resp.text
            self.assertIn('id="mcpToolsCountPill"', html_text)
            self.assertIn("3 组 7 项工具", html_text)
            self.assertNotIn("3 组 5 项工具", html_text)

            decl_resp = await client.get("/internal/dashboard-declaration", headers=headers)
            self.assertEqual(decl_resp.status_code, 200)
            decl_json = decl_resp.json()
            self.assertEqual(decl_json["dashboard"]["optionalCapabilities"], ["navigation.openApp", "navigation.request", "speech.creation"])
            self.assertNotIn("navigation.open", decl_json["dashboard"]["optionalCapabilities"])

            mjs_resp = await client.get("/internal/dashboard/assets/dashboard.mjs", headers=headers)
            self.assertEqual(mjs_resp.status_code, 200)
            mjs_text = mjs_resp.text
            self.assertNotIn('id: "whisper-small"', mjs_text)
            self.assertIn('indextts2: "speech-indextts2"', mjs_text)
            self.assertIn('cosyvoice3: "speech-cosyvoice3"', mjs_text)
            self.assertIn('navigation.openApp', mjs_text)
            self.assertIn('data-open-operator', mjs_text)
            self.assertIn('打开算子', mjs_text)
            self.assertNotIn("navigation.open'", mjs_text)
            self.assertNotIn('navigation.open"', mjs_text)
            for tool_name in (
                "speech.capabilities",
                "speech.voices",
                "speech.create",
                "speech.status",
                "speech.result",
                "speech.list",
                "speech.rate_content",
            ):
                self.assertIn(tool_name, mjs_text)

            # Behavioral JS verification: 2 local operator cards render buttons & call navigation.openApp once; cloud card renders none
            import shutil
            import subprocess
            if shutil.which("node"):
                js_script = r"""
                import assert from 'node:assert/strict';
                import fs from 'node:fs';
                import vm from 'node:vm';
                const src = fs.readFileSync('src/speech_mcp/dashboard_src/dashboard.mjs', 'utf8');
                const bodySrc = src.slice(0, src.lastIndexOf('mount();'));
                const els = new Map();
                const getEl = (sel) => {
                  if (!els.has(sel)) els.set(sel, { innerHTML: '', textContent: '', hidden: false, addEventListener(){} });
                  return els.get(sel);
                };
                let clickHandler = null;
                const calls = [];
                const document = {
                  querySelector: getEl,
                  querySelectorAll: () => [],
                  addEventListener(ev, fn) { if (ev === 'click') clickHandler = fn; },
                  documentElement: { dataset: {} },
                  body: { dataset: {} },
                };
                const ctx = {
                  document,
                  window: { location: { hash: '' }, addEventListener(){} },
                  setInterval: () => 1,
                  clearInterval() {},
                };
                vm.createContext(ctx);
                vm.runInContext(bodySrc + `\nglobalThis.__test = { state, renderModelsAndMcp, bindEvents };`, ctx);
                const { state, renderModelsAndMcp, bindEvents } = ctx.__test;
                state.sdk = {
                  capabilities: {
                    call: async (cap, payload) => { calls.push({ cap, payload }); }
                  }
                };
                state.modelsData = {
                  engines: [
                    { engine: 'indextts2', ready: true },
                    { engine: 'cosyvoice3', ready: false },
                    { engine: 'cloud-tts-preview', ready: true }
                  ],
                  runtime: { wake_on_task: true }
                };
                renderModelsAndMcp();
                const html = getEl('#modelGroups').innerHTML;
                const matches = [...html.matchAll(/data-open-operator="([^"]+)"/g)].map(m => m[1]);
                assert.deepEqual(matches, ['speech-indextts2', 'speech-cosyvoice3']);
                assert.ok(!/pod/i.test(html), 'zero pod metric strings allowed');
                bindEvents();
                for (const appId of ['speech-indextts2', 'speech-cosyvoice3']) {
                  const before = calls.length;
                  clickHandler({
                    preventDefault() {},
                    stopPropagation() {},
                    target: { closest: (sel) => sel === '[data-open-operator]' ? { dataset: { openOperator: appId } } : null }
                  });
                  assert.equal(calls.length, before + 1);
                  assert.equal(calls[calls.length - 1].cap, 'navigation.openApp');
                  assert.equal(JSON.stringify(calls[calls.length - 1].payload), JSON.stringify({ appId, path: '/' }));
                }
                """
                proc = subprocess.run(
                    ["node", "--input-type=module", "-e", js_script],
                    cwd=Path(__file__).resolve().parents[1],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
