from __future__ import annotations

import asyncio
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from speech_mcp import content_rating as cr_mod
from speech_mcp.content_rating import ContentRatingStore
from speech_mcp.dashboard import DashboardAPI


class TestT34SpeechPerfHardening(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        cr_mod.reset_ready_cache()

    def tearDown(self) -> None:
        cr_mod.reset_ready_cache()
        self._tmp.cleanup()

    def test_content_rating_ensure_ready_once_and_failure_not_cached(self) -> None:
        db_path = self.root / "speech_ratings.db"
        cr = ContentRatingStore(db_path)

        orig_connect = sqlite3.connect
        state = {"fail": True}

        def flaky_connect(*args, **kwargs):
            if state["fail"]:
                state["fail"] = False
                raise sqlite3.OperationalError("simulated init failure")
            return orig_connect(*args, **kwargs)

        with mock.patch("speech_mcp.content_rating.sqlite3.connect", side_effect=flaky_connect):
            with self.assertRaises(sqlite3.OperationalError):
                cr.ensure_ready()

        before = cr_mod._RATING_DDL_INIT_COUNT
        cr.ensure_ready()
        self.assertEqual(cr_mod._RATING_DDL_INIT_COUNT, before + 1)

        for i in range(50):
            cr.ensure_ready()
            cr.get(f"ver-{i}")
        self.assertEqual(cr_mod._RATING_DDL_INIT_COUNT, before + 1)

    def test_dashboard_runtime_info_swr_ttl_cache(self) -> None:
        async def _run() -> None:
            calls = 0
            bg_done = asyncio.Event()

            async def fake_all_engines(p):
                nonlocal calls
                calls += 1
                if calls >= 2:
                    await asyncio.sleep(0.05)
                    bg_done.set()
                return [{"capability": {"engine": "indextts2", "seq": calls}, "ready": True}]

            svc = mock.MagicMock()
            svc.store = mock.MagicMock()
            svc.peers = mock.MagicMock()
            svc.all_engines_runtime_info = fake_all_engines

            api = DashboardAPI(svc)
            # 1. Cold call populates cache once
            r1 = await api.models(None)
            self.assertEqual(r1["engines"][0]["seq"], 1)
            self.assertEqual(calls, 1)

            # 2. Repeated calls within TTL hit memory cache (0 upstream probes)
            for _ in range(10):
                r2 = await api.models(None)
                s2 = await api.mcp_status(None)
                self.assertEqual(r2["engines"][0]["seq"], 1)
                self.assertEqual(s2["engine"]["capability"]["seq"], 1)
            self.assertEqual(calls, 1)

            # 3. Expired TTL returns stale immediately and refreshes in background
            api._rt_until = time.monotonic() - 1.0
            t0 = time.monotonic()
            r3 = await api.models(None)
            self.assertLess(time.monotonic() - t0, 0.03)
            self.assertEqual(r3["engines"][0]["seq"], 1)

            await asyncio.wait_for(bg_done.wait(), timeout=2.0)
            await asyncio.sleep(0.02)
            r4 = await api.models(None)
            self.assertEqual(r4["engines"][0]["seq"], 2)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
