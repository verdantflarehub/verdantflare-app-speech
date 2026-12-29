"""Completed runtime tasks remain recoverable while new GPU admission is busy."""
import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from speech_mcp.domain import Failure, new_id
from speech_mcp.gpu_lease import SchedulerError, SchedulerLeaseClient
from speech_mcp.worker import Worker
from test_speech import MemoryStore, fixture


class ResultReconciliationTest(unittest.IsolatedAsyncioTestCase):
    def make_worker(self, status="succeeded"):
        _, _, row = fixture()
        row.update(phase="inference", status="running")
        tid = new_id()
        lease = {"lease_id": "original-lease", "fencing_token": 77,
                 "state": "running", "version": 3}
        row["state"].update(runtime_task_id=tid, gpu_scheduler_lease=lease.copy())
        response = {"task_id": tid, "model_manifest_sha256": "a" * 64, "status": status,
                    "outputs": [{"name": name, "size": 1, "sha256": "b" * 64,
                                 "mime": "application/json" if name.endswith("json") else "audio/wav"}
                                for name in ("original.wav", "editing.wav", "report.json")]}
        if status == "failed":
            response["error"] = {"code": "stale_fencing_token"}
        runtime = SimpleNamespace(json=AsyncMock(return_value=response))
        peers = SimpleNamespace(open=AsyncMock(), runtime=runtime)
        scheduler = SimpleNamespace(enabled=True, heartbeat=Mock(return_value=lease.copy()),
                                    acquire=Mock(side_effect=RuntimeError("capacity unavailable")),
                                    release=Mock())
        store = MemoryStore(row)
        store.renew = Mock()
        worker = Worker(SimpleNamespace(store=store, peers=peers,
                                        gpu=SimpleNamespace(enabled=False), scheduler=scheduler))
        worker._ensure_gpu = AsyncMock(side_effect=Failure("waiting_gpu_lease", 503, True))
        return worker, row, response

    async def test_idle_probe_shares_poll_loop_and_stops_with_worker(self):
        worker, row, _ = self.make_worker()
        worker.reconcile_startup_leases = AsyncMock()
        worker.scheduler.flush_pending_releases = Mock()
        worker.store.claim = Mock(return_value=row)
        worker.gpu = SimpleNamespace(scale_enabled=True, replicas_for=lambda: 1,
                                     deployment_pods=lambda: ["pod"], stop_deployment_and_wait=Mock())
        lease = dict(row["state"]["gpu_scheduler_lease"], state="reclaiming", pod_uid="pod")
        worker._register_orphan_lease(lease, task_id=row["task_id"], runtime_task_id=row["state"]["runtime_task_id"])
        polled = asyncio.Event()
        ready = asyncio.Event()
        probes = []
        waits = []
        loops = []

        async def tick(delay):
            waits.append(delay)
            if len(waits) > 1:
                await asyncio.Event().wait()

        async def probe(method, path, **kwargs):
            probes.append(asyncio.current_task())
            loops.append(asyncio.get_running_loop())
            ready.set()
            await asyncio.Event().wait()

        async def poll(task):
            await ready.wait()
            loops.append(asyncio.get_running_loop())
            await worker.step(task)
            polled.set()
            await asyncio.Event().wait()

        worker.peers.runtime.request_status_json = AsyncMock(side_effect=probe)
        worker.process = poll
        with patch("speech_mcp.worker.asyncio.sleep", new=tick):
            running = asyncio.create_task(worker.run())
            try:
                await asyncio.wait_for(polled.wait(), timeout=3)
            finally:
                running.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await running
        self.assertEqual(waits, [30])
        self.assertEqual(loops, [asyncio.get_running_loop()] * 2)
        self.assertTrue(probes[0].cancelled())
        self.assertEqual(worker.peers.runtime.request_status_json.await_args.args, ("GET", "/health"))
        self.assertEqual(worker.peers.runtime.json.await_args.args[1:],
                         ("GET", "/v1/tasks/" + row["state"]["runtime_task_id"]))
        worker.gpu.stop_deployment_and_wait.assert_not_called()
        worker.scheduler.flush_pending_releases.assert_called_once()
        worker.scheduler.acquire.assert_not_called()
        self.assertEqual(row["phase"], "archive")

    async def test_scale_down_requires_explicit_zero_in_health_and_guard(self):
        worker, row, _ = self.make_worker()
        row.update(phase="complete", status="succeeded")
        lease = dict(row["state"]["gpu_scheduler_lease"], state="reclaiming")
        bound = dict(lease, pod_uid="pod")
        worker.gpu = SimpleNamespace(scale_enabled=True, replicas_for=lambda: 1, idle_seconds=0,
                                     deployment_pods=lambda: ["pod"], stop_deployment_and_wait=Mock())
        proof = {"proof_source": "receiver_guard", "token_sealed": True,
                 "active_tasks": 0, "sealed_pod_uid": "pod", "consumed_fencing_token": 77, "revoked_lease_id": lease["lease_id"]}
        worker._probe_reclaim_guard = AsyncMock(return_value=None)
        for health in ({}, {"active_tasks": None}, {"active_tasks": False}, {"active_tasks": "0"},
                       {"active_tasks": 0.5}, {"active_tasks": -1}, {"active_tasks": 1}):
            with self.subTest(health=health):
                worker._probe_runtime_health = AsyncMock(return_value=health)
                await worker._reconcile_scheduler_idle()
                worker.gpu.stop_deployment_and_wait.assert_not_called()
                for candidate in (lease, bound):
                    self.assertFalse(await worker._settle_and_release_lease(candidate, reclaim_proof=proof))
                worker._probe_runtime_health = AsyncMock(return_value={"active_tasks": 0})
                invalid = dict(proof)
                invalid.pop("active_tasks")
                invalid.update(health)
                self.assertFalse(await worker._settle_and_release_lease(bound, reclaim_proof=invalid))
                worker.gpu.stop_deployment_and_wait.assert_not_called()
                worker.scheduler.release.assert_not_called()

    async def test_bound_release_requires_current_pod_and_fence(self):
        worker, row, _ = self.make_worker()
        row.update(phase="complete", status="succeeded")
        lease = dict(row["state"]["gpu_scheduler_lease"], state="reclaiming", pod_uid="pod")
        worker.gpu = SimpleNamespace(scale_enabled=True, replicas_for=lambda: 1,
                                     deployment_pods=lambda: ["pod"], stop_deployment_and_wait=Mock())
        proof = {"proof_source": "receiver_guard", "token_sealed": True, "reclaimed": True,
                 "active_tasks": 0, "revoked_lease_id": lease["lease_id"],
                 "sealed_pod_uid": "pod", "consumed_fencing_token": 77}
        worker._probe_runtime_health = AsyncMock(return_value={"active_tasks": 0})
        for change in ({"sealed_pod_uid": "other"}, {"sealed_pod_uid": None},
                       {"consumed_fencing_token": 76}, {"consumed_fencing_token": True},
                       {"consumed_fencing_token": None}):
            stale = dict(proof, **change)
            worker._probe_reclaim_guard = AsyncMock(return_value=stale)
            self.assertFalse(await worker._settle_and_release_lease(lease, reclaim_proof=stale))
            worker._probe_reclaim_guard.assert_awaited_once()
        worker._probe_runtime_health.return_value = {"active_tasks": 0, "runtime_identity": {"pod_uid": "other"}}
        self.assertFalse(await worker._settle_and_release_lease(lease, reclaim_proof=proof))
        worker.gpu.stop_deployment_and_wait.assert_not_called()
        worker.scheduler.release.assert_not_called()
        worker._probe_runtime_health.return_value = {"active_tasks": 0, "runtime_identity": {"pod_uid": "pod"}}
        worker._probe_reclaim_guard.return_value = proof
        self.assertTrue(await worker._settle_and_release_lease(lease, reclaim_proof=stale))
        worker.gpu.stop_deployment_and_wait.assert_called_once()

    async def test_deferred_release_does_not_race_idle_poll_or_archive(self):
        for first, second in (("poll", "idle"), ("archive", "poll"), ("idle", "archive")):
            with self.subTest(first=first, second=second):
                worker, row, _ = self.make_worker()
                lease = row["state"]["gpu_scheduler_lease"]
                worker._register_orphan_lease(lease, task_id=row["task_id"])
                entered, resume = asyncio.Event(), asyncio.Event()

                async def settle(*args, **kwargs):
                    entered.set()
                    await resume.wait()
                    return True

                worker._settle_and_release_lease = AsyncMock(side_effect=settle)

                def attempt(path):
                    if path == "archive":
                        return worker._release_scheduler_lease(row)
                    return worker._drain_orphan_leases()

                one = asyncio.create_task(attempt(first))
                await entered.wait()
                two = asyncio.create_task(attempt(second))
                await asyncio.sleep(0)
                resume.set()
                await asyncio.gather(one, two)
                worker._settle_and_release_lease.assert_awaited_once()
                self.assertFalse(worker._orphan_leases)
                if "archive" in (first, second):
                    self.assertNotIn("gpu_scheduler_lease", row["state"])

    def test_partial_proxy_inventory_cannot_prove_idle(self):
        worker, _, _ = self.make_worker()
        worker.store.rows.clear()
        worker.scheduler = SchedulerLeaseClient(enabled=True, operator_lease_proxies={
            "speech-indextts2": "http://unused", "speech-cosyvoice3": "http://unused"})

        def reply(data, status=200):
            response = Mock(status_code=status, content=b"json")
            response.json.return_value = data
            return response

        for bad in (TimeoutError(), reply([], 503), reply({}), reply([{}]), reply([{"lease_id": "a"}])):
            with patch.object(worker.scheduler, "_request_raw", side_effect=[reply([]), bad]):
                self.assertTrue(worker._has_other_active_scheduler_leases())
        with patch.object(worker.scheduler, "_request_raw", side_effect=[reply([]), reply({"leases": []})]):
            self.assertFalse(worker._has_other_active_scheduler_leases())
        for state in ("releasing", "legacy_acquired", "reconciling", "quarantined", "future"):
            snapshot = reply([{"lease_id": "other", "state": state}])
            with patch.object(worker.scheduler, "_request_raw", side_effect=[snapshot, reply([])]):
                self.assertTrue(worker._has_other_active_scheduler_leases())
        known = {"lease_id": "known", "state": "reclaiming"}
        with patch.object(worker.scheduler, "_request_raw", side_effect=[reply([known]), TimeoutError()]):
            self.assertEqual(worker.scheduler.list_own_leases()[0]["lease_id"], "known")

    def test_proxy_lookup_requires_conclusive_absence(self):
        client = SchedulerLeaseClient(enabled=True, operator_lease_proxies={
            "speech-indextts2": "http://unused", "speech-cosyvoice3": "http://unused"})
        missing = SchedulerError("missing", status_code=404)
        outage = SchedulerError("unavailable", status_code=503)
        for replies, expected in (([missing, missing, missing], 404),
                                  ([missing, outage, missing], 503),
                                  ([missing, missing, outage], 503)):
            with patch.object(client, "_request", side_effect=replies), self.assertRaises(SchedulerError) as error:
                client.get_lease("original")
            self.assertEqual(error.exception.status_code, expected)
        live = {"lease_id": "original", "state": "running"}
        with patch.object(client, "_request", side_effect=[missing, outage, live]):
            self.assertEqual(client.get_lease("original"), live)

    async def test_startup_rejects_wrong_terminal_id_and_changed_receiver(self):
        for source in ("detail", "list", "completed"):
            with self.subTest(source=source):
                worker, row, _ = self.make_worker()
                local = row["state"]["gpu_scheduler_lease"]
                local["pod_uid"] = "original"
                bad = dict(local, state="reclaiming", pod_uid="other")
                if source == "detail":
                    bad.update(lease_id="other", state="released")
                else:
                    worker.scheduler.list_own_leases = Mock(return_value=[bad])
                if source == "completed":
                    row.update(status="succeeded", phase="complete")
                worker.scheduler.get_lease = Mock(return_value=bad)
                worker._settle_and_release_lease = AsyncMock(return_value=True)
                summary = await worker.reconcile_startup_leases()
                self.assertEqual(summary["deferred"], [local["lease_id"]])
                await worker._release_scheduler_lease(row)
                self.assertEqual(row["state"]["gpu_scheduler_lease"], local)
                worker._settle_and_release_lease.assert_not_awaited()
                worker.scheduler.heartbeat.assert_not_called()
                worker.scheduler.get_lease.return_value = dict(local, state="released")
                self.assertEqual(await worker._drain_orphan_leases(), 1)
                worker._settle_and_release_lease.assert_not_awaited()

    async def test_shared_receiver_does_not_transfer_a_pending_release(self):
        worker, row, _ = self.make_worker()
        lease = row["state"]["gpu_scheduler_lease"]
        lease.update(pod_uid="shared", holder_task_id=row["task_id"], state="reclaiming")
        other = dict(lease, holder_task_id="other-task")
        worker.scheduler.list_own_leases = Mock(return_value=[other])
        worker.scheduler.get_lease = Mock(return_value=other)
        worker._settle_and_release_lease = AsyncMock(return_value=True)
        summary = await worker.reconcile_startup_leases()
        self.assertEqual(summary["deferred"], [lease["lease_id"]])
        for patch_fields in ({"holder_task_id": "other-task", "state": "released"},
                             {"holder_task_id": ""}, {"fencing_token": 78}):
            worker.scheduler.get_lease.return_value = dict(lease, **patch_fields)
            self.assertEqual(await worker._drain_orphan_leases(), 0)
            worker._settle_and_release_lease.assert_not_awaited()
        worker.scheduler.get_lease.return_value = dict(lease, version=5)
        self.assertEqual(await worker._drain_orphan_leases(), 1)
        worker._settle_and_release_lease.assert_awaited_once()

    def test_version_conflict_does_not_release_another_task_on_the_same_pod(self):
        worker, row, _ = self.make_worker()
        lease = dict(row["state"]["gpu_scheduler_lease"], pod_uid="shared", holder_task_id=row["task_id"])
        worker.scheduler.release.side_effect = SchedulerError("conflict", status_code=409)
        for fields in ({"holder_task_id": "other-task"}, {"fencing_token": 78}, {"lease_id": "other"}):
            worker.scheduler.release.reset_mock()
            worker.scheduler.get_lease = Mock(return_value=dict(lease, version=4, **fields))
            with self.assertRaises(SchedulerError):
                worker._call_scheduler_release_sync(lease, reclaim_proof=None, target_identity=None,
                                                    reason="test", worker_settled=True, reclaim_mode="")
            worker.scheduler.release.assert_called_once()

    async def test_unconfirmed_refresh_keeps_the_original_pending_lease(self):
        worker, row, _ = self.make_worker()
        lease = row["state"]["gpu_scheduler_lease"]
        worker._register_orphan_lease(dict(lease, pod_uid="original"), task_id=row["task_id"])
        invalid = [TimeoutError(), {}, dict(lease, lease_id="other", state="released"),
                   dict(lease, state=""), lease, dict(lease, pod_uid="other")]
        worker.scheduler.get_lease = Mock(side_effect=[*invalid, dict(lease, state="released")])
        worker._settle_and_release_lease = AsyncMock()
        for _ in invalid:
            self.assertEqual(await worker._drain_orphan_leases(), 0)
            self.assertIn(lease["lease_id"], worker._orphan_leases)
        self.assertEqual(await worker._drain_orphan_leases(), 1)
        worker._settle_and_release_lease.assert_not_awaited()

    async def test_cancelled_recovery_remains_retryable(self):
        worker, row, _ = self.make_worker()
        lease = row["state"]["gpu_scheduler_lease"]
        worker._register_orphan_lease(lease, task_id=row["task_id"])
        worker._settle_and_release_lease = AsyncMock(side_effect=[asyncio.CancelledError(), False, True])
        with self.assertRaises(asyncio.CancelledError):
            await worker._drain_orphan_leases()
        self.assertEqual(await worker._drain_orphan_leases(), 0)
        self.assertIn(lease["lease_id"], worker._orphan_leases)
        self.assertEqual(await worker._drain_orphan_leases(), 1)
        self.assertFalse(worker._orphan_leases)

    async def test_orphan_recovery_keeps_the_last_result_available_until_archived(self):
        for phase in ("inference", "archive"):
            with self.subTest(phase=phase):
                worker, row, _ = self.make_worker()
                row["phase"] = phase
                runtime_id = row["state"]["runtime_task_id"]
                lease = dict(row["state"]["gpu_scheduler_lease"], state="reclaiming", pod_uid="pod")
                worker.scheduler.list_own_leases = Mock(return_value=[lease])
                worker.gpu = SimpleNamespace(scale_enabled=True, replicas_for=lambda: 1,
                                             deployment_pods=lambda: ["pod"], stop_deployment_and_wait=Mock())
                worker._probe_runtime_health = AsyncMock(return_value={"active_tasks": 0})
                worker._probe_reclaim_guard = AsyncMock(return_value={
                    "proof_source": "receiver_guard", "token_sealed": True,
                    "active_tasks": 0, "sealed_pod_uid": "pod", "consumed_fencing_token": 77, "revoked_lease_id": lease["lease_id"],
                })
                summary = await worker.reconcile_startup_leases()
                worker.gpu.stop_deployment_and_wait.assert_not_called()
                self.assertEqual(summary["deferred"], [lease["lease_id"]])
                self.assertEqual(await worker._drain_orphan_leases(), 0)
                worker.gpu.stop_deployment_and_wait.assert_not_called()
                worker.scheduler.release.assert_not_called()
                worker.scheduler.acquire.assert_not_called()
                self.assertEqual(row["state"]["runtime_task_id"], runtime_id)

                row.update(phase="complete", status="succeeded")
                self.assertEqual(await worker._drain_orphan_leases(), 1)
                worker.gpu.stop_deployment_and_wait.assert_called_once()
                worker.scheduler.release.assert_called_once()
                self.assertEqual(await worker._drain_orphan_leases(), 0)

    def test_recovery_preserves_proxy_holder_and_skips_mismatched_leases(self):
        client = SchedulerLeaseClient(enabled=True, operator_lease_proxies={"speech-cosyvoice3": "http://unused"})
        response = Mock(status_code=200, content=b"[]")
        response.json.return_value = [
            {"lease_id": "original", "state": "reclaiming"},
            {"lease_id": "other", "state": "running", "holder_app_id": "speech-indextts2"},
        ]
        with patch.object(client, "_request_raw", return_value=response):
            self.assertEqual(client.list_own_leases(), [
                {"lease_id": "original", "state": "reclaiming", "holder_app_id": "speech-cosyvoice3"}
            ])

    async def test_orphan_recovery_keeps_engine_at_startup_and_retry(self):
        for source in ("profile", "request", "remote", "holder", "default"):
            with self.subTest(source=source):
                worker, row, _ = self.make_worker()
                lease = dict(row["state"]["gpu_scheduler_lease"], state="reclaiming", pod_uid="pod")
                row["state"]["profile"].pop("engine", None)
                row["request"].pop("engine", None)
                if source in ("remote", "holder"):
                    if source == "remote":
                        worker.store.rows.clear()
                    lease["holder_app_id"] = "speech-cosyvoice3"
                elif source == "profile":
                    row["state"]["profile"]["engine"] = "cosyvoice3"
                elif source == "request":
                    row["request"]["engine"] = "cosyvoice3"
                worker.scheduler.list_own_leases = Mock(return_value=[lease])
                worker._settle_and_release_lease = AsyncMock(return_value=False)
                await worker.reconcile_startup_leases()
                await worker._drain_orphan_leases()
                engine = "indextts2" if source == "default" else "cosyvoice3"
                self.assertEqual([c.kwargs.get("engine", "indextts2")
                                  for c in worker._settle_and_release_lease.await_args_list], [engine, engine])

    async def test_deferred_release_uses_the_original_cosyvoice_deployment(self):
        worker, row, _ = self.make_worker()
        lease = dict(row["state"]["gpu_scheduler_lease"], state="reclaiming", pod_uid="pod")
        row.update(phase="complete", status="succeeded")
        worker.gpu = SimpleNamespace(scale_enabled=True, replicas_for=Mock(return_value=1),
                                     deployment_pods=Mock(return_value=["pod"]), stop_deployment_and_wait=Mock())
        worker._probe_runtime_health = AsyncMock(return_value={"active_tasks": 0})
        worker._probe_reclaim_guard = AsyncMock(return_value={
            "proof_source": "receiver_guard", "token_sealed": True,
            "active_tasks": 0, "sealed_pod_uid": "pod", "consumed_fencing_token": 77, "revoked_lease_id": lease["lease_id"],
        })
        worker._register_orphan_lease(lease, engine="cosyvoice3")
        self.assertEqual(await worker._drain_orphan_leases(), 1)
        worker.gpu.replicas_for.assert_called_once_with("speech-cosyvoice3")
        worker.gpu.deployment_pods.assert_called_once_with("speech-cosyvoice3")
        worker.gpu.stop_deployment_and_wait.assert_called_once()
        self.assertEqual(worker.gpu.stop_deployment_and_wait.call_args.args, ("speech-cosyvoice3",))
        self.assertEqual(worker.gpu.stop_deployment_and_wait.call_args.kwargs["lease_id"], lease["lease_id"])
        self.assertEqual(worker._probe_runtime_health.await_args.kwargs["engine"], "cosyvoice3")
        self.assertEqual(worker._probe_reclaim_guard.await_args.kwargs["engine"], "cosyvoice3")

    async def test_failure_log_is_bounded_and_claim_does_not_reuse_previous_phase(self):
        worker, row, _ = self.make_worker()
        worker.scheduler.enabled = False
        worker.store.claim = Mock(side_effect=[
            row, TimeoutError("private database"), {"phase": ["private"]}, asyncio.CancelledError()
        ])
        worker.process = AsyncMock(side_effect=[KeyError("private text"), Exception("private")])
        with self.assertLogs("speech_worker", level="ERROR") as logs, patch(
            "speech_mcp.worker.asyncio.sleep", new_callable=AsyncMock
        ), self.assertRaises(asyncio.CancelledError):
            await worker.run()
        self.assertEqual(len(logs.records), 3)
        for record, phase, category in zip(logs.records, ("inference", "claim", "unknown"),
                                           ("lookup", "timeout", "other")):
            self.assertRegex(record.getMessage(),
                             rf"^speech_worker_dependency_failure phase={phase} category={category} worker_line=[1-9]\d*$")
            self.assertIsNone(record.exc_info)

    async def test_unexpected_poll_error_stops_claim_renewal_before_recovery(self):
        worker, row, _ = self.make_worker()
        original = row["state"]["runtime_task_id"]
        active = asyncio.Event()
        heartbeat = None

        async def renew_while_running(_row):
            nonlocal heartbeat
            heartbeat = asyncio.current_task()
            active.set()
            await asyncio.Event().wait()

        async def poll_failed(_row):
            await active.wait()
            raise RuntimeError("poll failed")

        with patch.object(worker, "renew", renew_while_running), patch.object(worker, "step", poll_failed):
            with self.assertRaisesRegex(RuntimeError, "poll failed"):
                await worker.process(row)
        try:
            self.assertTrue(heartbeat.done(), "failed phase still renews its claim")
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)
        self.assertEqual(row["phase"], "inference")
        self.assertEqual(row["state"]["runtime_task_id"], original)
        worker.scheduler.release.assert_not_called()
        await worker.process(row)
        self.assertEqual(row["phase"], "archive")
        self.assertEqual(row["state"]["runtime_task_id"], original)
        worker.scheduler.acquire.assert_not_called()

    async def test_completed_result_archives_despite_busy_admission(self):
        worker, row, _ = self.make_worker()
        await worker.process(row)
        self.assertEqual(row["phase"], "archive")
        self.assertTrue(row["state"]["gpu_execution_finished"])
        self.assertEqual(len(row["state"]["archive_entries"]), 4)
        worker._ensure_gpu.assert_not_awaited()
        worker.scheduler.acquire.assert_not_called()
        worker.scheduler.heartbeat.assert_not_called()
        self.assertEqual(worker.peers.runtime.json.await_args.args[1:3],
                         ("GET", "/v1/tasks/" + row["state"]["runtime_task_id"]))

    async def test_running_task_renews_original_lease_without_resubmission(self):
        worker, row, _ = self.make_worker("running")
        await worker.process(row)
        self.assertEqual(row["phase"], "inference")
        worker.scheduler.heartbeat.assert_called_once_with("original-lease", 77)
        worker.scheduler.acquire.assert_not_called()
        worker._ensure_gpu.assert_not_awaited()
        self.assertEqual(worker.peers.runtime.json.await_count, 1)
        self.assertNotIn("gpu_attempt_seq", row["state"])

    async def test_failed_receiver_is_not_hidden_by_admission_wait(self):
        worker, row, _ = self.make_worker("failed")
        await worker.process(row)
        self.assertEqual(row["status"], "failed")
        self.assertEqual(row["last_error"], "stale_fencing_token")
        worker.scheduler.acquire.assert_not_called()

    async def test_result_identity_mismatch_is_rejected_before_reclaim(self):
        for field, value in (("task_id", new_id()), ("model_manifest_sha256", "c" * 64)):
            with self.subTest(field=field):
                worker, row, response = self.make_worker()
                response[field] = value
                await worker.process(row)
                self.assertEqual(row["status"], "failed")
                self.assertEqual(row["last_error"], "runtime_identity_mismatch")
                worker.scheduler.release.assert_not_called()
                self.assertNotIn("gpu_execution_finished", row["state"])

    async def test_unavailable_result_retries_original_task_without_dispatch(self):
        worker, row, _ = self.make_worker()
        tid = row["state"]["runtime_task_id"]
        worker.peers.runtime.json.side_effect = Failure("runtime_unavailable", 503, True)
        await worker.process(row)
        self.assertEqual((row["status"], row["phase"]), ("running", "inference"))
        self.assertEqual(row["state"]["runtime_task_id"], tid)
        self.assertNotIn("gpu_execution_finished", row["state"])
        worker.scheduler.release.assert_not_called()
        worker.scheduler.acquire.assert_not_called()

    async def test_result_read_heartbeat_keeps_db_claim_without_gpu_gate(self):
        for phase in ("inference", "archive"):
            with self.subTest(phase=phase):
                worker, row, _ = self.make_worker()
                row["phase"] = phase
                worker.scheduler.heartbeat.side_effect = RuntimeError("lease unavailable")
                with patch("speech_mcp.worker.asyncio.sleep", new=AsyncMock(
                        side_effect=[None, asyncio.CancelledError()])):
                    with self.assertRaises(asyncio.CancelledError):
                        await worker.renew(row)
                worker.store.renew.assert_called_once_with(row)
                worker.scheduler.heartbeat.assert_not_called()

    async def test_new_submission_still_requires_admission(self):
        worker, row, _ = self.make_worker()
        row["phase"] = "submit"
        await worker.process(row)
        self.assertEqual(row["phase"], "submit")
        self.assertEqual(row["last_error"], "waiting_gpu_lease")
        worker._ensure_gpu.assert_awaited_once()
        worker.peers.runtime.json.assert_not_awaited()
