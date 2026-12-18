import concurrent.futures
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator, FormatChecker

from speech_runtime.audio import inspect_wav
from speech_runtime.domain import CONTRACT, Failure, Scope, new_id, validate_create
from speech_runtime.models import verify_models, safe_target
from speech_runtime.server import create_app
from speech_runtime.store import Store
from speech_runtime.worker import Worker

MODEL = "a" * 64
TOKEN = "test-only-runtime-credential-123456789"


def wav(seconds=2, rate=22050, width=16):
    buffer = io.BytesIO()
    samples = 0.15 * np.sin(np.arange(int(rate * seconds)) * 2 * np.pi * 220 / rate)
    sf.write(buffer, samples, rate, format="WAV", subtype="PCM_" + str(width))
    return buffer.getvalue()


class Fixture(unittest.TestCase):
    def assertContract(self, value):
        Draft202012Validator(CONTRACT, format_checker=FormatChecker()).validate(value)

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name).resolve()
        self.scope = Scope(new_id(), new_id(), new_id())
        self.reference = wav()
        self.hash = hashlib.sha256(self.reference).hexdigest()
        self.inputs = {"idempotency_key": "utterance-take-001", "text": "这是一句新的台词。", "language": "zh-CN", "reference_sha256": self.hash}

    def tearDown(self):
        self.directory.cleanup()

    def assertFailure(self, code, fn):
        with self.assertRaises(Failure) as error:
            fn()
        self.assertEqual(error.exception.code, code)


class Inputs(Fixture):
    def test_reject_unimplemented_controls_and_bad_emotion(self):
        for change in ({"exact_duration": 3}, {"reference_url": "http://localhost/private"}, {"text": "  "},
                       {"emotion_vector": [0.2] * 8}, {"emotion_vector": [True] * 8}, {"language": "xx"}):
            with self.subTest(change=change), self.assertRaises(Failure):
                validate_create(self.inputs | change)

    def test_reference_duration_format_and_silence(self):
        self.assertFailure("reference_duration_or_size", lambda: inspect_wav(wav(16), reference=True))
        b = io.BytesIO()
        sf.write(b, np.zeros(22050), 22050, format="WAV", subtype="PCM_16")
        self.assertFailure("silent_audio", lambda: inspect_wav(b.getvalue(), reference=True))
        report = inspect_wav(wav(2, 48000, 24), reference=True)
        self.assertEqual((report["bit_depth"], report["sample_rate_hz"]), (24, 48000))


class DurableQueue(Fixture):
    def setUp(self):
        super().setUp()
        self.store = Store(self.root, MODEL)
        self.store.put_reference(self.scope, self.hash, self.reference)

    def tearDown(self):
        self.store.close()
        super().tearDown()

    def test_idempotency_conflict_and_simultaneous_submission(self):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            a, b = list(pool.map(lambda _: self.store.create(self.scope, self.inputs), range(2)))
        self.assertEqual(a["task_id"], b["task_id"])
        self.assertFailure("idempotency_conflict", lambda: self.store.create(self.scope, self.inputs | {"text": "另一句话。"}))
        self.assertEqual(self.store.claim()["id"], a["task_id"])
        self.assertIsNone(self.store.claim())

    def test_project_and_subject_isolation(self):
        task = self.store.create(self.scope, self.inputs)
        for scope in (Scope(self.scope.organization_id, self.scope.subject_id, new_id()),
                      Scope(self.scope.organization_id, new_id(), self.scope.project_id)):
            self.assertFailure("task_not_found", lambda: self.store.get(scope, task["task_id"]))
            self.assertFailure("reference_not_found", lambda: self.store.create(scope, self.inputs))

    def test_checksum_failure_does_not_register_reference(self):
        bad = "b" * 64
        self.assertFailure("reference_hash_mismatch", lambda: self.store.put_reference(self.scope, bad, self.reference))
        self.assertFalse(self.store.reference_path(self.scope, bad).exists())

    def test_restart_does_not_repeat_uncertain_inference(self):
        task = self.store.create(self.scope, self.inputs)
        self.store.claim()
        self.store.close()
        self.store = Store(self.root, MODEL)
        recovered = self.store.get(self.scope, task["task_id"])
        self.assertEqual(recovered["status"], "failed")
        self.assertTrue(recovered["error"]["recovery_required"])
        self.assertContract(recovered)
        self.assertEqual(self.store.create(self.scope, self.inputs)["task_id"], task["task_id"])
        self.assertIsNone(self.store.claim())

    def test_pending_task_cannot_silently_switch_model(self):
        task = self.store.create(self.scope, self.inputs)
        self.store.close()
        self.store = Store(self.root, "b" * 64)
        self.assertIsNone(self.store.claim())
        self.assertEqual(self.store.get(self.scope, task["task_id"])["error"]["code"], "model_version_changed")

    def test_process_lock_prevents_two_gpu_consumers(self):
        with self.assertRaisesRegex(RuntimeError, "runtime_already_active"):
            Store(self.root, MODEL)

    def test_completed_outputs_recover_after_commit_interruption(self):
        task = self.store.create(self.scope, self.inputs)
        row = self.store.claim()
        class Engine:
            def generate(inner, reference, inputs, output):
                output.write_bytes(wav())
                return {"test_engine": True}
        def convert(original, output):
            output.write_bytes(wav(rate=48000, width=24))
        worker = Worker(self.store, Engine(), convert)
        original_finish = self.store.finish
        self.store.finish = lambda _: None  # Simulate death after the durable completion marker.
        worker.execute(row)
        self.store.finish = original_finish
        self.store.close()
        self.store = Store(self.root, MODEL)
        result = self.store.get(self.scope, task["task_id"])
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(len(result["outputs"]), 3)
        self.assertContract(result)
        (self.store.output_dir(task["task_id"]) / "original.wav").write_bytes(b"corruption")
        self.assertFailure("output_integrity_failed", lambda: self.store.get(self.scope, task["task_id"]))

    def test_hot_editing_copy_gets_fixed_attenuation_and_warnings(self):
        def hot(rate, width, gain_db=0.0):
            # Quarter-rate sine sampled off its crest: samples stay below full scale, true peak does not.
            n = np.arange(rate)
            samples = 0.99 * 10 ** (gain_db / 20) * np.sin(n * np.pi / 2 + np.pi / 4)
            buffer = io.BytesIO()
            sf.write(buffer, samples, rate, format="WAV", subtype="PCM_" + str(width))
            return buffer.getvalue()
        calls = []
        raw_orig = hot(22050, 16)
        class Engine:
            def generate(inner, reference, inputs, output):
                output.write_bytes(raw_orig)
                return {"test_engine": True}
        def convert(original, output, gain_db=0.0):
            calls.append(gain_db)
            output.write_bytes(hot(48000, 24, gain_db))
        task = self.store.create(self.scope, self.inputs)
        Worker(self.store, Engine(), convert).execute(self.store.claim())
        out_dir = self.store.output_dir(task["task_id"])
        report = json.loads((out_dir / "report.json").read_text())
        self.assertEqual(calls, [0.0])
        self.assertEqual((out_dir / "original.wav").read_bytes(), raw_orig)
        self.assertLess(report["editing_gain_db"], 0)
        self.assertEqual(report["editing"]["applied_gain_db"], report["editing_gain_db"])
        self.assertLessEqual(report["editing"]["true_peak_dbtp"], -1.0)
        self.assertIn(report["editing"]["limited_by"], ("none", "true_peak"))
        self.assertContract(report)
        self.assertContract(report["editing"])
        self.assertIn("true_peak_over", [w["code"] for w in report["warnings"]])
        self.assertIn("transcript_check", report)
        self.assertEqual(self.store.get(self.scope, task["task_id"])["status"], "succeeded")

    def test_worker_stops_accepting_tasks_after_store_failure(self):
        class Engine:
            def load(inner):
                pass
        original_claim = self.store.claim
        def broken_claim():
            raise RuntimeError("simulated_disk_failure")
        self.store.claim = broken_claim
        worker = Worker(self.store, Engine())
        worker.start()
        worker.thread.join(timeout=2)
        self.assertFalse(worker.ready)
        self.assertEqual(worker.error, "worker_failed")
        self.assertFalse(worker.thread.is_alive())
        self.store.claim = original_claim


class InternalAPI(Fixture):
    def setUp(self):
        super().setUp()
        self.app = create_app(root=self.root, token=TOKEN, model_hash=MODEL, start_worker=False)
        self.headers = {"Authorization": "Bearer " + TOKEN, "X-Organization-Id": self.scope.organization_id,
                        "X-User-Id": self.scope.subject_id, "X-Project-Id": self.scope.project_id, "X-Request-Id": new_id()}
        self.client = TestClient(self.app)

    def tearDown(self):
        self.client.close()
        self.app.state.store.close()
        super().tearDown()

    def test_authentication_and_no_model_readiness(self):
        self.assertEqual(self.client.get("/live").status_code, 200)
        self.assertEqual(self.client.get("/health").status_code, 503)
        self.assertEqual(self.client.get("/v1/capabilities").status_code, 401)
        self.assertEqual(self.client.get("/v1/capabilities", headers={"Authorization": "Bearer " + TOKEN}).status_code, 403)
        caps = self.client.get("/v1/capabilities", headers=self.headers).json()
        self.assertFalse(caps["ready"])
        self.assertFalse(caps["exact_duration"])
        response = self.client.post("/v1/tasks", json=self.inputs, headers=self.headers)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "model_not_ready")
        self.assertContract(response.json())

    def test_upload_create_replay_and_scope_query(self):
        response = self.client.put("/v1/references/" + self.hash, content=self.reference,
                                   headers=self.headers | {"Content-Type": "audio/wav"})
        self.assertEqual(response.status_code, 200)
        self.assertContract(response.json())
        self.app.state.worker.ready = True
        result = self.client.post("/v1/tasks", json=self.inputs, headers=self.headers)
        self.assertEqual(result.status_code, 202)
        self.assertContract(result.json())
        task_id = result.json()["task_id"]
        self.app.state.worker.ready = False
        replay = self.client.post("/v1/tasks", json=self.inputs, headers=self.headers)
        self.assertEqual(replay.json()["task_id"], task_id)
        wrong = self.headers | {"X-Project-Id": new_id()}
        self.assertEqual(self.client.get("/v1/tasks/" + task_id, headers=wrong).status_code, 404)
        self.assertEqual(self.client.get("/v1/tasks/" + task_id + "/outputs/original.wav", headers=self.headers).status_code, 409)

    def test_duplicate_json_and_encoded_upload_rejected(self):
        response = self.client.post("/v1/tasks", content=b'{"text":"one","text":"two"}',
                                    headers=self.headers | {"Content-Type": "application/json"})
        self.assertEqual(response.json()["error"]["code"], "duplicate_json_key")
        response = self.client.put("/v1/references/" + self.hash, content=self.reference,
                                   headers=self.headers | {"Content-Type": "audio/wav", "Content-Encoding": "gzip"})
        self.assertEqual(response.status_code, 400)

    def test_custom_engine_capabilities_reflected_on_fastapi_route(self):
        class CosyStub:
            engine_id = "cosyvoice3"
            supported_languages = ["zh-CN", "yue-HK", "ja-JP", "ko-KR", "en-US"]
            emotion_inputs = ["emotion_text"]
            load_seconds = 1.25

        cosy_root = self.root / "cosy"
        cosy_root.mkdir(parents=True, exist_ok=True)
        cosy_app = create_app(
            root=cosy_root,
            token=TOKEN,
            model_hash="e" * 64,
            engine=CosyStub(),
            start_worker=False,
        )
        with TestClient(cosy_app) as c:
            caps = c.get("/v1/capabilities", headers=self.headers).json()
            self.assertEqual(caps["engine"], "cosyvoice3")
            self.assertEqual(caps["model_manifest_sha256"], "e" * 64)
            self.assertEqual(caps["languages"], ["zh-CN", "yue-HK", "ja-JP", "ko-KR", "en-US"])
            self.assertEqual(caps["emotion_inputs"], ["emotion_text"])
            self.assertNotIn("emotion_vector_order", caps)


class ModelIntegrity(Fixture):
    def test_fixed_manifest_and_file_integrity(self):
        payload = b"small-test-model"
        manifest = {"files": [{"path": "model/test.bin", "sha256": hashlib.sha256(payload).hexdigest(),
                                "size": len(payload), "url": "https://huggingface.co/test/model/resolve/fixed/test.bin"}]}
        source = self.root / "source.json"
        source.write_text(json.dumps(manifest))
        root = self.root / "installed"
        (root / "model").mkdir(parents=True)
        (root / "manifest.lock.json").write_bytes(source.read_bytes())
        (root / "model/test.bin").write_bytes(payload)
        self.assertEqual(verify_models(root, source)["files"], 1)
        (root / "model/test.bin").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "model_integrity_failed"):
            verify_models(root, source)
        with self.assertRaisesRegex(ValueError, "invalid_model_path"):
            safe_target(root, "../outside")


if __name__ == "__main__":
    unittest.main()
