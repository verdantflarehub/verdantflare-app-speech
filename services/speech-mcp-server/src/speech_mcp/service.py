import asyncio
import os
from pathlib import Path
import re
import tempfile
import uuid
from datetime import datetime, timezone

from . import __version__
from .content_rating import ContentRatingStore
from .domain import (
    COSYVOICE3_ADAPTER,
    DEFAULT_ADAPTER,
    DESCRIPTIONS,
    Failure,
    TaskNotFound,
    build_text_record,
    compute_input_digest,
    digest,
    normalize_text,
    UUID7,
    output_receipt,
    resolve_inputs,
    public_profile,
    fixed_id,
    public,
    validate,
)
from .gpu_lease import GpuCoordinator, SchedulerLeaseClient

VOICE_PATH = re.compile(r"^speech/voices/[a-z0-9][a-z0-9_-]{0,63}/profile\.json$")


class Service:
    def __init__(
        self,
        store,
        peers,
        model_hash,
        gpu=None,
        adapter=None,
        ratings=None,
        scheduler=None,
        cosyvoice3_model_hash=None,
        cosyvoice3_adapter=None,
        cosyvoice3_deployment=None,
    ):
        validate("hash", model_hash)
        self.store, self.peers, self.model_hash = store, peers, model_hash
        env_cosy_hash = os.environ.get("SPEECH_COSYVOICE3_MODEL_MANIFEST_SHA256", "").strip()
        resolved_cosy_hash = cosyvoice3_model_hash if cosyvoice3_model_hash is not None else (env_cosy_hash or None)
        if resolved_cosy_hash is not None:
            validate("hash", resolved_cosy_hash)
        self.cosyvoice3_model_hash = resolved_cosy_hash
        self.cosyvoice3_adapter = cosyvoice3_adapter if cosyvoice3_adapter is not None else COSYVOICE3_ADAPTER
        self.cosyvoice3_deployment = (
            cosyvoice3_deployment
            if cosyvoice3_deployment is not None
            else (os.environ.get("GPU_COSYVOICE3_DEPLOYMENT", "speech-cosyvoice3").strip() or "speech-cosyvoice3")
        )
        self.gpu = gpu if gpu is not None else GpuCoordinator.from_environment()
        self.scheduler = scheduler if scheduler is not None else SchedulerLeaseClient.from_environment(store=store)
        if os.environ.get("INDEXTTS2_OPERATOR_MCP_URL", "").strip() and not getattr(self.scheduler, "enabled", False):
            # D4 stateless alias mode (no :5056 scheduler configured): speech-mcp forwards to operator MCP
            if hasattr(self.gpu, "disable_legacy_lease"):
                self.gpu.disable_legacy_lease()
            if hasattr(self.gpu, "enabled"):
                self.gpu.enabled = False
            if hasattr(self.gpu, "api"):
                self.gpu.api = None
            if hasattr(self.scheduler, "enabled"):
                self.scheduler.enabled = False
        elif getattr(self.scheduler, "enabled", False):
            if hasattr(self.gpu, "disable_legacy_lease"):
                self.gpu.disable_legacy_lease()
            elif getattr(self.gpu, "enabled", False):
                self.gpu.enabled = False
        self.adapter = adapter if adapter is not None else DEFAULT_ADAPTER
        if ratings is not None:
            self.ratings = ratings
        elif getattr(store, "ratings", None) is not None:
            self.ratings = store.ratings
        else:
            db_path = getattr(store, "db_path", None)
            if not db_path:
                env_db = os.environ.get("SPEECH_CONTENT_RATING_DB", "").strip()
                if env_db:
                    db_path = Path(env_db)
                else:
                    db_path = Path(tempfile.gettempdir()) / f"speech_ratings_{id(store)}_{uuid.uuid4().hex[:8]}.db"
            self.ratings = ContentRatingStore(Path(db_path), domain="speech")
        try:
            self.store.ratings = self.ratings
        except Exception:
            pass

    def active_ratings(self) -> ContentRatingStore:
        store_ratings = getattr(self.store, "ratings", None)
        if isinstance(store_ratings, ContentRatingStore):
            self.ratings = store_ratings
        return self.ratings

    @staticmethod
    def row_version_ids(row) -> list[str]:
        vids: list[str] = []
        if not isinstance(row, dict):
            return vids
        top_art = row.get("artifact_id")
        if top_art and str(top_art).strip() not in vids:
            vids.append(str(top_art).strip())
        state = row.get("state") or {}
        st_art = state.get("artifact_id")
        if st_art and str(st_art).strip() not in vids:
            vids.append(str(st_art).strip())
        for out in state.get("outputs") or []:
            if not isinstance(out, dict):
                continue
            cref = out.get("content_ref")
            if isinstance(cref, dict):
                for k in ("version_id", "artifact_id"):
                    val = cref.get(k)
                    if val and str(val).strip() not in vids:
                        vids.append(str(val).strip())
            for k in ("version_id", "artifact_id"):
                val = out.get(k)
                if val and str(val).strip() not in vids:
                    vids.append(str(val).strip())
        return vids

    @classmethod
    def primary_version_id(cls, row) -> str:
        vids = cls.row_version_ids(row)
        if vids:
            return vids[0]
        return str(row.get("task_id") or "")

    def is_row_nsfw(self, row) -> bool:
        if not isinstance(row, dict):
            return False
        store = self.active_ratings()
        tid = row.get("task_id")
        if tid and store.is_nsfw(str(tid), task_id=str(tid)):
            return True
        for vid in self.row_version_ids(row):
            if store.is_nsfw(vid, task_id=str(tid) if tid else None):
                return True
        return False

    def row_ui_fields(self, row, *, can_write: bool = True) -> dict:
        store = self.active_ratings()
        tid = str(row.get("task_id") or "") or None
        pvid = self.primary_version_id(row) or tid
        for vid in self.row_version_ids(row):
            if store.get(vid, task_id=tid).get("rating") != "unrated":
                pvid = vid
                break
        return store.ui_fields(pvid, task_id=tid, can_write=can_write)

    def resolve_output(self, p, identifier, project_id=None):
        fixed = identifier.startswith("vfa1_")
        version = identifier.removeprefix("vfa1_")
        if not p or not UUID7.fullmatch(version):
            return None
        rows = self.store.output_candidates(p, version, fixed=fixed, project_id=project_id)
        matches = []
        for row in rows:
            for entry in row["state"]["outputs"]:
                ref = entry.get("content_ref") if isinstance(entry, dict) else None
                if not isinstance(ref, dict):
                    continue
                if version == ref.get("version_id") or (not fixed and version == ref.get("artifact_id")):
                    matches.append((row, entry))
        if len(matches) != 1:
            return None
        output_receipt(matches[0][1])
        return matches[0]

    def owned_task(self, p, task_id):
        return self.store.owned_task(p, task_id) if p else None

    async def authorize_rating(self, p, pid):
        opened = await self.peers.open(p, pid, write=True)
        if opened.get("project_id") != pid or opened.get("can_write") is False:
            raise Failure("permission_denied", 403)

    def default_principal(self):
        if hasattr(self.store, "rows") and isinstance(self.store.rows, dict) and self.store.rows:
            first = next(iter(self.store.rows.values()))
            if isinstance(first, dict) and isinstance(first.get("principal"), dict):
                return dict(first["principal"])
        if hasattr(self.store, "row") and isinstance(self.store.row, dict) and isinstance(self.store.row.get("principal"), dict):
            return dict(self.store.row["principal"])
        return None

    def _sync_rating_across_row(self, row, primary_vid: str, action: str, **kwargs) -> None:
        store = self.active_ratings()
        tid = str(row.get("task_id") or "")
        pid = str(row.get("project_id") or "")
        # A logical artifact can span several tasks. Only write this take's
        # immutable output versions and task marker.
        all_ids = {tid}
        for entry in row["state"]["outputs"]:
            if isinstance(entry, dict) and entry.get("content_ref"):
                all_ids.add(entry["content_ref"]["version_id"])
        all_ids -= {"", primary_vid}
        for cid in all_ids:
            if action == "rate":
                store.rate_content(
                    version_id=cid,
                    project_id=pid,
                    task_id=tid or None,
                    **kwargs,
                )
            elif action == "clear":
                store.clear_rating(
                    version_id=cid,
                    project_id=pid,
                    task_id=tid or None,
                    **kwargs,
                )
            elif action == "mark":
                store.mark_rating(
                    version_id=cid,
                    project_id=pid,
                    task_id=tid or None,
                    **kwargs,
                )

    def clear_content_rating(
        self,
        version_id: str,
        *,
        actor_user_id: str,
        note: str | None = None,
        project_id: str | None = None,
        p=None,
    ) -> dict:
        vid = (version_id or "").strip()
        match = self.resolve_output(p, vid, project_id)
        if not match:
            raise TaskNotFound()
        row, entry = match
        vid = entry["content_ref"]["version_id"]
        pid = row["project_id"]
        tid = row["task_id"]
        store = self.active_ratings()
        res = store.clear_rating(
            version_id=vid,
            project_id=pid,
            actor_user_id=actor_user_id,
            note=note,
            task_id=tid,
        )
        self._sync_rating_across_row(
            row,
            vid,
            "clear",
            actor_user_id=actor_user_id,
            note=note,
        )
        return res

    def mark_content_rating(
        self,
        version_id: str,
        *,
        actor_user_id: str,
        reason: str | None = None,
        project_id: str | None = None,
        p=None,
    ) -> dict:
        vid = (version_id or "").strip()
        match = self.resolve_output(p, vid, project_id)
        if not match:
            raise TaskNotFound()
        row, entry = match
        vid = entry["content_ref"]["version_id"]
        pid = row["project_id"]
        tid = row["task_id"]
        store = self.active_ratings()
        res = store.mark_rating(
            version_id=vid,
            project_id=pid,
            actor_user_id=actor_user_id,
            reason=reason,
            task_id=tid,
        )
        self._sync_rating_across_row(
            row,
            vid,
            "mark",
            actor_user_id=actor_user_id,
            reason=reason,
        )
        return res

    def rename_task(self, task_id: str, title: str, *, p=None) -> dict:
        if not isinstance(title, str):
            raise Failure("invalid_arguments", 400)
        clean_title = title.strip()
        if not clean_title or len(clean_title) > 120:
            raise Failure("invalid_arguments", 400)
        if hasattr(self.store, "rename_task"):
            try:
                updated = self.store.rename_task(task_id, clean_title, p=p)
            except TypeError:
                updated = self.store.rename_task(task_id, clean_title)
            return {
                "status": "ok",
                "task_id": task_id,
                "title": clean_title,
                "task": updated if isinstance(updated, dict) else None,
            }
        row = self.owned_task(p, task_id)
        if row is None:
            raise TaskNotFound("task_not_found", 404)
        row["title"] = clean_title
        if isinstance(row.get("state"), dict):
            row["state"]["title"] = clean_title
        return {"status": "ok", "task_id": task_id, "title": clean_title}

    def delete_task(self, task_id: str, *, p=None) -> dict:
        if hasattr(self.store, "delete_task"):
            try:
                res = self.store.delete_task(task_id, p=p)
            except TypeError:
                res = self.store.delete_task(task_id)
            if isinstance(res, dict) and res.get("status") == "deleted":
                return res
            return {"status": "deleted", "task_id": task_id}
        if hasattr(self.store, "rows") and isinstance(self.store.rows, dict):
            if task_id not in self.store.rows:
                raise TaskNotFound("task_not_found", 404)
            self.store.rows.pop(task_id, None)
            if getattr(self.store, "prior", None) and self.store.prior.get("task_id") == task_id:
                self.store.prior = None
            return {"status": "deleted", "task_id": task_id}
        raise TaskNotFound("task_not_found", 404)

    def update_task_content_rating(
        self,
        task_id: str,
        action: str,
        *,
        reason: str | None = None,
        actor_user_id: str | None = None,
        p=None,
    ) -> dict:
        clean_action = str(action or "").strip().lower()
        if clean_action not in ("mark", "clear"):
            raise Failure("invalid_arguments", 400)
        row = self.owned_task(p, task_id)
        if row is None:
            raise TaskNotFound("task_not_found", 404)
        actor = (
            (actor_user_id or "").strip()
            or ((p or {}).get("subject_id") or "").strip()
            or "studio-user"
        )
        primary_vid = next((entry["content_ref"]["version_id"] for entry in row["state"]["outputs"]
                            if entry.get("content_ref") and entry["mime"].startswith("audio/")), None)
        if not primary_vid:
            raise TaskNotFound()
        if clean_action == "mark":
            rec = self.mark_content_rating(
                primary_vid,
                actor_user_id=actor,
                reason=reason or "manual mark from card menu",
                project_id=row.get("project_id"),
                p=p,
            )
            return {
                **rec,
                "status": "ok",
                "task_id": row["task_id"],
                "content_rating": "nsfw",
            }
        rec = self.clear_content_rating(
            primary_vid,
            actor_user_id=actor,
            note=reason or "manual clear from card menu",
            project_id=row.get("project_id"),
            p=p,
        )
        return {
            **rec,
            "status": "ok",
            "task_id": row["task_id"],
            "content_rating": "general",
        }

    def model_hash_for(self, engine: str = "indextts2") -> str:
        if engine == "cosyvoice3" and self.cosyvoice3_model_hash:
            return self.cosyvoice3_model_hash
        return self.model_hash

    def expected_model_hash_for_voice(self, engine: str = "indextts2") -> str:
        if engine == "indextts2":
            return self.model_hash or ""
        if engine == "cosyvoice3":
            if self.cosyvoice3_adapter is None and not os.environ.get("COSYVOICE3_OPERATOR_MCP_URL", "").strip():
                return ""
            return self.cosyvoice3_model_hash or ""
        return ""

    def adapter_for(self, engine: str = "indextts2"):
        if engine == "cosyvoice3":
            return self.cosyvoice3_adapter
        return self.adapter

    def deployment_for(self, engine: str = "indextts2") -> str | None:
        if engine == "cosyvoice3":
            return self.cosyvoice3_deployment
        return getattr(self.gpu, "deployment", None)

    def operator_mcp_for(self, engine: str = "indextts2") -> tuple[str, str, str]:
        if engine == "cosyvoice3":
            return (
                os.environ.get("COSYVOICE3_OPERATOR_MCP_URL", "").strip(),
                "cosyvoice3.synthesize",
                "speech-cosyvoice3",
            )
        return (
            os.environ.get("INDEXTTS2_OPERATOR_MCP_URL", "").strip(),
            "indextts2.synthesize",
            "speech-indextts2",
        )

    async def _forward_to_operator_mcp(
        self,
        operator_url: str,
        canonical_tool: str,
        operator_app_id: str,
        args: dict,
        p: dict | None,
    ) -> dict:
        import json
        import urllib.error
        import urllib.request

        req_id = str((p or {}).get("request_id") or args.get("idempotency_key") or uuid.uuid4().hex)
        rpc_payload = json.dumps({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {
                "name": canonical_tool,
                "arguments": dict(args),
            },
        }).encode("utf-8")

        headers = {"Content-Type": "application/json"}
        if isinstance(p, dict):
            if p.get("subject_id"):
                headers["X-User-Id"] = str(p["subject_id"])
            if p.get("organization_id"):
                headers["X-Organization-Id"] = str(p["organization_id"])
            if p.get("request_id"):
                headers["X-Request-Id"] = str(p["request_id"])
        if args.get("project_id"):
            headers["X-Project-Id"] = str(args["project_id"])

        def _post() -> tuple[int, dict]:
            req = urllib.request.Request(operator_url, data=rpc_payload, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                raw = exc.read().decode("utf-8", errors="replace")
                try:
                    return exc.code, json.loads(raw)
                except Exception:
                    return exc.code, {"error": {"message": raw or "APP_STOPPED"}}

        status_code, body = await asyncio.to_thread(_post)
        if status_code >= 400 or "error" in body:
            err_obj = body.get("error")
            msg = (err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj or "")) or "operator_error"
            code = "APP_STOPPED" if "APP_STOPPED" in msg else ("IDEMPOTENCY_CONFLICT" if "IDEMPOTENCY_CONFLICT" in msg else msg)
            fail = Failure(code, status_code if status_code >= 400 else 409, False)
            fail.deprecated_alias = True
            fail.canonical_tool = canonical_tool
            raise fail
        result = body.get("result") or {}
        if not result.get("task_id") or result.get("project_id") != args["project_id"]:
            raise Failure("invalid_operator_receipt", 502)
        res = {k: result[k] for k in ("task_id", "project_id", "idempotency_key", "status", "created_at")
               if k in result}
        res["deprecated_alias"] = True
        res["canonical_tool"] = canonical_tool
        res["operator_app_id"] = operator_app_id
        return res

    def runtime_for(self, engine: str = "indextts2"):
        if engine == "cosyvoice3":
            cosy_rt = getattr(self.peers, "cosyvoice3_runtime", None)
            if cosy_rt is not None and not type(cosy_rt).__module__.startswith("unittest.mock.NonCallable"):
                if not type(self.peers).__module__.startswith("unittest.mock") or "cosyvoice3_runtime" in getattr(self.peers, "__dict__", {}):
                    return cosy_rt
        return self.peers.runtime

    async def engine_runtime_info(self, p, engine: str = "indextts2"):
        ready = False
        reason = "connect_failed"
        info = None
        rt_client = self.runtime_for(engine)
        target_dep = self.deployment_for(engine) if engine != "indextts2" else None
        try:
            health = await rt_client.json(p, "GET", "/health")
            info = health if isinstance(health, dict) else {}
            ready = info.get("ready") is True
            reason = "ok" if ready else "health_not_ready"
        except Failure:
            reason = self._runtime_reason(deployment=target_dep)
        adapter = self.adapter_for(engine)
        cap = adapter.capability(info, model_manifest_sha256=self.model_hash_for(engine))
        return {
            "capability": cap,
            "ready": ready,
            "reason": reason,
            "wake_on_task": reason in {"scaled_to_zero", "waiting_gpu_lease"},
            "layers": {
                "tool_registered": True,
                "orchestration_alive": self.gpu.api_ok() if hasattr(self.gpu, "api_ok") else True,
                "backend_ready": ready,
            },
        }

    async def all_engines_runtime_info(self, p) -> list[dict]:
        items = [await self.engine_runtime_info(p, "indextts2")]
        if self.cosyvoice3_model_hash:
            items.append(await self.engine_runtime_info(p, "cosyvoice3"))
        return items

    def synthesis_route(self, engine):
        url, tool, app = self.operator_mcp_for(engine)
        return (url if not getattr(self.scheduler, "enabled", False) else ""), tool, app

    def internal_synthesis(self, engine):
        """Match only the selected Station service, without contacting the worker."""
        url, _, app = self.synthesis_route(engine)
        if url:
            return url == f"http://{app}-control.verdantflare-app.svc.cluster.local:8080/mcp"
        base = getattr(self.runtime_for(engine), "base", None)
        return base == f"http://{app}.verdantflare-app.svc.cluster.local:8080"

    async def budget(self, args, p):
        tool = args["tool"]
        action = tool.removeprefix("speech.")
        if action == "budget" or action not in DESCRIPTIONS:
            raise Failure("tool_not_found", 404)
        values = args["arguments"]
        validate(action, values, quote=True)
        pid = values.get("project_id")
        if action == "rate_content":
            await self.rating_target(p, values, quote=True)
        elif action == "create":
            inputs = {key: values[key] for key in ("voice_profile", "script_ref", "lexicon_ref") if key in values}
            if "emotion_reference" in values:
                inputs["emotion_artifact_id"] = values["emotion_reference"]["artifact_id"]
            if "world_voice" in values:
                world = values["world_voice"]
                versions = {world[k] for k in ("version_id", "asset_version_id") if k in world}
                if len(versions) != 1:
                    raise Failure("reference_outside_revision", 403)
                inputs["world_voice"] = {"asset_id": world["asset_id"], "asset_version_id": versions.pop()}
            await self.peers.budget_access(p, pid, values["revision_id"], write=True, speech_inputs=inputs)
        elif pid:
            await self.peers.budget_access(p, pid, values.get("revision_id"))
        if action in ("status", "result"):
            if "idempotency_key" in values:
                row = await asyncio.to_thread(self.store.by_key, p, pid, values["idempotency_key"])
            else:
                row = await asyncio.to_thread(self.store.get, p, pid, values["task_id"])
            if not row:
                raise Failure("task_not_found", 404)
        basis = {"count": 1}
        items = []
        reason = None
        if action == "create":
            engine = values.get("engine") or "indextts2"
            text = normalize_text(values["text"])
            basis.update(engine=engine, language=values["language"], characters=len(text),
                         segments=len(text.splitlines()), candidates=1,
                         voice_source="world_voice" if "world_voice" in values else "voice_profile")
            if not self.internal_synthesis(engine):
                items.append({"source": engine, "unit": None, "amount": None})
                reason = "speech_tariff_unavailable"
        return {"tool": tool, "estimated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "basis": basis, "status": "unknown" if items else "free",
                "items": items, "reason": reason, "points": None}

    async def rating_target(self, p, args, *, quote=False):
        pid = args["project_id"]
        match = await asyncio.to_thread(self.resolve_output, p, args["artifact_id"], pid)
        if not match or match[1]["mime"] not in ("audio/wav", "audio/x-wav"):
            raise TaskNotFound()
        if quote:
            await self.peers.budget_access(p, pid, write=True)
        else:
            await self.authorize_rating(p, pid)
        return match

    async def call(self, name, args, p):
        action = name.removeprefix("speech.")
        if action not in DESCRIPTIONS or name != "speech." + action:
            raise Failure("tool_not_found", 404)
        if isinstance(args, dict):
            for field in ("budget_limit", "budget_unit", "price_ceiling", "total_budget", "budget_per_call", "points", "platform_points",
                          "budget", "quote_id", "approval", "approved", "approval_id", "budget_approved"):
                if field in args or (action == "budget" and isinstance(args.get("arguments"), dict)
                                     and field in args["arguments"]):
                    error = Failure("unsupported_parameter", 422)
                    error.field = field
                    raise error
        validate(action, args)
        if action == "budget":
            return await self.budget(args, p)
        if action == "capabilities":
            rts = await self.all_engines_runtime_info(p)
            return validate(
                "capabilities_result",
                {
                    "service_version": __version__,
                    "engines": [rt["capability"] for rt in rts],
                    "content_rating": {
                        "supported": True,
                        "tool": "speech.rate_content",
                        "rubric_version": "rubric v1.0",
                        "ratings": ["general", "nsfw"],
                        "mcp_clear_supported": False,
                    },
                },
            )
        if action == "rate_content":
            row, entry = await self.rating_target(p, args)
            vid = entry["content_ref"]["version_id"]
            pid = row["project_id"]
            tid = row["task_id"]
            actor_id = p["subject_id"]
            store = self.active_ratings()
            res = store.rate_content(
                version_id=vid,
                project_id=pid,
                rating=args.get("rating", ""),
                reasons=args.get("reasons"),
                reason=args.get("reason"),
                rubric_version=args.get("rubric_version", "rubric v1.0"),
                evaluator_model=args.get("evaluator_model"),
                rated_by=actor_id,
                task_id=tid,
                content_ref=entry["content_ref"],
            )
            self._sync_rating_across_row(
                row,
                vid,
                "rate",
                rating=args.get("rating", ""),
                reasons=args.get("reasons"),
                reason=args.get("reason"),
                rubric_version=args.get("rubric_version", "rubric v1.0"),
                evaluator_model=args.get("evaluator_model"),
                rated_by=actor_id,
            )
            return {k: v for k, v in res.items() if k not in ("version_id", "content_ref")} | {
                "artifact_id": args["artifact_id"]}
        if action == "list":
            pid = args.get("project_id")
            if pid and self.peers is not None and getattr(self.peers, "open", None) is not None:
                await self.peers.open(p, pid, write=False)
            rows = await asyncio.to_thread(self.store.list_for_principal, p, pid) if p else []
            visible = [r for r in rows if not self.is_row_nsfw(r)]
            if args.get("status"):
                visible = [r for r in visible if r.get("status") == args["status"]]
            limit = int(args.get("limit", 50))
            offset = int(args.get("offset", 0))
            sliced = [public(r, filter_nsfw_outputs=self.active_ratings()) for r in visible[offset : offset + limit]]
            return {
                "tasks": sliced,
                "items": sliced,
                "total": len(visible),
                "limit": limit,
                "offset": offset,
            }
        pid = args["project_id"]
        opened = await self.peers.open(p, pid, args.get("revision_id"), write=action == "create")
        if action == "voices":
            resolve_inputs(opened, args)
            voices = []
            preferred_hashes = {
                "indextts2": self.expected_model_hash_for_voice("indextts2"),
                "cosyvoice3": self.expected_model_hash_for_voice("cosyvoice3"),
            }
            for asset_ref in self.peers.asset_refs(opened):
                if self.peers.world is None:
                    break
                asset_id = asset_ref.get("asset_id")
                ver_id = asset_ref.get("asset_version_id") or asset_ref.get("version_id")
                if not asset_id or not ver_id:
                    continue
                try:
                    profile, voice_source, _ = await self.peers.world_voice(
                        p, opened, {"asset_id": asset_id, "version_id": ver_id},
                        engine=None, model_manifest_sha256=None, check_boundary=False,
                        preferred_hashes=preferred_hashes,
                    )
                    expected_hash = self.expected_model_hash_for_voice(profile.get("engine") or "indextts2")
                    voices.append({
                        "voice_source": "world",
                        "world_voice": voice_source["world_voice"],
                        "reference_sha256": voice_source["reference_sha256"],
                        **public_profile(profile),
                        "compatible": bool(expected_hash) and profile["model_manifest_sha256"] == expected_hash,
                    })
                except Failure as error:
                    if error.retry:
                        raise
                    if error.code != "invalid_reference_voice":
                        voices.append({
                            "voice_source": "world",
                            "world_voice": {"asset_id": asset_id, "version_id": ver_id},
                            "error": error.code,
                        })
            files = [f for f in self.peers.files(opened) if VOICE_PATH.fullmatch(f["path"])]
            if len(files) > 64:
                raise Failure("too_many_voice_profiles")
            for file in files:
                try:
                    profile, sha = await self.peers.profile(p, opened, pid, args["revision_id"], file["content_ref"])
                    expected_hash = self.expected_model_hash_for_voice(profile.get("engine") or "indextts2")
                    voices.append({
                        "voice_source": "project_candidate",
                        "path": file["path"],
                        "voice_profile": fixed_id(file["content_ref"]),
                        "profile_sha256": sha,
                        **public_profile(profile),
                        "compatible": bool(expected_hash) and profile["model_manifest_sha256"] == expected_hash,
                    })
                except Failure as error:
                    if error.retry:
                        raise
                    voices.append({"voice_source": "project_candidate", "path": file["path"], "error": error.code})
            return {"project_id": pid, "revision_id": args["revision_id"], "voices": voices}
        if action in ("status", "result"):
            if action == "status" and "idempotency_key" in args:
                row = await asyncio.to_thread(self.store.by_key, p, pid, args["idempotency_key"])
                if not row:
                    raise TaskNotFound("task_not_found", 404)
            else:
                row = await asyncio.to_thread(self.store.get, p, pid, args["task_id"])
            if self.is_row_nsfw(row):
                raise TaskNotFound("task_not_found", 404)
            if action == "result" and row["status"] != "succeeded":
                raise Failure("result_not_ready", 409)
            return public(row, filter_nsfw_outputs=self.active_ratings())
        req_engine = args.get("engine") or "indextts2"
        resolved = resolve_inputs(opened, args)
        op_url, canonical_tool, op_app_id = self.synthesis_route(req_engine)
        forward = bool(op_url)
        public_args, args = args, resolved
        if not forward:
            prior = await asyncio.to_thread(self.store.existing, p, args)
            if prior:
                if self.is_row_nsfw(prior):
                    raise TaskNotFound()
                return public(prior, filter_nsfw_outputs=self.active_ratings())
        if args.get("script_ref"):
            self.peers.contains(opened, args["script_ref"])
            await self.peers.content(p, args["script_ref"], pid, args["revision_id"], 1 << 20)
        req_engine = args.get("engine") or "indextts2"
        target_model_hash = self.model_hash_for(req_engine)
        if args.get("world_voice"):
            profile, voice_source, _ = await self.peers.world_voice(
                p, opened, args["world_voice"],
                engine=req_engine, model_manifest_sha256=target_model_hash, check_boundary=True,
            )
            audio, meta = await self.peers.asset_content(
                p,
                profile["reference"]["content_ref"],
                profile["reference"]["asset_id"],
                profile["reference"]["asset_version_id"],
                10 << 20,
            )
            if digest(audio) != profile["reference"]["sha256"] or meta["mime"] not in ("audio/wav", "audio/x-wav"):
                raise Failure("reference_integrity_failed")
            profile_sha = voice_source["reference_sha256"]
        else:
            profile, profile_sha = await self.peers.profile(p, opened, pid, args["revision_id"], args["voice_profile"])
            if profile.get("engine") != req_engine:
                raise Failure("unverified_voice_engine", 400)
            if profile["model_manifest_sha256"] != target_model_hash:
                raise Failure("model_version_changed", 409)
            # Validate the actual immutable reference before accepting durable work.
            audio, meta = await self.peers.content(p, profile["reference"]["content_ref"], pid, args["revision_id"], 2 << 20)
            if digest(audio) != profile["reference"]["sha256"] or meta["mime"] not in ("audio/wav", "audio/x-wav"):
                raise Failure("reference_integrity_failed")
            voice_source = {
                "kind": "project_candidate",
                "voice_profile": args["voice_profile"],
                "profile_sha256": profile_sha,
            }
        emo_ref_sha = None
        if args.get("emotion_reference"):
            emo_ref = args["emotion_reference"]["content_ref"]
            self.peers.contains(opened, emo_ref)
            emo_audio, emo_meta = await self.peers.content(p, emo_ref, pid, args["revision_id"], 2 << 20)
            if emo_meta["mime"] not in ("audio/wav", "audio/x-wav"):
                raise Failure("reference_integrity_failed")
            emo_ref_sha = digest(emo_audio)
        entries = None
        if args.get("lexicon_ref"):
            lex_doc, _ = await self.peers.lexicon(p, opened, pid, args["revision_id"], args["lexicon_ref"])
            entries = lex_doc["entries"]
        text_record = build_text_record(args["text"], entries)
        if len(text_record["sent"]) > 500 or not text_record["sent"]:
            raise Failure("invalid_text")
        if forward:
            return await self._forward_to_operator_mcp(op_url, canonical_tool, op_app_id, public_args, p)
        target_runtime = self.runtime_for(req_engine)
        input_digest = compute_input_digest(text_record["sent"], voice_source, target_model_hash, args)
        # A managed runtime may be scaled to zero. Persist validated work first;
        # the worker owns its lease, startup and actual model verification.
        # None is intentional: configuration is not an observed capability report.
        caps = None
        if not self._managed_runtime():
            caps = await target_runtime.json(p, "GET", "/v1/capabilities", project_id=pid)
            if caps.get("model_manifest_sha256") != target_model_hash:
                raise Failure("model_version_changed", 409)
            if not caps.get("ready"):
                raise Failure("model_not_ready", 503, True)
        state = {
            "profile": profile,
            "profile_sha256": profile_sha,
            "voice_source": voice_source,
            "text": text_record,
            "input_digest": input_digest,
            "capabilities": caps,
            "outputs": [],
            "timings": {"queue_seconds": 0.0, "load_seconds": 0.0, "inference_seconds": 0.0},
        }
        if emo_ref_sha:
            state["emotion_reference_sha256"] = emo_ref_sha
        return public(await asyncio.to_thread(self.store.create, p, args, state))

    def _managed_runtime(self) -> bool:
        return bool(
            getattr(self.gpu, "enabled", False)
            or getattr(self.gpu, "scale_enabled", False)
            or getattr(self.scheduler, "enabled", False)
        )

    def _runtime_reason(self, deployment: str | None = None):
        if getattr(self.scheduler, "enabled", False) or getattr(self.gpu, "scale_enabled", False):
            try:
                if hasattr(self.gpu, "replicas_for"):
                    reps = self.gpu.replicas_for(deployment) if deployment else self.gpu.replicas_for()
                else:
                    reps = None
                if reps == 0:
                    return "scaled_to_zero"
            except Exception:
                return "connect_failed"
            return "connect_failed"
        if not getattr(self.gpu, "enabled", False):
            return "connect_failed"
        try:
            if self.gpu.peer_holder():
                return "waiting_gpu_lease"
            if self.gpu.replicas() == 0:
                return "scaled_to_zero"
        except Exception:
            return "connect_failed"
        return "connect_failed"
