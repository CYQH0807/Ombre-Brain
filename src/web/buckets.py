"""
========================================
web/buckets.py — 记忆桶管理 + 设置 + 锚点 + 自我认知读取
========================================

仪表板「记忆」页的后端：列表/详情、pin/resolve/archive/forget、批量遗忘、
采样与 human 名设置（持久化 config.yaml）、锚点、/api/self。
应用层只允许归档/淡忘，不提供物理删除记忆桶的能力。

对外暴露：register(mcp)。
========================================
"""

import hmac
import json
import math
import os
import re
import threading
import unicodedata
from contextlib import AsyncExitStack

from starlette.requests import Request
from starlette.responses import Response

from ombrebrain.domain.memory_messages import resolved_hint
from ombrebrain.policy.surfacing import SurfacePolicyVM
from tools.i import disputing_candidates, superseded_by
from . import _shared as sh

logger = sh.logger

try:
    from utils import (  # type: ignore
        atomic_update_config_yaml,
        parse_bool,
        parse_iso_datetime,
        strip_wikilinks,
    )
except ImportError:  # pragma: no cover
    from ..utils import (  # type: ignore
        atomic_update_config_yaml,
        parse_bool,
        parse_iso_datetime,
        strip_wikilinks,
    )

try:
    from tools._common import (  # type: ignore
        _quota_turn,
        check_pinned_quota as _check_pinned_quota,
        is_terminal_memory_metadata as _is_terminal_memory_metadata,
    )
except ImportError:  # pragma: no cover
    from ..tools._common import (  # type: ignore
        _quota_turn,
        check_pinned_quota as _check_pinned_quota,
        is_terminal_memory_metadata as _is_terminal_memory_metadata,
    )

try:
    from tools.plan.core import (  # type: ignore
        is_letter_bucket,
        letter_lock_state,
        safe_letter_metadata,
    )
except ImportError:  # pragma: no cover
    from ..tools.plan.core import (  # type: ignore
        is_letter_bucket,
        letter_lock_state,
        safe_letter_metadata,
    )


_LOCKED_LETTER_NAME = "一封上锁的信"
_LOCKED_LETTER_NOTICE = "这封信尚未向你开放。"
_SIDECAR_BUCKET_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,160}\Z")
_SIDECAR_BUCKET_MAP_MAX_STARS = 20_000
_XI_RECALL_DEFAULT_LIMIT = 6
_XI_RECALL_MAX_LIMIT = 8
_XI_RECALL_MAX_QUERY_CHARS = 500
_XI_RECALL_MAX_ID_CHARS = 128
_XI_RECALL_MAX_TEXT_CHARS = 16_000
_XI_RECALL_MAX_BODY_BYTES = 16_384
_XI_RECALL_CANDIDATE_FLOOR = 24
_XI_RECALL_HIDDEN_TYPES = frozenset({"feel", "plan", "letter", "self", "i"})
_XI_RECALL_BUCKET_ID_RE = re.compile(r"[A-Za-z0-9._-]+\Z")
_XI_RECALL_SURFACE_POLICY = SurfacePolicyVM.default()


def _xi_recall_flag(value) -> bool:
    """Match SurfacePolicyVM's truthy parsing for strict hidden flags."""
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _xi_recall_valid_id(value) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= _XI_RECALL_MAX_ID_CHARS
        and value not in {".", ".."}
        and _XI_RECALL_BUCKET_ID_RE.fullmatch(value) is not None
    )


def _xi_recall_include_archive_enabled() -> bool:
    import os as _os

    return _os.environ.get("OMBRE_XI_RECALL_INCLUDE_ARCHIVE", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _xi_recall_semantic_enabled() -> bool:
    import os as _os

    return _os.environ.get("OMBRE_XI_RECALL_SEMANTIC", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _xi_recall_visible(
    bucket,
    *,
    purpose: str = "turn_reply",
    domain_key: str = "",
    revoked_targets: set[str] | None = None,
    revoked_entries: list[tuple[str, str, str]] | None = None,
    allow_archived: bool = False,
) -> bool:
    """Structured M1 visibility check across recall & breath (never blunt keyword bans)."""
    if not isinstance(bucket, dict):
        return False
    metadata = bucket.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    hidden_types = (
        _XI_RECALL_HIDDEN_TYPES - {"archived"}
        if allow_archived
        else _XI_RECALL_HIDDEN_TYPES
    )
    bucket_type = str(metadata.get("type") or "dynamic").strip().lower()
    if bucket_type in hidden_types or is_letter_bucket(bucket):
        return False
    from ombrebrain.policy.surfacing import evaluate_xi_visibility

    return evaluate_xi_visibility(
        bucket,
        purpose=purpose,
        domain_key=domain_key or None,
        strict_domain=True,
        revoked_targets=revoked_targets,
        revoked_entries=revoked_entries,
        allow_archived=allow_archived,
    ).allowed


def _xi_recall_request(body):
    """Validate recall request shape; preserves legacy {query, limit} when M1 fields are omitted."""
    if not isinstance(body, dict):
        return None
    if set(body) - {"query", "limit", "purpose", "domain_key"}:
        return None
    raw_query = body.get("query")
    if not isinstance(raw_query, str):
        return None
    query = raw_query.strip()
    if not query or len(query) > _XI_RECALL_MAX_QUERY_CHARS:
        return None
    limit = body.get("limit", _XI_RECALL_DEFAULT_LIMIT)
    if type(limit) is not int or not 1 <= limit <= _XI_RECALL_MAX_LIMIT:
        return None
    has_purpose = "purpose" in body and body.get("purpose") is not None
    if has_purpose:
        raw_purpose = body.get("purpose")
        if not isinstance(raw_purpose, str):
            return None
        purpose = raw_purpose.strip().lower()
        from ombrebrain.policy.surfacing import VALID_XI_PURPOSES

        if purpose not in VALID_XI_PURPOSES:
            return None
    else:
        purpose = "turn_reply"
    domain_key = ""
    if "domain_key" in body and body.get("domain_key") is not None:
        raw_dom = body.get("domain_key")
        if not isinstance(raw_dom, str):
            return None
        domain_key = raw_dom.strip()
        if not domain_key or len(domain_key) > 256 or any(ord(c) < 32 or ord(c) == 127 for c in domain_key):
            return None
    return query, limit, purpose, domain_key, has_purpose


def _xi_recall_item(bucket, *, include_source_refs: bool = False):
    """Project one stored bucket using structured fields only (no display parsing)."""
    if not isinstance(bucket, dict):
        return None
    bucket_id = bucket.get("id")
    if not _xi_recall_valid_id(bucket_id):
        return None
    content = bucket.get("content")
    if not isinstance(content, str) or not content.strip():
        return None
    item: dict = {"id": bucket_id, "text": content[:_XI_RECALL_MAX_TEXT_CHARS]}
    meta = bucket.get("metadata") if isinstance(bucket.get("metadata"), dict) else {}
    raw_origin = meta.get("xi_origin")
    origin = raw_origin.strip().lower()[:64] if isinstance(raw_origin, str) else ""
    if origin:
        item["origin"] = origin
    if origin == "dream" or _xi_recall_flag(meta.get("xi_non_reality")):
        item["non_reality"] = True
    raw_quotes = meta.get("quotes")
    if isinstance(raw_quotes, list) and raw_quotes:
        clean_quotes: list[dict[str, str]] = []
        for raw_q in raw_quotes:
            if len(clean_quotes) >= 3:
                break
            if isinstance(raw_q, str):
                q_text = raw_q.strip()
                q_speaker = ""
                q_at = ""
            elif isinstance(raw_q, dict):
                q_text = str(raw_q.get("text") or "").strip()
                q_speaker = str(raw_q.get("speaker") or "").strip()[:40]
                q_at = str(raw_q.get("at") or "").strip()[:32]
            else:
                continue
            if (
                not q_text
                or len(q_text) > 100
                or any(ord(ch) < 32 or ord(ch) == 127 for ch in q_text)
            ):
                continue
            q_entry: dict[str, str] = {"text": q_text}
            if q_speaker and not any(ord(ch) < 32 or ord(ch) == 127 for ch in q_speaker):
                q_entry["speaker"] = q_speaker
            if q_at and not any(ord(ch) < 32 or ord(ch) == 127 for ch in q_at):
                q_entry["at"] = q_at
            clean_quotes.append(q_entry)
        if clean_quotes:
            item["quotes"] = clean_quotes
    if include_source_refs:
        refs: list[str] = []
        for field in ("xi_source_refs", "source_refs"):
            raw = meta.get(field)
            if isinstance(raw, list):
                refs.extend(str(r).strip() for r in raw if str(r).strip())
            elif isinstance(raw, str) and raw.strip():
                refs.extend(x.strip() for x in raw.split(",") if x.strip())
        clean_refs = list(dict.fromkeys(r for r in refs if len(r) <= _XI_RECALL_MAX_ID_CHARS))[:32]
        if clean_refs:
            item["source_refs"] = clean_refs
    return item


def _xi_recall_content_length(request) -> str:
    headers = getattr(request, "headers", None)
    if headers is None:
        return ""
    for name in ("content-length", "Content-Length"):
        try:
            value = headers.get(name)
        except Exception:
            value = None
        if value is not None:
            return str(value).strip()
    return ""


async def _xi_recall_read_json(request):
    """Read a bounded JSON body, returning (payload, error_status)."""
    declared = _xi_recall_content_length(request)
    if declared:
        if not declared.isdigit():
            return None, 400
        if int(declared) > _XI_RECALL_MAX_BODY_BYTES:
            return None, 413
    stream = getattr(request, "stream", None)
    if callable(stream):
        chunks = []
        total = 0
        try:
            async for chunk in stream():
                if not isinstance(chunk, (bytes, bytearray)):
                    return None, 400
                total += len(chunk)
                if total > _XI_RECALL_MAX_BODY_BYTES:
                    return None, 413
                chunks.append(bytes(chunk))
        except Exception:
            return None, 400
        raw = b"".join(chunks)
    else:
        body_reader = getattr(request, "body", None)
        if callable(body_reader):
            try:
                raw = await body_reader()
            except Exception:
                return None, 400
            if not isinstance(raw, (bytes, bytearray)):
                return None, 400
            if len(raw) > _XI_RECALL_MAX_BODY_BYTES:
                return None, 413
            raw = bytes(raw)
        else:
            try:
                payload = await request.json()
            except Exception:
                return None, 400
            return payload, 0
    if not raw:
        return None, 400
    try:
        return json.loads(raw.decode("utf-8")), 0
    except Exception:
        return None, 400


async def _xi_recall_search(
    query: str,
    limit: int,
    *,
    purpose: str = "turn_reply",
    domain_key: str = "",
    include_source_refs: bool = False,
) -> list[dict]:
    """Run OM's internal read-only retrieval with M1 structured visibility filtering."""
    manager = getattr(sh, "bucket_mgr", None)
    if manager is None:
        return []
    revoked_entries: list[tuple[str, str, str]] = []
    buckets_dir = getattr(manager, "base_dir", None) or getattr(manager, "buckets_dir", None)
    if buckets_dir is not None:
        from ombrebrain.storage.operation_receipts import peek_om_revoked_entries

        revoked_entries = peek_om_revoked_entries(buckets_dir)
    allow_archived = (
        _xi_recall_include_archive_enabled()
        and purpose in ("explicit_user_query", "turn_reply")
    )
    candidate_limit = max(limit * 4, _XI_RECALL_CANDIDATE_FLOOR)
    visible_ids = None
    list_all = getattr(manager, "list_all", None)
    if callable(list_all):
        active = await list_all(include_archive=allow_archived)
        visible_ids = {
            bucket.get("id")
            for bucket in (active or [])
            if _xi_recall_visible(
                bucket,
                purpose=purpose,
                domain_key=domain_key,
                revoked_entries=revoked_entries,
                allow_archived=allow_archived,
            )
            and _xi_recall_valid_id(bucket.get("id"))
        }
        if not visible_ids:
            return []
    vector_scores: dict[str, float] = {}
    if _xi_recall_semantic_enabled():
        engine = getattr(sh, "embedding_engine", None)
        search_similar = getattr(engine, "search_similar", None)
        if callable(search_similar):
            try:
                pairs = await search_similar(query, top_k=candidate_limit)
                vector_scores = {
                    str(bid): float(score)
                    for bid, score in (pairs or [])
                    if _xi_recall_valid_id(bid)
                }
            except Exception as exc:
                logger.warning(
                    "xi recall semantic search failed; falling back to keyword/BM25: %s",
                    type(exc).__name__,
                )
                vector_scores = {}
    search_kwargs = {
        "limit": candidate_limit,
        "include_archive": allow_archived,
        "vector_scores": vector_scores,
    }
    if visible_ids is not None:
        search_kwargs["allowed_bucket_ids"] = visible_ids
    try:
        matches = await manager.search(query, **search_kwargs)
    except TypeError as exc:
        message = str(exc)
        if not any(
            name in message
            for name in ("include_archive", "allowed_bucket_ids")
        ):
            raise
        matches = await manager.search(
            query,
            limit=candidate_limit,
            vector_scores=vector_scores,
        )
    items = []
    seen = set()
    for bucket in matches or []:
        if not _xi_recall_visible(
            bucket,
            purpose=purpose,
            domain_key=domain_key,
            revoked_entries=revoked_entries,
            allow_archived=allow_archived,
        ):
            continue
        item = _xi_recall_item(bucket, include_source_refs=include_source_refs)
        if item is None or item["id"] in seen:
            continue
        seen.add(item["id"])
        items.append(item)
        if len(items) >= limit:
            break
    return items


def _require_sidecar_auth(request: Request) -> Response | None:
    """Require the dedicated long-lived token used by the local sidecar."""
    from starlette.responses import JSONResponse

    configured = os.environ.get("OMBRE_MCP_SERVICE_TOKEN", "").strip()
    authorization = request.headers.get("Authorization", "")
    supplied = authorization[7:].strip() if authorization.startswith("Bearer ") else ""
    valid = (
        len(configured) >= 32
        and len(supplied) == len(configured)
        and hmac.compare_digest(supplied, configured)
    )
    if not valid:
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    return None


def _datetime_epoch_ms(value) -> int | None:
    """Return one server-normalized instant for Dashboard sorting/display."""
    try:
        return round(parse_iso_datetime(value).timestamp() * 1000)
    except (OSError, OverflowError, TypeError, ValueError):
        return None


async def rename_human_in_buckets(old: str, new: str) -> dict:
    """把所有桶里字面量 `old` 正则替换成 `new`（name / content / why_remembered /
    letter user_name 四处都换）。

    用途：她/他改了称呼后，改名前就存在的老桶仍写着旧词（默认「用户」），breath 里
    新桶显示新名、老桶还是旧名，看起来"批量替换没生效"。这里一次性补齐。

    每个桶都走 BucketManager 的正常事务边界，但不刷新 ``last_active``；
    content 改变时派生索引也会按普通更新流程重建。

    返回 {buckets_changed, replacements}。old 为空 / old==new 时直接 no-op。"""
    result = await sh.bucket_mgr.replace_text_fields(old, new)
    logger.info(
        "rename_human_in_buckets: %r->%r changed=%s replacements=%s",
        old,
        new,
        result["buckets_changed"],
        result["replacements"],
    )
    return result


def register(mcp) -> None:
    # 每次路由注册使用一个原生提交锁，不与 asyncio 事件循环绑定；临界区内
    # 不执行 await，因此既能跨测试事件循环串行化，也不会因持锁等待而死锁。
    sampling_commit_lock = threading.Lock()

    @mcp.custom_route("/api/bucket-preview/{bucket_id}", methods=["GET"])
    async def api_bucket_preview(request: Request) -> Response:
        """Return at most seven non-empty lines for the local memory map."""
        from starlette.responses import JSONResponse

        err = _require_sidecar_auth(request)
        if err:
            return err
        bucket_id = str(request.path_params.get("bucket_id", "")).strip()
        if not _SIDECAR_BUCKET_ID_RE.fullmatch(bucket_id):
            return JSONResponse({"error": "invalid id"}, status_code=400)
        try:
            bucket = await sh.bucket_mgr.get(bucket_id)
            if not bucket or (bucket.get("metadata") or {}).get("deleted_at"):
                return JSONResponse({"error": "not found"}, status_code=404)
            source = strip_wikilinks(str(bucket.get("content") or ""))
            all_lines = [line.strip() for line in source.splitlines() if line.strip()]
            lines = all_lines[:7]
            return JSONResponse({
                "id": str(bucket.get("id") or bucket_id),
                "preview": "\n".join(lines)[:1400],
                "lineCount": len(lines),
                "truncated": len(all_lines) > len(lines),
            })
        except Exception:
            logger.exception("sidecar bucket preview failed")
            return JSONResponse({"error": "internal error"}, status_code=500)

    @mcp.custom_route("/api/bucket-map", methods=["GET"])
    async def api_bucket_map(request: Request) -> Response:
        """Return metadata-only star rows for the local sidecar memory map."""
        from starlette.responses import JSONResponse

        err = _require_sidecar_auth(request)
        if err:
            return err
        try:
            all_buckets = await sh.bucket_mgr.list_all(include_archive=True)
            stars = []
            stats = {"pinned": 0, "dynamic": 0, "archived": 0}
            for bucket in all_buckets:
                meta = bucket.get("metadata", {}) or {}
                if meta.get("deleted_at"):
                    continue
                bucket_id = str(bucket.get("id") or "").strip()
                if not bucket_id:
                    continue
                bucket_type = meta.get("type", "dynamic")
                if meta.get("pinned") or bucket_type == "permanent":
                    stats["pinned"] += 1
                elif bucket_type == "archive":
                    stats["archived"] += 1
                else:
                    stats["dynamic"] += 1
                try:
                    score = float(sh.decay_engine.calculate_score(meta))
                except (AttributeError, TypeError, ValueError):
                    score = 0.0
                stars.append({
                    "id": bucket_id,
                    "name": meta.get("name", bucket_id),
                    "type": bucket_type,
                    "domain": meta.get("domain", []),
                    "tags": meta.get("tags", []),
                    "valence": meta.get("valence", 0.5),
                    "arousal": meta.get("arousal", 0.3),
                    "importance": meta.get("importance", 5),
                    "resolved": meta.get("resolved", False),
                    "pinned": meta.get("pinned", False),
                    "created_at": meta.get("created", ""),
                    "last_active": meta.get("last_active", ""),
                    "activation_count": meta.get("activation_count", 0),
                    "score": score,
                })
            stars.sort(key=lambda item: (-item["score"], item["id"]))
            return JSONResponse({
                "stats": stats,
                "total": len(stars),
                # Keep this one-response projection aligned with the Godot client bound;
                # ordinary maps are returned in full, while larger maps retain true total.
                "stars": stars[:_SIDECAR_BUCKET_MAP_MAX_STARS],
            })
        except Exception:
            logger.exception("sidecar bucket map failed")
            return JSONResponse({"error": "internal error"}, status_code=500)

    @mcp.custom_route("/api/xi/recall", methods=["POST"])
    async def api_xi_recall(request: Request) -> Response:
        """Fixed automatic-mode recall for the local sidecar (read-only)."""
        from starlette.responses import JSONResponse

        err = _require_sidecar_auth(request)
        if err:
            return err
        if getattr(request, "query_params", None):
            return JSONResponse({"error": "invalid request"}, status_code=400)
        body, status = await _xi_recall_read_json(request)
        if status:
            error = "request too large" if status == 413 else "invalid request"
            return JSONResponse({"error": error}, status_code=status)
        parsed = _xi_recall_request(body)
        if parsed is None:
            return JSONResponse({"error": "invalid request"}, status_code=400)
        query, limit, purpose, domain_key, has_purpose = parsed
        import os as _os

        trusted_dom = _os.environ.get("OM_XI_TRUSTED_DOMAIN_KEY", "").strip()
        if trusted_dom and domain_key and domain_key != trusted_dom:
            return JSONResponse({"error": "domain_mismatch"}, status_code=403)
        effective_dom = domain_key or trusted_dom
        try:
            items = await _xi_recall_search(
                query,
                limit,
                purpose=purpose,
                domain_key=effective_dom,
                include_source_refs=bool(has_purpose or effective_dom),
            )
        except Exception as exc:
            logger.warning("xi recall failed: %s", type(exc).__name__)
            return JSONResponse({"error": "internal error"}, status_code=500)
        resp_payload = {"items": items, "purpose": purpose} if has_purpose else {"items": items}
        return JSONResponse(resp_payload)

    @mcp.custom_route("/api/xi/operations/{operation_id}", methods=["GET"])
    async def api_xi_operation_status(request: Request) -> Response:
        """M1 durable operation receipt reconciliation endpoint for sidecar/NEKO."""
        from starlette.responses import JSONResponse

        err = _require_sidecar_auth(request)
        if err:
            return err
        op_id = str(request.path_params.get("operation_id") or "").strip()
        if not op_id or len(op_id) > 120:
            return JSONResponse({"error": "invalid operation_id"}, status_code=400)
        import os as _os

        req_domain_key = str(request.query_params.get("domain_key") or "").strip()
        if len(req_domain_key) > 256:
            return JSONResponse({"error": "invalid domain_key"}, status_code=400)
        trusted_dom = _os.environ.get("OM_XI_TRUSTED_DOMAIN_KEY", "").strip()
        if trusted_dom and req_domain_key and req_domain_key != trusted_dom:
            return JSONResponse({"error": "domain_mismatch"}, status_code=403)
        effective_dom = req_domain_key or trusted_dom
        manager = getattr(sh, "bucket_mgr", None)
        buckets_dir = getattr(manager, "base_dir", None) or getattr(manager, "buckets_dir", None)
        if buckets_dir is None:
            return JSONResponse({"ok": False, "error": "store_unavailable"}, status_code=503)
        from ombrebrain.storage.operation_receipts import get_om_receipt_store

        store = get_om_receipt_store(buckets_dir)
        rcpt = store.get_receipt(op_id)
        if rcpt is None:
            # Crash-window reconciliation: scan persisted buckets before answering found=False.
            try:
                buckets = await manager.list_all(include_archive=True)
            except Exception as exc:
                logger.warning("xi operation reconcile scan failed: %s", type(exc).__name__)
                return JSONResponse({"ok": False, "error": "recovery_unavailable"}, status_code=503)
            for b in buckets or []:
                if not isinstance(b, dict):
                    continue
                meta = b.get("metadata") or {}
                op_records = meta.get("xi_operation_records")
                rec = op_records.get(op_id) if isinstance(op_records, dict) else None
                op_ids = meta.get("xi_operation_ids") or []
                if isinstance(op_ids, str):
                    op_ids = [op_ids]
                matched = (
                    isinstance(rec, dict)
                    or str(meta.get("xi_operation_id") or "") == op_id
                    or op_id in [str(x) for x in op_ids]
                )
                if matched:
                    if not isinstance(rec, dict) or not str(rec.get("content_digest") or "").strip():
                        return JSONResponse({"ok": False, "error": "recovery_incomplete"}, status_code=503)
                    hist_dom = str(rec.get("domain_key") or meta.get("xi_domain_key") or "").strip()
                    if hist_dom != effective_dom:
                        return JSONResponse({"error": "domain_mismatch"}, status_code=403)
                    refs = rec.get("source_refs") or meta.get("xi_source_refs") or []
                    if isinstance(refs, str):
                        refs = [x.strip() for x in refs.split(",") if x.strip()]
                    rcpt = store.put_receipt(
                        operation_id=op_id,
                        domain_key=hist_dom,
                        op_type="hold_memory",
                        bucket_id=str(b.get("id") or ""),
                        action=str(rec.get("action") or ("merged" if len(op_ids) > 1 else "created")),
                        revision=int(rec.get("revision") or max(1, len(op_ids))),
                        content_digest=str(rec.get("content_digest") or ""),
                        source_refs=refs,
                        origin=str(rec.get("origin") or meta.get("xi_origin") or ""),
                        non_reality=bool(rec.get("non_reality", meta.get("xi_non_reality", False))),
                        status="confirmed",
                    )
                    break
        if rcpt is None:
            return JSONResponse({"ok": True, "found": False, "operation_id": op_id})
        if str(rcpt.get("domain_key") or "").strip() != effective_dom:
            return JSONResponse({"error": "domain_mismatch"}, status_code=403)
        return JSONResponse({"ok": True, "found": True, "receipt": rcpt})

    @mcp.custom_route("/api/xi/revocations", methods=["POST"])
    async def api_xi_revocations(request: Request) -> Response:
        """M1 permanent revocation endpoint: marks matching buckets & blocks recall/replay."""
        from starlette.responses import JSONResponse

        err = _require_sidecar_auth(request)
        if err:
            return err
        body, status = await _xi_recall_read_json(request)
        if status or not isinstance(body, dict):
            return JSONResponse({"error": "invalid request"}, status_code=status or 400)
        revocation_id = str(body.get("revocation_id") or "").strip()[:120]
        target_id = str(body.get("target_id") or "").strip()[:120]
        target_type = str(body.get("target_type") or "original").strip()[:32]
        domain_key = str(body.get("domain_key") or "").strip()
        if len(domain_key) > 256:
            return JSONResponse({"error": "invalid domain_key"}, status_code=400)
        import os as _os

        trusted_dom = _os.environ.get("OM_XI_TRUSTED_DOMAIN_KEY", "").strip()
        if trusted_dom and domain_key and domain_key != trusted_dom:
            return JSONResponse({"error": "domain_mismatch"}, status_code=403)
        domain_key = domain_key or trusted_dom
        scope = str(body.get("scope") or "retract_memory_and_use").strip()[:64]
        try:
            revoked_version = int(body.get("revoked_version") or 1)
        except (TypeError, ValueError):
            revoked_version = 1
        if not revocation_id or not target_id:
            return JSONResponse({"error": "revocation_id and target_id required"}, status_code=400)
        manager = getattr(sh, "bucket_mgr", None)
        buckets_dir = getattr(manager, "base_dir", None) or getattr(manager, "buckets_dir", None)
        if manager is None or buckets_dir is None:
            return JSONResponse({"ok": False, "error": "store_unavailable"}, status_code=503)
        from ombrebrain.storage.operation_receipts import get_om_receipt_store

        store = get_om_receipt_store(buckets_dir)
        # Reject explicit cross-domain target ownership before persisting revocation.
        all_buckets = []
        if scope == "retract_memory_and_use":
            try:
                all_buckets = await manager.list_all(include_archive=True)
            except Exception as exc:
                logger.warning("xi revocation bucket scan failed: %s", type(exc).__name__)
                return JSONResponse({"ok": False, "error": "recovery_unavailable"}, status_code=503)
            for b in all_buckets or []:
                if not isinstance(b, dict):
                    continue
                bid = str(b.get("id") or "")
                meta = b.get("metadata") or {}
                b_dom = str(meta.get("xi_domain_key") or "").strip()
                op_ids = meta.get("xi_operation_ids") or []
                if isinstance(op_ids, str):
                    op_ids = [op_ids]
                op_id_set = {str(meta.get("xi_operation_id") or "")} | {str(x) for x in op_ids if str(x)}
                op_recs = meta.get("xi_operation_records")
                if isinstance(op_recs, dict):
                    op_id_set.update(str(k) for k in op_recs.keys() if str(k))
                if target_id == bid or (target_id and target_id in op_id_set):
                    if b_dom != domain_key:
                        return JSONResponse({"error": "domain_mismatch"}, status_code=403)
        rec = store.record_revocation(
            revocation_id=revocation_id,
            target_id=target_id,
            target_type=target_type,
            domain_key=domain_key,
            revoked_version=revoked_version,
            scope=scope,
        )
        affected_buckets: list[str] = []
        if scope == "retract_memory_and_use":
            try:
                for b in all_buckets or []:
                    if not isinstance(b, dict):
                        continue
                    bid = str(b.get("id") or "")
                    meta = b.get("metadata") or {}
                    b_dom = str(meta.get("xi_domain_key") or "").strip()
                    # Strict cross-domain isolation: revoking in dom_b NEVER touches dom_a's buckets.
                    if b_dom != domain_key:
                        continue
                    refs = meta.get("xi_source_refs") or []
                    if isinstance(refs, str):
                        refs = [x.strip() for x in refs.split(",") if x.strip()]
                    op_ids = meta.get("xi_operation_ids") or []
                    if isinstance(op_ids, str):
                        op_ids = [op_ids]
                    op_id_set = {str(meta.get("xi_operation_id") or "")} | {str(x) for x in op_ids if str(x)}
                    op_recs = meta.get("xi_operation_records")
                    if isinstance(op_recs, dict):
                        op_id_set.update(str(k) for k in op_recs.keys() if str(k))
                    if target_id == bid or target_id in op_id_set or target_id in refs:
                        await manager.update(
                            bid,
                            xi_revoked=True,
                            xi_revocation_version=revoked_version,
                            dont_surface=True,
                        )
                        affected_buckets.append(bid)
            except Exception as exc:
                logger.warning("xi revocation bucket mark failed: %s", type(exc).__name__)
                return JSONResponse({"ok": False, "error": "mark_failed", "revocation": rec}, status_code=503)
        return JSONResponse({
            "ok": True,
            "contract_version": "v1",
            "reliable": True,
            "revocation": rec,
            "affected_buckets": affected_buckets,
        })

    @mcp.custom_route("/api/buckets", methods=["GET"])
    async def api_buckets(request: Request) -> Response:
        """List buckets, optionally ordered by their first-recorded time."""
        from starlette.responses import JSONResponse
        err = sh._require_auth(request)
        if err:
            return err
        sort_mode = str(request.query_params.get("sort", "score") or "score").strip()
        allowed_sort_modes = {"score", "created_desc", "created_asc"}
        if sort_mode not in allowed_sort_modes:
            return JSONResponse(
                {
                    "error": "invalid sort mode",
                    "allowed": sorted(allowed_sort_modes),
                },
                status_code=400,
            )
        try:
            all_buckets = await sh.bucket_mgr.list_all(include_archive=True)
            deletion_statuses = (
                sh.deletion_requests.status_snapshot()
                if sh.deletion_requests is not None else {}
            )
            result = []
            for b in all_buckets:
                meta = b.get("metadata", {})
                if meta.get("deleted_at"):
                    continue
                lock_state = letter_lock_state(b, "human")
                letter_locked = bool(lock_state["locked"])
                created_epoch_ms = _datetime_epoch_ms(meta.get("created"))
                last_active_epoch_ms = _datetime_epoch_ms(meta.get("last_active"))
                result.append({
                    "id": b["id"],
                    "name": (
                        _LOCKED_LETTER_NAME
                        if letter_locked
                        else meta.get("name", b["id"])
                    ),
                    "type": meta.get("type", "dynamic"),
                    "domain": (
                        ["letter"] if letter_locked else meta.get("domain", [])
                    ),
                    "tags": (
                        ["__letter__"] if letter_locked else meta.get("tags", [])
                    ),
                    "valence": meta.get("valence", 0.5),
                    "arousal": meta.get("arousal", 0.3),
                    "model_valence": meta.get("model_valence"),
                    "importance": meta.get("importance", 5),
                    "resolved": meta.get("resolved", False),
                    "pinned": meta.get("pinned", False),
                    "digested": meta.get("digested", False),
                    "imported": parse_bool(meta.get("imported"), default=False)
                    or str(meta.get("source_tool") or "").strip() == "import",
                    "created": meta.get("created", ""),
                    "created_epoch_ms": created_epoch_ms,
                    "last_active": meta.get("last_active", ""),
                    "last_active_epoch_ms": last_active_epoch_ms,
                    "activation_count": meta.get("activation_count", 0),
                    "score": sh.decay_engine.calculate_score(meta),
                    "content_preview": (
                        _LOCKED_LETTER_NOTICE
                        if letter_locked
                        else strip_wikilinks(b.get("content", ""))[:200]
                    ),
                    "letter_locked": letter_locked,
                    "lock_type": lock_state["lock_type"],
                    "unlock_date": lock_state["unlock_date"],
                    # iter 1.8 新增字段（后台老桶读出默认值）
                    "why_remembered": (
                        "" if letter_locked else meta.get("why_remembered", "")
                    ),
                    "dont_surface": bool(meta.get("dont_surface", False)),
                    "first_of_kind": bool(meta.get("first_of_kind", False)),
                    "weight": meta.get("weight"),  # plan 专有，非 plan 为 None
                    "triggered_by": (
                        "" if letter_locked else meta.get("triggered_by", "")
                    ),
                    "erasable_test_data": bool(
                        isinstance(meta.get("provenance"), dict)
                        and meta["provenance"].get("kind") == "test"
                        and meta["provenance"].get("erasable") is True
                    ),
                    "deletion_request": (
                        deletion_statuses.get(str(b["id"]))
                    ),
                })
            if sort_mode == "score":
                # Preserve the long-standing Dashboard default while making
                # equal-score ordering deterministic across os.walk refreshes.
                result.sort(key=lambda item: (-float(item["score"]), str(item["id"])))
            else:
                descending = sort_mode == "created_desc"

                def created_sort_key(item: dict) -> tuple[int, int, str]:
                    timestamp = item["created_epoch_ms"]
                    if timestamp is None:
                        # Legacy/hand-written buckets can lack a valid created
                        # value. Unknown times always stay at the end, not at
                        # an arbitrary extreme of either chronological view.
                        return (1, 0, str(item["id"]))
                    ordered_timestamp = -timestamp if descending else timestamp
                    return (0, ordered_timestamp, str(item["id"]))

                result.sort(key=created_sort_key)
            return JSONResponse(result)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)


    @mcp.custom_route("/api/bucket/{bucket_id}", methods=["GET"])
    async def api_bucket_detail(request: Request) -> Response:
        """Get full raw bucket content plus display-only derived text by ID."""
        from starlette.responses import JSONResponse
        err = sh._require_auth(request)
        if err:
            return err
        bucket_id = request.path_params["bucket_id"]
        bucket = await sh.bucket_mgr.get(bucket_id)
        if not bucket:
            return JSONResponse({"error": "not found"}, status_code=404)
        meta = bucket.get("metadata", {})
        lock_state = letter_lock_state(bucket, "human")
        if lock_state["locked"]:
            safe_letter = safe_letter_metadata(bucket, "human")
            return JSONResponse({
                "id": bucket["id"],
                "metadata": {
                    "name": _LOCKED_LETTER_NAME,
                    "type": meta.get("type", "letter"),
                    "domain": ["letter"],
                    "author": safe_letter["author"],
                    "user_name": safe_letter["user_name"],
                    "writer_name": safe_letter["writer_name"],
                    "letter_date": safe_letter["date"],
                    "created": safe_letter["created"],
                    "lock_type": safe_letter["lock_type"],
                    "unlock_date": safe_letter["unlock_date"],
                    "locked": True,
                },
                "content": "",
                "display_content": _LOCKED_LETTER_NOTICE,
                "score": sh.decay_engine.calculate_score(meta),
                "triggered_feels": [],
                "letter_locked": True,
                "can_pin": False,
            })
        # iter 1.9 D / iter 2.0 §10 U-04: 反向链——只扫 feel_dir，O(feel桶数) 而非全库扫描
        triggered_feels = []
        try:
            triggered_feels = await sh.bucket_mgr.get_triggered_feels(bucket_id)
        except Exception as e:
            logger.warning(f"triggered_feels lookup failed / 反向链查询失败: {e}")
        raw_content = bucket.get("content", "")
        return JSONResponse({
            "id": bucket["id"],
            "metadata": meta,
            # Editing must round-trip the exact stored Markdown.  Keep the
            # bracket-free presentation text separate so a metadata-only edit
            # can never write a stripped [[wikilink]] body back to disk.
            "content": raw_content,
            "display_content": strip_wikilinks(raw_content),
            "score": sh.decay_engine.calculate_score(meta),
            "triggered_feels": triggered_feels,  # iter 1.9 D
            "letter_locked": False,
            "can_pin": not is_letter_bucket(bucket),
            "deletion_request": (
                sh.deletion_requests.status(str(bucket["id"]))
                if sh.deletion_requests is not None else None
            ),
        })


    # ---- Bucket-level mutation endpoints (iter 1.4) ----
    # 桶维度变更端点：钉选/解钉、resolve toggle、归档、删除到档案
    @mcp.custom_route("/api/bucket/{bucket_id}/pin", methods=["POST"])
    async def api_bucket_pin(request: Request) -> Response:
        """Toggle pinned flag (also flips type permanent⇄dynamic when needed)."""
        from starlette.responses import JSONResponse
        err = sh._require_auth(request)
        if err:
            return err
        bucket_id = request.path_params["bucket_id"]
        try:
            # Both pin and unpin share the pinned turn.  Otherwise an unpin can
            # race a new pin and make the latter reject against a stale count;
            # more importantly, two new pins could both pass the same precheck.
            async with AsyncExitStack() as quota_stack:
                await quota_stack.enter_async_context(_quota_turn("pinned"))

                bucket = await sh.bucket_mgr.get(bucket_id)
                if not bucket:
                    return JSONResponse({"error": "not found"}, status_code=404)
                meta = bucket.get("metadata", {})
                if is_letter_bucket(bucket):
                    return JSONResponse(
                        {"error": "letters cannot be pinned from the bucket API"},
                        status_code=403,
                    )
                if _is_terminal_memory_metadata(meta):
                    return JSONResponse(
                        {"error": "archived buckets cannot be pinned or unpinned"},
                        status_code=409,
                    )
                current_pinned = parse_bool(meta.get("pinned"), default=False)
                new_pinned = not current_pinned
                protected = parse_bool(meta.get("protected"), default=False)
                if protected and new_pinned:
                    return JSONResponse(
                        {
                            "error": "protected 与 pinned 互斥；请先解除保护",
                            "conflict": "pinned_protected_mutually_exclusive",
                        },
                        status_code=409,
                    )
                update_kwargs: dict[str, object] = {"pinned": new_pinned}
                try:
                    current_importance = int(meta.get("importance") or 0)
                except (TypeError, ValueError):
                    current_importance = 0
                unpin_importance = current_importance
                if current_pinned and not protected:
                    try:
                        body = await sh._read_json_object(request)
                        raw_importance = body.get("importance")
                        if isinstance(raw_importance, bool):
                            raise ValueError("boolean is not an importance")
                        unpin_importance = int(raw_importance)
                        if (
                            isinstance(raw_importance, float)
                            and not raw_importance.is_integer()
                        ):
                            raise ValueError("fractional importance")
                    except Exception:
                        return JSONResponse(
                            {
                                "error": "unpin requires importance=1..10 in the same request",
                                "field": "importance",
                            },
                            status_code=400,
                        )
                    if not 1 <= unpin_importance <= 10:
                        return JSONResponse(
                            {
                                "error": "unpin requires importance=1..10 in the same request",
                                "field": "importance",
                            },
                            status_code=400,
                        )
                    update_kwargs["importance"] = unpin_importance
                current_type = str(
                    meta.get("type") or "dynamic"
                ).strip().lower()

                locked_bucket = await sh.bucket_mgr.get(bucket_id)
                if not locked_bucket:
                    return JSONResponse({"error": "not found"}, status_code=404)
                locked_meta = locked_bucket.get("metadata", {})
                if not isinstance(locked_meta, dict):
                    locked_meta = {}
                if is_letter_bucket(locked_bucket):
                    return JSONResponse(
                        {"error": "letter state changed concurrently"},
                        status_code=409,
                    )
                if _is_terminal_memory_metadata(locked_meta):
                    return JSONResponse(
                        {"error": "bucket was archived concurrently"},
                        status_code=409,
                    )
                initial_quota_state = (
                    current_pinned,
                    protected,
                    current_importance,
                    current_type,
                    parse_bool(meta.get("dont_surface"), default=False),
                )
                try:
                    locked_importance = int(
                        locked_meta.get("importance") or 0
                    )
                except (TypeError, ValueError):
                    locked_importance = 0
                locked_quota_state = (
                    parse_bool(locked_meta.get("pinned"), default=False),
                    parse_bool(locked_meta.get("protected"), default=False),
                    locked_importance,
                    str(locked_meta.get("type") or "dynamic").strip().lower(),
                    parse_bool(
                        locked_meta.get("dont_surface"), default=False
                    ),
                )
                if locked_quota_state != initial_quota_state:
                    return JSONResponse(
                        {
                            "error": "bucket changed concurrently; reload and retry",
                            "conflict": "concurrent_change",
                        },
                        status_code=409,
                    )

                if new_pinned:
                    quota_err = await _check_pinned_quota()
                    if quota_err:
                        return JSONResponse({"error": quota_err}, status_code=400)

                ok = await sh.bucket_mgr.update(
                    bucket_id,
                    event_actor="human",
                    **update_kwargs,
                )
                if not ok:
                    latest = await sh.bucket_mgr.get(bucket_id)
                    if _is_terminal_memory_metadata(
                        (latest or {}).get("metadata", {})
                    ):
                        return JSONResponse(
                            {"error": "bucket was archived concurrently"},
                            status_code=409,
                        )
                    return JSONResponse({"error": "update failed"}, status_code=500)

                persisted = await sh.bucket_mgr.get(bucket_id)
                actual_pinned = parse_bool(
                    (persisted or {}).get("metadata", {}).get("pinned"),
                    default=False,
                )
                if not persisted or actual_pinned != new_pinned:
                    return JSONResponse(
                        {
                            "error": "pin state was not persisted",
                            "pinned": actual_pinned,
                        },
                        status_code=409,
                    )
                persisted_meta = persisted.get("metadata", {})
                return JSONResponse({
                    "ok": True,
                    "pinned": actual_pinned,
                    "importance": persisted_meta.get("importance"),
                    "type": persisted_meta.get("type"),
                })
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)


    @mcp.custom_route("/api/bucket/{bucket_id}/resolve", methods=["POST"])
    async def api_bucket_resolve(request: Request) -> Response:
        """Toggle resolved flag."""
        from starlette.responses import JSONResponse
        err = sh._require_auth(request)
        if err:
            return err
        bucket_id = request.path_params["bucket_id"]
        bucket = await sh.bucket_mgr.get(bucket_id)
        if not bucket:
            return JSONResponse({"error": "not found"}, status_code=404)
        new_resolved = not bool(bucket["metadata"].get("resolved", False))
        try:
            await sh.bucket_mgr.update(bucket_id, resolved=new_resolved)
            return JSONResponse({
                "ok": True,
                "resolved": new_resolved,
                "message": resolved_hint(new_resolved),
            })
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)


    @mcp.custom_route("/api/bucket/{bucket_id}/archive", methods=["POST"])
    async def api_bucket_archive(request: Request) -> Response:
        """Submit the single human archive request for a formal bucket.

        Human-facing archive intentionally uses the delete-to-archive terminal
        action: after AI approval the Markdown is retained in ``archive/`` and
        receives ``deleted_at``. The lower-level ``bucket_mgr.archive()`` path
        remains available to AI/system lifecycle code and keeps its distinct
        non-tombstone semantics.
        """
        from starlette.responses import JSONResponse
        err = sh._require_auth(request)
        if err:
            return err
        bucket_id = request.path_params["bucket_id"]
        try:
            try:
                body = await sh._read_json_object(request)
            except Exception:
                body = {}
            result = await sh.deletion_requests.submit(
                bucket_id, body.get("reason", ""), action="delete"
            )
            if result.get("ok"):
                return JSONResponse(result)
            status = 404 if result.get("code") == "not_found" else 409 if result.get("code") in {"pending_exists", "daily_limit", "lifetime_limit"} else 400
            return JSONResponse(result, status_code=status)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)


    # ---- iter 1.8: 主动遗忘开关 / voluntary forget toggle ---------
    # Toggle the dont_surface flag. Bucket itself stays on disk, only its
    # active push to breath() is suppressed. Search still finds it.
    # 切换 dont_surface 字段。桶仍在磁盘上，只是不再主动浮现到 breath。
    # 搜索（breath(query=...)）仍能找到它。
    @mcp.custom_route("/api/bucket/{bucket_id}/forget", methods=["POST"])
    async def api_bucket_forget(request: Request) -> Response:
        """Toggle dont_surface flag (iter 1.8 voluntary forget)."""
        from starlette.responses import JSONResponse
        err = sh._require_auth(request)
        if err:
            return err
        bucket_id = request.path_params["bucket_id"]
        try:
            bucket = await sh.bucket_mgr.get(bucket_id)
            if not bucket:
                return JSONResponse({"error": "not found"}, status_code=404)
            metadata = bucket.get("metadata", {})
            if not isinstance(metadata, dict):
                metadata = {}
            current = parse_bool(
                metadata.get("dont_surface"), default=False
            )
            new_val = not current
            ok = await sh.bucket_mgr.update(bucket_id, dont_surface=new_val)
            if not ok:
                return JSONResponse({"error": "update failed"}, status_code=500)
            return JSONResponse({"ok": True, "dont_surface": new_val})
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)


    # ---- iter 1.9 C: 批量主动遗忘 / batch voluntary forget ---------
    # Body: {ids: [...], dont_surface: true|false}
    # 不像单条端点那样 toggle —— 批量必须显式说成 true 还是 false，避免误反转。
    @mcp.custom_route("/api/buckets/forget", methods=["POST"])
    async def api_buckets_forget_batch(request: Request) -> Response:
        """Batch toggle dont_surface for many buckets (iter 1.9 §C)."""
        from starlette.responses import JSONResponse
        err = sh._require_auth(request)
        if err:
            return err
        try:
            body = await sh._read_json_object(request)
        except Exception:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)
        ids = body.get("ids") or []
        if not isinstance(ids, list) or not ids:
            return JSONResponse({"error": "ids must be a non-empty list"}, status_code=400)
        if len(ids) > 500:
            return JSONResponse({"error": "ids exceeds the 500-item batch limit"}, status_code=400)
        if any(not isinstance(bid, str) or not bid or len(bid) > 128 for bid in ids):
            return JSONResponse({"error": "each id must be a non-empty string up to 128 characters"}, status_code=400)
        if "dont_surface" not in body:
            return JSONResponse({"error": "dont_surface (bool) required"}, status_code=400)
        try:
            target = parse_bool(body["dont_surface"])
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        ok_ids, missing_ids, errors = [], [], []
        for bid in dict.fromkeys(ids):
            try:
                b = await sh.bucket_mgr.get(bid)
                if not b:
                    missing_ids.append(bid)
                    continue
                ok = await sh.bucket_mgr.update(bid, dont_surface=target)
                if ok:
                    ok_ids.append(bid)
                else:
                    errors.append({"id": bid, "error": "update failed"})
            except Exception as e:
                errors.append({"id": bid, "error": str(e)})
                logger.warning(f"batch forget failed for {bid}: {e}")
        payload = {
            "ok": not errors,
            "dont_surface": target,
            "updated": ok_ids,
            "missing": missing_ids,
            "errors": errors,
        }
        return JSONResponse(payload)

    @mcp.custom_route("/api/buckets/batch", methods=["POST"])
    async def api_buckets_batch(request: Request) -> Response:
        """Batch ordinary memory actions; never physically deletes files."""
        from starlette.responses import JSONResponse
        err = sh._require_auth(request)
        if err:
            return err
        try:
            body = await sh._read_json_object(request)
        except Exception:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)
        ids = body.get("ids") or []
        action = str(body.get("action") or "")
        if not isinstance(ids, list) or not ids or len(ids) > 500:
            return JSONResponse({"error": "ids must contain 1-500 items"}, status_code=400)
        if any(not isinstance(item, str) or not item or len(item) > 128 for item in ids):
            return JSONResponse({"error": "invalid bucket id"}, status_code=400)
        if action not in {"forget", "resolve", "archive"}:
            return JSONResponse({"error": "unsupported batch action"}, status_code=400)
        if action == "archive":
            result = await sh.deletion_requests.submit_batch(
                list(dict.fromkeys(ids)), body.get("reason", ""), action="delete"
            )
            status = 400 if result.get("code") == "reason_required" else 200
            return JSONResponse({"action": action, **result}, status_code=status)
        updated, missing, errors = [], [], []
        for bucket_id in dict.fromkeys(ids):
            try:
                bucket = await sh.bucket_mgr.get(bucket_id)
                if not bucket:
                    missing.append(bucket_id)
                    continue
                if action == "forget":
                    ok = await sh.bucket_mgr.update(bucket_id, dont_surface=True)
                elif action == "resolve":
                    ok = await sh.bucket_mgr.update(bucket_id, resolved=True)
                if ok:
                    updated.append(bucket_id)
                else:
                    errors.append({"id": bucket_id, "error": f"{action} failed"})
            except Exception as exc:
                errors.append({"id": bucket_id, "error": str(exc)})
        return JSONResponse({"ok": not errors, "action": action,
                             "updated": updated, "missing": missing, "errors": errors})

    @mcp.custom_route("/api/developer/buckets/hard-delete", methods=["POST"])
    async def api_developer_hard_delete(request: Request) -> Response:
        """Erase explicitly erasable test buckets after a developer confirmation phrase."""
        from starlette.responses import JSONResponse
        err = sh._require_auth(request)
        if err:
            return err
        try:
            body = await sh._read_json_object(request)
        except Exception:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)
        ids = body.get("ids") or []
        if body.get("confirm") != "DELETE TEST DATA":
            return JSONResponse({"error": "confirmation phrase required"}, status_code=400)
        if not isinstance(ids, list) or not ids or len(ids) > 100:
            return JSONResponse({"error": "ids must contain 1-100 items"}, status_code=400)
        deleted, refused, errors = [], [], []
        for bucket_id in dict.fromkeys(ids):
            if not isinstance(bucket_id, str) or not bucket_id or len(bucket_id) > 128:
                errors.append({"id": str(bucket_id), "error": "invalid bucket id"})
                continue
            result = await sh.bucket_mgr.hard_delete_test_bucket(
                bucket_id, reason=str(body.get("reason") or "developer cleanup")
            )
            if result.get("ok"):
                deleted.append(bucket_id)
            elif result.get("error") == "not_erasable_test_data":
                refused.append(bucket_id)
            else:
                errors.append({"id": bucket_id, "error": result.get("error")})
        status = 200 if deleted and not errors else (403 if refused and not deleted else 400)
        return JSONResponse({"ok": bool(deleted) and not errors, "deleted": deleted,
                             "refused": refused, "errors": errors}, status_code=status)


    # ---- iter 1.9 B: dashboard 调 sampling 配置 / sampling control ----
    # GET 返回当前 surfacing.sampling；POST 接收新值并热更新内存里的 config。
    # 这里只改运行时 config，不写回 yaml—— yaml 持久化交给 1.6 已有的设置面板机制（如开发者愿意手 sync）。
    @mcp.custom_route("/api/settings/sampling", methods=["GET", "POST"])
    async def api_settings_sampling(request: Request) -> Response:
        """Get / hot-update breath weighted sampling settings (iter 1.9 §B)."""
        from starlette.responses import JSONResponse
        err = sh._require_auth(request)
        if err:
            return err
        surfacing = sh.config.get("surfacing")
        if not isinstance(surfacing, dict):
            surfacing = {}
        sampling = surfacing.get("sampling")
        if not isinstance(sampling, dict):
            sampling = {}
        if request.method == "GET":
            return JSONResponse({
                "enabled": parse_bool(sampling.get("enabled", False), default=False),
                "top_k": int(sampling.get("top_k") or 5),
                "sample_k": int(sampling.get("sample_k") or 2),
                "temperature": float(sampling.get("temperature") or 0.7),
            })
        try:
            body = await sh._read_json_object(request)
        except Exception:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)
        # JSON 读取已经结束，以下原生锁临界区内没有 await。锁覆盖候选快照、
        # 落盘和运行态发布，防止并发更新丢字段或出现磁盘/运行态逆序。
        with sampling_commit_lock:
            live_surfacing = sh.config.get("surfacing")
            if not isinstance(live_surfacing, dict):
                live_surfacing = {}
            live_sampling = live_surfacing.get("sampling")
            if not isinstance(live_sampling, dict):
                live_sampling = {}

            # 先在独立候选副本上完成全部校验。若逐字段发布，后续字段无效或
            # config.yaml 写入失败时，运行态会残留一半新、一半旧的配置。
            candidate = dict(live_sampling)
            try:
                if "enabled" in body:
                    candidate["enabled"] = parse_bool(body["enabled"])
                if "top_k" in body:
                    if isinstance(body["top_k"], bool):
                        raise ValueError("top_k must be an integer")
                    tk = int(body["top_k"])
                    if isinstance(body["top_k"], float) and body["top_k"] != tk:
                        raise ValueError("top_k must be an integer")
                    if not (1 <= tk <= 50):
                        return JSONResponse(
                            {"error": "top_k must be in [1,50]"}, status_code=400
                        )
                    candidate["top_k"] = tk
                if "sample_k" in body:
                    if isinstance(body["sample_k"], bool):
                        raise ValueError("sample_k must be an integer")
                    sk = int(body["sample_k"])
                    if (
                        isinstance(body["sample_k"], float)
                        and body["sample_k"] != sk
                    ):
                        raise ValueError("sample_k must be an integer")
                    if not (1 <= sk <= 20):
                        return JSONResponse(
                            {"error": "sample_k must be in [1,20]"},
                            status_code=400,
                        )
                    candidate["sample_k"] = sk
                if "temperature" in body:
                    if isinstance(body["temperature"], bool):
                        raise ValueError("temperature must be a number")
                    temperature = float(body["temperature"])
                    if not math.isfinite(temperature) or not (
                        0.1 <= temperature <= 5.0
                    ):
                        return JSONResponse(
                            {"error": "temperature must be in [0.1,5.0]"},
                            status_code=400,
                        )
                    candidate["temperature"] = temperature
            except (OverflowError, ValueError, TypeError) as e:
                return JSONResponse(
                    {"error": f"invalid field type: {e}"}, status_code=400
                )

            # 写回 config.yaml，保证重启后设置不丢失。
            def _mutate_sampling(save_config: dict) -> None:
                sf = save_config.setdefault("surfacing", {})
                if not isinstance(sf, dict):
                    sf = {}
                    save_config["surfacing"] = sf
                samp = sf.setdefault("sampling", {})
                if not isinstance(samp, dict):
                    samp = {}
                    sf["sampling"] = samp
                samp.update({
                    "enabled": candidate.get("enabled", False),
                    "top_k": candidate.get("top_k", 5),
                    "sample_k": candidate.get("sample_k", 2),
                    "temperature": candidate.get("temperature", 0.7),
                })

            try:
                atomic_update_config_yaml(_mutate_sampling)
            except Exception as e:
                # 磁盘未落地就如实报错，不能让用户看到“已保存”。
                return JSONResponse(
                    {"error": f"采样设置写入磁盘失败，未保存：{e}"},
                    status_code=500,
                )

            # 以磁盘写入成功为提交点；尽量保留原嵌套字典对象，因为浮现逻辑
            # 可能持有这个对象的引用。
            published_surfacing = sh.config.get("surfacing")
            if not isinstance(published_surfacing, dict):
                published_surfacing = {}
                sh.config["surfacing"] = published_surfacing
            published_sampling = published_surfacing.get("sampling")
            if not isinstance(published_sampling, dict):
                published_sampling = {}
                published_surfacing["sampling"] = published_sampling
            published_sampling.clear()
            published_sampling.update(candidate)

            return JSONResponse({"ok": True, **published_sampling})


    # ---- iter 2.0: /api/settings/human — 读写通知称呼（human 宏）----
    # GET 返回当前 human 配置；POST 更新内存并写回 config.yaml。
    @mcp.custom_route("/api/settings/human", methods=["GET", "POST"])
    async def api_settings_human(request: Request) -> Response:
        """Get / update the 'human' display name used in deletion notices."""
        from starlette.responses import JSONResponse
        err = sh._require_auth(request)
        if err:
            return err
        if request.method == "GET":
            return JSONResponse({"human": sh.config.get("human", "人类")})
        try:
            body = await sh._read_json_object(request)
        except Exception:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)
        human_raw = body.get("human", "")
        if not isinstance(human_raw, str):
            return JSONResponse({"error": "human name must be a string"}, status_code=400)
        human = human_raw.strip()
        if not human:
            human = "人类"
        if len(human) > 20:
            return JSONResponse({"error": "human name must be ≤ 20 characters"}, status_code=400)
        if any(unicodedata.category(char).startswith("C") for char in human):
            return JSONResponse(
                {"error": "human name must not contain control characters"},
                status_code=400,
            )
        # Config read/write, live runtime update and the full-vault replacement
        # are one outer transaction.  Without it, concurrent A->B and B->C
        # requests can interleave their per-bucket writes and leave mixed names.
        async with sh.bucket_mgr.human_name_change_turn():
            # 旧称呼（默认「用户」，与 dehydrator / import 的兜底同源）—— 用于把老桶里的旧词换成新名。
            old_human = (sh.config.get("human") or "用户").strip() or "用户"
            try:
                atomic_update_config_yaml(
                    lambda save_config: save_config.__setitem__("human", human)
                )
            except Exception as e:
                # Do not mutate live state unless persistence succeeded.
                return JSONResponse(
                    {"error": f"称呼写入磁盘失败，未保存：{e}"},
                    status_code=500,
                )

            sh.config["human"] = human
            # 同步活的 dehydrator.human：否则改名后、重启前，新记忆仍按旧称呼脱水。
            if getattr(sh, "dehydrator", None) is not None and hasattr(
                sh.dehydrator, "human"
            ):
                sh.dehydrator.human = human

            # 改名时把老桶里残留的旧称呼一起换成新名（name/content/why_remembered/user_name）。
            renamed = {"buckets_changed": 0, "replacements": 0}
            if old_human and old_human != human:
                try:
                    renamed = await rename_human_in_buckets(old_human, human)
                except Exception as _re:
                    logger.warning(f"human rename batch failed: {_re}")
        return JSONResponse({"ok": True, "human": human, "renamed": renamed})

    # ---- 手动「同步旧记忆」：把指定旧称呼（默认「用户」）批量换成当前称呼 ----
    # 用于：已经改过昵称、但改名前就存在的老桶仍写着旧词，breath 里新旧名并存。
    @mcp.custom_route("/api/settings/human/sync-existing", methods=["POST"])
    async def api_settings_human_sync(request: Request) -> Response:
        from starlette.responses import JSONResponse
        err = sh._require_auth(request)
        if err:
            return err
        try:
            body = await sh._read_json_object(request)
        except Exception:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)
        from_raw = body.get("from") or "用户"
        if not isinstance(from_raw, str):
            return JSONResponse({"error": "from must be a string"}, status_code=400)
        from_term = from_raw.strip()
        if len(from_term) > 100:
            return JSONResponse({"error": "from must be at most 100 characters"}, status_code=400)
        if not from_term:
            return JSONResponse({"error": "缺少要替换的旧称呼"}, status_code=400)
        async with sh.bucket_mgr.human_name_change_turn():
            # Re-read inside the same reservation used by name-change requests.
            cur = (sh.config.get("human") or "人类").strip() or "人类"
            if from_term == cur:
                return JSONResponse({
                    "ok": True, "from": from_term, "to": cur,
                    "renamed": {"buckets_changed": 0, "replacements": 0},
                    "note": "要替换的词与当前称呼相同，无需处理",
                })
            try:
                stats = await rename_human_in_buckets(from_term, cur)
            except Exception as e:
                return JSONResponse({"error": str(e)}, status_code=500)
        return JSONResponse({"ok": True, "from": from_term, "to": cur, "renamed": stats})


    # ---- iter 2.0: anchor 端点 / coordinate-system buckets ----
    # anchor = 「定义我们是谁」的 24 槽。不进默认 breath，硬上限。
    @mcp.custom_route("/api/anchors", methods=["GET"])
    async def api_anchors_list(request: Request) -> Response:
        """Return all anchor buckets (sorted by created asc)."""
        from starlette.responses import JSONResponse
        err = sh._require_auth(request)
        if err:
            return err
        try:
            anchors = await sh.bucket_mgr.list_anchors()
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)
        items = []
        for b in anchors:
            m = b.get("metadata", {})
            lock_state = letter_lock_state(b, "human")
            letter_locked = bool(lock_state["locked"])
            items.append({
                "id": b["id"],
                "name": (
                    _LOCKED_LETTER_NAME
                    if letter_locked
                    else m.get("name") or b["id"]
                ),
                "created": m.get("created", ""),
                "domain": (
                    ["letter"] if letter_locked else m.get("domain", [])
                ),
                "tags": (
                    ["__letter__"] if letter_locked else m.get("tags", [])
                ),
                "type": m.get("type", "dynamic"),
                "pinned": bool(m.get("pinned", False)),
                "preview": (
                    _LOCKED_LETTER_NOTICE
                    if letter_locked
                    else (b.get("content", "") or "")[:80]
                ),
                "letter_locked": letter_locked,
            })
        return JSONResponse({
            "ok": True,
            "count": len(items),
            "limit": sh.bucket_mgr.ANCHOR_LIMIT,
            "anchors": items,
        })


    @mcp.custom_route("/api/bucket/{bucket_id}/anchor", methods=["POST"])
    async def api_bucket_anchor(request: Request) -> Response:
        """Toggle anchor flag on a bucket. 409 if cap reached when setting True."""
        from starlette.responses import JSONResponse
        err = sh._require_auth(request)
        if err:
            return err
        bucket_id = request.path_params["bucket_id"]
        bucket = await sh.bucket_mgr.get(bucket_id)
        if not bucket:
            return JSONResponse({"error": "not found"}, status_code=404)
        # Allow explicit value via JSON body; default = toggle
        target = None
        try:
            body = await request.json()
            if not isinstance(body, dict):
                return JSONResponse({"error": "JSON body must be an object"}, status_code=400)
            if "value" in body:
                target = parse_bool(body["value"])
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        except Exception:
            pass  # no body → toggle
        if target is None:
            target = not bool(bucket["metadata"].get("anchor", False))
        result = await sh.bucket_mgr.set_anchor(bucket_id, target)
        if not result["ok"]:
            # Cap-reached errors → 409 Conflict; everything else → 500
            status = 409 if "上限" in result.get("error", "") or "limit" in result.get("error", "") else 500
            return JSONResponse(result, status_code=status)
        return JSONResponse(result)


    @mcp.custom_route("/api/bucket/{bucket_id}", methods=["DELETE"])
    async def api_bucket_delete(request: Request) -> Response:
        """Submit a human deletion request for a formal bucket."""
        from starlette.responses import JSONResponse
        err = sh._require_auth(request)
        if err:
            return err
        if request.query_params.get("confirm", "").lower() not in ("true", "1", "yes"):
            return JSONResponse({"error": "confirm=true required for delete-to-archive"}, status_code=400)
        bucket_id = request.path_params["bucket_id"]
        try:
            try:
                body = await sh._read_json_object(request)
            except Exception:
                body = {}
            result = await sh.deletion_requests.submit(bucket_id, body.get("reason", ""))
            if result.get("ok"):
                return JSONResponse(result)
            status = 404 if result.get("code") == "not_found" else 409 if result.get("code") in {"pending_exists", "daily_limit", "lifetime_limit"} else 400
            return JSONResponse(result, status_code=status)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @mcp.custom_route("/api/bucket/{bucket_id}/deletion-request/withdraw", methods=["POST"])
    async def api_bucket_delete_withdraw(request: Request) -> Response:
        from starlette.responses import JSONResponse
        err = sh._require_auth(request)
        if err:
            return err
        result = await sh.deletion_requests.withdraw(request.path_params["bucket_id"])
        return JSONResponse(result, status_code=200 if result.get("ok") else 409)


    @mcp.custom_route("/api/buckets/purge", methods=["POST"])
    async def api_buckets_purge(request: Request) -> Response:
        """Retired hard-purge endpoint: memory may be archived, never physically erased."""
        from starlette.responses import JSONResponse
        err = sh._require_auth(request)
        if err:
            return err
        return JSONResponse({
            "error": "physical_deletion_forbidden",
            "message": (
                "Ombre Brain 不提供物理删除记忆桶的能力。请使用归档或主动遗忘；"
                "Markdown 文件会继续保留。"
            ),
            "philosophy": "记忆会被遗忘，但绝不能被抹去。",
        }, status_code=410)


    # ---- letter REST endpoints (iter 1.4) ------------------------
    # =============================================================
    # /api/letters、/api/letter、/letters、/api/letter/{id} —— 已拆分到 web/letters.py
    # =============================================================


    @mcp.custom_route("/api/self", methods=["GET"])
    async def api_self(request: Request) -> Response:
        """Return all self-type (I tool) entries, newest first."""
        from starlette.responses import JSONResponse
        err = sh._require_auth(request)
        if err:
            return err
        try:
            all_b = await sh.bucket_mgr.list_all(include_archive=False)
            self_buckets = [
                b for b in all_b
                if not is_letter_bucket(b)
                and (
                    b["metadata"].get("type") == "i"
                    or "__i__" in (b["metadata"].get("tags") or [])
                )
            ]
            self_buckets.sort(key=lambda b: b["metadata"].get("created", ""), reverse=True)
            # 被取代的和正在被质疑的必须标出来，否则人在 Dashboard 上看到的是
            # 一堆并列的「我认为」，中间夹着几条模型早就不这么想了的——
            # 而人恰恰是最该看到「这条被替换了」的那个。
            buckets_by_id = {b["id"]: b for b in all_b}
            result = []
            for b in self_buckets:
                meta = b["metadata"]
                tags = meta.get("tags") or []
                aspect = next((t.replace("aspect:", "") for t in tags if t.startswith("aspect:")), "")
                result.append({
                    "id": b["id"],
                    "content": b.get("content", ""),
                    "aspect": aspect,
                    "created": meta.get("created", ""),
                    "superseded_by": superseded_by(b),
                    "disputed_by": disputing_candidates(b, buckets_by_id),
                    "sedimented": bool(meta.get("i_from_candidate")),
                })
            return JSONResponse(result)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)


    # =============================================================
    # /api/search、/api/duplicates、/api/network、/api/breath、/api/breath-debug
    # —— 已拆分到 web/search.py
    # =============================================================
