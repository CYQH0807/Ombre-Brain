"""
========================================
tools/hold/__init__.py — hold 工具入口
========================================

hold 是「我把这件事/这个感受存进我的记忆」。这个文件按入参把请求
路由到三种分支：feel（写第一人称感受）、pinned（钉为永久核心准则）、
core（普通存入 + 自动合并）。

关键行为：
- null-safe 兜底；先做 content / 字节上限校验，再分支
- feel=True / pinned=True 是互斥分支，否则走 core
- core 写完后 fire-and-forget 触发 plan 完成建议 + 疑似重复扫描

不做什么（边界）：
- 不在这里做 LLM 打标，分支模块负责
- 不返回结构化数据，统一返回供模型阅读的中文短句

对外暴露：dispatch(content, tags, importance, pinned, feel, source_bucket,
                   valence, arousal, why_remembered, meaning, media, domain) → str
========================================
"""

import asyncio
import hashlib
import json
import re
from typing import Optional

from errors import ToolInputError, safe_error_detail
from ombrebrain.storage.media_store import MediaPersistenceError
from ombrebrain.storage.quote_store import normalize_quotes
from ombrebrain.storage.source_store import normalize_source_ranges
from utils import normalize_memory_title, parse_bool
from ombrebrain.storage.situation import normalize_kind, normalize_links, situation_for_write

from .. import _runtime as rt
from .._common import (
    _push_warning_safe,
    check_content_size,
    check_metadata_size,
    enforce_pinned_quota,
)
from .feel import store_feel
from .pinned import store_pinned
from .core import store_core


def _normalize_explicit_domain(value: str | list[str] | None) -> list[str] | None:
    if isinstance(value, list):
        parts = [str(item).strip() for item in value if item is not None]
    else:
        parts = [item.strip() for item in str(value or "").split(",")]
    normalized = list(dict.fromkeys(item for item in parts if item))
    return normalized or None


def _prepare_quotes(value: object) -> list[dict] | None:
    """校验本次要原样记住的那几句话。

    超限直接拒绝，不静默截断——截断过的引语已经不是原话了，
    而"原样"正是这个功能存在的全部理由。

    拒绝一律走 ToolInputError：错误信息是给调用方（也就是我自己）看的，
    要说清楚为什么被拒，而且不能被当成一次成功返回。
    """
    if value in (None, "", []):
        return None
    try:
        quotes = normalize_quotes(value)
    except ValueError as exc:
        raise ToolInputError(f"引语无效，未创建任何桶：{safe_error_detail(exc)}") from exc
    return quotes or None


def _prepare_source_refs(
    source_content: object,
    source_ranges: object,
) -> list[dict] | None:
    """把 hold 可选原文挂到与 grow 共用的不可变 SourceStore。

    hold 是单桶写入：调用方提供原文但省略 ranges 时，整份原文默认就是
    该桶的 event 证据。显式 ranges 仍使用与 grow 一致的 1-based 闭区间。
    """
    source_text = "" if source_content is None else str(source_content)
    has_ranges = source_ranges not in (None, "", [])
    if not source_text.strip():
        if has_ranges:
            raise ToolInputError("source_ranges 需要同时提供 source_content，未创建任何桶。")
        return None

    try:
        ranges = normalize_source_ranges(source_ranges)
    except ValueError as exc:
        raise ToolInputError(f"原文范围无效，未创建任何桶：{safe_error_detail(exc)}") from exc

    line_count = len(source_text.splitlines()) or 1
    if not ranges:
        ranges = [[1, line_count]]
    elif any(end > line_count for _start, end in ranges):
        raise ToolInputError(f"source_ranges 超出原文总行数 {line_count}，未创建任何桶。")

    store = getattr(rt, "source_store", None)
    if store is None:
        raise ToolInputError("原文证据存储不可用，未创建任何桶。")
    try:
        ref = store.put(source_text)
    except (OSError, UnicodeError, ValueError) as exc:
        raise ToolInputError(f"原文证据保存失败，未创建任何桶：{safe_error_detail(exc)}") from exc
    return [{"ref": ref, "ranges": ranges}]


async def dispatch(
    content: str,
    title: Optional[str] = "",
    tags: Optional[str] = "",
    importance: Optional[int] = 5,
    pinned: Optional[bool] = False,
    feel: Optional[bool] = False,
    source_bucket: Optional[str] = "",
    valence: Optional[float] = -1,
    arousal: Optional[float] = -1,
    why_remembered: Optional[str] = "",
    meaning: Optional[str] = "",
    media: Optional[list | str] = None,
    test_data: Optional[bool] = False,
    domain: Optional[str | list[str]] = "",
    source_content: Optional[str] = "",
    source_ranges: Optional[list] = None,
    quotes: Optional[list] = None,
    context: Optional[dict] = None,
    kind: Optional[str] = "",
    links: Optional[dict] = None,
    operation_id: Optional[str] = "",
    domain_key: Optional[str | list] = "",
    xi_source_refs: Optional[list] = None,
    origin: Optional[str] = "",
    non_reality: Optional[bool] = False,
    dont_surface: Optional[bool] = False,
) -> str:
    content = "" if content is None else str(content)
    try:
        title = normalize_memory_title(title)
    except ValueError as exc:
        raise ToolInputError(str(exc)) from exc
    if tags is None:
        tags = ""
    if importance is None:
        importance = 5
    if pinned is None:
        pinned = False
    if feel is None:
        feel = False
    if source_bucket is None:
        source_bucket = ""
    if valence is None:
        valence = -1
    if arousal is None:
        arousal = -1
    if why_remembered is None:
        why_remembered = ""
    why_remembered = str(why_remembered).strip()[:500]
    if meaning is None:
        meaning = ""
    meaning = str(meaning).strip()
    explicit_domain = _normalize_explicit_domain(domain)
    test_data = parse_bool(test_data, default=False)
    if test_data and (pinned or feel):
        raise ToolInputError("测试数据不能创建为 pinned 或 feel；请使用普通测试桶。")
    if feel and explicit_domain:
        raise ToolInputError("feel 的 domain 固定为 feel，不能显式覆盖。")
    raw_importance = importance
    importance_unparsable = False
    try:
        importance = int(importance)
    except (TypeError, ValueError, OverflowError):
        importance = 5
        importance_unparsable = True
    try:
        valence = float(valence)
    except (TypeError, ValueError, OverflowError):
        valence = -1
    try:
        arousal = float(arousal)
    except (TypeError, ValueError, OverflowError):
        arousal = -1

    metadata_err = check_metadata_size(
        tags=tags,
        title=title,
        source_bucket=source_bucket,
        why_remembered=why_remembered,
        meaning=meaning,
        domain=domain,
    )
    if metadata_err:
        raise ToolInputError(metadata_err)
    if rt.mark_op:
        rt.mark_op("hold")
    rt.record_v3_tool_event("hold", {
        "content_length": len(content or ""),
        "tags": tags,
        "importance": importance,
        "pinned": pinned,
        "feel": feel,
        "source_bucket": source_bucket,
        "valence": valence,
        "arousal": arousal,
        "why_remembered_length": len(why_remembered or ""),
        "source_content_length": len(str(source_content or "")),
        "source_ranges_count": len(source_ranges or []) if isinstance(source_ranges, list) else 0,
        "quotes_count": len(quotes or []) if isinstance(quotes, list) else 0,
    })
    await rt.decay_engine.ensure_started()

    if not content or not content.strip():
        raise ToolInputError("内容为空，无法存储。")

    err = check_content_size(content)
    if err:
        raise ToolInputError(err)

    # 这里先 clamp 到 [1,10]，bucket_manager 收到的已是合法值，它那边的 OB-W001
    # 不会再触发；越界提示因此由本入口在下面补发，落盘值仍是 clamp 后的值。
    importance_out_of_range = not 1 <= importance <= 10
    importance = max(1, min(10, importance))

    # pinned 配额检查（OB-W004 软警告 / OB-I002 自动退出）
    if pinned and not feel:
        pinned = await enforce_pinned_quota(True)

    # feel 固定 importance=5、pinned 固定 10，传入值本来就不用，不提示。
    if not feel and not pinned:
        if importance_unparsable:
            _push_warning_safe(
                "OB-W001", f"importance={raw_importance!r} 无法解析，回退为 5（hold）"
            )
        elif importance_out_of_range:
            _push_warning_safe(
                "OB-W001",
                f"importance={raw_importance!r} 超出 [1,10]，已修正为 {importance}（hold）",
            )

    # 普通桶的 importance 配额在 merge_or_create 的最终 merge/create
    # 事务内检查；这里预检查会在“合并到已占位桶”时产生假降级提示。

    # valence/arousal 越界回退到自动打标（OB-W002 由 bucket_manager 在 clamp 时 push；
    # 这里的 -1 咨兵语义是"她/他未传"，越界则忽略，让 LLM analyze 决定）
    if valence != -1 and not (0 <= valence <= 1):
        try:
            try:
                from errors import push_warning  # type: ignore
            except ImportError:
                from ..errors import push_warning  # type: ignore
            push_warning("OB-W002", f"hold 入参 valence={valence} 越界，已忽略，回退到自动打标")
        except Exception:
            pass
        valence = -1
    if arousal != -1 and not (0 <= arousal <= 1):
        try:
            try:
                from errors import push_warning  # type: ignore
            except ImportError:
                from ..errors import push_warning  # type: ignore
            push_warning("OB-W002", f"hold 入参 arousal={arousal} 越界，已忽略，回退到自动打标")
        except Exception:
            pass
        arousal = -1

    if isinstance(tags, list):
        extra_tags = [str(t).strip() for t in tags if t]
    else:
        extra_tags = [t.strip() for t in str(tags).split(",") if t.strip()]

    if feel and (not source_bucket or not source_bucket.strip()):
        raise ToolInputError(
            "feel 必须指向一条原始记忆（source_bucket 不能为空）。请先用 "
            "breath_search(query=...) 找到那条桶的 bucket_id，再传入 source_bucket=id。"
        )

    # 媒体的持久化在建桶那一步，比下面 _prepare_source_refs 写原文证据晚。
    # 等到那时才失败，原文已经落进 _sources，而错误正文说的是「未创建任何桶」
    # ——调用方据此重试，上一半副作用已经在那了。真机复现过：
    #   hold(source_content="...", media=[{"data_base64": "@@@垃圾@@@"}])
    #     → isError=True、buckets=0，但 _sources 里多了一个 38 字节的文件
    # 所以先把媒体里所有可失败的部分跑一遍，不落盘。
    # 只在真要写原文时才付这个代价（path 类媒体会被读两遍），普通 hold 不受影响。
    if media and source_content and str(source_content).strip():
        try:
            await rt.bucket_mgr.media_store.precheck(media)
        except MediaPersistenceError as exc:
            raise ToolInputError(str(exc)) from exc

    # M1 durable operation_id idempotency, concurrency serialization, crash-window
    # bucket reconciliation, conflict detection, and revocation pre-check.
    clean_op_id = str(operation_id or "").strip()[:120]
    if isinstance(domain_key, list):
        clean_domain_key = json.dumps(domain_key, ensure_ascii=False, separators=(",", ":"))
    else:
        clean_domain_key = str(domain_key or "").strip()
    if len(clean_domain_key) > 256:
        raise ToolInputError("INVALID_DOMAIN: domain_key 超过 256 字符限制。")
    clean_origin = str(origin or "").strip().lower()[:64]
    is_non_reality = parse_bool(non_reality, default=False) or clean_origin == "dream"
    # Non-reality/dream is a provenance marker, not a blanket silence request.
    # Only an explicit caller-supplied dont_surface mutes the bucket.
    force_dont_surface = parse_bool(dont_surface, default=False)
    norm_xi_refs: list[str] = []
    if isinstance(xi_source_refs, (list, tuple, set)):
        norm_xi_refs = list(dict.fromkeys(str(x).strip() for x in xi_source_refs if str(x).strip()))
    elif isinstance(xi_source_refs, str) and xi_source_refs.strip():
        norm_xi_refs = list(dict.fromkeys(x.strip() for x in xi_source_refs.split(",") if x.strip()))
    # feel / pinned 分支可以直接把轻量 M1 元数据（域隔离、根来源、非现实/禁浮现）
    # 原子写进新桶 frontmatter；但它们没有可靠的 operation_id 回执链路，显式传入
    # operation_id 时仍明确拒绝，避免静默降级成无回执写入。
    if (feel or pinned) and clean_op_id:
        branch_name = "feel" if feel else "pinned"
        raise ToolInputError(
            f"CAPABILITY_UNAVAILABLE: {branch_name} 分支不支持 operation_id 回执；"
            "请移除 operation_id 后重试，轻量域/来源/非现实元数据仍可写入。"
        )
    op_digest = hashlib.sha256(
        json.dumps(
            {
                "content": content,
                "meaning": meaning,
                "tags": tags,
                "domain": explicit_domain or [],
                "origin": clean_origin,
                "non_reality": is_non_reality,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    async def _run_hold_body() -> str:
        receipt_store = None
        bm = getattr(rt, "bucket_mgr", None)
        buckets_dir = getattr(bm, "base_dir", None) or getattr(bm, "buckets_dir", None)
        if buckets_dir is not None:
            if clean_op_id:
                from ombrebrain.storage.operation_receipts import get_om_receipt_store

                receipt_store = get_om_receipt_store(buckets_dir)
                try:
                    existing_rcpt = receipt_store.get_receipt(clean_op_id)
                except Exception as exc:
                    raise ToolInputError(f"RECOVERY_UNAVAILABLE: {type(exc).__name__}") from exc
                if existing_rcpt is None:
                    # Crash-window recovery: bucket may have committed before receipt table wrote.
                    # Never treat a recovery scan failure as a fresh write!
                    existing_rcpt = await _reconcile_bucket_by_operation_id(
                        clean_op_id,
                        receipt_store=receipt_store,
                        expected_domain_key=clean_domain_key,
                        expected_digest=op_digest,
                    )
                if existing_rcpt is not None:
                    ex_dom = str(existing_rcpt.get("domain_key") or "")
                    ex_dig = str(existing_rcpt.get("content_digest") or "")
                    if (ex_dom and clean_domain_key and ex_dom != clean_domain_key) or (
                        ex_dig and op_digest and ex_dig != op_digest
                    ):
                        raise ToolInputError(
                            f"IDENTITY_CONFLICT: operation_id={clean_op_id} 与已提交域或载荷冲突。"
                        )
                    return (
                        f"{'合并' if existing_rcpt['action'] == 'merged' else '新建'}→{existing_rcpt['bucket_id']} "
                        f"[xi_receipt:op={clean_op_id},bucket={existing_rcpt['bucket_id']},"
                        f"action={existing_rcpt['action']},rev={existing_rcpt['revision']},reliable=1,replayed=1]"
                    )
            if norm_xi_refs:
                if receipt_store is not None:
                    sources_revoked = receipt_store.is_any_revoked(
                        norm_xi_refs, domain_key=clean_domain_key or None
                    )
                else:
                    # Ordinary hold without operation_id must not depend on (or create)
                    # the receipt ledger; read-only lookup still enforces revocations.
                    from ombrebrain.storage.operation_receipts import peek_om_revoked_targets

                    revoked_targets = peek_om_revoked_targets(
                        buckets_dir, domain_key=clean_domain_key or None
                    )
                    sources_revoked = any(ref in revoked_targets for ref in norm_xi_refs)
                if sources_revoked:
                    raise ToolInputError("REVOKED_SOURCE: 引用的根来源已被撤回，拒绝写入。")

        source_refs = _prepare_source_refs(source_content, source_ranges)
        quotes_list = _prepare_quotes(quotes)

        # Build atomic M1 metadata persisted in the SAME create/merge write
        # (never relying on a second update() or regex-parsing Chinese output).
        xi_metadata: dict | None = None
        if clean_op_id or clean_domain_key or norm_xi_refs or clean_origin or is_non_reality or force_dont_surface:
            xi_metadata = {}
            if clean_op_id:
                xi_metadata["xi_operation_id"] = clean_op_id
                xi_metadata["xi_operation_ids"] = [clean_op_id]
                xi_metadata["xi_operation_records"] = {
                    clean_op_id: {
                        "domain_key": clean_domain_key,
                        "content_digest": op_digest,
                        "action": "created",
                        "revision": 1,
                        "source_refs": list(norm_xi_refs),
                        "origin": clean_origin,
                        "non_reality": is_non_reality,
                    }
                }
            if clean_domain_key:
                xi_metadata["xi_domain_key"] = clean_domain_key
            if norm_xi_refs:
                xi_metadata["xi_source_refs"] = list(norm_xi_refs)
            if clean_origin:
                xi_metadata["xi_origin"] = clean_origin
            if is_non_reality:
                xi_metadata["xi_non_reality"] = True
            if force_dont_surface:
                xi_metadata["dont_surface"] = True

        commit_out: dict = {}
        try:
            result = await _store(
                feel=feel,
                pinned=pinned,
                content=content,
                title=title,
                extra_tags=extra_tags,
                importance=importance,
                valence=valence,
                arousal=arousal,
                source_bucket=source_bucket,
                why_remembered=why_remembered,
                meaning=meaning,
                media=media,
                test_data=test_data,
                explicit_domain=explicit_domain,
                source_refs=source_refs,
                quotes_list=quotes_list,
                xi_metadata=xi_metadata,
                commit_out=commit_out,
            )
        except MediaPersistenceError as exc:
            raise ToolInputError(str(exc)) from exc
        result = await attach_extras(result, context=context, kind=kind, links=links)
        return await _finalize_xi_hold_metadata(
            result,
            commit_out=commit_out,
            receipt_store=receipt_store,
            operation_id=clean_op_id,
            domain_key=clean_domain_key,
            xi_source_refs=norm_xi_refs,
            origin=clean_origin,
            non_reality=is_non_reality,
            dont_surface=force_dont_surface,
            content_digest=op_digest,
        )

    if clean_op_id:
        lock = _get_op_lock(clean_op_id)
        async with lock:
            return await _run_hold_body()
    return await _run_hold_body()


_OP_LOCKS: dict[str, asyncio.Lock] = {}


def _get_op_lock(operation_id: str) -> asyncio.Lock:
    lock = _OP_LOCKS.get(operation_id)
    if lock is None:
        if len(_OP_LOCKS) > 2048:
            # Prune unlocked entries to bound memory without breaking active locks.
            for k in [key for key, lk in _OP_LOCKS.items() if not lk.locked()][:1024]:
                _OP_LOCKS.pop(k, None)
        lock = asyncio.Lock()
        _OP_LOCKS[operation_id] = lock
    return lock


async def _reconcile_bucket_by_operation_id(
    operation_id: str,
    *,
    receipt_store,
    expected_domain_key: str = "",
    expected_digest: str = "",
) -> dict | None:
    """Scan persisted buckets for an uncommitted-receipt crash window.

    Raises ToolInputError(RECOVERY_UNAVAILABLE) if the scan itself fails so a
    storage/recovery fault is NEVER mistaken for a fresh write.
    """
    mgr = getattr(rt, "bucket_mgr", None)
    if mgr is None:
        return None
    list_all = getattr(mgr, "list_all", None)
    if not callable(list_all):
        return None
    try:
        buckets = await list_all(include_archive=True)
    except Exception as exc:
        raise ToolInputError(f"RECOVERY_UNAVAILABLE: bucket_scan_failed:{type(exc).__name__}") from exc
    for bucket in buckets or []:
        if not isinstance(bucket, dict):
            continue
        meta = bucket.get("metadata") or {}
        if not isinstance(meta, dict):
            continue
        op_recs = meta.get("xi_operation_records") or {}
        op_ids = meta.get("xi_operation_ids") or []
        if isinstance(op_ids, str):
            op_ids = [op_ids]
        matched = (
            (isinstance(op_recs, dict) and operation_id in op_recs)
            or str(meta.get("xi_operation_id") or "") == operation_id
            or operation_id in [str(x) for x in op_ids]
        )
        if not matched:
            continue
        bucket_id = str(bucket.get("id") or "")
        rec = op_recs.get(operation_id) if isinstance(op_recs, dict) else None
        if not isinstance(rec, dict) or not str(rec.get("content_digest") or "").strip():
            # Never fabricate or borrow the retry's expected_digest as historical proof!
            raise ToolInputError(
                f"IDENTITY_CONFLICT: operation_id={operation_id} 缺少可核对历史摘要。"
            )
        hist_dom = str(rec.get("domain_key") or meta.get("xi_domain_key") or "")
        hist_digest = str(rec.get("content_digest") or "")
        if (hist_dom and expected_domain_key and hist_dom != expected_domain_key) or (
            expected_digest and hist_digest != expected_digest
        ):
            raise ToolInputError(
                f"IDENTITY_CONFLICT: operation_id={operation_id} 与已落盘桶的域或载荷冲突。"
            )
        refs = rec.get("source_refs") or meta.get("xi_source_refs") or []
        if isinstance(refs, str):
            refs = [x.strip() for x in refs.split(",") if x.strip()]
        action = str(rec.get("action") or ("merged" if len(op_ids) > 1 else "created"))
        rev = max(1, int(rec.get("revision") or 1))
        return receipt_store.put_receipt(
            operation_id=operation_id,
            domain_key=hist_dom,
            op_type="hold_memory",
            bucket_id=bucket_id,
            action=action,
            revision=rev,
            source_refs=refs,
            origin=str(rec.get("origin") or meta.get("xi_origin") or ""),
            non_reality=bool(rec.get("non_reality", meta.get("xi_non_reality", False))),
            content_digest=hist_digest,
            status="confirmed",
        )
    return None


async def _finalize_xi_hold_metadata(
    result: str,
    *,
    commit_out: dict,
    receipt_store,
    operation_id: str,
    domain_key: str,
    xi_source_refs: list[str],
    origin: str,
    non_reality: bool,
    dont_surface: bool,
    content_digest: str = "",
) -> str:
    """Persist durable receipt from structured commit_out (never regex-parsing Chinese text)."""
    if not operation_id or receipt_store is None:
        return result
    bucket_id = str(commit_out.get("bucket_id") or "").strip()
    action = str(commit_out.get("action") or "created")
    if not bucket_id:
        return result
    rev = 1
    try:
        existing_bucket = await rt.bucket_mgr.get(bucket_id)
        if isinstance(existing_bucket, dict):
            meta = existing_bucket.get("metadata") or {}
            rec = (meta.get("xi_operation_records") or {}).get(operation_id)
            if isinstance(rec, dict) and rec.get("revision"):
                rev = max(1, int(rec["revision"]))
    except Exception:
        pass
    rcpt = receipt_store.put_receipt(
        operation_id=operation_id,
        domain_key=domain_key,
        op_type="hold_memory",
        bucket_id=bucket_id,
        action=action,
        revision=rev,
        source_refs=xi_source_refs,
        origin=origin,
        non_reality=non_reality,
        content_digest=content_digest,
        status="confirmed",
    )
    return (
        f"{result}\n"
        f"[xi_receipt:op={operation_id},bucket={rcpt['bucket_id']},"
        f"action={rcpt['action']},rev={rcpt['revision']},reliable=1]"
    )


_NEW_ID_RE = re.compile(r"(?:新建|feel)→([A-Za-z0-9_\-]{6,40})")


async def attach_extras(result: str, *, context=None, kind="", links=None) -> str:
    """新桶落盘之后补三样元数据——情境指纹（situation）、要义/回忆版本的
    类型（kind → type）和链接（links）。

    只对**新建**的桶做（合并→ 的老桶有它自己的场，不覆盖）。这一步失败不影响正文：
    正文已经逐字落盘，这里只追加一行警告。situation 永不进向量和检索算分，见
    ombrebrain/storage/situation.py 顶部。
    """
    m = _NEW_ID_RE.search(result or "")
    if not m:
        return result
    bucket_id = m.group(1)
    extras: dict = {}
    try:
        sit = situation_for_write(context, getattr(rt, "config", None))
        if sit:
            extras["situation"] = sit
    except Exception as exc:
        rt.logger.warning(f"situation build failed / 情境指纹没算出来: {exc}")
    normalized_kind = normalize_kind(kind)
    if normalized_kind:
        extras["type"] = normalized_kind
    normalized_links = normalize_links(links)
    if normalized_links:
        extras["links"] = normalized_links
    if not extras:
        return result
    try:
        ok = await rt.bucket_mgr.update(bucket_id, **extras)
    except Exception as exc:
        rt.logger.warning(f"attach extras failed / 情境或链接没写上 {bucket_id}: {exc}")
        ok = False
    if not ok:
        return result + "\n⚠️ 情境/链接没写上（正文已保存）：" + ",".join(sorted(extras))
    return result


async def _store(
    *,
    feel: bool,
    pinned: bool,
    content: str,
    title: str,
    extra_tags: list,
    importance: int,
    valence: float,
    arousal: float,
    source_bucket: str,
    why_remembered: str,
    meaning: str,
    media: object,
    test_data: bool,
    explicit_domain: list | None,
    source_refs: list | None,
    quotes_list: list | None,
    xi_metadata: dict | None = None,
    commit_out: dict | None = None,
) -> str:
    """按 feel / pinned / 普通三分支落库。三条路的媒体失败由 dispatch 统一翻译。"""
    if feel:
        result = await store_feel(
            content=content,
            title=title,
            extra_tags=extra_tags,
            valence=valence,
            arousal=arousal,
            source_bucket=source_bucket,
            why_remembered=why_remembered,
            meaning=meaning,
            media=media,
            source_refs=source_refs,
            quotes=quotes_list,
            xi_metadata=xi_metadata,
        )
        return result

    if pinned:
        result = await store_pinned(
            content=content,
            title=title,
            extra_tags=extra_tags,
            valence=valence,
            arousal=arousal,
            why_remembered=why_remembered,
            meaning=meaning,
            media=media,
            explicit_domain=explicit_domain,
            source_refs=source_refs,
            quotes=quotes_list,
            xi_metadata=xi_metadata,
        )
        return result

    result = await store_core(
        content=content,
        title=title,
        extra_tags=extra_tags,
        importance=importance,
        valence=valence,
        arousal=arousal,
        why_remembered=why_remembered,
        meaning=meaning,
        media=media,
        test_data=test_data,
        explicit_domain=explicit_domain,
        source_refs=source_refs,
        quotes=quotes_list,
        xi_metadata=xi_metadata,
        commit_out=commit_out,
    )
    return result
