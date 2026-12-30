"""M1 cognition tests for Ombre-Brain: durable receipts, crash recovery, visibility, I & You."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
import sys

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bucket_manager import BucketManager
from errors import ToolInputError
from ombrebrain.policy.surfacing import SurfacePolicyVM, evaluate_xi_visibility
from ombrebrain.storage.operation_receipts import (
    OmOperationReceiptStore,
    get_om_receipt_store,
)
from ombrebrain.you.service import YouService
from ombrebrain.you.store import YouStore
from tools import _runtime as rt
from tools.hold import dispatch as hold_dispatch


class _DummyLogger:
    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass

    def debug(self, *args, **kwargs):
        pass


class _DummyDehydrator:
    def invalidate_cache(self, *args, **kwargs):
        pass


class _DummyDecayEngine:
    async def ensure_started(self):
        pass

    def calculate_score(self, metadata):
        return float((metadata or {}).get("importance") or 5)


def _setup_runtime(tmp_path: Path):
    buckets_dir = tmp_path / "buckets"
    buckets_dir.mkdir(parents=True, exist_ok=True)
    bm = BucketManager({"buckets_dir": str(buckets_dir)})
    rt.bucket_mgr = bm
    rt.embedding_engine = None
    rt.decay_engine = _DummyDecayEngine()
    rt.memory_analyzer = None
    rt.logger = _DummyLogger()
    rt.dehydrator = _DummyDehydrator()
    rt.config = {"limits": {"max_pinned": 20, "max_protected": 20}}
    return bm, buckets_dir


@pytest.mark.asyncio
async def test_om_hold_create_retry_and_concurrent_dedupe(tmp_path: Path):
    bm, buckets_dir = _setup_runtime(tmp_path)
    op_id = "op_hold_create_001"

    # Concurrent identical operation_id submissions must serialize and write only once.
    res1, res2 = await asyncio.gather(
        hold_dispatch(
            content="今天在海边散步决定以后每周五一起看日落",
            meaning="共同约定",
            domain="关系",
            operation_id=op_id,
            domain_key="dom_alpha",
            xi_source_refs=["orig_u1"],
            origin="user_text",
        ),
        hold_dispatch(
            content="今天在海边散步决定以后每周五一起看日落",
            meaning="共同约定",
            domain="关系",
            operation_id=op_id,
            domain_key="dom_alpha",
            xi_source_refs=["orig_u1"],
            origin="user_text",
        ),
    )
    all_buckets = await bm.list_all(include_archive=True)
    assert len(all_buckets) == 1
    assert "xi_receipt:op=op_hold_create_001" in res1
    assert "xi_receipt:op=op_hold_create_001" in res2

    store = get_om_receipt_store(buckets_dir)
    rcpt = store.get_receipt(op_id)
    assert rcpt is not None
    assert rcpt["bucket_id"] == all_buckets[0]["id"]
    assert rcpt["domain_key"] == "dom_alpha"
    assert rcpt["status"] == "confirmed"
    assert rcpt["content_digest"]

    # Same operation_id with different payload -> IDENTITY_CONFLICT
    with pytest.raises(ToolInputError, match="IDENTITY_CONFLICT"):
        await hold_dispatch(
            content="完全不同的内容",
            meaning="共同约定",
            domain="关系",
            operation_id=op_id,
            domain_key="dom_alpha",
        )

    # Same operation_id with different domain -> IDENTITY_CONFLICT
    with pytest.raises(ToolInputError, match="IDENTITY_CONFLICT"):
        await hold_dispatch(
            content="今天在海边散步决定以后每周五一起看日落",
            meaning="共同约定",
            domain="关系",
            operation_id=op_id,
            domain_key="dom_beta",
        )
    assert len(await bm.list_all(include_archive=True)) == 1


@pytest.mark.asyncio
async def test_om_hold_crash_window_reconcile_and_recovery_fail_closed(tmp_path: Path):
    bm, buckets_dir = _setup_runtime(tmp_path)
    op_id = "op_crash_win_001"
    content = "崩溃窗口测试：磁盘桶已落盘但回执未提交"
    meaning = "验证不重复新建"
    digest = hashlib.sha256(
        json.dumps(
            {
                "content": content,
                "meaning": meaning,
                "tags": "",
                "domain": ["日常"],
                "origin": "user_text",
                "non_reality": False,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    # Simulate bucket written to disk BEFORE receipt SQLite commit.
    bucket_id = await bm.create(
        content=content,
        tags=[],
        importance=6,
        domain=["日常"],
        meaning=meaning,
        xi_metadata={
            "xi_operation_id": op_id,
            "xi_operation_ids": [op_id],
            "xi_operation_records": {
                op_id: {
                    "content_digest": digest,
                    "domain_key": "dom_crash",
                    "action": "created",
                    "revision": 1,
                    "source_refs": ["orig_crash_1"],
                    "origin": "user_text",
                    "non_reality": False,
                }
            },
            "xi_domain_key": "dom_crash",
            "xi_source_refs": ["orig_crash_1"],
            "xi_origin": "user_text",
            "xi_non_reality": False,
        },
    )

    # Retry with same operation_id must reconcile existing bucket instead of creating a second one.
    replayed = await hold_dispatch(
        content=content,
        meaning=meaning,
        domain="日常",
        importance=6,
        operation_id=op_id,
        domain_key="dom_crash",
        xi_source_refs=["orig_crash_1"],
        origin="user_text",
    )
    assert "xi_receipt:op=op_crash_win_001" in replayed
    assert "replayed=1" in replayed
    assert bucket_id in replayed
    assert len(await bm.list_all(include_archive=True)) == 1
    store = get_om_receipt_store(buckets_dir)
    rcpt = store.get_receipt(op_id)
    assert rcpt is not None and rcpt["bucket_id"] == bucket_id

    # Recovery scan failure must FAIL CLOSED and never create a fresh bucket.
    orig_list_all = bm.list_all

    async def _broken_list_all(*args, **kwargs):
        raise RuntimeError("disk_io_error")

    bm.list_all = _broken_list_all
    try:
        with pytest.raises(ToolInputError, match="RECOVERY_UNAVAILABLE"):
            await hold_dispatch(
                content="另一条内容",
                meaning="扫描故障测试",
                operation_id="op_scan_fail_001",
                domain_key="dom_crash",
            )
    finally:
        bm.list_all = orig_list_all
    assert len(await bm.list_all(include_archive=True)) == 1


@pytest.mark.asyncio
async def test_om_structured_visibility_blocks_non_reality_and_allows_ordinary_same_word():
    # Ordinary fact containing the words "梦" and "候选" MUST be allowed.
    ordinary_same_word = {
        "id": "b_ordinary_1",
        "content": "他今天说自己做了一个关于海边灯塔的梦，还聊到团队里的候选方案",
        "metadata": {
            "type": "dynamic",
            "tags": ["日常"],
            "xi_origin": "user_text",
            "xi_non_reality": False,
        },
    }
    dream_bucket = {
        "id": "b_dream_1",
        "content": "梦里海边灯塔变成了玻璃",
        "metadata": {
            "type": "dynamic",
            "tags": ["dream"],
            "xi_origin": "dream",
            "xi_non_reality": True,
            "dont_surface": True,
        },
    }
    i_candidate = {
        "id": "b_i_cand_1",
        "content": "我好像越来越喜欢安静的夜晚",
        "metadata": {
            "type": "dynamic",
            "tags": ["__i_candidate__"],
            "i_stage": "candidate",
        },
    }
    failed_mark = {
        "id": "b_incomplete_1",
        "content": "半成品",
        "metadata": {"type": "dynamic", "xi_mark_incomplete": True},
    }
    superseded = {
        "id": "b_old_1",
        "content": "旧结论",
        "metadata": {"type": "dynamic", "xi_superseded_by": "b_new_1"},
    }
    revoked = {
        "id": "b_revoked_1",
        "content": "被撤回的事实",
        "metadata": {"type": "dynamic", "xi_source_refs": ["orig_rev_1"]},
    }

    assert evaluate_xi_visibility(ordinary_same_word, purpose="turn_reply").allowed is True
    assert evaluate_xi_visibility(ordinary_same_word, purpose="explicit_user_query").allowed is True

    for blocked in (dream_bucket, i_candidate, failed_mark, superseded):
        assert evaluate_xi_visibility(blocked, purpose="turn_reply").allowed is False
        assert evaluate_xi_visibility(blocked, purpose="explicit_user_query").allowed is False
        assert SurfacePolicyVM.default().evaluate_bucket(blocked, mode="search").allowed is False

    # Revoked by source_ref blocks all user-facing purposes.
    assert evaluate_xi_visibility(
        revoked, purpose="turn_reply", revoked_targets={"orig_rev_1"}
    ).allowed is False
    assert evaluate_xi_visibility(
        revoked, purpose="explicit_user_query", revoked_targets={"orig_rev_1"}
    ).allowed is False


def test_om_dream_recall_allows_same_domain_unmuted_dreams_but_enforces_guards():
    dream_bucket = {
        "id": "b_dream_recall_1",
        "content": "梦里和鲸鱼一起穿过走廊",
        "metadata": {
            "type": "dynamic",
            "tags": ["dream"],
            "xi_origin": "dream",
            "xi_non_reality": True,
            "xi_domain_key": "dom_dream",
            "xi_source_refs": ["orig_dream_recall_1"],
        },
    }
    # Same-domain, un-muted dream is visible only through dream_recall.
    assert evaluate_xi_visibility(
        dream_bucket,
        purpose="dream_recall",
        domain_key="dom_dream",
        strict_domain=True,
    ).allowed is True
    for purpose in ("turn_reply", "explicit_user_query", "proactive_contact"):
        decision = evaluate_xi_visibility(
            dream_bucket,
            purpose=purpose,
            domain_key="dom_dream",
            strict_domain=True,
        )
        assert decision.allowed is False
        assert "non_reality_dream" in decision.reasons

    # Explicit dont_surface still suppresses dream_recall.
    muted = {
        "id": "b_dream_recall_muted",
        "content": "被显式静音的梦",
        "metadata": {
            **dream_bucket["metadata"],
            "dont_surface": True,
        },
    }
    muted_decision = evaluate_xi_visibility(
        muted,
        purpose="dream_recall",
        domain_key="dom_dream",
        strict_domain=True,
    )
    assert muted_decision.allowed is False
    assert "dont_surface" in muted_decision.reasons

    # Cross-domain, direct revocation, and scoped revoked_entries stay effective.
    cross_decision = evaluate_xi_visibility(
        dream_bucket,
        purpose="dream_recall",
        domain_key="dom_other",
        strict_domain=True,
    )
    assert cross_decision.allowed is False
    assert "domain_mismatch" in cross_decision.reasons

    direct_revoked = evaluate_xi_visibility(
        dream_bucket,
        purpose="dream_recall",
        domain_key="dom_dream",
        strict_domain=True,
        revoked_targets={"orig_dream_recall_1"},
    )
    assert direct_revoked.allowed is False
    assert "xi_revoked" in direct_revoked.reasons

    scoped_revoked = evaluate_xi_visibility(
        dream_bucket,
        purpose="dream_recall",
        domain_key="dom_dream",
        strict_domain=True,
        revoked_entries=[
            ("dom_dream", "orig_dream_recall_1", "retract_memory_and_use")
        ],
    )
    assert scoped_revoked.allowed is False
    assert "xi_revoked" in scoped_revoked.reasons

    # A revocation scoped to another domain must not block this dream bucket.
    other_domain_revoked = evaluate_xi_visibility(
        dream_bucket,
        purpose="dream_recall",
        domain_key="dom_dream",
        strict_domain=True,
        revoked_entries=[
            ("dom_other", "orig_dream_recall_1", "retract_memory_and_use")
        ],
    )
    assert other_domain_revoked.allowed is True


@pytest.mark.asyncio
async def test_om_hold_dream_decoupled_from_dont_surface_and_keeps_non_merge(
    tmp_path: Path,
):
    bm, _ = _setup_runtime(tmp_path)
    kwargs = {
        "content": "梦里看见鲸鱼在楼顶游过",
        "meaning": "梦境记录",
        "domain": "梦",
        "domain_key": "dom_dream_core",
        "xi_source_refs": ["orig_dream_core_1"],
        "origin": "dream",
        "non_reality": True,
    }
    res = await hold_dispatch(**kwargs)
    assert "新建→" in res

    buckets = await bm.list_all(include_archive=True)
    assert len(buckets) == 1
    meta = buckets[0]["metadata"]
    assert meta["xi_origin"] == "dream"
    assert meta["xi_non_reality"] is True
    assert not meta.get("dont_surface")

    # Dream buckets still skip exact/candidate merge and stay separate memories.
    res2 = await hold_dispatch(**kwargs)
    assert "新建→" in res2
    assert len(await bm.list_all(include_archive=True)) == 2

    # Explicit dont_surface remains honored when requested by the caller.
    explicit_muted = await hold_dispatch(
        content="梦里的另一段经历",
        meaning="显式静音梦境",
        domain="梦",
        domain_key="dom_dream_core",
        origin="dream",
        dont_surface=True,
    )
    assert "新建→" in explicit_muted
    muted_bucket = next(
        b
        for b in await bm.list_all(include_archive=True)
        if "显式静音梦境" in str(b.get("metadata", {}).get("meaning"))
    )
    assert muted_bucket["metadata"]["dont_surface"] is True
    assert evaluate_xi_visibility(
        muted_bucket,
        purpose="dream_recall",
        domain_key="dom_dream_core",
        strict_domain=True,
    ).allowed is False


@pytest.mark.asyncio
async def test_om_xi_recall_http_dream_recall_provenance_and_negative_guards(
    tmp_path: Path, monkeypatch
):
    from starlette.applications import Starlette
    from starlette.routing import Route
    import httpx
    import web.buckets as buckets_web

    bm, buckets_dir = _setup_runtime(tmp_path)
    query = "鲸鱼"

    await hold_dispatch(
        content="梦里的鲸鱼穿过夜间走廊",
        meaning="同域梦境",
        domain="梦",
        domain_key="dom_dream",
        xi_source_refs=["orig_http_dream"],
        origin="dream",
        non_reality=True,
    )
    await hold_dispatch(
        content="普通事实：鲸鱼走廊旁边有一家咖啡馆",
        meaning="同域事实",
        domain="日常",
        domain_key="dom_dream",
        xi_source_refs=["orig_http_fact"],
        origin="user_text",
    )
    await hold_dispatch(
        content="被显式静音的鲸鱼走廊梦境",
        meaning="静音梦境",
        domain="梦",
        domain_key="dom_dream",
        xi_source_refs=["orig_http_muted"],
        origin="dream",
        dont_surface=True,
    )
    await hold_dispatch(
        content="另一域的鲸鱼走廊梦境",
        meaning="跨域梦境",
        domain="梦",
        domain_key="dom_other",
        xi_source_refs=["orig_http_other"],
        origin="dream",
        non_reality=True,
    )
    await hold_dispatch(
        content="被撤回的鲸鱼走廊梦境",
        meaning="撤回梦境",
        domain="梦",
        domain_key="dom_dream",
        xi_source_refs=["orig_http_revoked"],
        origin="dream",
        non_reality=True,
    )
    store = get_om_receipt_store(buckets_dir)
    store.record_revocation(
        revocation_id="rev_http_dream_1",
        domain_key="dom_dream",
        target_type="source_original",
        target_id="orig_http_revoked",
        revoked_version=1,
    )
    flag_revoked_id = await bm.create(
        content="标记为已撤回的鲸鱼走廊梦境",
        tags=["梦"],
        importance=6,
        domain=["梦"],
        xi_metadata={
            "xi_domain_key": "dom_dream",
            "xi_origin": "dream",
            "xi_non_reality": True,
            "xi_revoked": True,
        },
    )

    buckets = await bm.list_all(include_archive=True)
    by_content = {str(b.get("content") or ""): b for b in buckets}
    dream_bucket = by_content["梦里的鲸鱼穿过夜间走廊"]
    fact_bucket = by_content["普通事实：鲸鱼走廊旁边有一家咖啡馆"]
    muted_bucket = by_content["被显式静音的鲸鱼走廊梦境"]
    other_bucket = by_content["另一域的鲸鱼走廊梦境"]
    revoked_bucket = by_content["被撤回的鲸鱼走廊梦境"]

    dream_meta = dream_bucket["metadata"]
    assert dream_meta["xi_domain_key"] == "dom_dream"
    assert dream_meta["xi_origin"] == "dream"
    assert dream_meta["xi_non_reality"] is True
    assert not dream_meta.get("dont_surface")
    assert muted_bucket["metadata"]["dont_surface"] is True

    token = "t" * 40
    monkeypatch.setenv("OMBRE_MCP_SERVICE_TOKEN", token)
    monkeypatch.delenv("OM_XI_TRUSTED_DOMAIN_KEY", raising=False)
    monkeypatch.setattr(buckets_web.sh, "bucket_mgr", bm)

    class _FakeMcp:
        def __init__(self):
            self.routes = []

        def custom_route(self, path, methods=None):
            def _dec(fn):
                self.routes.append(Route(path, fn, methods=methods or ["GET"]))
                return fn

            return _dec

    fake_mcp = _FakeMcp()
    buckets_web.register(fake_mcp)
    app = Starlette(routes=fake_mcp.routes)
    headers = {"Authorization": f"Bearer {token}"}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        dream_resp = await client.post(
            "/api/xi/recall",
            headers=headers,
            json={
                "query": query,
                "limit": 8,
                "purpose": "dream_recall",
                "domain_key": "dom_dream",
            },
        )
        assert dream_resp.status_code == 200
        dream_payload = dream_resp.json()
        assert dream_payload["purpose"] == "dream_recall"
        dream_items = {item["id"]: item for item in dream_payload["items"]}
        assert dream_bucket["id"] in dream_items
        assert dream_items[dream_bucket["id"]]["origin"] == "dream"
        assert dream_items[dream_bucket["id"]]["non_reality"] is True
        assert fact_bucket["id"] in dream_items
        fact_item = dream_items[fact_bucket["id"]]
        assert fact_item.get("origin") == "user_text"
        assert "non_reality" not in fact_item
        for hidden_id in (
            muted_bucket["id"],
            other_bucket["id"],
            revoked_bucket["id"],
            flag_revoked_id,
        ):
            assert hidden_id not in dream_items

        # Ordinary purposes must never surface dream buckets.
        for purpose in ("turn_reply", "explicit_user_query", "proactive_contact"):
            resp = await client.post(
                "/api/xi/recall",
                headers=headers,
                json={
                    "query": query,
                    "limit": 8,
                    "purpose": purpose,
                    "domain_key": "dom_dream",
                },
            )
            assert resp.status_code == 200
            got = {item["id"] for item in resp.json()["items"]}
            assert fact_bucket["id"] in got
            for hidden_id in (
                dream_bucket["id"],
                muted_bucket["id"],
                other_bucket["id"],
                revoked_bucket["id"],
                flag_revoked_id,
            ):
                assert hidden_id not in got

        # Cross-domain dream_recall sees only the matching domain's dream.
        cross_resp = await client.post(
            "/api/xi/recall",
            headers=headers,
            json={
                "query": query,
                "limit": 8,
                "purpose": "dream_recall",
                "domain_key": "dom_other",
            },
        )
        assert cross_resp.status_code == 200
        cross_items = {item["id"]: item for item in cross_resp.json()["items"]}
        assert other_bucket["id"] in cross_items
        assert cross_items[other_bucket["id"]]["origin"] == "dream"
        assert cross_items[other_bucket["id"]]["non_reality"] is True
        assert dream_bucket["id"] not in cross_items
        assert fact_bucket["id"] not in cross_items

        # dream_recall without domain_key must not widen access to domain-bound buckets.
        no_dom_resp = await client.post(
            "/api/xi/recall",
            headers=headers,
            json={"query": query, "limit": 8, "purpose": "dream_recall"},
        )
        assert no_dom_resp.status_code == 200
        no_dom_ids = {item["id"] for item in no_dom_resp.json()["items"]}
        assert dream_bucket["id"] not in no_dom_ids
        assert other_bucket["id"] not in no_dom_ids
        assert fact_bucket["id"] not in no_dom_ids


@pytest.mark.asyncio
async def test_om_c5_i_fields_persisted_and_you_revocation_blocks_resurrection(tmp_path: Path):
    bm, _ = _setup_runtime(tmp_path)
    bid = await bm.create(content="自我认知演进", tags=["__i_candidate__"], importance=7)
    ok = await bm.update(
        bid,
        i_supersedes="b_prev_i",
        i_dream_offered=2,
        i_dream_offered_last="2026-12-29",
    )
    assert ok is True
    reloaded = await bm.get(bid)
    assert reloaded is not None
    meta = reloaded["metadata"]
    assert meta.get("i_supersedes") == "b_prev_i"
    assert meta.get("i_dream_offered") == 2
    assert meta.get("i_dream_offered_last") == "2026-12-29"

    # C5/C6 You revocation: delete() must clear review_receipts so replay cannot resurrect.
    you_store = YouStore(tmp_path / "you_store")
    you_svc = YouService(
        store=you_store,
        bucket_mgr=bm,
        dehydrator=_DummyDehydrator(),
        source_store=None,
    )
    you_svc.set_enabled(True)
    ev_bid1 = await bm.create(content="今天聊到名字时，对方提到平时叫 Nova 会很顺口。", tags=["日常"], importance=7)
    ev_bid2 = await bm.create(content="另一次聊天里对方再次说起喜欢被叫做 Nova。", tags=["日常"], importance=7)
    created, _ = await you_svc.write(
        content="对方日常偏好的称呼是 Nova",
        bucket_ids=[ev_bid1, ev_bid2],
        aspect="preferred_address",
        concept_key="preferred_address",
        concept_value="nova",
        explicit=True,
    )
    # Simulate claim having accumulated valid ReviewReceipt objects & formal lifecycle before revocation.
    from dataclasses import replace as _dc_replace
    from ombrebrain.you.models import ReviewReceipt

    confirmed_claim = _dc_replace(
        created,
        lifecycle="formal",
        review_receipts=(
            ReviewReceipt(
                reviewed_at="2026-12-27T10:00:00+00:00",
                reviewer_role_id="role_00000000000000000000000000000001",
                evidence_revision=created.evidence_revision,
                result="reaffirmed",
            ),
            ReviewReceipt(
                reviewed_at="2026-12-28T10:00:00+00:00",
                reviewer_role_id="role_00000000000000000000000000000002",
                evidence_revision=created.evidence_revision,
                result="reaffirmed",
            ),
        ),
        valid_from="2026-12-28T00:00:00+00:00",
    )
    you_store.put_claim(confirmed_claim)
    await you_svc.delete(created.id)
    deleted = you_store.get_claim(you_svc.status().scope, created.id)
    assert deleted is not None
    assert deleted.lifecycle == "expired"
    assert deleted.review_receipts == ()
    assert deleted.valid_from is None

    # Replaying the same claim later must NOT reuse old receipts to resurrect as formal.
    replayed, _ = await you_svc.write(
        content="对方日常偏好的称呼是 Nova",
        bucket_ids=[ev_bid1, ev_bid2],
        aspect="preferred_address",
        concept_key="preferred_address",
        concept_value="nova",
        explicit=True,
    )
    assert replayed.lifecycle == "candidate"
    # Old 2026-12-27 / 2026-12-28 receipts must be gone (at most today's single receipt).
    old_dates = {r.review_date for r in replayed.review_receipts}
    assert "2026-12-27" not in old_dates
    assert "2026-12-28" not in old_dates
    assert len(replayed.review_receipts) <= 1


@pytest.mark.asyncio
async def test_om_cross_domain_isolation_merge_recall_receipt_and_revocation(tmp_path: Path, monkeypatch):
    bm, buckets_dir = _setup_runtime(tmp_path)
    shared_text = "同一句话：周三晚上一起去海边看星星"
    shared_ref = "orig_shared_1"

    # Create identical-word memories in two distinct domains.
    res_a = await hold_dispatch(
        content=shared_text,
        meaning="域 A 的记忆",
        domain="日常",
        operation_id="op_dom_a_1",
        domain_key="dom_a",
        xi_source_refs=[shared_ref],
        origin="user_text",
    )
    res_b = await hold_dispatch(
        content=shared_text,
        meaning="域 B 的记忆",
        domain="日常",
        operation_id="op_dom_b_1",
        domain_key="dom_b",
        xi_source_refs=[shared_ref],
        origin="user_text",
    )
    assert "xi_receipt:op=op_dom_a_1" in res_a
    assert "xi_receipt:op=op_dom_b_1" in res_b

    all_buckets = await bm.list_all(include_archive=True)
    assert len(all_buckets) == 2
    by_dom = {b["metadata"]["xi_domain_key"]: b for b in all_buckets}
    assert set(by_dom) == {"dom_a", "dom_b"}
    assert by_dom["dom_a"]["id"] != by_dom["dom_b"]["id"]

    # Merging a second hold inside dom_a merges into dom_a only and records action=merged.
    merge_a = await hold_dispatch(
        content=shared_text,
        meaning="域 A 的补充",
        domain="日常",
        operation_id="op_dom_a_merge_2",
        domain_key="dom_a",
        xi_source_refs=["orig_a_2"],
        origin="user_text",
    )
    assert "action=merged" in merge_a
    assert by_dom["dom_a"]["id"] in merge_a
    # Retry of merge operation must replay exact receipt without duplicating or changing rev.
    merge_a_retry = await hold_dispatch(
        content=shared_text,
        meaning="域 A 的补充",
        domain="日常",
        operation_id="op_dom_a_merge_2",
        domain_key="dom_a",
        xi_source_refs=["orig_a_2"],
        origin="user_text",
    )
    assert "replayed=1" in merge_a_retry
    assert "action=merged" in merge_a_retry
    assert by_dom["dom_a"]["id"] in merge_a_retry

    # Cross-domain hold reusing dom_a's operation_id must raise IDENTITY_CONFLICT.
    with pytest.raises(ToolInputError, match="IDENTITY_CONFLICT"):
        await hold_dispatch(
            content=shared_text,
            meaning="域 A 的记忆",
            domain="日常",
            operation_id="op_dom_a_1",
            domain_key="dom_b",
        )

    # Revoking shared_ref in dom_b must NOT hide dom_a's bucket (neither scoped nor unscoped breath).
    store = get_om_receipt_store(buckets_dir)
    store.record_revocation(
        revocation_id="rev_b_shared",
        domain_key="dom_b",
        target_type="source_original",
        target_id=shared_ref,
        revoked_version=1,
    )
    entries = store.active_revoked_entries()
    reloaded = {b["metadata"]["xi_domain_key"]: b for b in await bm.list_all(include_archive=True)}
    assert evaluate_xi_visibility(reloaded["dom_b"], purpose="turn_reply", domain_key="dom_b", revoked_entries=entries).allowed is False
    assert evaluate_xi_visibility(reloaded["dom_a"], purpose="turn_reply", domain_key="dom_a", revoked_entries=entries).allowed is True
    # Cross-domain recall check: dom_a cannot see dom_b's bucket and vice versa.
    assert evaluate_xi_visibility(reloaded["dom_b"], purpose="turn_reply", domain_key="dom_a", revoked_entries=entries).allowed is False
    assert evaluate_xi_visibility(reloaded["dom_a"], purpose="turn_reply", domain_key="dom_b", revoked_entries=entries).allowed is False
    # Unscoped evaluation (breath) respects per-bucket domain boundaries.
    assert evaluate_xi_visibility(reloaded["dom_b"], purpose="turn_reply", revoked_entries=entries).allowed is False
    assert evaluate_xi_visibility(reloaded["dom_a"], purpose="turn_reply", revoked_entries=entries).allowed is True

    # Revoking an earlier merged operation_id (op_dom_a_1) MUST still block the merged dom_a bucket.
    store.record_revocation(
        revocation_id="rev_a_orig_op",
        domain_key="dom_a",
        target_type="operation",
        target_id="op_dom_a_1",
        revoked_version=1,
    )
    entries2 = store.active_revoked_entries()
    assert evaluate_xi_visibility(reloaded["dom_a"], purpose="turn_reply", domain_key="dom_a", revoked_entries=entries2).allowed is False
    # dom_a bucket must not be blocked in breath either after its own op is revoked.
    assert evaluate_xi_visibility(reloaded["dom_a"], purpose="turn_reply", revoked_entries=entries2).allowed is False

    # Omitting domain_key with strict_domain=True MUST NOT widen access to domain-bound buckets!
    legacy_bucket = {
        "id": "b_legacy_unscoped",
        "content": "旧版无域记忆",
        "metadata": {"type": "dynamic", "tags": ["日常"]},
    }
    assert evaluate_xi_visibility(reloaded["dom_a"], purpose="turn_reply", domain_key=None, strict_domain=True).allowed is False
    assert evaluate_xi_visibility(reloaded["dom_b"], purpose="turn_reply", domain_key="", strict_domain=True).allowed is False
    assert evaluate_xi_visibility(legacy_bucket, purpose="turn_reply", domain_key="", strict_domain=True).allowed is True
    assert evaluate_xi_visibility(legacy_bucket, purpose="turn_reply", domain_key="dom_a", strict_domain=True).allowed is False

    # Real HTTP route checks: omitted domain_key cannot read/recall/revoke domain-bound records!
    from types import SimpleNamespace
    from starlette.applications import Starlette
    from starlette.routing import Route
    import httpx
    import web.buckets as buckets_web

    token = "t" * 40
    monkeypatch.setenv("OMBRE_MCP_SERVICE_TOKEN", token)
    monkeypatch.delenv("OM_XI_TRUSTED_DOMAIN_KEY", raising=False)
    monkeypatch.setattr(buckets_web.sh, "bucket_mgr", bm)

    class _FakeMcp:
        def __init__(self):
            self.routes = []

        def custom_route(self, path, methods=None):
            def _dec(fn):
                self.routes.append(Route(path, fn, methods=methods or ["GET"]))
                return fn
            return _dec

    fake_mcp = _FakeMcp()
    buckets_web.register(fake_mcp)
    app = Starlette(routes=fake_mcp.routes)
    headers = {"Authorization": f"Bearer {token}"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        # 1) Recall omitting domain_key -> only legacy unscoped visible, dom_a/dom_b hidden!
        await bm.create(content=shared_text, tags=["日常"], importance=5, domain=["日常"])
        r_omit = await client.post("/api/xi/recall", headers=headers, json={"query": "海边看星星", "limit": 8})
        assert r_omit.status_code == 200
        omit_ids = [it["id"] for it in r_omit.json()["items"]]
        assert by_dom["dom_a"]["id"] not in omit_ids
        assert by_dom["dom_b"]["id"] not in omit_ids
        # 2) Receipt lookup omitting domain_key -> 403 domain_mismatch for domain-bound receipt!
        r_op_omit = await client.get("/api/xi/operations/op_dom_a_1", headers=headers)
        assert r_op_omit.status_code == 403
        # 3) Receipt lookup with wrong domain_key -> 403 domain_mismatch!
        r_op_wrong = await client.get("/api/xi/operations/op_dom_a_1", params={"domain_key": "dom_b"}, headers=headers)
        assert r_op_wrong.status_code == 403
        # 4) Receipt lookup with exact domain_key -> 200!
        r_op_ok = await client.get("/api/xi/operations/op_dom_a_1", params={"domain_key": "dom_a"}, headers=headers)
        assert r_op_ok.status_code == 200 and r_op_ok.json()["found"] is True
        # 5) Revocation omitting domain_key against domain-bound bucket -> 403 domain_mismatch!
        r_rev_omit = await client.post(
            "/api/xi/revocations",
            headers=headers,
            json={"revocation_id": "rev_omit_1", "target_type": "bucket", "target_id": by_dom["dom_a"]["id"]},
        )
        assert r_rev_omit.status_code == 403


@pytest.mark.asyncio
async def test_om_hold_feel_and_pinned_accept_lightweight_xi_metadata_and_enforce_isolation(
    tmp_path: Path,
):
    bm, buckets_dir = _setup_runtime(tmp_path)
    src_bid = await bm.create(content="原始经历", tags=["日常"], importance=6)

    feel_res = await hold_dispatch(
        content="一条情绪感受",
        feel=True,
        source_bucket=src_bid,
        domain_key="dom_feel",
        xi_source_refs=["orig_feel_1"],
        origin="user_text",
    )
    assert "feel→" in feel_res

    pinned_res = await hold_dispatch(
        content="一条核心准则",
        pinned=True,
        domain_key="dom_pin",
        xi_source_refs=["orig_pin_1"],
        origin="user_text",
    )
    assert "钉选→" in pinned_res

    buckets = await bm.list_all(include_archive=True)
    feel_bucket = next(b for b in buckets if b["metadata"].get("type") == "feel")
    pinned_bucket = next(b for b in buckets if b["metadata"].get("type") == "permanent")
    for bucket, dom, ref in (
        (feel_bucket, "dom_feel", "orig_feel_1"),
        (pinned_bucket, "dom_pin", "orig_pin_1"),
    ):
        meta = bucket["metadata"]
        assert meta["xi_domain_key"] == dom
        assert meta["xi_source_refs"] == [ref]
        assert meta["xi_origin"] == "user_text"
        # Lightweight branches do not write operation ledgers into the bucket.
        assert "xi_operation_records" not in meta
        assert "xi_operation_id" not in meta

    # Domain isolation: matching domain allowed, wrong/missing domain denied.
    assert evaluate_xi_visibility(
        feel_bucket, purpose="turn_reply", domain_key="dom_feel", strict_domain=True
    ).allowed is True
    assert evaluate_xi_visibility(
        feel_bucket, purpose="turn_reply", domain_key="dom_other", strict_domain=True
    ).allowed is False
    assert evaluate_xi_visibility(
        feel_bucket, purpose="turn_reply", domain_key=None, strict_domain=True
    ).allowed is False
    assert evaluate_xi_visibility(
        pinned_bucket, purpose="turn_reply", domain_key="dom_pin", strict_domain=True
    ).allowed is True
    assert evaluate_xi_visibility(
        pinned_bucket, purpose="turn_reply", domain_key="dom_feel", strict_domain=True
    ).allowed is False

    # Revocations are domain-scoped and match persisted xi_source_refs.
    store = get_om_receipt_store(buckets_dir)
    store.record_revocation(
        revocation_id="rev_feel_1",
        domain_key="dom_feel",
        target_type="source_original",
        target_id="orig_feel_1",
        revoked_version=1,
    )
    store.record_revocation(
        revocation_id="rev_pin_other_domain",
        domain_key="dom_other",
        target_type="source_original",
        target_id="orig_pin_1",
        revoked_version=1,
    )
    entries = store.active_revoked_entries()
    assert evaluate_xi_visibility(
        feel_bucket,
        purpose="turn_reply",
        domain_key="dom_feel",
        strict_domain=True,
        revoked_entries=entries,
    ).allowed is False
    assert evaluate_xi_visibility(
        pinned_bucket,
        purpose="turn_reply",
        domain_key="dom_pin",
        strict_domain=True,
        revoked_entries=entries,
    ).allowed is True

    store.record_revocation(
        revocation_id="rev_pin_1",
        domain_key="dom_pin",
        target_type="source_original",
        target_id="orig_pin_1",
        revoked_version=1,
    )
    entries = store.active_revoked_entries()
    assert evaluate_xi_visibility(
        pinned_bucket,
        purpose="turn_reply",
        domain_key="dom_pin",
        strict_domain=True,
        revoked_entries=entries,
    ).allowed is False

    # Revoked root source also blocks new writes on the feel/pinned branches.
    with pytest.raises(ToolInputError, match="REVOKED_SOURCE"):
        await hold_dispatch(
            content="另一条情绪感受",
            feel=True,
            source_bucket=src_bid,
            domain_key="dom_feel",
            xi_source_refs=["orig_feel_1"],
            origin="user_text",
        )

    # Non-reality provenance persists without forcing dont_surface; ordinary
    # conversation purposes still block dreams while dream_recall can see them.
    dream_pin_res = await hold_dispatch(
        content="梦里的核心准则",
        pinned=True,
        domain_key="dom_dream",
        xi_source_refs=["orig_dream_1"],
        origin="dream",
    )
    assert "钉选→" in dream_pin_res
    dream_bucket = next(
        b
        for b in await bm.list_all(include_archive=True)
        if b["metadata"].get("xi_domain_key") == "dom_dream"
    )
    assert dream_bucket["metadata"]["xi_origin"] == "dream"
    assert dream_bucket["metadata"]["xi_non_reality"] is True
    assert not dream_bucket["metadata"].get("dont_surface")
    assert evaluate_xi_visibility(
        dream_bucket,
        purpose="turn_reply",
        domain_key="dom_dream",
        strict_domain=True,
    ).allowed is False
    assert evaluate_xi_visibility(
        dream_bucket,
        purpose="dream_recall",
        domain_key="dom_dream",
        strict_domain=True,
    ).allowed is True


@pytest.mark.asyncio
async def test_om_hold_feel_and_pinned_explicitly_reject_operation_id(tmp_path: Path):
    bm, _ = _setup_runtime(tmp_path)
    src_bid = await bm.create(content="原始经历", tags=["日常"], importance=6)

    with pytest.raises(ToolInputError, match="CAPABILITY_UNAVAILABLE"):
        await hold_dispatch(
            content="一条情绪感受",
            feel=True,
            source_bucket=src_bid,
            operation_id="op_feel_m1_1",
            domain_key="dom_a",
        )

    with pytest.raises(ToolInputError, match="CAPABILITY_UNAVAILABLE"):
        await hold_dispatch(
            content="一条核心准则",
            pinned=True,
            operation_id="op_pinned_m1_1",
            domain_key="dom_a",
        )

    assert len(await bm.list_all(include_archive=True)) == 1


@pytest.mark.asyncio
async def test_om_hold_without_operation_id_does_not_write_receipts(tmp_path: Path):
    bm, buckets_dir = _setup_runtime(tmp_path)
    res = await hold_dispatch(
        content="普通记忆",
        meaning="普通保存",
        domain="日常",
        domain_key="dom_plain",
        xi_source_refs=["orig_plain_1"],
        origin="user_text",
    )
    assert "新建→" in res
    res2 = await hold_dispatch(
        content="普通记忆",
        meaning="普通保存补充",
        domain="日常",
        domain_key="dom_plain",
        xi_source_refs=["orig_plain_2"],
        origin="user_text",
    )
    assert "合并→" in res2

    db_path = buckets_dir / "_cognition" / "operation_receipts.sqlite3"
    if db_path.exists():
        import sqlite3

        with sqlite3.connect(str(db_path)) as conn:
            receipt_count = conn.execute(
                "SELECT COUNT(*) FROM om_operation_receipts"
            ).fetchone()[0]
        assert receipt_count == 0

    buckets = await bm.list_all(include_archive=True)
    assert len(buckets) == 1
    meta = buckets[0]["metadata"]
    assert meta["xi_domain_key"] == "dom_plain"
    assert set(meta["xi_source_refs"]) == {"orig_plain_1", "orig_plain_2"}


@pytest.mark.asyncio
async def test_breath_batch_visibility_queries_revocations_once(tmp_path: Path, monkeypatch):
    from ombrebrain.storage import operation_receipts
    from tools.breath.search import surface_search
    from tools.breath.surface import surface_default

    bm, _ = _setup_runtime(tmp_path)
    for i in range(4):
        await bm.create(
            content=f"批量过滤记忆 {i}",
            tags=["日常"],
            importance=6,
            domain=["日常"],
        )
    await bm.create(
        content="核心准则",
        tags=["日常"],
        importance=10,
        pinned=True,
        domain=["日常"],
    )

    calls = []
    real_peek = operation_receipts.peek_om_revoked_entries

    def counting_peek(buckets_dir):
        calls.append(str(buckets_dir))
        return real_peek(buckets_dir)

    monkeypatch.setattr(
        operation_receipts, "peek_om_revoked_entries", counting_peek
    )
    monkeypatch.setattr("tools.breath.surface.random.random", lambda: 1.0)

    default_out = await surface_default(
        max_results=10,
        max_tokens=20_000,
        tag_filter=[],
    )
    assert "核心准则" in default_out
    assert len(calls) == 1

    calls.clear()
    search_out = await surface_search(
        query="批量过滤记忆",
        max_results=10,
        max_tokens=20_000,
        domain="",
        valence=-1,
        arousal=-1,
        tag_filter=[],
    )
    assert "批量过滤记忆" in search_out
    assert len(calls) == 1
