"""Targeted tests for the local sidecar ``POST /api/xi/recall`` endpoint."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import httpx
import pytest
from starlette.applications import Starlette
from starlette.routing import Route

import web.buckets as buckets_web
from tests.xi_recall_fixture import (
    EXPECTED_IDS_BY_QUERY,
    SYNTHETIC_QUOTES,
    build_xi_recall_asgi_fixture,
)

_ENDPOINT = "/api/xi/recall"


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _client(app: Starlette) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://xi-recall.test",
    )


@pytest.fixture
def xi_recall_asgi(tmp_path, monkeypatch):
    return build_xi_recall_asgi_fixture(
        tmp_path / "synthetic-vault",
        monkeypatch=monkeypatch,
    )


class _Collector:
    def __init__(self) -> None:
        self.routes: dict[tuple[str, str], Any] = {}

    def custom_route(self, path: str, methods):
        def decorator(handler):
            for method in methods:
                self.routes[(str(method).upper(), path)] = handler
            return handler

        return decorator


def _build_app_for_manager(monkeypatch, manager, token: str = "synthetic-test-token-" + "y" * 16):
    monkeypatch.setenv("OMBRE_MCP_SERVICE_TOKEN", token)
    monkeypatch.setattr(buckets_web.sh, "bucket_mgr", manager)
    collector = _Collector()
    buckets_web.register(collector)
    handler = collector.routes[("POST", _ENDPOINT)]
    app = Starlette(routes=[Route(_ENDPOINT, handler, methods=["POST"])])
    return app, token


class _FakeManager:
    def __init__(self, buckets, *, results=None):
        self.buckets = list(buckets)
        self.results = list(buckets) if results is None else list(results)
        self.list_calls = []
        self.search_calls = []

    async def list_all(self, *, include_archive=False):
        self.list_calls.append(include_archive)
        return list(self.buckets)

    async def search(self, query, **kwargs):
        self.search_calls.append((query, kwargs))
        return list(self.results)


def _bucket(bucket_id, content="合成记忆正文。", **metadata):
    base = {
        "name": str(bucket_id),
        "type": "dynamic",
        "domain": ["生活"],
        "tags": ["日常"],
        "importance": 7,
        "created": "2026-12-20T10:00:00",
        "last_active": "2026-12-20T10:00:00",
        "activation_count": 1,
    }
    base.update(metadata)
    return {"id": bucket_id, "metadata": base, "content": content}


def _snapshot_tree(root: Path) -> dict[str, tuple[str, int, int]]:
    snapshot = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        stat = path.stat()
        snapshot[str(path.relative_to(root))] = (
            hashlib.sha256(path.read_bytes()).hexdigest(),
            stat.st_size,
            stat.st_mtime_ns,
        )
    return snapshot


@pytest.mark.asyncio
async def test_xi_recall_reuses_sidecar_auth(xi_recall_asgi, monkeypatch):
    fx = xi_recall_asgi
    async with _client(fx.app) as client:
        malformed = await client.post(
            _ENDPOINT,
            content=b"{not-json",
            headers={"Content-Type": "application/json"},
        )
        assert malformed.status_code == 401
        assert malformed.json() == {"error": "Unauthorized"}

        for headers in (
            {},
            _auth(fx.token[:-1]),
            _auth(fx.token + "x"),
            _auth("wrong-" + "x" * 32),
            {"Authorization": f"Basic {fx.token}"},
        ):
            response = await client.post(_ENDPOINT, headers=headers, json={"query": "西湖"})
            assert response.status_code == 401
            assert response.json() == {"error": "Unauthorized"}
            assert fx.token not in response.text

    # Existing sidecar auth requires a configured token of at least 32 chars.
    monkeypatch.setenv("OMBRE_MCP_SERVICE_TOKEN", "short-synthetic")
    async with _client(fx.app) as client:
        response = await client.post(
            _ENDPOINT,
            headers=_auth("short-synthetic"),
            json={"query": "西湖"},
        )
        assert response.status_code == 401
        assert response.json() == {"error": "Unauthorized"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": ""},
        {"query": "   "},
        {"query": None},
        {"query": 123},
        {"query": ["西湖"]},
        {"query": "x" * 501},
        {"query": "西湖", "limit": 0},
        {"query": "西湖", "limit": 9},
        {"query": "西湖", "limit": -1},
        {"query": "西湖", "limit": True},
        {"query": "西湖", "limit": False},
        {"query": "西湖", "limit": 1.0},
        {"query": "西湖", "limit": "3"},
        {"query": "西湖", "limit": None},
        {"query": "西湖", "mode": "manual"},
        {"query": "西湖", "mode": "automatic"},
        {"query": "西湖", "tool": "breath"},
        {"query": "西湖", "purpose": "automatic"},
        {"query": "西湖", "url": "http://127.0.0.1:9/leak"},
        {"query": "西湖", "limit": 2, "mode": "automatic"},
    ],
)
async def test_xi_recall_rejects_invalid_requests(xi_recall_asgi, payload):
    fx = xi_recall_asgi
    async with _client(fx.app) as client:
        response = await client.post(_ENDPOINT, headers=_auth(fx.token), json=payload)
    assert response.status_code == 400
    assert response.json() == {"error": "invalid request"}
    assert fx.token not in response.text
    assert "127.0.0.1" not in response.text
    if isinstance(payload.get("query"), str) and payload["query"]:
        assert payload["query"] not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"{",
        b"[]",
        b"null",
        b'"query"',
        b"123",
        b"true",
    ],
)
async def test_xi_recall_rejects_malformed_json_without_echo(xi_recall_asgi, raw):
    fx = xi_recall_asgi
    async with _client(fx.app) as client:
        response = await client.post(
            _ENDPOINT,
            headers={**_auth(fx.token), "Content-Type": "application/json"},
            content=raw,
        )
    assert response.status_code == 400
    assert response.json() == {"error": "invalid request"}
    assert fx.token not in response.text


@pytest.mark.asyncio
async def test_xi_recall_rejects_oversized_json_body(xi_recall_asgi):
    fx = xi_recall_asgi
    padding = "Z" * 20_000
    huge = json.dumps({"query": "西湖", "padding": padding}).encode("utf-8")

    async def chunked_body():
        yield b'{"query":"' + b"x" * 9_000
        yield b"x" * 9_000 + b'"}'

    async with _client(fx.app) as client:
        declared = await client.post(
            _ENDPOINT,
            headers={**_auth(fx.token), "Content-Type": "application/json"},
            content=huge,
        )
        chunked = await client.post(
            _ENDPOINT,
            headers={**_auth(fx.token), "Content-Type": "application/json"},
            content=chunked_body(),
        )
        # Exactly at the 16 KiB body cap is still accepted (JSON whitespace).
        valid = json.dumps({"query": "喝茶"}).encode("utf-8")
        padded = b" " * (buckets_web._XI_RECALL_MAX_BODY_BYTES - len(valid)) + valid
        boundary = await client.post(
            _ENDPOINT,
            headers={**_auth(fx.token), "Content-Type": "application/json"},
            content=padded,
        )
    for response in (declared, chunked):
        assert response.status_code == 413
        assert response.json() == {"error": "request too large"}
        assert padding not in response.text
        assert "x" * 100 not in response.text
        assert fx.token not in response.text
    assert boundary.status_code == 200
    assert [item["id"] for item in boundary.json()["items"]] == [fx.ids["visible_tea"]]


@pytest.mark.asyncio
async def test_xi_recall_rejects_query_string_parameters(xi_recall_asgi):
    fx = xi_recall_asgi
    async with _client(fx.app) as client:
        response = await client.post(
            _ENDPOINT + "?mode=automatic&url=http://127.0.0.1:9",
            headers=_auth(fx.token),
            json={"query": "西湖"},
        )
    assert response.status_code == 400
    assert response.json() == {"error": "invalid request"}


@pytest.mark.asyncio
async def test_xi_recall_accepts_valid_boundaries(xi_recall_asgi):
    fx = xi_recall_asgi
    async with _client(fx.app) as client:
        padded = await client.post(
            _ENDPOINT,
            headers=_auth(fx.token),
            json={"query": "  喝茶  ", "limit": 1},
        )
        boundary = await client.post(
            _ENDPOINT,
            headers=_auth(fx.token),
            json={"query": "x" * 500, "limit": 8},
        )
        max_limit = await client.post(
            _ENDPOINT,
            headers=_auth(fx.token),
            json={"query": "西湖", "limit": 8},
        )
    assert padded.status_code == 200
    assert [item["id"] for item in padded.json()["items"]] == [fx.ids["visible_tea"]]
    assert boundary.status_code == 200
    assert boundary.json() == {"items": []}
    assert max_limit.status_code == 200
    assert {item["id"] for item in max_limit.json()["items"]} == EXPECTED_IDS_BY_QUERY["西湖"]


@pytest.mark.asyncio
async def test_xi_recall_returns_relevant_raw_memory_items(xi_recall_asgi):
    fx = xi_recall_asgi
    async with _client(fx.app) as client:
        response = await client.post(
            _ENDPOINT,
            headers=_auth(fx.token),
            json={"query": "西湖", "limit": 6},
        )
        unrelated = await client.post(
            _ENDPOINT,
            headers=_auth(fx.token),
            json={"query": "zzzz-no-synthetic-match"},
        )
    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {"items"}
    items = payload["items"]
    assert {item["id"] for item in items} == EXPECTED_IDS_BY_QUERY["西湖"]
    for item in items:
        assert set(item) == {"id", "text"}
        assert item["id"] and len(item["id"]) <= 128
        assert item["text"] and len(item["text"]) <= 16_000
    texts = {item["id"]: item["text"] for item in items}
    # Raw stored content, not rendered headers or stripped display text.
    assert texts[fx.ids["visible_tea"]] == SYNTHETIC_QUOTES["visible_tea"]
    assert fx.ids["core_pinned"] not in texts
    assert SYNTHETIC_QUOTES["core_pinned"] not in response.text
    assert "[bucket_id:" not in response.text
    assert "=== ombre:result-ids ===" not in response.text
    assert unrelated.status_code == 200
    assert unrelated.json() == {"items": []}


@pytest.mark.asyncio
async def test_xi_recall_uses_internal_search_and_automatic_policy(monkeypatch):
    buckets = [
        _bucket("visible"),
        _bucket("core", pinned=True, type="permanent"),
        _bucket("anchor", anchor=True),
        _bucket("protected", protected=True),
        _bucket("resolved", resolved=True),
        _bucket("muted", dont_surface=True),
        _bucket("muted-string", dont_surface="true"),
        _bucket("digested", digested=True),
        _bucket("archived", type="archived"),
        _bucket("deleted", deleted_at="2026-12-01T00:00:00"),
        _bucket("tombstone", tombstone=True),
        _bucket("tombstone-type", type="tombstone"),
        _bucket("feel", type="feel"),
        _bucket("plan", type="plan"),
        _bucket("letter", type="letter"),
        _bucket("self", type="self"),
        _bucket("i", type="i"),
        _bucket("uppercase-feel", type=" FEEL "),
        _bucket("letter-source", source_tool="letter"),
        _bucket("letter-tag", tags=["__letter__"]),
    ]
    manager = _FakeManager(buckets)
    app, token = _build_app_for_manager(monkeypatch, manager)
    async with _client(app) as client:
        response = await client.post(
            _ENDPOINT,
            headers=_auth(token),
            json={"query": "  合成记忆  ", "limit": 8},
        )
    assert response.status_code == 200
    items = response.json()["items"]
    assert {item["id"] for item in items} == {
        "visible",
        "core",
        "anchor",
        "protected",
        "resolved",
    }
    hidden = {
        "muted",
        "muted-string",
        "digested",
        "archived",
        "deleted",
        "tombstone",
        "tombstone-type",
        "feel",
        "plan",
        "letter",
        "self",
        "i",
        "uppercase-feel",
        "letter-source",
        "letter-tag",
    }
    assert hidden.isdisjoint({item["id"] for item in items})
    assert all(
        item["text"] == "合成记忆正文。"
        for item in items
        if item["id"] in {b["id"] for b in buckets}
    )

    assert manager.list_calls == [False]
    assert len(manager.search_calls) == 1
    query, kwargs = manager.search_calls[0]
    assert query == "合成记忆"
    assert kwargs["include_archive"] is False
    assert kwargs["vector_scores"] == {}
    assert "mode" not in kwargs
    assert kwargs["limit"] >= 8
    assert hidden.isdisjoint(kwargs["allowed_bucket_ids"])
    assert {"visible", "core", "anchor", "protected", "resolved"} <= set(
        kwargs["allowed_bucket_ids"]
    )


@pytest.mark.asyncio
async def test_xi_recall_strictly_hides_flagged_memories_even_when_protected(monkeypatch):
    from ombrebrain.policy.surfacing import SurfacePolicyVM

    buckets = [
        _bucket("plain"),
        _bucket("pinned", pinned=True, type="permanent"),
        _bucket("protected", protected=True),
        _bucket("anchor", anchor=True),
        _bucket("pinned-digested", pinned=True, type="permanent", digested=True),
        _bucket("permanent-digested", type="permanent", digested=True),
        _bucket("protected-digested", protected=True, digested=True),
        _bucket("anchor-digested", anchor=True, digested=True),
        _bucket("pinned-protected-digested", pinned=True, protected=True, digested=True),
        _bucket("anchor-protected-digested", anchor=True, protected=True, digested=True),
        _bucket("pinned-muted", pinned=True, type="permanent", dont_surface=True),
        _bucket("protected-muted", protected=True, dont_surface=True),
        _bucket("anchor-muted", anchor=True, dont_surface=True),
        _bucket("protected-pinned-muted", protected=True, pinned=True, dont_surface=True),
        _bucket("pinned-string-digested", pinned=True, type="permanent", digested=" TRUE "),
        _bucket("protected-string-muted", protected=True, dont_surface="yes"),
        _bucket(
            "pinned-false-flags",
            pinned=True,
            type="permanent",
            digested=False,
            dont_surface=False,
        ),
        _bucket(
            "protected-false-strings",
            protected=True,
            digested="false",
            dont_surface="0",
        ),
    ]
    manager = _FakeManager(buckets)
    app, token = _build_app_for_manager(monkeypatch, manager)
    async with _client(app) as client:
        response = await client.post(
            _ENDPOINT,
            headers=_auth(token),
            json={"query": "记忆", "limit": 8},
        )
    assert response.status_code == 200
    returned = {item["id"] for item in response.json()["items"]}
    assert returned == {
        "plain",
        "pinned",
        "protected",
        "anchor",
        "pinned-false-flags",
        "protected-false-strings",
    }
    hidden = {
        "pinned-digested",
        "permanent-digested",
        "protected-digested",
        "anchor-digested",
        "pinned-protected-digested",
        "anchor-protected-digested",
        "pinned-muted",
        "protected-muted",
        "anchor-muted",
        "protected-pinned-muted",
        "pinned-string-digested",
        "protected-string-muted",
    }
    assert hidden.isdisjoint(returned)
    _query, kwargs = manager.search_calls[0]
    assert hidden.isdisjoint(kwargs["allowed_bucket_ids"])
    assert returned <= set(kwargs["allowed_bucket_ids"])

    # The shared surface policy keeps its existing automatic-mode exemption;
    # only /api/xi/recall applies the stricter hidden-flag boundary.
    policy = SurfacePolicyVM.default()
    assert (
        policy.evaluate_bucket(
            _bucket("policy-core", pinned=True, type="permanent", digested=True),
            mode="automatic",
        ).allowed
        is True
    )
    assert (
        policy.evaluate_bucket(
            _bucket("policy-muted", pinned=True, dont_surface=True),
            mode="automatic",
        ).allowed
        is False
    )


@pytest.mark.asyncio
async def test_xi_recall_filters_post_search_and_enforces_response_shape(monkeypatch):
    long_id = "i" * 128
    buckets = [
        _bucket(long_id, "字" * 16_000),
        _bucket("too-long-text", "文" * 16_001),
        _bucket("duplicate", "第一条"),
        _bucket("duplicate", "第二条"),
        _bucket("ok.id-1_x", "合法标点 ID"),
        {"metadata": {}, "content": "缺少 ID [bucket_id:inferred-id]"},
        {"id": 123, "metadata": {}, "content": "非字符串 ID"},
        {"id": "", "metadata": {}, "content": "空 ID"},
        {"id": "   ", "metadata": {}, "content": "空白 ID"},
        {"id": "x" * 129, "metadata": {}, "content": "超长 ID"},
        {"id": "bad id", "metadata": {}, "content": "空格 ID"},
        {"id": "../escape", "metadata": {}, "content": "路径 ID"},
        {"id": "line\nbreak", "metadata": {}, "content": "换行 ID"},
        {"id": "中文id", "metadata": {}, "content": "非 ASCII ID"},
        {"id": ".", "metadata": {}, "content": "点 ID"},
        {"id": "..", "metadata": {}, "content": "双点 ID"},
        {"id": "missing-content", "metadata": {}},
        {"id": "non-string-content", "metadata": {}, "content": 123},
        {"id": "empty-content", "metadata": {}, "content": ""},
        {"id": "whitespace-content", "metadata": {}, "content": " \n\t "},
        _bucket("hidden", dont_surface=True),
        _bucket("hidden-digested", digested=True),
        _bucket("after-hidden", "过滤后补位"),
    ]
    manager = _FakeManager(buckets, results=buckets)
    # list_all deliberately omits one hidden bucket so post-search filtering is
    # exercised on the search results as well.
    manager.buckets = [b for b in buckets if b.get("id") != "hidden-digested"]
    app, token = _build_app_for_manager(monkeypatch, manager)
    async with _client(app) as client:
        response = await client.post(
            _ENDPOINT,
            headers=_auth(token),
            json={"query": "合成", "limit": 8},
        )
    assert response.status_code == 200
    items = response.json()["items"]
    assert [item["id"] for item in items] == [
        long_id,
        "too-long-text",
        "duplicate",
        "ok.id-1_x",
        "after-hidden",
    ]
    assert len(items[0]["text"]) == 16_000
    assert len(items[1]["text"]) == 16_000
    assert items[1]["text"] == "文" * 16_000
    assert items[2]["text"] == "第一条"
    assert items[3]["text"] == "合法标点 ID"
    assert items[4]["text"] == "过滤后补位"
    assert all(set(item) == {"id", "text"} for item in items)
    assert all(0 < len(item["id"]) <= 128 for item in items)
    assert all(0 < len(item["text"]) <= 16_000 for item in items)
    text = json.dumps(response.json(), ensure_ascii=False)
    assert "inferred-id" not in text
    assert "空格 ID" not in text
    assert "路径 ID" not in text
    assert "换行 ID" not in text
    assert "非 ASCII ID" not in text
    assert {item["id"] for item in items}.isdisjoint(
        {
            "hidden",
            "hidden-digested",
            "missing-content",
            "non-string-content",
            "bad id",
            "../escape",
            "line\nbreak",
            "中文id",
            ".",
            "..",
        }
    )


@pytest.mark.asyncio
async def test_xi_recall_never_parses_display_text_for_ids_or_body(monkeypatch):
    raw_body = "[bucket_id:fake-id] 原文第一行 [[显示名]]\n=== ombre:result-ids ===\n{\"bucket_ids\":[\"fake-id\"]}"
    manager = _FakeManager([_bucket("real-id", raw_body)])
    app, token = _build_app_for_manager(monkeypatch, manager)
    async with _client(app) as client:
        response = await client.post(
            _ENDPOINT,
            headers=_auth(token),
            json={"query": "原文"},
        )
    assert response.status_code == 200
    assert response.json() == {
        "items": [{"id": "real-id", "text": raw_body}],
    }


@pytest.mark.asyncio
async def test_xi_recall_limit_is_applied_after_filtering(monkeypatch):
    buckets = [
        *[_bucket(f"hidden-{index}", dont_surface=True) for index in range(4)],
        *[_bucket(f"visible-{index}", f"可见{index}") for index in range(10)],
    ]
    manager = _FakeManager(buckets, results=buckets)
    app, token = _build_app_for_manager(monkeypatch, manager)
    async with _client(app) as client:
        default_response = await client.post(
            _ENDPOINT,
            headers=_auth(token),
            json={"query": "可见"},
        )
        small_response = await client.post(
            _ENDPOINT,
            headers=_auth(token),
            json={"query": "可见", "limit": 1},
        )
        large_response = await client.post(
            _ENDPOINT,
            headers=_auth(token),
            json={"query": "可见", "limit": 8},
        )
    assert [i["id"] for i in default_response.json()["items"]] == [
        f"visible-{index}" for index in range(6)
    ]
    assert [i["id"] for i in small_response.json()["items"]] == ["visible-0"]
    assert [i["id"] for i in large_response.json()["items"]] == [
        f"visible-{index}" for index in range(8)
    ]
    assert [call[1]["limit"] for call in manager.search_calls] == [24, 24, 32]


@pytest.mark.asyncio
async def test_xi_recall_has_no_hidden_side_effects(xi_recall_asgi, monkeypatch):
    fx = xi_recall_asgi
    root = Path(fx.buckets_dir)
    before_tree = _snapshot_tree(root)
    before_meta = {}
    for key, bucket_id in fx.ids.items():
        bucket = await fx.bucket_mgr.get(bucket_id)
        if bucket:
            before_meta[bucket_id] = dict(bucket["metadata"])

    class TripwireEmbedding:
        enabled = True

        def __init__(self):
            self.calls = []

        def _boom(self, name):
            self.calls.append(name)
            raise AssertionError(f"embedding call must not happen: {name}")

        async def search_similar(self, *args, **kwargs):
            return self._boom("search_similar")

        async def search_similar_strict(self, *args, **kwargs):
            return self._boom("search_similar_strict")

        async def generate_and_store(self, *args, **kwargs):
            return self._boom("generate_and_store")

    embedding = TripwireEmbedding()
    fx.bucket_mgr.embedding_engine = embedding
    monkeypatch.setattr(buckets_web.sh, "embedding_engine", embedding)

    class TripwireDeletionRequests:
        touched = False

        async def render_pending_batch(self):
            self.touched = True
            raise AssertionError("deletion notifications must not be consumed")

        def status_snapshot(self):
            self.touched = True
            raise AssertionError("deletion requests must not be touched")

        def status(self, *_args, **_kwargs):
            self.touched = True
            raise AssertionError("deletion requests must not be touched")

    deletion = TripwireDeletionRequests()
    monkeypatch.setattr(buckets_web.sh, "deletion_requests", deletion)

    webhook_calls = []

    async def webhook_tripwire(*args, **kwargs):
        webhook_calls.append((args, kwargs))
        raise AssertionError("webhook must not fire")

    try:
        import tools._runtime as rt

        monkeypatch.setattr(rt, "fire_webhook", webhook_tripwire, raising=False)
    except Exception:
        rt = None

    random_calls = []

    def random_tripwire(*args, **kwargs):
        random_calls.append((args, kwargs))
        raise AssertionError("random association must not be used")

    monkeypatch.setattr(random, "sample", random_tripwire)
    monkeypatch.setattr(random, "randint", random_tripwire)
    monkeypatch.setattr(random, "choice", random_tripwire)

    class TripwireDecay:
        def calculate_score(self, *args, **kwargs):
            raise AssertionError("decay/touch scoring must not be used")

    monkeypatch.setattr(buckets_web.sh, "decay_engine", TripwireDecay())

    async with _client(fx.app) as client:
        first = await client.post(
            _ENDPOINT,
            headers=_auth(fx.token),
            json={"query": "西湖", "limit": 6},
        )
        second = await client.post(
            _ENDPOINT,
            headers=_auth(fx.token),
            json={"query": "zzzz-no-synthetic-match"},
        )
        assert first.status_code == 200
        assert second.status_code == 200

    assert {item["id"] for item in first.json()["items"]} == EXPECTED_IDS_BY_QUERY["西湖"]
    assert second.json() == {"items": []}
    assert embedding.calls == []
    assert deletion.touched is False
    assert webhook_calls == []
    assert random_calls == []
    after_tree = _snapshot_tree(root)
    assert after_tree == before_tree
    assert not (root / ".autorecall").exists()
    assert not (root / ".human_deletion_requests.json").exists()
    for bucket_id, before in before_meta.items():
        after_bucket = await fx.bucket_mgr.get(bucket_id)
        if after_bucket:
            after = dict(after_bucket["metadata"])
            assert after.get("activation_count") == before.get("activation_count")
            assert after.get("last_active") == before.get("last_active")
            assert after.get("digested") == before.get("digested")
            assert after.get("dont_surface") == before.get("dont_surface")


@pytest.mark.asyncio
async def test_xi_recall_errors_are_generic_and_do_not_leak(monkeypatch):
    class ExplodingManager:
        def __init__(self):
            self.mode = "search"

        async def list_all(self, *, include_archive=False):
            if self.mode == "list":
                raise RuntimeError("raw-secret-internal-detail-token-abc")
            return [_bucket("visible")]

        async def search(self, query, **kwargs):
            raise RuntimeError("raw-secret-internal-detail-token-abc")

    manager = ExplodingManager()
    app, token = _build_app_for_manager(monkeypatch, manager)
    query = "秘密查询语句-不可回显"
    async with _client(app) as client:
        search_failure = await client.post(
            _ENDPOINT,
            headers=_auth(token),
            json={"query": query},
        )
        manager.mode = "list"
        list_failure = await client.post(
            _ENDPOINT,
            headers=_auth(token),
            json={"query": query},
        )
    for response in (search_failure, list_failure):
        assert response.status_code == 500
        assert response.json() == {"error": "internal error"}
        assert "raw-secret" not in response.text
        assert "Traceback" not in response.text
        assert query not in response.text
        assert token not in response.text
        assert "location" not in {key.lower() for key in response.headers}
        assert response.headers["content-type"].startswith("application/json")


@pytest.mark.asyncio
async def test_xi_recall_missing_manager_returns_empty_items(monkeypatch):
    app, token = _build_app_for_manager(monkeypatch, None)
    async with _client(app) as client:
        response = await client.post(
            _ENDPOINT,
            headers=_auth(token),
            json={"query": "西湖"},
        )
    assert response.status_code == 200
    assert response.json() == {"items": []}
