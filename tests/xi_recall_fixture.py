"""Synthetic-data ASGI harness for the OM ``POST /api/xi/recall`` endpoint.

This fixture is intentionally isolated: it writes only synthetic Markdown
buckets below the caller's temporary directory, never imports ``server`` and
never contacts a model, embedding provider, webhook or existing vault.

Usage::

    from tests.xi_recall_fixture import build_xi_recall_asgi_fixture

    fixture = build_xi_recall_asgi_fixture(tmp_path / "vault", monkeypatch=mp)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=fixture.app),
        base_url="http://fixture.test",
    ) as client:
        response = await client.post(
            "/api/xi/recall",
            headers={"Authorization": f"Bearer {fixture.token}"},
            json={"query": "西湖"},
        )

The token is a synthetic local-test string, not a credential.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import frontmatter
from starlette.applications import Starlette
from starlette.routing import Route

import web.buckets as buckets_web
from bucket_manager import BucketManager

SYNTHETIC_TOKEN = "xi-recall-asgi-synthetic-token-" + "x" * 12

SYNTHETIC_IDS = {
    "visible_tea": "xi-tea-visible",
    "visible_bike": "xi-bike-visible",
    "muted": "xi-muted-hidden",
    "digested": "xi-digested-hidden",
    "core_pinned": "xi-core-pinned",
    "archived": "xi-archived-hidden",
}

SYNTHETIC_QUOTES = {
    "visible_tea": "周末在西湖边喝茶，记得带一本旧书。",
    "visible_bike": "明天要修自行车链条。",
    "muted": "西湖边那家茶馆已经关门了。",
    "digested": "西湖醋鱼的做法已经记住了。",
    "core_pinned": "西湖散步时说过的话要算数。",
    "archived": "西湖旧档案不该浮现。",
}

# Expected recall IDs for queries that acceptance can use directly.
# ``xi-core-pinned`` is pinned/permanent but also digested, so the recall
# endpoint's strict hidden-flag filter must exclude it.
EXPECTED_IDS_BY_QUERY = {
    "西湖": {"xi-tea-visible"},
    "喝茶": {"xi-tea-visible"},
    "自行车": {"xi-bike-visible"},
    "zzzz-no-synthetic-match": set(),
}


class _RouteCollector:
    def __init__(self) -> None:
        self.routes: dict[tuple[str, str], Any] = {}

    def custom_route(self, path: str, methods):
        def decorator(handler):
            for method in methods:
                self.routes[(str(method).upper(), path)] = handler
            return handler

        return decorator


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")


def synthetic_config(buckets_dir: str | Path) -> dict[str, Any]:
    root = os.path.realpath(str(buckets_dir))
    for name in ("permanent", "dynamic", "archive", "feel", "plans", "letters"):
        os.makedirs(os.path.join(root, name), exist_ok=True)
    return {
        "buckets_dir": root,
        "matching": {"fuzzy_threshold": 50, "max_results": 10},
        "wikilink": {"enabled": False},
        "scoring_weights": {
            "topic_relevance": 4.0,
            "emotion_resonance": 2.0,
            "time_proximity": 1.5,
            "importance": 1.0,
            "content_weight": 1.0,
        },
        "decay": {
            "lambda": 0.05,
            "threshold": 0.3,
            "check_interval_hours": 24,
            "emotion_weights": {"base": 1.0, "arousal_boost": 0.8},
        },
        "dehydration": {
            "api_key": "synthetic-unused",
            "base_url": "",
            "model": "",
        },
        "embedding": {
            "api_key": "",
            "base_url": "",
            "model": "",
            "enabled": False,
        },
    }


def _bucket_document(bucket_id: str, content: str, **metadata: Any) -> str:
    now = _now_iso()
    base = {
        "id": bucket_id,
        "name": bucket_id,
        "type": "dynamic",
        "domain": ["生活"],
        "tags": ["合成测试"],
        "created": now,
        "last_active": now,
        "importance": 6,
        "valence": 0.5,
        "arousal": 0.3,
        "activation_count": 0,
        "resolved": False,
    }
    base.update(metadata)
    return frontmatter.dumps(frontmatter.Post(content, **base))


def _write_bucket(root: str, relative_dir: str, bucket_id: str, content: str, **metadata: Any) -> None:
    directory = os.path.join(root, relative_dir)
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{bucket_id}.md")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(_bucket_document(bucket_id, content, **metadata))


def seed_synthetic_vault(buckets_dir: str | Path) -> dict[str, str]:
    """Create a small deterministic synthetic vault and return semantic IDs."""
    root = os.path.realpath(str(buckets_dir))
    synthetic_config(root)
    ids = dict(SYNTHETIC_IDS)
    quotes = SYNTHETIC_QUOTES
    _write_bucket(
        root,
        os.path.join("dynamic", "生活"),
        ids["visible_tea"],
        quotes["visible_tea"],
        name="西湖茶",
        tags=["日常"],
        importance=8,
        activation_count=2,
        valence=0.7,
        arousal=0.4,
    )
    _write_bucket(
        root,
        os.path.join("dynamic", "生活"),
        ids["visible_bike"],
        quotes["visible_bike"],
        name="修车",
        tags=["日常"],
        importance=5,
    )
    _write_bucket(
        root,
        os.path.join("dynamic", "生活"),
        ids["muted"],
        quotes["muted"],
        name="静音茶馆",
        tags=["日常"],
        importance=9,
        dont_surface=True,
    )
    _write_bucket(
        root,
        os.path.join("dynamic", "生活"),
        ids["digested"],
        quotes["digested"],
        name="消化菜谱",
        tags=["日常"],
        importance=9,
        digested=True,
    )
    _write_bucket(
        root,
        os.path.join("permanent", "生活"),
        ids["core_pinned"],
        quotes["core_pinned"],
        name="核心约定",
        tags=["日常"],
        type="permanent",
        pinned=True,
        digested=True,
        importance=10,
        activation_count=4,
    )
    _write_bucket(
        root,
        os.path.join("archive", "生活"),
        ids["archived"],
        quotes["archived"],
        name="旧档案",
        type="archived",
        deleted_at=_now_iso(),
        importance=9,
    )
    return ids


@dataclass
class XiRecallAsgiFixture:
    app: Starlette
    token: str
    buckets_dir: str
    config: dict[str, Any] = field(default_factory=dict)
    ids: dict[str, str] = field(default_factory=dict)
    bucket_mgr: BucketManager | None = None


def build_xi_recall_asgi_fixture(
    buckets_dir: str | Path,
    *,
    token: str = SYNTHETIC_TOKEN,
    monkeypatch: Any = None,
    seed: bool = True,
) -> XiRecallAsgiFixture:
    """Build a real Starlette ASGI app around the registered recall handler.

    ``monkeypatch`` is optional; pass pytest's monkeypatch to restore
    ``OMBRE_MCP_SERVICE_TOKEN`` and ``web._shared.bucket_mgr`` after the test.
    """
    root = os.path.realpath(str(buckets_dir))
    os.makedirs(root, exist_ok=True)
    config = synthetic_config(root)
    ids = seed_synthetic_vault(root) if seed else dict(SYNTHETIC_IDS)
    manager = BucketManager(config, embedding_engine=None)
    if monkeypatch is not None:
        monkeypatch.setenv("OMBRE_MCP_SERVICE_TOKEN", token)
        monkeypatch.setattr(buckets_web.sh, "bucket_mgr", manager)
        monkeypatch.setattr(buckets_web.sh, "config", config)
    else:
        os.environ["OMBRE_MCP_SERVICE_TOKEN"] = token
        buckets_web.sh.bucket_mgr = manager
        buckets_web.sh.config = config
    collector = _RouteCollector()
    buckets_web.register(collector)
    handler = collector.routes[("POST", "/api/xi/recall")]
    app = Starlette(routes=[Route("/api/xi/recall", handler, methods=["POST"])])
    return XiRecallAsgiFixture(
        app=app,
        token=token,
        buckets_dir=root,
        config=config,
        ids=ids,
        bucket_mgr=manager,
    )
