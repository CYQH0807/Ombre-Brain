"""Extra validation for the 20000 star cap and _affinity_meta port."""

import json

import pytest

import web.buckets as buckets_web
from tools.breath._verbatim import _affinity_meta, render_stored_bucket


class FakeMCP:
    def __init__(self):
        self.routes = {}

    def custom_route(self, path, methods):
        def decorator(handler):
            for method in methods:
                self.routes[(method, path)] = handler
            return handler

        return decorator


class Request:
    def __init__(self, *, bucket_id="", token=None):
        self.path_params = {"bucket_id": bucket_id}
        self.headers = {
            "Authorization": f"Bearer {token}" if token is not None else "",
        }


class FakeBucketManager:
    def __init__(self, buckets):
        self.buckets = list(buckets)

    async def get(self, bucket_id):
        return next((bucket for bucket in self.buckets if bucket["id"] == bucket_id), None)

    async def list_all(self, *, include_archive=False):
        assert include_archive is True
        return list(self.buckets)


class FakeDecayEngine:
    def calculate_score(self, metadata):
        return metadata.get("test_score", 0.0)


def _payload(response):
    return json.loads(response.body.decode("utf-8"))


def _install(monkeypatch, buckets):
    token = "local-sidecar-token-" + "x" * 20
    monkeypatch.setenv("OMBRE_MCP_SERVICE_TOKEN", token)
    monkeypatch.setattr(buckets_web.sh, "bucket_mgr", FakeBucketManager(buckets), raising=False)
    monkeypatch.setattr(buckets_web.sh, "decay_engine", FakeDecayEngine(), raising=False)
    mcp = FakeMCP()
    buckets_web.register(mcp)
    return mcp, token


@pytest.mark.asyncio
async def test_sidecar_bucket_map_caps_stars_at_20000_and_keeps_true_total(monkeypatch):
    buckets = [
        {
            "id": f"b{index:05d}",
            "metadata": {"name": f"n{index}", "test_score": float(index)},
            "content": "not returned",
        }
        for index in range(20_001)
    ]
    mcp, token = _install(monkeypatch, buckets)

    assert buckets_web._SIDECAR_BUCKET_MAP_MAX_STARS == 20_000
    response = await mcp.routes[("GET", "/api/bucket-map")](Request(token=token))
    payload = _payload(response)

    assert response.status_code == 200
    assert payload["total"] == 20_001
    assert len(payload["stars"]) == 20_000
    assert payload["stars"][0]["id"] == "b20000"
    assert payload["stars"][-1]["id"] == "b00001"
    assert all(star["id"] != "b00000" for star in payload["stars"])


def test_affinity_meta_is_inserted_after_metadata_header():
    bucket = {
        "id": "b1",
        "metadata": {
            "domain": ["生活", "工作"],
            "tags": ["日常", " 心情 ", ""],
        },
        "content": "今天散步",
    }

    assert _affinity_meta(bucket) == " [domain:生活,工作] [tags:日常,心情]"
    rendered, _ = render_stored_bucket(bucket, "[bucket_id:b1]")
    assert rendered == "[bucket_id:b1] [domain:生活,工作] [tags:日常,心情]\n今天散步"


def test_affinity_meta_handles_commas_strings_and_absent_values():
    assert _affinity_meta(
        {"metadata": {"domain": "生活, 工作", "tags": ("日常", "心情")}}
    ) == " [domain:生活,工作] [tags:日常,心情]"
    assert _affinity_meta({"metadata": {}}) == ""
    assert _affinity_meta({}) == ""

    rendered, _ = render_stored_bucket(
        {"id": "b2", "metadata": {}, "content": "正文"}, "[bucket_id:b2]"
    )
    assert rendered == "[bucket_id:b2]\n正文"
