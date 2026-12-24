from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import redis
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from redis.exceptions import RedisError, TimeoutError as RedisTimeout

from splatops.api.app import create_app
from splatops.rag.chunker import chunk_markdown, load_knowledge_dir
from splatops.rag.hybrid import HashEmbedder, HybridSearchService
from splatops.repositories.cache import InMemoryTTLCache, RedisCache


KB = Path(__file__).resolve().parents[1] / "data" / "knowledge_base"
CHUNKS = chunk_markdown("## OOM\n显存溢出 OOM", "guide.md")
URL = "redis://127.0.0.1:6399/0"


def offline_app(tmp_path, **options):
    return create_app(
        database_url=f"sqlite:///{tmp_path / 'test.db'}", knowledge_dir=KB, qdrant_location=":memory:",
        checkpoints_path=tmp_path / "cp.db", reports_dir=tmp_path / "reports",
        embedder=HashEmbedder(), **options,
    )


@pytest.fixture
def clock(monkeypatch):
    now = Mock(return_value=100.0)
    monkeypatch.setattr("splatops.repositories.cache.time", SimpleNamespace(monotonic=now))
    return now


def test_memory_expiry_overwrite_and_atomic_version(clock):
    cache = InMemoryTTLCache()
    cache.set("same", "first", 1)
    cache.set("same", "second", 4)
    clock.return_value += 1
    cache.set("other", "value", 1)
    assert cache.get("same") == "second"
    with ThreadPoolExecutor(max_workers=8) as pool:
        versions = list(pool.map(lambda _: cache.bump_version(), range(100)))
    assert sorted(versions) == list(range(1, 101))
    assert cache.get_version() == 100
    assert cache.get("same") == "second"  # 切换版本不扫描或删除已有键。
    clock.return_value += 3
    assert cache.get("same") is None


def test_positive_and_empty_ttl_new_objects_and_counters(clock):
    cache = InMemoryTTLCache()
    with closing(HybridSearchService(load_knowledge_dir(KB), HashEmbedder(), cache=cache)) as service:
        service.rank_candidates = Mock(wraps=service.rank_candidates)
        assert service.cache_stats()["hit_rate"] == 0
        query, unrelated = "COLMAP 位姿漂移 重影", "明天杭州天气怎么样"
        original = service.search(query)
        cached = service.search("  " + query + "\n")
        assert original == cached and original[0] is not cached[0]
        cached[0].content = "调用方修改"
        assert service.search(query) == original
        assert service.search(unrelated) == []
        clock.return_value += 59
        assert service.search(unrelated) == []
        assert service.rank_candidates.call_count == 2
        clock.return_value += 1
        assert service.search(unrelated) == []
        assert service.search(query) == original
        assert service.rank_candidates.call_count == 3
        clock.return_value += 540
        assert service.search(query) == original
        assert service.rank_candidates.call_count == 4
        assert service.cache_stats() == {
            "backend": "memory", "kb_version": 0, "hits": 4, "misses": 4,
            "empty_hits": 1, "fallbacks": 0, "hit_rate": 0.5,
        }


def test_cache_key_separates_all_retrieval_settings():
    cache = InMemoryTTLCache()
    cache.set = Mock(wraps=cache.set)
    configs = [
        {}, {"min_score": 1.0}, {"deduplicate_sections": False}, {"embedder": HashEmbedder(128)},
        {"reranker": lambda q, hits: [0.8] * len(hits)},
        {"reranker": lambda q, hits: [0.9] * len(hits)},
    ]
    for config in configs:
        with closing(HybridSearchService(CHUNKS, cache=cache, **config)) as service:
            hits = service.search("显存溢出 OOM")
            assert bool(hits) == ("min_score" not in config)
            assert service.cache_stats()["misses"] == 1
    with closing(HybridSearchService(CHUNKS, cache=cache)) as reader:
        assert reader.search("显存溢出 OOM")
        assert reader.cache_stats()["hits"] == 1
        reader.search("显存溢出 OOM", top_k=1)
        reader.search("OOM")
        cache.bump_version()
        reader.search("显存溢出 OOM")
        assert reader.cache_stats()["misses"] == 3
    keys = [call.args[0] for call in cache.set.call_args_list]
    assert len(keys) == len(set(keys)) == len(configs) + 3
    assert len({len(k) for k in keys}) == 1 and all("OOM" not in k for k in keys)


def test_late_rerank_does_not_write_to_new_generation():
    started, resume = Event(), Event()

    def rerank(query, hits):
        started.set()
        assert resume.wait(5)
        return [0.9 if h.doc_name == "new.md" else 0.6 for h in hits]

    with closing(HybridSearchService(CHUNKS, cache=InMemoryTTLCache(), reranker=rerank)) as service:
        with ThreadPoolExecutor(max_workers=1) as pool:
            previous = pool.submit(service.search, "OOM")
            assert started.wait(5)
            try:
                service.add_markdown("## OOM\n显存溢出 OOM 新方案", "new.md")
            finally:
                resume.set()
            assert previous.result(timeout=5)[0].doc_name == "guide.md"
        assert service.search("OOM")[0].doc_name == "new.md"
        assert service.cache_stats()["misses"] == 2


def test_redis_incr_and_shared_index_refresh(monkeypatch):
    # 两个独立服务通过同一个内存 Qdrant 模拟远程索引，Redis 协议由本地桩响应。
    data = {}
    client = Mock()
    client.get.side_effect = data.get
    client.set.side_effect = lambda k, v, ex: data.update({k: v})

    def incr(key):
        data[key] = int(data.get(key, 0)) + 1
        return data[key]

    client.incr.side_effect = incr
    monkeypatch.setattr(redis.Redis, "from_url", Mock(return_value=client))
    index = QdrantClient(location=":memory:")
    monkeypatch.setattr("splatops.rag.hybrid.QdrantClient", lambda location: index)
    # 上传后至少有三个文档，确保仅出现在一篇的词具有正 BM25 IDF。
    initial = CHUNKS + chunk_markdown("## COLMAP\n位姿漂移", "pose.md")
    with (
        closing(HybridSearchService(initial, qdrant_location="http://qdrant", cache=RedisCache(URL))) as writer,
        closing(HybridSearchService(initial, qdrant_location="http://qdrant", cache=RedisCache(URL))) as reader,
    ):
        assert reader.search("alignment_probe") == []
        assert client.set.call_args.kwargs == {"ex": 60}
        assert writer.search("alignment_probe") == []
        assert writer.cache_stats()["empty_hits"] == 1
        writer.add_markdown("## alignment_probe\nalignment_probe 标定", "new.md")
        client.incr.assert_called_once_with("splatops:rag:kb_version")
        expected = writer.search("alignment_probe")
        assert client.set.call_args.kwargs == {"ex": 600}
        reader.vector.reload_chunks = Mock(wraps=reader.vector.reload_chunks)
        assert reader.search("alignment_probe") == expected
        assert reader.cache_stats()["kb_version"] == 1
        reader.vector.reload_chunks.assert_not_called()

        # 第二个实例尚未刷新 BM25 便接到另一次上传，不能跳过第一个实例写入的内容。
        reader.add_markdown("## other_probe\nother_probe 曝光", "other.md")
        hit = reader.search("alignment_probe")[0]
        assert hit.doc_name == "new.md" and hit.bm25_rank == 1
        assert reader.cache_stats()["kb_version"] == 2
        reader.vector.reload_chunks.assert_called_once_with()
        assert writer.search("other_probe")[0].bm25_rank == 1


def test_failed_invalidation_bypasses_stale_entries_until_recovery():
    backend = InMemoryTTLCache()
    real_bump = backend.bump_version
    backend.bump_version = Mock(side_effect=RedisError("unavailable"))
    backend.get = Mock(wraps=backend.get)
    with closing(HybridSearchService([], cache=backend)) as service:
        assert service.search("OOM") == []
        service.add_markdown("## OOM\n显存溢出 OOM", "new.md")
        assert service.search("OOM")[0].doc_name == "new.md"
        assert service.cache_stats()["fallbacks"] == 2
        assert backend.get.call_count == 1
        backend.bump_version = real_bump
        assert service.search("OOM")[0].doc_name == "new.md"
        assert backend.get_version() == 1
        assert service.search("OOM")[0].doc_name == "new.md"
        assert service.cache_stats()["hits"] == 1


@pytest.mark.parametrize("failure", ["version", "read", "write", "invalid_json"])
def test_unavailable_redis_falls_back_without_500(tmp_path, monkeypatch, failure):
    client = Mock()
    client.get.side_effect = {
        "version": [RedisTimeout("timeout")], "read": [None, OSError("connection closed")],
        "write": [None, None], "invalid_json": [None, "invalid"],
    }[failure]
    if failure == "write":
        client.set.side_effect = RedisError("write failed")
    connect = Mock(return_value=client)
    monkeypatch.setattr(redis.Redis, "from_url", connect)
    monkeypatch.setenv("REDIS_URL", URL)
    with TestClient(offline_app(tmp_path)) as api:
        result = api.get("/knowledge/search", params={"query": "COLMAP 位姿漂移 重影"})
        assert result.status_code == 200 and "COLMAP 位姿漂移" in result.json()[0]["section_title"]
        stats = api.get("/knowledge/cache/stats").json()
        assert stats["backend"] == "redis"
        assert stats["fallbacks"] == stats["misses"] == 1 and stats["hits"] == 0
        if failure != "write":
            client.set.assert_not_called()
    connect.assert_called_once_with(URL, decode_responses=True, socket_connect_timeout=0.5, socket_timeout=0.5)
    client.close.assert_called_once_with()


def test_explicit_backend_precedes_url_and_is_closed(tmp_path, monkeypatch):
    backend = InMemoryTTLCache()
    backend.close = Mock(wraps=backend.close)
    monkeypatch.setenv("REDIS_URL", URL)
    monkeypatch.setattr(redis.Redis, "from_url", Mock(side_effect=AssertionError("unexpected Redis")))
    with TestClient(offline_app(tmp_path, cache=backend, redis_url=URL)) as api:
        assert api.get("/knowledge/cache/stats").json()["backend"] == "memory"
    backend.close.assert_called_once_with()
