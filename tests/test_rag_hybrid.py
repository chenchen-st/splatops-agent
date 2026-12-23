import sys
from contextlib import closing
from math import exp, hypot
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from splatops.api.app import create_app
from splatops.rag.chunker import chunk_markdown, load_knowledge_dir
from splatops.rag.hybrid import (
    CROSS_ENCODER_MIN_SCORE,
    FastCrossEncoderReranker,
    FastEmbedder,
    HashEmbedder,
    HybridSearchService,
    QdrantVectorRetriever,
    SearchHit,
    reciprocal_rank_fusion,
)


KB_DIR = Path(__file__).resolve().parents[1] / "data" / "knowledge_base"


def test_no_heading_uses_document_name_and_overlapping_windows():
    chunks = chunk_markdown("  abcdefghijk\n", "notes.md", max_chars=5, overlap=2)
    assert [c.content for c in chunks] == ["abcde", "defgh", "ghijk"]
    assert all(c.section_title == c.doc_name == "notes.md" for c in chunks)
    assert len({c.chunk_id for c in chunks}) == 3
    assert chunk_markdown(" \n ", "empty.md") == []


def test_hash_embedder_is_deterministic_and_normalized():
    vectors = HashEmbedder(64).embed(["COLMAP 位姿漂移", ""])
    assert vectors == HashEmbedder(64).embed(["colmap 位姿漂移", ""])
    assert len(vectors[0]) == 64
    assert hypot(*vectors[0]) == pytest.approx(1)
    assert vectors[1] == [0.0] * 64


def test_fastembed_is_optional_and_lazy(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed", None)
    embedder = FastEmbedder()
    with pytest.raises(ImportError, match="pip install"):
        embedder.embed(["测试"])


def test_qdrant_cosine_search():
    chunks = chunk_markdown("## OOM\n显存溢出\n## COLMAP\n位姿漂移", "guide.md")
    retriever = QdrantVectorRetriever(chunks, embedder=HashEmbedder())
    try:
        matches = retriever.search("OOM 显存溢出")
        assert matches[0][0] == chunks[0]
        assert matches[0][1] == pytest.approx(1)
        assert all(score > 0 for _, score in matches)
        assert retriever.search("...") == []
    finally:
        retriever.close()


def test_rrf_uses_one_based_ranks_and_preserves_provenance():
    a, b, c = chunk_markdown("## A\n一\n## B\n二\n## C\n三", "ranks.md")
    hits = reciprocal_rank_fusion([(a, 100), (b, 10)], [(b, 0.8), (c, 0.4)])
    assert [hit.chunk_id for hit in hits] == [b.chunk_id, a.chunk_id, c.chunk_id]
    assert [(hit.bm25_rank, hit.vector_rank) for hit in hits] == [(2, 1), (1, None), (None, 2)]
    assert hits[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert hits[1].score == pytest.approx(1 / 61)
    assert reciprocal_rank_fusion([], [(c, 0.4)], k=9)[0].score == pytest.approx(0.1)


@pytest.fixture
def service():
    search = HybridSearchService(load_knowledge_dir(KB_DIR))
    try:
        yield search
    finally:
        search.close()


@pytest.mark.parametrize(
    "query, expected",
    [
        ("densify_grad_threshold sh_degree", "高反光金属"),
        ("COLMAP 位姿漂移 重影", "COLMAP 位姿漂移"),
        ("peak_vram_mb 显存溢出 OOM", "显存溢出 OOM"),
    ],
)
def test_hybrid_search_runbooks(service, query, expected):
    results = service.search(query)
    assert expected in results[0].section_title
    assert results[0].bm25_rank == 1
    assert 1 <= len(results) <= 3
    assert all(hit.score >= service.min_score for hit in results)


def test_hybrid_rejects_unrelated_query(service):
    assert service.search("明天杭州天气怎么样") == []
    assert service.search("COLMAP", top_k=0) == []


def test_add_markdown_updates_both_indexes_and_reopens(tmp_path):
    location = tmp_path / "qdrant"
    search = HybridSearchService(load_knowledge_dir(KB_DIR), qdrant_location=location)
    try:
        assert search.add_markdown("校准参数 calibration_probe", "notes.md") == 1
        hit = search.search("校准参数 calibration_probe", top_k=1)[0]
        assert hit.doc_name == "notes.md"
        assert hit.bm25_rank == hit.vector_rank == 1
    finally:
        search.close()

    reopened = HybridSearchService([], qdrant_location=location)
    try:
        hit = reopened.search("校准参数 calibration_probe")[0]
        assert hit.section_title == "notes.md"
        assert hit.bm25_rank == hit.vector_rank == 1
    finally:
        reopened.close()


def test_batch_reranker_can_change_ranking_and_reject_all():
    chunks = chunk_markdown("## A\n显存\n## B\n显存", "rerank.md")

    def rerank(query, hits):
        return [0.6 if query == "显存" and hit.section_title == "B" else 0.1 for hit in hits]

    search = HybridSearchService(chunks, reranker=rerank, min_score=0.6)
    try:
        assert [h.section_title for h in search.search("显存", top_k=1)] == ["B"]
        assert search.search("显存 A") == []
    finally:
        search.close()


@pytest.mark.parametrize("dedup,expected", [(True, [1, 2, 3]), (False, [1, 0, 2])])
def test_dedup_keeps_best_reranked_chunk_before_cutoff(dedup, expected):
    # 两个同节切片、同文档的另一节、另一个文档的同名节。
    chunks = chunk_markdown("## A\nabcdeFGHIJ\n## B\nabc", "one.md", max_chars=5, overlap=0)
    chunks += chunk_markdown("## A\nxyz", "two.md")
    ranked = [(c, 1 / i) for i, c in enumerate(chunks, 1)]
    def rerank(query, hits):
        # 在精排调用当下检查 RRF 顺序，后续排序会原地改动列表。
        assert [h.chunk_id for h in hits] == [c.chunk_id for c in chunks]
        assert hits[0].score > hits[1].score
        return [0.8, 0.95, 0.7, 0.6]

    with closing(HybridSearchService([], HashEmbedder(), reranker=rerank, min_score=0.6,
                                     deduplicate_sections=dedup)) as service:
        service.bm25.search = Mock(return_value=ranked)
        service.vector.search = Mock(return_value=ranked)
        hits = service.search("topic", top_k=3)
        service.bm25.search.assert_called_once_with("topic", 10)
        service.vector.search.assert_called_once_with("topic", 10)
        assert [h.chunk_id for h in hits] == [chunks[i].chunk_id for i in expected]
        assert hits[0].bm25_rank == hits[0].vector_rank == 2
        assert hits[0].score == 0.95


def test_default_dedup_and_min_score_after_reranking():
    chunks = chunk_markdown("## A\n显存显存\n## B\n显存", "a.md", max_chars=2, overlap=0)
    with closing(HybridSearchService(chunks, HashEmbedder(), reranker=lambda q, hits: [
        0.28 if h.section_title == "A" else 0.27 for h in hits
    ])) as service:
        assert [h.section_title for h in service.search("显存")] == ["A"]


def test_cross_encoder_lazy_batch_sigmoid(monkeypatch):
    constructor = Mock()
    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", SimpleNamespace(TextCrossEncoder=constructor))
    encoder = FastCrossEncoderReranker()
    assert encoder("q", []) == []
    constructor.assert_not_called()
    hits = [SearchHit(chunk_id=str(i), doc_name="a.md", section_title="小节", content=f"内容{i}", score=0)
            for i in range(5)]
    constructor.return_value.rerank.side_effect = lambda q, docs: iter([-1000, -1, 0, 0.5, 1000])
    scores = encoder("查询", hits)
    assert 0 < scores[0] < scores[1] and scores[-2] < scores[-1] < 1
    assert scores[1:4] == pytest.approx([1 / (1 + exp(1)), 0.5, 1 / (1 + exp(-0.5))])
    constructor.return_value.rerank.assert_called_once_with("查询", [f"小节\n内容{i}" for i in range(5)])
    assert encoder("另一个查询", hits) == scores
    constructor.assert_called_once_with(model_name="BAAI/bge-reranker-v2-m3-int8")


def test_cross_encoder_optional_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", None)
    with pytest.raises(ImportError, match="pip install"):
        FastCrossEncoderReranker().model


def test_api_reranker_injection_and_offline_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("SPLATOPS_RERANKER", "cross_encoder")
    monkeypatch.setenv("SPLATOPS_EMBEDDER", "fastembed")
    options = dict(database_url=f"sqlite:///{tmp_path / 'api.db'}", qdrant_location=":memory:",
                   checkpoints_path=tmp_path / "cp.db", knowledge_dir=tmp_path)
    with TestClient(create_app(**options, embedder=HashEmbedder())) as client:
        assert client.app.state.search.reranker is None
        assert client.app.state.search.min_score == 0.28
    ranker = Mock()
    with TestClient(create_app(**options, embedder=HashEmbedder(), reranker=ranker, min_score=0.0)) as client:
        assert client.app.state.search.reranker is ranker
        assert client.app.state.search.min_score == 0.0
    # 空知识库无需载入任何权重。
    with TestClient(create_app(**options)) as client:
        search = client.app.state.search
        assert isinstance(search.reranker, FastCrossEncoderReranker)
        assert search.min_score == CROSS_ENCODER_MIN_SCORE
        assert "model" not in vars(search.reranker)
    monkeypatch.setenv("SPLATOPS_RERANKER", "heuristic")
    with TestClient(create_app(**options)) as client:
        assert client.app.state.search.reranker is None
