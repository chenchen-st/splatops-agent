import sys
from math import hypot
from pathlib import Path

import pytest

from splatops.rag.chunker import chunk_markdown, load_knowledge_dir
from splatops.rag.hybrid import (
    FastEmbedder,
    HashEmbedder,
    HybridSearchService,
    QdrantVectorRetriever,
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
