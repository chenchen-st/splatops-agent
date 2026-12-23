from dataclasses import dataclass
from functools import cached_property
from math import exp, hypot, nextafter
from typing import Callable, Protocol
from uuid import NAMESPACE_URL, uuid5
from zlib import crc32

from qdrant_client import QdrantClient, models

from .bm25 import BM25Retriever, tokenize_text
from .chunker import KnowledgeChunk, chunk_markdown


class SearchHit(KnowledgeChunk):
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None


Reranker = Callable[[str, list[SearchHit]], list[float]]
# 仅由公开 dev 集在默认 INT8 模型的 sigmoid 分数上选定，详见 scripts/run_eval.py。
CROSS_ENCODER_MIN_SCORE = 0.061719218720221326


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass
class HashEmbedder:
    dim: int = 256

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * self.dim
            for token in tokenize_text(text):
                key = crc32(token.encode("utf-8"))
                vector[(key >> 1) % self.dim] += 1 if key & 1 else -1
            norm = hypot(*vector) or 1.0
            vectors.append([value / norm for value in vector])
        return vectors


@dataclass
class FastEmbedder:
    model_name: str = "BAAI/bge-small-zh-v1.5"

    @cached_property
    def model(self):
        try:
            from fastembed import TextEmbedding
        except ImportError as err:
            raise ImportError('请先运行 pip install -e ".[embed]" 安装 fastembed') from err
        return TextEmbedding(model_name=self.model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.model.embed(texts)]


@dataclass
class FastCrossEncoderReranker:
    model_name: str = "BAAI/bge-reranker-v2-m3-int8"

    @cached_property
    def model(self):
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as err:
            raise ImportError('请先运行 pip install -e ".[embed]" 安装 fastembed') from err
        return TextCrossEncoder(model_name=self.model_name)

    @staticmethod
    def _sigmoid(logit: float) -> float:
        # FastEmbed 0.9.1 的该模型直接返回 logit。分支避免 exp 溢出，极值也保持在开区间内。
        z = exp(-abs(logit))
        score = 1 / (1 + z) if logit >= 0 else z / (1 + z)
        return min(max(score, nextafter(0.0, 1.0)), nextafter(1.0, 0.0))

    def __call__(self, query: str, hits: list[SearchHit]) -> list[float]:
        if not hits:
            return []
        documents = [f"{hit.section_title}\n{hit.content}" for hit in hits]
        return [self._sigmoid(float(x)) for x in self.model.rerank(query, documents)]


class QdrantVectorRetriever:
    def __init__(self, chunks, embedder: Embedder | None = None, location=":memory:"):
        self.embedder = embedder or HashEmbedder()
        location = str(location)
        local = location != ":memory:" and not location.startswith(("http://", "https://"))
        self.client = QdrantClient(path=location) if local else QdrantClient(location=location)
        self.collection = "splatops_" + uuid5(NAMESPACE_URL, repr(self.embedder)).hex
        self.chunks = {}
        try:
            if self.client.collection_exists(self.collection):
                offset = None
                while True:
                    points, offset = self.client.scroll(self.collection, offset=offset, limit=256)
                    stored = (KnowledgeChunk.model_validate(p.payload) for p in points)
                    self.chunks.update((c.chunk_id, c) for c in stored)
                    if offset is None:
                        break
            self.add(chunks)
        except Exception:
            self.close()
            raise

    def add(self, chunks):
        if not chunks:
            return
        vectors = self.embedder.embed([f"{c.section_title} {c.content}" for c in chunks])
        if not self.client.collection_exists(self.collection):
            config = models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE)
            self.client.create_collection(self.collection, vectors_config=config)
        ids = [str(uuid5(NAMESPACE_URL, c.chunk_id)) for c in chunks]
        batch = models.Batch(ids=ids, vectors=vectors, payloads=[c.model_dump() for c in chunks])
        self.client.upsert(self.collection, batch, wait=True)
        self.chunks.update((c.chunk_id, c) for c in chunks)

    def search(self, query: str, top_k: int = 5) -> list[tuple[KnowledgeChunk, float]]:
        if not self.chunks or not query.strip() or top_k <= 0:
            return []
        vector = self.embedder.embed([query])[0]
        points = self.client.query_points(self.collection, query=vector, limit=top_k).points
        return [(KnowledgeChunk.model_validate(p.payload), float(p.score)) for p in points if p.score > 0]

    def close(self):
        self.client.close()


def reciprocal_rank_fusion(bm25_results, vector_results, k: int = 60) -> list[SearchHit]:
    hits = {}
    for field, results in (("bm25_rank", bm25_results), ("vector_rank", vector_results)):
        for rank, (chunk, _) in enumerate(results, 1):
            hit = hits.setdefault(chunk.chunk_id, SearchHit(**chunk.model_dump(), score=0.0))
            setattr(hit, field, rank)
            hit.score += 1 / (k + rank)
    return sorted(hits.values(), key=lambda hit: hit.score, reverse=True)


class HybridSearchService:
    def __init__(self, chunks, embedder=None, qdrant_location=":memory:", min_score: float | None = None,
                 reranker: Reranker | None = None, deduplicate_sections: bool = True):
        self.vector = QdrantVectorRetriever(chunks, embedder, qdrant_location)
        self.bm25 = BM25Retriever(list(self.vector.chunks.values()))
        if min_score is None:
            min_score = CROSS_ENCODER_MIN_SCORE if isinstance(reranker, FastCrossEncoderReranker) else 0.28
        self.min_score = min_score
        self.reranker = reranker
        self.deduplicate_sections = deduplicate_sections

    def add_markdown(self, text: str, doc_name: str) -> int:
        chunks = chunk_markdown(text, doc_name)
        self.vector.add(chunks)
        self.bm25 = BM25Retriever(list(self.vector.chunks.values()))
        return len(chunks)

    def rank_candidates(self, query: str) -> list[SearchHit]:
        """返回门槛与截断前的排序，用于检查拒答和候选名次。"""
        terms = set(tokenize_text(query))
        if not terms:
            return []
        limit = 10
        dense = self.vector.search(query, limit)
        hits = reciprocal_rank_fusion(self.bm25.search(query, limit), dense)
        if self.reranker is not None and hits:
            for hit, score in zip(hits, self.reranker(query, hits), strict=True):
                hit.score = float(score)
        else:
            similarity = {chunk.chunk_id: score for chunk, score in dense}
            for hit in hits:
                words = tokenize_text(f"{hit.section_title} {hit.content}")
                coverage = len(terms.intersection(words)) / len(terms)
                rrf = hit.score / (2 / 61)  # 两路都排第一时的 RRF 上限为 2 / (60 + 1)
                hit.score = 0.5 * coverage + 0.3 * similarity.get(hit.chunk_id, 0) + 0.2 * rrf
        hits.sort(key=lambda hit: hit.score, reverse=True)
        if self.deduplicate_sections:
            best = {}
            for hit in hits:
                best.setdefault((hit.doc_name, hit.section_title), hit)
            hits = list(best.values())
        return hits

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
        if top_k <= 0:
            return []
        hits = self.rank_candidates(query)
        return [hit for hit in hits if hit.score >= self.min_score][:top_k]

    def close(self):
        self.vector.close()
