import re

from rank_bm25 import BM25Okapi

from splatops.rag.chunker import KnowledgeChunk


def tokenize_text(text: str) -> list[str]:
    """保留技术标识符，在每段连续汉字内生成相邻双字词。"""
    tokens = []
    for word in re.findall(r"[a-z0-9_]+|[\u3400-\u4dbf\u4e00-\u9fff]+", text.lower()):
        if word.isascii() or len(word) == 1:
            tokens.append(word)
        else:
            tokens.extend(word[i : i + 2] for i in range(len(word) - 1))
    return tokens


class BM25Retriever:
    def __init__(self, chunks: list[KnowledgeChunk]):
        self.chunks = list(chunks)
        corpus = [
            tokenize_text(f"{chunk.section_title} {chunk.content}")
            for chunk in self.chunks
        ]
        self.index = BM25Okapi(corpus) if any(corpus) else None

    def search(self, query: str, top_k: int = 5) -> list[tuple[KnowledgeChunk, float]]:
        tokens = tokenize_text(query)
        if self.index is None or not tokens or top_k <= 0:
            return []

        scores = self.index.get_scores(tokens)
        matches = [
            (chunk, float(score))
            for chunk, score in zip(self.chunks, scores)
            if score > 0
        ]
        matches.sort(key=lambda pair: pair[1], reverse=True)
        return matches[:top_k]
