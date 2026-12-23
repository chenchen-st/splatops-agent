"""按原始名次评估单一目标章节。整个模块仅依赖标准库。"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Literal

Section = tuple[str, str]  # (doc_name, section_title)


@dataclass(frozen=True)
class RankedHit:
    chunk_id: str
    doc_name: str
    section_title: str
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None


@dataclass(frozen=True)
class QueryResult:
    id: str
    split: Literal["dev", "test"]
    query: str
    expected: Section | None  # None 表示应返回空列表
    hits: list[RankedHit]
    latency_ms: float

    @property
    def sections(self) -> list[Section]:
        return [(hit.doc_name, hit.section_title) for hit in self.hits]


def recall_at_k(ranked: Sequence[Section], expected: Section, k: int = 3) -> float:
    return float(expected in ranked[:max(0, k)])


def mrr_at_k(ranked: Sequence[Section], expected: Section, k: int = 3) -> float:
    for rank, section in enumerate(ranked[:max(0, k)], start=1):
        if section == expected:
            return 1 / rank
    return 0.0


def unique_section_ratio(ranked: Sequence[Section], k: int = 3) -> float:
    """按实际返回条数归一化，少返回不算重复。"""
    top = ranked[:max(0, k)]
    return len(set(top)) / len(top) if top else 0.0


def section_duplication_rate(ranked: Sequence[Section], k: int = 3) -> float:
    """每个章节首次出现之后的重复位置数 / 实际返回位置数。"""
    top = ranked[:max(0, k)]
    return (len(top) - len(set(top))) / len(top) if top else 0.0


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return fmean(items) if items else 0.0


def refusal_accuracy(results: Sequence[Sequence[Section]]) -> float:
    return _mean(len(hits) == 0 for hits in results)


def summarize_by_split(results: Sequence[QueryResult], k: int = 3) -> dict:
    """正常题算相关性和多样性，负例单独算拒答。总体直接按题汇总。"""
    summary = {}
    for split in ("dev", "test", "overall"):
        rows = [r for r in results if split == "overall" or r.split == split]
        positive = [(r.sections, r.expected) for r in rows if r.expected is not None]
        negatives = [r.sections for r in rows if r.expected is None]
        rankings = [sections[:max(0, k)] for sections, _ in positive]
        summary[split] = {
            "retrieval_count": len(positive),
            "refusal_count": len(negatives),
            "recall_at_k": _mean(recall_at_k(s, gold, k) for s, gold in positive),
            "mrr_at_k": _mean(mrr_at_k(s, gold, k) for s, gold in positive),
            "mean_unique_sections": _mean(len(set(s)) for s in rankings),
            "unique_section_ratio": _mean(unique_section_ratio(s, k) for s in rankings),
            "section_duplication_rate": _mean(section_duplication_rate(s, k) for s in rankings),
            "queries_with_duplicates_rate": _mean(len(set(s)) < len(s) for s in rankings),
            "refusal_accuracy": refusal_accuracy(negatives),
            "mean_latency_ms": _mean(r.latency_ms for r in rows),
        }
    return summary
