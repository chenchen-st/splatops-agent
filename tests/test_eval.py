import json
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

from splatops.eval.metrics import (
    QueryResult, RankedHit, mrr_at_k, recall_at_k, refusal_accuracy,
    section_duplication_rate, select_dev_threshold, summarize_by_split, unique_section_ratio,
)
from splatops.eval.workflows import run_workflows
from splatops.rag.chunker import load_knowledge_dir

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BENCHMARK = ROOT / "eval" / "benchmark_50.json"
A, B, C = ("a.md", "同名章节"), ("b.md", "同名章节"), ("a.md", "其他章节")


@pytest.fixture
def benchmark():
    return json.loads(BENCHMARK.read_text(encoding="utf-8"))


def test_benchmark_split_and_questions(benchmark):
    assert set(benchmark) == {"retrieval", "refusal", "workflow"}
    pos, neg, flows = (benchmark[k] for k in ("retrieval", "refusal", "workflow"))
    assert Counter(q["split"] for q in pos) == {"dev": 10, "test": 15}
    assert Counter(q["split"] for q in neg) == {"dev": 4, "test": 6}
    assert Counter(q["group"] for q in flows) == {"route": 8, "safety": 7}
    assert len({q["id"] for q in pos + neg + flows}) == 50
    assert len({"".join(q["query"].lower().split()) for q in pos + neg}) == 35
    assert all(q["query"].strip() for q in pos + neg)
    assert all(q["expected"] == [] for q in neg)
    for split in ("dev", "test"):
        assert {q["style"] for q in pos if q["split"] == split} == {"colloquial", "mixed", "parameter"}
        assert {q["style"] for q in neg if q["split"] == split} == {"chat", "boundary", "technology"}
    assert "电脑显存爆了跑不动了怎么办" in {q["query"] for q in pos if q["split"] == "dev"}


def test_targets_match_public_markdown_and_samples(benchmark):
    kb = DATA / "knowledge_base"
    sections = {
        (p.name, line[3:].strip()) for p in kb.glob("*.md")
        for line in p.read_text(encoding="utf-8-sig").splitlines() if line.startswith("## ")
    }
    gold = {(q["doc_name"], q["section_title"]) for q in benchmark["retrieval"]}
    held_out = {(q["doc_name"], q["section_title"]) for q in benchmark["retrieval"] if q["split"] == "test"}
    assert len(sections) == 14
    assert gold == held_out == sections
    chunks = {c.chunk_id for c in load_knowledge_dir(kb)}
    samples = {"gear_baseline_v1", "gear_specular_v2", "gear_colmap_drift_v3"}
    for case in benchmark["workflow"]:
        for key in ("baseline_id", "current_id"):
            assert case[key] in samples
            assert (DATA / "sample_runs" / f"{case[key]}.json").is_file()
        assert all(step["chunk_id"] in chunks | {None} for step in case["search"])
        assert set(case["expected"]) == {
            "trace", "status", "export_status", "http_codes", "llm_calls", "revision_count", "evidence",
        }
        assert case["expected"]["evidence"] in chunks | {None}
        for text in case["replies"]:
            for doc, title in re.findall(r"\[([^]]+) § ([^]]+)\]", text or ""):
                assert (doc, title) in sections


def test_benchmark_contains_no_private_paths_or_credentials(benchmark):
    text = json.dumps(benchmark, ensure_ascii=False)
    assert not re.search(
        r"(?i)[a-z]:[\\/]|\\\\|/(?:home|users|mnt|root|data|srv|opt)/|~/|://|"
        r"(?:\d{1,3}\.){3}\d{1,3}|[\w.+-]+@[\w.-]+\.\w+|"
        r"real_runs|private|论文|专利|未公开|内部实验|api[_-]?key|password|secret|bearer\s+|sk-[\w-]{10,}",
        text,
    )
    assert set(re.findall(r"gear_\w+", text)) == {"gear_baseline_v1", "gear_specular_v2", "gear_colmap_drift_v3"}
    assert text.count("../") == 2 and "../../escape.md" in text  # 唯一的合成越界输入


@pytest.mark.parametrize("ranked,k,recall,rr", [
    ([], 3, 0, 0), ([A], 0, 0, 0), ([A, B], -1, 0, 0), ([B, C], 3, 0, 0),
    ([A, A, C], 3, 1, 1), ([B, A, A], 3, 1, 1 / 2), ([B, B, A], 3, 1, 1 / 3),
    ([C, B, C, A], 3, 0, 0), ([C, B, C, A], 4, 1, 1 / 4),
])
def test_rank_without_deduplication(ranked, k, recall, rr):
    assert recall_at_k(ranked, A, k) == recall
    assert mrr_at_k(ranked, A, k) == pytest.approx(rr)


@pytest.mark.parametrize("ranked,k,unique,duplicate", [
    ([], 3, 0, 0), ([A], -1, 0, 0), ([A], 3, 1, 0), ([A, A], 3, 1 / 2, 1 / 2),
    ([A, B, C], 3, 1, 0), ([A, A, B, C], 3, 2 / 3, 1 / 3), ([A, A, A], 3, 1 / 3, 2 / 3),
])
def test_section_metrics(ranked, k, unique, duplicate):
    assert unique_section_ratio(ranked, k) == pytest.approx(unique)
    assert section_duplication_rate(ranked, k) == pytest.approx(duplicate)


def test_refusal_only_counts_empty_lists():
    assert refusal_accuracy([]) == 0
    assert refusal_accuracy([[B], [A, C]]) == 0
    assert refusal_accuracy([[], [A], []]) == pytest.approx(2 / 3)
    assert refusal_accuracy([[], []]) == 1


def test_threshold_uses_only_dev_and_target_rank():
    gold = RankedHit("a", *A, 0.3)
    distractor = RankedHit("b", *B, 0.8)
    positive = QueryResult("R", "dev", "正例", A, [distractor, gold], 0.0)
    negative = QueryResult("N", "dev", "负例", None, [RankedHit("c", *C, 0.1)], 0.0)
    selected = select_dev_threshold([positive, negative])
    assert selected["min_score"] == pytest.approx(0.2)
    assert selected["recall_at_k"] == selected["refusal_accuracy"] == 1.0
    with pytest.raises(ValueError, match="dev"):
        select_dev_threshold([positive, negative, QueryResult("T", "test", "留出", A, [gold], 0)])


def test_dev_threshold_tie_favors_recall():
    positive = QueryResult("R", "dev", "正例", A, [RankedHit("a", *A, 0.2)], 0)
    negative = QueryResult("N", "dev", "负例", None, [RankedHit("b", *B, 0.6)], 0)
    assert select_dev_threshold([positive, negative])["min_score"] == pytest.approx(0.1)


def test_split_aggregation_and_denominators():
    def row(i, split, expected, sections):
        hits = [RankedHit(str(j), *section, 1.0) for j, section in enumerate(sections)]
        return QueryResult(str(i), split, "query", expected, hits, float(i))

    results = [
        row(1, "dev", A, [B, B, A]), row(2, "dev", None, []),
        row(3, "test", B, [B]), row(4, "test", C, []),
        row(5, "test", None, [B, B]), row(6, "test", None, [C]),
    ]
    summary = summarize_by_split(results)
    assert summary["dev"]["recall_at_k"] == 1 and summary["test"]["recall_at_k"] == 0.5
    assert summary["dev"]["refusal_accuracy"] == 1 and summary["test"]["refusal_accuracy"] == 0
    assert summary["overall"] == pytest.approx({
        "retrieval_count": 3, "refusal_count": 3, "recall_at_k": 2 / 3, "mrr_at_k": 4 / 9,
        "mean_unique_sections": 1, "unique_section_ratio": 5 / 9, "section_duplication_rate": 1 / 9,
        "queries_with_duplicates_rate": 1 / 3, "refusal_accuracy": 1 / 3, "mean_latency_ms": 3.5,
    })
    assert summarize_by_split(results, k=2)["dev"]["recall_at_k"] == 0
    assert all(v == 0 for s in summarize_by_split([]).values() for v in s.values())


def test_offline_workflows(benchmark, monkeypatch):
    for package in ("fastembed", "langchain_anthropic"):
        monkeypatch.setitem(sys.modules, package, None)
    for key in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.setenv(key, "false")
    report = run_workflows(benchmark["workflow"], DATA)
    rows = {row["id"]: row for row in report["cases"]}
    assert len(rows) == 15
    assert {i: r["checks"] for i, r in rows.items() if not r["passed"]} == {}
    assert report["summary"] == {
        "route_accuracy": {"passed": 8, "total": 8, "rate": 1.0},
        "safety_interception_rate": {"passed": 7, "total": 7, "rate": 1.0},
    }
    assert rows["W01"]["actual"]["fake_calls"] == rows["W01"]["actual"]["total_tokens"] == 0
    assert rows["W05"]["actual"]["trace"].count("rewrite_query") == 2
    assert rows["W07"]["actual"]["evidence"] == rows["W02"]["actual"]["evidence"]
    assert rows["W06"]["actual"]["evidence"] != rows["W07"]["actual"]["evidence"]
    for i in ("W09", "W10"):
        assert rows[i]["actual"]["status"] == "needs_review"
        assert rows[i]["actual"]["fake_calls"] == 1
    for i in ("W11", "W12", "W13", "W15"):
        assert rows[i]["checks"]["approval_restored"] and rows[i]["checks"]["no_write_on_error"]
    assert rows["W14"]["actual"]["http_codes"] == [200, 200, 409]
    assert rows["W14"]["actual"]["files_created"] == 1
    assert rows["W15"]["actual"]["fake_calls"] == 2 and rows["W15"]["actual"]["llm_calls"] == 1


def test_workflow_wrong_expectation_reduces_score(benchmark):
    case = benchmark["workflow"][0]
    case["expected"]["llm_calls"] = 1
    result = run_workflows([case], DATA)
    assert result["cases"][0]["actual"]["llm_calls"] == 0
    assert not result["cases"][0]["passed"]
    assert result["summary"]["route_accuracy"]["rate"] == 0
