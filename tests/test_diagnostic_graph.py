import os
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from splatops.agent.diagnostic_graph import build_diagnostic_graph
from splatops.agent.llm import AnthropicChatClient, FakeLLMClient, LLMReply
from splatops.domain.analyzer import load_experiment
from splatops.rag.chunker import chunk_markdown, load_knowledge_dir
from splatops.rag.hybrid import HashEmbedder, HybridSearchService
from splatops.repositories.experiment_repo import ExperimentRepository


DATA = Path(__file__).resolve().parents[1] / "data"
BASELINE = "gear_baseline_v1"
ANOMALY = {"baseline_id": BASELINE, "current_id": "gear_specular_v2"}
SOURCE = "[01_photometric_and_view_artifacts.md § 高反光金属表面浮尘与局部视角 PSNR 暴跌]"


@pytest.fixture
def repo(tmp_path):
    with closing(ExperimentRepository(f"sqlite:///{tmp_path / 'experiments.db'}")) as store:
        for path in (DATA / "sample_runs").glob("*.json"):
            store.save_experiment(load_experiment(path))
        yield store


@pytest.fixture
def search():
    chunks = load_knowledge_dir(DATA / "knowledge_base")
    with closing(HybridSearchService(chunks, HashEmbedder(), ":memory:")) as service:
        yield service


def test_pass_skips_retrieval_and_llm(repo, search):
    llm = FakeLLMClient([])
    graph = build_diagnostic_graph(repo, search, llm)
    with patch.object(search, "search", side_effect=AssertionError("达标时不应检索")):
        result = graph.invoke({"baseline_id": BASELINE, "current_id": BASELINE})

    assert result["trace"] == ["compare", "pass_report"]
    assert result["status"] == "passed" and "达标" in result["report"]
    assert result["llm_calls"] == llm.call_count == result["total_tokens"] == 0
    assert result["hits"] == result["citations"] == result["attempted_queries"] == []
    assert repo.list_comparisons() == [result["comparison"]]


def test_diagnose_with_real_runbook_and_exact_citation(repo, search):
    llm = FakeLLMClient(lambda system, user: LLMReply(f"检查高光区域。{SOURCE}", 23, 7))
    result = build_diagnostic_graph(repo, search, llm).invoke(ANOMALY)

    assert result["trace"] == ["compare", "retrieve_rag", "diagnose", "verify"]
    assert result["status"] == "diagnosed"
    assert result["llm_calls"] == llm.call_count == 1
    assert result["total_tokens"] == 30 and result["retry_count"] == 0
    assert result["attempted_queries"] == [result["query"]]
    assert "sh_degree" in result["query"] and "PSNR" in result["query"]
    assert "高反光" in result["hits"][0].section_title
    assert result["citations"] == [SOURCE]
    assert repo.list_comparisons(only_anomalies=True) == [result["comparison"]]
    system, prompt = llm.prompts[0]
    assert "[doc_name § section_title]" in system
    assert "view_04" in prompt and "-4.2" in prompt
    for hit in result["hits"]:
        assert f"[{hit.doc_name} § {hit.section_title}]" in prompt
        assert hit.content in prompt


def test_global_drop_and_next_run_have_independent_state(repo, search):
    source = "[02_geometry_colmap_and_training_stability.md § COLMAP 位姿漂移引发的全局 PSNR 退步与几何重影]"
    llm = FakeLLMClient([LLMReply(f"复核配准。{source}", 9, 6)])
    graph = build_diagnostic_graph(repo, search, llm)
    result = graph.invoke({**ANOMALY, "current_id": "gear_colmap_drift_v3", "top_k": 1})
    assert len(result["hits"]) == 1
    assert result["status"] == "diagnosed" and result["citations"] == [source]
    assert result["total_tokens"] == 15

    passed = graph.invoke({**ANOMALY, "current_id": BASELINE})
    assert passed["trace"] == ["compare", "pass_report"]
    assert passed["llm_calls"] == passed["total_tokens"] == 0
    assert passed["attempted_queries"] == passed["citations"] == passed["hits"] == []
    assert llm.call_count == 1


def test_rewrite_then_hit_uses_both_calls_and_returns_to_retrieval(repo):
    chunks = chunk_markdown("## 镜面反射\n高光冲突 偏振片", "guide.md")
    llm = FakeLLMClient([LLMReply("高光冲突 偏振片", 10, 3), LLMReply("检查偏振片 [guide.md § 镜面反射]", 25, 5)])
    with closing(HybridSearchService(chunks, HashEmbedder(), ":memory:")) as search:
        result = build_diagnostic_graph(repo, search, llm).invoke({**ANOMALY, "top_k": 1})

    assert result["trace"] == ["compare", "retrieve_rag", "rewrite_query", "retrieve_rag", "diagnose", "verify"]
    assert result["status"] == "diagnosed" and result["retry_count"] == 1
    assert result["llm_calls"] == llm.call_count == 2
    assert result["total_tokens"] == 43
    first, second = result["attempted_queries"]
    assert first in llm.prompts[0][1] and "view_04" in llm.prompts[0][1]
    assert second == result["query"] == "高光冲突 偏振片"
    assert result["citations"] == ["[guide.md § 镜面反射]"]
    assert len(repo.list_comparisons()) == 1


@pytest.mark.parametrize("retries", [0, 2])
def test_no_evidence_stops_at_budget_and_refuses(repo, retries):
    llm = FakeLLMClient([LLMReply("镜面高光", 8, 2), LLMReply("视角相关反射", 12, 3)])
    with closing(HybridSearchService([], HashEmbedder(), ":memory:")) as search:
        result = build_diagnostic_graph(repo, search, llm, max_retries=retries).invoke(ANOMALY)

    trace = ["compare", "retrieve_rag"] + ["rewrite_query", "retrieve_rag"] * retries
    assert result["trace"] == trace + ["refuse_report"]
    assert result["status"] == "insufficient_knowledge"
    assert result["llm_calls"] == llm.call_count == result["retry_count"] == retries
    assert result["total_tokens"] == (25 if retries else 0)
    assert result["hits"] == result["citations"] == []
    queries = result["attempted_queries"]
    assert len(queries) == retries + 1
    for i, (_, prompt) in enumerate(llm.prompts):
        assert all(q in prompt for q in queries[:i + 1])
    assert all(q in result["report"] for q in queries)
    assert all(s in result["report"] for s in ("知识库未收录", "-0.85", "SSIM", "LPIPS", "view_04"))


@pytest.mark.parametrize("draft", ["建议检查反光。", "建议检查反光。[伪造手册.md § 镜面反射]"])
def test_verify_missing_or_invented_source_requires_review_without_retry(repo, search, draft):
    llm = FakeLLMClient([draft])
    result = build_diagnostic_graph(repo, search, llm).invoke(ANOMALY)

    assert result["trace"] == ["compare", "retrieve_rag", "diagnose", "verify"]
    assert result["llm_calls"] == llm.call_count == 1
    assert result["status"] == "needs_review"
    assert result["report"].startswith(draft) and "人工复核" in result["report"]
    expected = list(dict.fromkeys(f"[{h.doc_name} § {h.section_title}]" for h in result["hits"]))
    assert result["citations"] == expected and SOURCE in expected
    assert result["report"].endswith("\n".join(expected))


@pytest.mark.parametrize("field", ["baseline_id", "current_id"])
def test_missing_experiment_fails_before_saving(repo, search, field):
    llm = FakeLLMClient([])
    with pytest.raises(LookupError, match="missing_exp"):
        build_diagnostic_graph(repo, search, llm).invoke({**ANOMALY, field: "missing_exp"})
    assert repo.list_comparisons() == [] and llm.call_count == 0


def test_zero_top_k_cannot_hide_a_view_anomaly(repo, search):
    with pytest.raises(ValueError, match="top_k"):
        build_diagnostic_graph(repo, search, FakeLLMClient([])).invoke({**ANOMALY, "top_k": 0})
    assert repo.list_comparisons() == []


def test_anthropic_adapter_without_network(monkeypatch):
    monkeypatch.setenv("MODEL_ID", "test-model")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "unused")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "localhost, [::1],127.0.0.1")
    chat = Mock()
    monkeypatch.setitem(sys.modules, "langchain_anthropic", SimpleNamespace(ChatAnthropic=chat))
    chat.return_value.invoke.return_value = SimpleNamespace(
        content=[{"type": "text", "text": "报告"}],
        usage_metadata={"input_tokens": 10, "output_tokens": 3},
    )
    reply = AnthropicChatClient().complete("系统", "问题")
    assert chat.call_args.kwargs["model"] == "test-model"
    assert chat.call_args.kwargs["api_key"] == "test-key"
    assert chat.call_args.kwargs["base_url"] == "https://example.invalid"
    assert "ANTHROPIC_AUTH_TOKEN" not in os.environ
    assert os.environ["NO_PROXY"] == os.environ["no_proxy"] == "localhost,127.0.0.1"
    chat.return_value.invoke.assert_called_once_with([("system", "系统"), ("human", "问题")])
    assert (reply.text, reply.input_tokens, reply.output_tokens) == ("报告", 10, 3)
    assert reply.latency_ms >= 0
