import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest
from langgraph.types import Command

from splatops.agent.diagnostic_graph import build_diagnostic_graph
from splatops.agent.harness import SqliteCheckpointerStore, safe_report_path
from splatops.agent.llm import FakeLLMClient
from splatops.domain.analyzer import load_experiment
from splatops.rag.chunker import load_knowledge_dir
from splatops.rag.hybrid import HashEmbedder, HybridSearchService
from splatops.repositories.experiment_repo import ExperimentRepository


DATA = Path(__file__).resolve().parents[1] / "data"
ANOMALY = {"baseline_id": "gear_baseline_v1", "current_id": "gear_specular_v2"}
SOURCE = "[01_photometric_and_view_artifacts.md § 高反光金属表面浮尘与局部视角 PSNR 暴跌]"
REPORT = f"请复核高光区域。{SOURCE}"


def config(thread_id):
    return {"configurable": {"thread_id": thread_id}}


@pytest.fixture
def repo(tmp_path):
    with closing(ExperimentRepository(f"sqlite:///{tmp_path / 'experiments.db'}")) as repo:
        for path in (DATA / "sample_runs").glob("*.json"):
            repo.save_experiment(load_experiment(path))
        yield repo


@pytest.fixture
def search():
    chunks = load_knowledge_dir(DATA / "knowledge_base")
    with closing(HybridSearchService(chunks, HashEmbedder(), ":memory:")) as service:
        yield service


@pytest.fixture
def graph(tmp_path, repo, search):
    llm = FakeLLMClient([REPORT, "第二份报告缺少出处。"])
    with SqliteCheckpointerStore(tmp_path / "state" / "checkpoints.db") as store:
        yield build_diagnostic_graph(repo, search, llm, checkpointer=store.saver, reports_dir=tmp_path / "reports")


def test_resume_after_restart_exports_without_repeating_diagnosis(tmp_path, repo, search):
    db, reports = tmp_path / "checkpoints.db", tmp_path / "reports"
    cfg = config("t-approve")
    filename = "gear_baseline_v1_vs_gear_specular_v2.md"
    with SqliteCheckpointerStore(db) as store:
        graph = build_diagnostic_graph(repo, search, FakeLLMClient([REPORT]),
                                       checkpointer=store.saver, reports_dir=reports)
        paused = graph.invoke(ANOMALY, cfg)
        assert graph.get_state(cfg).next == ("approve_export",)
        assert paused["__interrupt__"][0].value == {
            **ANOMALY, "status": "diagnosed", "citations": [SOURCE],
            "proposed_filename": filename, "report": REPORT, "revision_count": 0,
        }
        assert not reports.exists()

    with pytest.raises(sqlite3.ProgrammingError):
        store.saver.conn.execute("SELECT 1")
    del graph, store, paused

    llm = FakeLLMClient([])
    with SqliteCheckpointerStore(db) as reopened:
        graph = build_diagnostic_graph(repo, search, llm, checkpointer=reopened.saver, reports_dir=reports)
        result = graph.invoke(Command(resume={"approved": True, "comment": "确认归档"}), cfg)
        assert graph.get_state(cfg).next == ()
    assert result["trace"] == ["compare", "retrieve_rag", "diagnose", "verify", "approve_export"]
    assert llm.call_count == 0 and result["llm_calls"] == 1
    assert repo.list_comparisons() == [result["comparison"]]
    assert result["export_status"] == "exported" and result["review_comment"] == "确认归档"
    path = reports / filename
    assert result["exported_path"] == str(path.resolve())
    text = path.read_text(encoding="utf-8")
    expected = (*ANOMALY.values(), "PSNR", "-0.85", "SSIM", "LPIPS", "view_04", "diagnosed", REPORT)
    assert all(s in text for s in expected)
    assert SOURCE in text.partition("## 出处")[2]


def test_revision_with_no_new_matches_keeps_previous_evidence(graph, search, tmp_path):
    cfg = config("t-fallback")
    first = graph.invoke(ANOMALY, cfg)
    feedback = "请更精简地总结一下"
    assert search.search(feedback) == []
    result = graph.invoke(Command(resume={"action": "revise", "feedback": feedback}), cfg)
    assert result["query"] == result["human_feedback"] == result["attempted_queries"][-1] == feedback
    assert result["export_status"] == "revising" and result["revision_count"] == 1
    assert result["hits"] == first["hits"] and SOURCE in result["citations"]
    assert result["trace"] == first["trace"] + ["approve_export", "retrieve_rag", "diagnose", "verify"]
    assert result["__interrupt__"][0].value["status"] == "needs_review"
    assert result["llm_calls"] == 2 and result["retry_count"] == 0
    rejected = graph.invoke(Command(resume={"action": "reject"}), cfg)
    assert rejected["export_status"] == "rejected" and not (tmp_path / "reports").exists()


@pytest.mark.parametrize("review", [
    {"action": "revise", "feedback": " \n "},
    {"action": "revise", "feedback": 123},
    {"action": "approve", "approved": False},
    {"action": "approve", "approved": "false"},
])
def test_direct_resume_rejects_invalid_review(graph, tmp_path, review):
    cfg = config("t-bad-review")
    graph.invoke(ANOMALY, cfg)
    with pytest.raises(ValueError):
        graph.invoke(Command(resume=review), cfg)
    assert not (tmp_path / "reports").exists()


def test_rejection_never_writes(graph, tmp_path):
    cfg = config("t-reject")
    graph.invoke(ANOMALY, cfg)
    result = graph.invoke(Command(resume={"approved": False, "comment": "结论需补充实验"}), cfg)
    assert result["export_status"] == "rejected" and result["exported_path"] is None
    assert result["review_comment"] == "结论需补充实验"
    assert result["trace"][-1] == "approve_export" and not (tmp_path / "reports").exists()


@pytest.mark.parametrize("filename", ["", "  ", ".md", "a..b.md", r"a\b.md", "C:run.md", "NUL.md", "a:stream.md"])
def test_unsafe_report_names_are_rejected_before_mkdir(tmp_path, filename):
    with pytest.raises(ValueError):
        safe_report_path(tmp_path / "reports", filename)
    assert not (tmp_path / "reports").exists()


def test_resolved_path_cannot_escape_through_a_link(tmp_path):
    reports, outside = tmp_path / "reports", tmp_path / "outside"
    reports.mkdir()
    outside.mkdir()
    link = reports / "link.md"
    if sys.platform == "win32":
        import _winapi  # 目录联接无需 Windows 的符号链接创建权限
        _winapi.CreateJunction(str(outside), str(link))
    else:
        link.symlink_to(outside, target_is_directory=True)
    assert link.resolve() == outside.resolve()
    with pytest.raises(ValueError):
        safe_report_path(reports, link.name)


def test_proposed_filename_is_cleaned_before_approval(graph, repo, tmp_path):
    run = repo.get_experiment(ANOMALY["current_id"])
    run.exp_id = r"../测试\故障:01"
    repo.save_experiment(run)
    cfg = config("t-proposed")
    paused = graph.invoke({**ANOMALY, "current_id": run.exp_id}, cfg)
    proposal = paused["__interrupt__"][0].value
    assert proposal["current_id"] == run.exp_id and not (tmp_path / "reports").exists()
    result = graph.invoke(Command(resume={"approved": True}), cfg)
    path = Path(result["exported_path"])
    assert path.parent == (tmp_path / "reports").resolve()
    assert path.is_file() and path.name == proposal["proposed_filename"]


def test_export_never_overwrites_existing_report(graph, tmp_path):
    path = safe_report_path(tmp_path / "reports", "saved.md")
    path.write_text("保留原报告", encoding="utf-8")
    cfg = config("t-existing")
    graph.invoke(ANOMALY, cfg)
    with pytest.raises(FileExistsError):
        graph.invoke(Command(resume={"approved": True, "filename": path.name}), cfg)
    assert path.read_text(encoding="utf-8") == "保留原报告"


@pytest.mark.parametrize("filename", ["../../escape.md", "a/b.md", "run.txt", ""])
def test_resume_revalidates_filename(graph, tmp_path, filename):
    cfg = config("t-escape")
    reports = tmp_path / "reports"
    with pytest.raises(ValueError):
        safe_report_path(reports, filename)
    graph.invoke(ANOMALY, cfg)
    with pytest.raises(ValueError):
        graph.invoke(Command(resume={"approved": True, "filename": filename}), cfg)
    assert not reports.exists() and not (tmp_path.parent / "escape.md").exists()


def test_non_boolean_approval_cannot_export(graph, tmp_path):
    cfg = config("t-invalid")
    graph.invoke(ANOMALY, cfg)
    with pytest.raises(ValueError, match="approved"):
        graph.invoke(Command(resume={"approved": "false"}), cfg)
    assert not (tmp_path / "reports").exists()


def test_pass_skips_approval(graph, tmp_path):
    result = graph.invoke({**ANOMALY, "current_id": ANOMALY["baseline_id"]}, config("t-pass"))
    assert result["trace"] == ["compare", "pass_report"] and not result.get("__interrupt__")
    assert result["status"] == "passed" and result["export_status"] == "not_applicable"
    assert result["llm_calls"] == result["total_tokens"] == 0
    assert not (tmp_path / "reports").exists()


def test_no_knowledge_skips_approval(tmp_path, repo):
    with (
        SqliteCheckpointerStore(tmp_path / "checkpoints.db") as store,
        closing(HybridSearchService([], HashEmbedder(), ":memory:")) as empty,
    ):
        graph = build_diagnostic_graph(repo, empty, FakeLLMClient([]), max_retries=0,
                                       checkpointer=store.saver, reports_dir=tmp_path / "reports")
        result = graph.invoke(ANOMALY, config("t-refuse"))
    assert result["trace"][-1] == "refuse_report" and not result.get("__interrupt__")
    assert result["export_status"] == "not_applicable" and not (tmp_path / "reports").exists()


def test_pending_threads_are_isolated(graph, tmp_path):
    u1, u2 = config("u1"), config("u2")
    assert graph.invoke(ANOMALY, u1)["__interrupt__"][0].value["status"] == "diagnosed"
    assert graph.invoke(ANOMALY, u2)["__interrupt__"][0].value["status"] == "needs_review"
    first = graph.invoke(Command(resume={"approved": True, "filename": "归档-u1.md", "comment": "通过"}), u1)
    assert first["export_status"] == "exported" and graph.get_state(u2).next == ("approve_export",)
    second = graph.invoke(Command(resume={"approved": False, "comment": "驳回"}), u2)
    assert second["export_status"] == "rejected" and second["exported_path"] is None
    assert graph.get_state(u1).values["review_comment"] == "通过"
    assert graph.get_state(u2).values["review_comment"] == "驳回"
    path = tmp_path / "reports" / "归档-u1.md"
    assert list(path.parent.iterdir()) == [path]
    assert REPORT in path.read_text(encoding="utf-8") and "第二份" in second["report"]
