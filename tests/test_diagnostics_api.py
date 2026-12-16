import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from splatops.agent.llm import FakeLLMClient, LLMReply, LazyAnthropicChatClient
from splatops.api.app import create_app
from splatops.rag.hybrid import HashEmbedder


DATA = Path(__file__).resolve().parents[1] / "data"
ANOMALY = {"baseline_id": "gear_baseline_v1", "current_id": "gear_specular_v2"}
NORMAL = {**ANOMALY, "current_id": ANOMALY["baseline_id"]}
SOURCE = "[01_photometric_and_view_artifacts.md § 高反光金属表面浮尘与局部视角 PSNR 暴跌]"
REPLY = LLMReply(f"复核高光区域。{SOURCE}", input_tokens=19, output_tokens=6)


def api_client(tmp_path, llm):
    return TestClient(create_app(
        database_url=f"sqlite:///{tmp_path / 'runs.db'}",
        knowledge_dir=DATA / "knowledge_base",
        qdrant_location=":memory:",
        embedder=HashEmbedder(),
        checkpoints_path=tmp_path / "state" / "checkpoints.db",
        reports_dir=tmp_path / "reports",
        llm=llm,
    ))


def seed(client):
    for exp_id in ANOMALY.values():
        path = DATA / "sample_runs" / f"{exp_id}.json"
        assert client.post("/experiments", json=json.loads(path.read_text(encoding="utf-8"))).status_code == 200


@pytest.fixture
def client(tmp_path):
    with api_client(tmp_path, FakeLLMClient([REPLY])) as client:
        seed(client)
        yield client


def test_pass_returns_a_uuid_and_skips_approval(client, tmp_path):
    response = client.post("/diagnostics/run", json=NORMAL)
    assert response.status_code == 200
    result = response.json()
    assert UUID(result["thread_id"]).version == 4
    assert result["status"] == "passed" and result["export_status"] == "not_applicable"
    assert result["awaiting_approval"] is False and result["approval_proposal"] is None
    assert result["llm_calls"] == result["total_tokens"] == 0
    assert result["trace"] == ["compare", "pass_report"]
    assert client.post(f"/diagnostics/{result['thread_id']}/approve", json={"approved": True}).status_code == 409
    assert not (tmp_path / "reports").exists()


def test_run_then_approve_after_restart(tmp_path):
    with api_client(tmp_path, FakeLLMClient([REPLY])) as client:
        seed(client)
        response = client.post("/diagnostics/run", json={**ANOMALY, "thread_id": "restart"})
        assert response.status_code == 200
        pending = response.json()
        assert pending["thread_id"] == "restart" and pending["awaiting_approval"] is True
        assert pending["status"] == "diagnosed" and pending["export_status"] == "pending"
        assert pending["approval_proposal"]["report"] == pending["report"] == REPLY.text
        assert pending["approval_proposal"]["citations"] == pending["citations"] == [SOURCE]
        assert pending["llm_calls"] == 1 and pending["total_tokens"] == 25
        assert not (tmp_path / "reports").exists()

    llm = FakeLLMClient([])
    with api_client(tmp_path, llm) as reopened:
        url = "/diagnostics/restart/approve"
        response = reopened.post(url, json={"approved": True, "comment": "确认归档"})
        assert response.status_code == 200
        result = response.json()
        assert result["awaiting_approval"] is False and result["approval_proposal"] is None
        assert result["export_status"] == "exported" and result["review_comment"] == "确认归档"
        assert result["trace"] == pending["trace"] + ["approve_export"]
        path = tmp_path / "reports" / pending["approval_proposal"]["proposed_filename"]
        assert Path(result["exported_path"]) == path.resolve() and REPLY.text in path.read_text(encoding="utf-8")
        assert reopened.post(url, json={"approved": True}).status_code == 409
        assert llm.call_count == 0 and len(reopened.get("/comparisons").json()) == 1


def test_approval_errors_keep_the_same_report_pending(client, tmp_path):
    url = "/diagnostics/retry/approve"
    assert client.post(url, json={"approved": True}).status_code == 404
    pending = client.post("/diagnostics/run", json={**ANOMALY, "thread_id": "retry"}).json()
    assert client.post(url, json={"approved": "false"}).status_code == 422
    assert client.post(url, json={"approved": True, "filename": "../../escape.md"}).status_code == 422
    reports = tmp_path / "reports"
    assert not reports.exists() and not (tmp_path.parent / "escape.md").exists()
    reports.mkdir()
    saved = reports / "saved.md"
    saved.write_text("已有报告", encoding="utf-8")
    assert client.post(url, json={"approved": True, "filename": saved.name}).status_code == 409
    assert saved.read_text(encoding="utf-8") == "已有报告"
    response = client.post(url, json={"approved": True, "filename": "new.md"})
    assert response.status_code == 200 and response.json()["export_status"] == "exported"
    assert response.json()["trace"] == pending["trace"] + ["approve_export"]
    assert REPLY.text in (reports / "new.md").read_text(encoding="utf-8")


def test_only_one_concurrent_approval_can_export(client, tmp_path):
    client.post("/diagnostics/run", json={**ANOMALY, "thread_id": "double"})

    def approve(filename):
        response = client.post("/diagnostics/double/approve", json={"approved": True, "filename": filename})
        return response.status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(approve, ["first.md", "second.md"])) == [200, 409]
    assert len(list((tmp_path / "reports").glob("*.md"))) == 1


def stream_events(client, body):
    with client.stream("POST", "/diagnostics/stream", json=body) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        frames = response.read().decode("utf-8").split("\n\n")
    assert frames.pop() == "" and all(frame.startswith("data: ") for frame in frames)
    return [json.loads(frame.removeprefix("data: ")) for frame in frames]


def test_stream_nodes_interrupt_done_then_reject(client, tmp_path):
    events = stream_events(client, ANOMALY)
    nodes = ["compare", "retrieve_rag", "diagnose", "verify"]
    assert [e["event"] for e in events] == ["node"] * 4 + ["interrupt", "done"]
    assert [e["node"] for e in events[:4]] == nodes
    result = events[-1]["result"]
    assert {e["thread_id"] for e in events} == {result["thread_id"]}
    assert events[-2]["approval_proposal"] == result["approval_proposal"]
    assert result["awaiting_approval"] is True and result["export_status"] == "pending"
    assert result["report"] == REPLY.text and result["trace"] == nodes and result["total_tokens"] == 25
    url = f"/diagnostics/{result['thread_id']}/approve"
    rejected = client.post(url, json={"approved": False, "comment": "补充实验"}).json()
    assert rejected["export_status"] == "rejected" and rejected["exported_path"] is None
    assert rejected["review_comment"] == "补充实验" and rejected["awaiting_approval"] is False
    assert client.post(url, json={"approved": True}).status_code == 409
    assert not (tmp_path / "reports").exists()


def test_stream_pass_ends_without_interrupt(client):
    events = stream_events(client, {**NORMAL, "thread_id": "normal"})
    assert [e.get("node", e["event"]) for e in events] == ["compare", "pass_report", "done"]
    assert events[-1]["result"]["status"] == "passed"
    assert all(e["thread_id"] == "normal" for e in events)


@pytest.mark.parametrize("endpoint", ["run", "stream"])
def test_validate_before_running_or_streaming(client, endpoint):
    url = f"/diagnostics/{endpoint}"
    assert client.post(url, json={**ANOMALY, "top_k": 0}).status_code == 422
    for field in ANOMALY:
        response = client.post(url, json={**ANOMALY, field: "missing_exp"})
        assert response.status_code == 404 and "missing_exp" in response.json()["detail"]
    assert client.get("/comparisons").json() == []


def test_no_credentials_needed_until_diagnosis(tmp_path, monkeypatch):
    for key in ("MODEL_ID", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    load = Mock()
    monkeypatch.setattr("splatops.agent.llm.load_dotenv", load)
    with api_client(tmp_path, None) as client:
        seed(client)
        assert client.get("/health").status_code == 200
        assert client.get("/experiments").status_code == 200
        assert client.post("/diagnostics/run", json=NORMAL).json()["llm_calls"] == 0
        load.assert_not_called()
        error = client.post("/diagnostics/run", json=ANOMALY)
        assert error.status_code == 503
        assert all(k in error.json()["detail"] for k in ("MODEL_ID", "ANTHROPIC_API_KEY"))
        events = stream_events(client, ANOMALY)
        assert events[-1]["event"] == "error" and events[-1]["detail"] == error.json()["detail"]


def test_lazy_client_loads_dotenv_once_and_reuses_model(monkeypatch):
    def configure():
        monkeypatch.setenv("MODEL_ID", "fake-model")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")

    load = Mock(side_effect=configure)
    model = Mock(return_value=FakeLLMClient([REPLY, REPLY]))
    monkeypatch.setattr("splatops.agent.llm.load_dotenv", load)
    monkeypatch.setattr("splatops.agent.llm.AnthropicChatClient", model)
    client = LazyAnthropicChatClient()
    model.assert_not_called()
    assert client.complete("system", "first") == client.complete("system", "second") == REPLY
    load.assert_called_once()
    model.assert_called_once()
