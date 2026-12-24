import builtins
import json
import sys
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from splatops.agent.llm import FakeLLMClient, LLMReply
from splatops.api.app import create_app
from splatops.rag.hybrid import HashEmbedder
from splatops.ui.client import (
    DEFAULT_API_URL,
    SplatOpsAPIError,
    SplatOpsClient,
    SplatOpsConnectionError,
    iter_sse_events,
    resolve_api_url,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
BASELINE = "gear_baseline_v1"
SPECULAR = "gear_specular_v2"
SOURCE = "[01_photometric_and_view_artifacts.md § 高反光金属表面浮尘与局部视角 PSNR 暴跌]"
COLMAP = "[02_geometry_colmap_and_training_stability.md § COLMAP 位姿漂移引发的全局 PSNR 退步与几何重影]"
REPLY = LLMReply(f"建议检查高光区域。{SOURCE}", input_tokens=20, output_tokens=8)


def _sample(exp_id: str) -> dict:
    return json.loads((DATA_DIR / "sample_runs" / f"{exp_id}.json").read_text(encoding="utf-8"))


def _make_backend_client(tmp_path: Path, llm=None) -> TestClient:
    app = create_app(
        database_url=f"sqlite:///{tmp_path / 'ui_test.db'}",
        knowledge_dir=DATA_DIR / "knowledge_base",
        qdrant_location=":memory:",
        embedder=HashEmbedder(),
        checkpoints_path=tmp_path / "checkpoints.db",
        reports_dir=tmp_path / "reports",
        llm=llm,
        redis_url="",
    )
    return TestClient(app)


def _bridge_transport(tc: TestClient) -> httpx.MockTransport:
    """将标准 httpx 请求转发至 FastAPI TestClient，规避私有 _transport 与 httpx2 流类型差异。"""

    def handler(request: httpx.Request) -> httpx.Response:
        target = request.url.raw_path.decode("ascii")
        body = request.read()
        headers = {
            key: value
            for key, value in request.headers.items()
            if key.lower() not in {"host", "content-length"}
        }
        resp = tc.request(request.method, target, content=body or None, headers=headers)
        resp_headers = [
            (k, v)
            for k, v in resp.headers.raw
            if k.lower() != b"content-length"
        ]
        return httpx.Response(
            status_code=resp.status_code,
            headers=resp_headers,
            content=resp.content,
        )

    return httpx.MockTransport(handler)


def test_client_module_does_not_import_streamlit_or_plotly(monkeypatch):
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        root = name.split(".")[0]
        if root in {"streamlit", "plotly"}:
            raise AssertionError(f"禁止核心 UI 客户端导入可选依赖: {name}")
        return real_import(name, *args, **kwargs)

    sys.modules.pop("splatops.ui.client", None)
    sys.modules.pop("splatops.ui", None)
    with patch("builtins.__import__", side_effect=guarded_import):
        import splatops.ui.client as ui_client

        assert ui_client.DEFAULT_API_URL == DEFAULT_API_URL


def test_resolve_api_url(monkeypatch):
    monkeypatch.delenv("SPLATOPS_API_URL", raising=False)
    assert resolve_api_url() == DEFAULT_API_URL
    monkeypatch.setenv("SPLATOPS_API_URL", "http://10.0.0.8:9000/")
    assert resolve_api_url() == "http://10.0.0.8:9000"
    assert resolve_api_url("http://127.0.0.1:8123///") == "http://127.0.0.1:8123"
    assert resolve_api_url("   ") == DEFAULT_API_URL


def test_summary_upload_and_readonly_preview_never_persist(tmp_path):
    with _make_backend_client(tmp_path, llm=FakeLLMClient([REPLY])) as tc:
        client = SplatOpsClient(base_url="http://testserver", transport=_bridge_transport(tc))
        assert client.health() == {"status": "ok"}

        for exp_id in (BASELINE, SPECULAR):
            raw = (DATA_DIR / "sample_runs" / f"{exp_id}.json").read_bytes()
            uploaded = client.upload_experiment(f"{exp_id}.json", raw)
            assert uploaded["exp_id"] == exp_id

        other = _sample(SPECULAR)
        other["exp_id"] = "scene_b_run"
        other["scene"] = "other_scene"
        client.upload_experiment("scene_b.json", json.dumps(other).encode("utf-8"))

        summaries = client.list_experiment_summaries()
        assert len(summaries) == 3
        assert all("per_view" not in item for item in summaries)
        filtered = client.list_experiment_summaries(scene="other_scene")
        assert [item["exp_id"] for item in filtered] == ["scene_b_run"]

        detail = client.get_experiment(BASELINE)
        assert detail["exp_id"] == BASELINE and "per_view" in detail

        preview = client.preview_comparison(BASELINE, SPECULAR, top_k=3)
        assert preview["has_anomaly"] is True
        assert client.list_comparisons() == []
        assert client.list_comparisons(only_anomalies=True) == []


def test_upload_experiment_validation_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/experiments/upload":
            return httpx.Response(
                422,
                json={"detail": [{"loc": ["summary", "psnr"], "msg": "Input should be a valid number"}]},
            )
        return httpx.Response(404, json={"detail": "not found"})

    client = SplatOpsClient(base_url="http://mock", transport=httpx.MockTransport(handler))
    with pytest.raises(SplatOpsAPIError) as exc_info:
        client.upload_experiment("bad.json", b"{}")
    assert exc_info.value.status_code == 422
    assert "summary.psnr" in str(exc_info.value)


def test_stream_diagnostic_and_approval_revise_approve_flow(tmp_path):
    revised = LLMReply(f"请复核 COLMAP 配准。{COLMAP}", input_tokens=22, output_tokens=7)
    with _make_backend_client(tmp_path, llm=FakeLLMClient([REPLY, revised])) as tc:
        for exp_id in (BASELINE, SPECULAR):
            assert tc.post("/experiments", json=_sample(exp_id)).status_code == 200
        client = SplatOpsClient(base_url="http://testserver", transport=_bridge_transport(tc))

        events = list(client.stream_diagnostic(BASELINE, SPECULAR, top_k=1, thread_id="ui-thread"))
        assert [e["event"] for e in events] == ["node"] * 4 + ["interrupt", "done"]
        assert [e["node"] for e in events[:4]] == ["compare", "retrieve_rag", "diagnose", "verify"]
        pending = events[-1]["result"]
        assert pending["awaiting_approval"] is True and pending["thread_id"] == "ui-thread"
        assert pending["llm_calls"] == 1 and pending["total_tokens"] == 28

        # 触发修订（revise）
        after_revise = client.approve_diagnostic(
            "ui-thread",
            action="revise",
            feedback="COLMAP 位姿漂移 重影",
            comment="补充几何排查",
        )
        assert after_revise["awaiting_approval"] is True
        assert after_revise["revision_count"] == 1
        assert after_revise["citations"] == [COLMAP]

        # 批准导出（approve）
        exported = client.approve_diagnostic(
            "ui-thread",
            action="approve",
            filename="ui_report.md",
            comment="审核通过",
        )
        assert exported["awaiting_approval"] is False
        assert exported["export_status"] == "exported"
        assert (tmp_path / "reports" / "ui_report.md").exists()

        # 已关闭会话再次提交 -> 409
        with pytest.raises(SplatOpsAPIError) as exc_info:
            client.approve_diagnostic("ui-thread", action="approve")
        assert exc_info.value.status_code == 409
        assert "待审批" in str(exc_info.value)


def test_stream_diagnostic_reject_flow(tmp_path):
    with _make_backend_client(tmp_path, llm=FakeLLMClient([REPLY])) as tc:
        for exp_id in (BASELINE, SPECULAR):
            assert tc.post("/experiments", json=_sample(exp_id)).status_code == 200
        client = SplatOpsClient(base_url="http://testserver", transport=_bridge_transport(tc))
        events = list(client.stream_diagnostic(BASELINE, SPECULAR, thread_id="ui-reject"))
        assert events[-1]["result"]["awaiting_approval"] is True

        rejected = client.approve_diagnostic("ui-reject", action="reject", comment="退回重测")
        assert rejected["export_status"] == "rejected"
        assert rejected["review_comment"] == "退回重测"
        assert not (tmp_path / "reports").exists()


def test_stream_parses_error_event_and_handles_http_errors():
    sse_payload = (
        ": keep-alive\n\n"
        'data: {"event":"node","thread_id":"t1","node":"compare"}\n\n'
        'data: {"event":"error","thread_id":"t1","detail":"缺少 MODEL_ID 配置"}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/diagnostics/stream":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse_payload.encode("utf-8"),
            )
        return httpx.Response(404, json={"detail": "找不到实验 missing"})

    client = SplatOpsClient(base_url="http://mock", transport=httpx.MockTransport(handler))
    events = list(client.stream_diagnostic("a", "b"))
    assert events == [
        {"event": "node", "thread_id": "t1", "node": "compare"},
        {"event": "error", "thread_id": "t1", "detail": "缺少 MODEL_ID 配置"},
    ]

    with pytest.raises(SplatOpsAPIError) as exc_info:
        client.get_experiment("missing")
    assert exc_info.value.status_code == 404
    assert "找不到实验 missing" in str(exc_info.value)


def test_iter_sse_events_rejects_invalid_json():
    with pytest.raises(SplatOpsAPIError, match="非法 JSON"):
        list(iter_sse_events(["data: {broken", ""]))


def test_iter_sse_events_flushes_trailing_frame():
    events = list(iter_sse_events(['data: {"event":"done","thread_id":"t2"}']))
    assert events == [{"event": "done", "thread_id": "t2"}]


@pytest.mark.parametrize(("status", "detail"), [
    (404, "诊断会话不存在"),
    (409, "报告文件已存在，请更换文件名"),
    (422, "修订意见 feedback 不能为空"),
    (503, "请配置 MODEL_ID 和 ANTHROPIC_API_KEY"),
])
def test_approval_error_codes_parsed_clearly(status, detail):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"detail": detail})

    client = SplatOpsClient(base_url="http://mock", transport=httpx.MockTransport(handler))
    with pytest.raises(SplatOpsAPIError) as exc_info:
        client.approve_diagnostic("t1", action="revise", feedback="重试")
    assert exc_info.value.status_code == status
    assert str(status) in str(exc_info.value)
    assert detail in str(exc_info.value)


def test_stream_http_404_raises_before_iteration():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "找不到实验 ghost"})

    client = SplatOpsClient(base_url="http://mock", transport=httpx.MockTransport(handler))
    with pytest.raises(SplatOpsAPIError) as exc_info:
        list(client.stream_diagnostic("ghost", SPECULAR))
    assert exc_info.value.status_code == 404
    assert "找不到实验 ghost" in str(exc_info.value)


def test_knowledge_search_upload_and_cache_stats(tmp_path):
    with _make_backend_client(tmp_path, llm=FakeLLMClient([])) as tc:
        client = SplatOpsClient(base_url="http://testserver", transport=_bridge_transport(tc))
        stats0 = client.get_cache_stats()
        assert stats0["backend"] == "memory" and stats0["kb_version"] == 0

        # 空命中
        assert client.search_knowledge("ui_probe_doc_token", top_k=2) == []
        stats1 = client.get_cache_stats()
        assert stats1["misses"] == 1

        # 上传新文档递增 kb_version
        uploaded = client.upload_knowledge(
            "probe_runbook.md",
            "## 界面验收手册\nui_probe_doc_token 排查步骤".encode("utf-8"),
        )
        assert uploaded == {"doc_name": "probe_runbook.md", "chunks_indexed": 1}

        hits = client.search_knowledge("ui_probe_doc_token", top_k=1)
        assert len(hits) == 1
        assert hits[0]["doc_name"] == "probe_runbook.md"
        assert hits[0]["bm25_rank"] == 1
        stats2 = client.get_cache_stats()
        assert stats2["kb_version"] == 1


def test_offline_connection_and_timeout_errors():
    def connect_fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    def timeout_fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    offline_client = SplatOpsClient(base_url="http://127.0.0.1:9999", transport=httpx.MockTransport(connect_fail))
    with pytest.raises(SplatOpsConnectionError, match="无法连接后端服务"):
        offline_client.health()

    timeout_client = SplatOpsClient(base_url="http://127.0.0.1:9999", transport=httpx.MockTransport(timeout_fail))
    with pytest.raises(SplatOpsConnectionError, match="超时"):
        timeout_client.get_cache_stats()

    bad_url_client = SplatOpsClient(base_url="http://bad host:abc")
    with pytest.raises(SplatOpsConnectionError):
        bad_url_client.health()


def test_preview_query_string_uses_persist_false():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"has_anomaly": False})

    client = SplatOpsClient(base_url="http://mock", transport=httpx.MockTransport(handler))
    client.preview_comparison("b", "c", top_k=5)
    assert seen["method"] == "POST"
    assert seen["url"] == "http://mock/comparisons?persist=false"
    assert seen["body"] == {"baseline_id": "b", "current_id": "c", "top_k": 5}
