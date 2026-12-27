import json
from pathlib import Path
from uuid import UUID

import httpx
import pytest
from fastapi.testclient import TestClient

try:
    from mcp.shared.memory import create_connected_server_and_client_session as connect
except ImportError:  # SDK 2.x 的 Client 可以直接连接进程内服务。
    from mcp import Client as connect

from splatops.agent.llm import FakeLLMClient, LLMReply
from splatops.api.app import create_app
from splatops.mcp.server import create_mcp_server
from splatops.rag.hybrid import HashEmbedder
from splatops.ui.client import SplatOpsClient

pytestmark = pytest.mark.anyio
DATA = Path(__file__).resolve().parents[1] / "data"
BASELINE = "gear_baseline_v1"
SPECULAR = "gear_specular_v2"
PAIR = {"baseline_id": BASELINE, "current_id": SPECULAR}
SOURCE = "[01_photometric_and_view_artifacts.md § 高反光金属表面浮尘与局部视角 PSNR 暴跌]"
REPLY = LLMReply(f"请检查高光区域。{SOURCE}", input_tokens=20, output_tokens=8)
DIAGNOSTIC_KEYS = {
    "thread_id", "status", "awaiting_approval", "export_status", "report",
    "citations", "trace", "llm_calls", "total_tokens",
}


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def llm():
    return FakeLLMClient([REPLY])


@pytest.fixture
def backend(tmp_path, llm):
    app = create_app(
        database_url=f"sqlite:///{tmp_path / 'runs.db'}", knowledge_dir=DATA / "knowledge_base",
        qdrant_location=":memory:", embedder=HashEmbedder(), redis_url="", llm=llm,
        checkpoints_path=tmp_path / "state.db", reports_dir=tmp_path / "reports",
    )
    with TestClient(app) as api:
        for exp_id in (BASELINE, SPECULAR):
            sample = json.loads((DATA / "sample_runs" / f"{exp_id}.json").read_text(encoding="utf-8"))
            assert api.post("/experiments", json=sample).status_code == 200
        yield api


@pytest.fixture
def requests():
    return []


def _server(handler):
    return create_mcp_server(SplatOpsClient("http://testserver", transport=httpx.MockTransport(handler)))


@pytest.fixture
async def session(backend, requests):
    def bridge(request):
        requests.append(request)
        response = backend.request(
            request.method, request.url.raw_path.decode("ascii"), content=request.read(),
            headers={"content-type": "application/json"},
        )
        return httpx.Response(response.status_code, content=response.content)

    async with connect(_server(bridge)) as client:
        yield client


async def call(session, tool, **arguments):
    result = (await session.call_tool(tool, arguments)).model_dump(by_alias=True)
    assert not result["isError"], result["content"]
    return result["structuredContent"]


async def error(session, tool, **arguments):
    result = (await session.call_tool(tool, arguments)).model_dump(by_alias=True)
    assert result["isError"]
    message = result["content"][0]["text"]
    assert "Traceback" not in message and "private-marker" not in message
    return message


async def test_sdk_tool_allowlist_and_schema(session):
    tools = {t.name: t.model_dump(by_alias=True) for t in (await session.list_tools()).tools}
    assert set(tools) == {"list_experiments", "compare_experiments", "search_3dgs_runbook", "run_3dgs_diagnostic"}
    assert not any(word in name.lower() for name in tools for word in ("approve", "export", "write", "delete"))
    for name, tool in tools.items():
        props = tool["inputSchema"]["properties"]
        assert tool["description"] and all(field["description"] for field in props.values())
        assert tool["annotations"]["readOnlyHint"] == (name != "run_3dgs_diagnostic")
        if name != "list_experiments":
            assert props["top_k"]["default"] == 3 and props["top_k"]["minimum"] == 1
    limit = tools["list_experiments"]["inputSchema"]["properties"]["limit"]
    assert (limit["minimum"], limit["default"], limit["maximum"]) == (1, 20, 100)
    assert set(tools["run_3dgs_diagnostic"]["inputSchema"]["properties"]) == {*PAIR, "top_k", "thread_id"}


async def test_summary_limit_scene_and_light_payload(session, requests):
    page = await call(session, "list_experiments", limit=1)
    assert page["total_count"] == 2 and page["returned_count"] == 1 and page["truncated"] is True
    item, = page["experiments"]
    assert item["exp_id"] == BASELINE
    assert set(item) == {"exp_id", "scene", "psnr", "ssim", "lpips", "num_gaussians", "peak_vram_mb", "created_at"}
    assert requests[0].method == "GET" and requests[0].url.params["view"] == "summary"
    full = await call(session, "list_experiments", scene=item["scene"], limit=100)
    assert full["returned_count"] == 2 and full["truncated"] is False
    assert all("per_view" not in row and "hyperparams" not in row for row in full["experiments"])
    assert await call(session, "list_experiments", scene="absent") == {
        "total_count": 0, "returned_count": 0, "truncated": False, "experiments": [],
    }
    assert requests[-1].url.params["scene"] == "absent"


@pytest.mark.parametrize("limit", [0, 101])
async def test_limit_out_of_range_never_reaches_backend(session, requests, limit):
    assert "limit" in await error(session, "list_experiments", limit=limit)
    assert requests == []


async def test_comparison_is_read_only(session, backend, requests):
    result = await call(session, "compare_experiments", **PAIR, top_k=1)
    assert result["has_anomaly"] and result["avg_psnr_diff"] == -0.85
    assert [v["view_id"] for v in result["worst_regressions"]] == ["view_04"]
    assert requests[0].method == "POST" and requests[0].url.raw_path == b"/comparisons?persist=false"
    assert backend.get("/comparisons").json() == []


async def test_runbook_evidence_cache_and_refusal(session, backend):
    query = "COLMAP 位姿漂移 重影"
    result = await call(session, "search_3dgs_runbook", query=query, top_k=1)
    assert result["query"] == query and result["hit_count"] == 1 and result["honest_refusal"] is False
    hit, = result["hits"]
    assert hit["source"].startswith("[02_geometry_colmap_and_training_stability.md § COLMAP 位姿漂移")
    assert hit["source"].endswith("]") and hit["content"] and hit["score"] > 0
    assert hit["rank"] == 1 and hit["bm25_rank"] == 1 and hit["vector_rank"]
    assert await call(session, "search_3dgs_runbook", query=query, top_k=1) == result
    stats = backend.get("/knowledge/cache/stats").json()
    assert stats["hits"] == stats["misses"] == 1
    unrelated = "明天杭州天气怎么样"
    assert await call(session, "search_3dgs_runbook", query=unrelated) == {
        "query": unrelated, "hit_count": 0, "honest_refusal": True, "hits": [],
    }


async def test_passing_diagnostic_skips_llm_and_approval(session, requests, llm, tmp_path):
    result = await call(session, "run_3dgs_diagnostic", baseline_id=BASELINE, current_id=BASELINE)
    assert set(result) == DIAGNOSTIC_KEYS
    assert UUID(result["thread_id"]) and "thread_id" not in json.loads(requests[0].content)
    assert result["status"] == "passed" and result["trace"] == ["compare", "pass_report"]
    assert result["llm_calls"] == result["total_tokens"] == llm.call_count == 0
    assert result["awaiting_approval"] is False and result["export_status"] == "not_applicable"
    assert not (tmp_path / "reports").exists()


async def test_anomaly_stops_at_human_review(session, requests, backend, tmp_path):
    args = {**PAIR, "thread_id": "mcp-review", "top_k": 1}
    result = await call(session, "run_3dgs_diagnostic", **args)
    assert set(result) == DIAGNOSTIC_KEYS | {"next_action"}
    assert result["thread_id"] == args["thread_id"] and result["status"] == "diagnosed"
    assert result["awaiting_approval"] is True and result["export_status"] == "pending"
    assert result["report"] == REPLY.text and result["citations"] == [SOURCE]
    assert result["llm_calls"] == 1 and result["total_tokens"] == 28
    assert "MCP 不提供批准写盘工具" in result["next_action"] and "工程师" in result["next_action"]
    assert [(req.method, req.url.path) for req in requests] == [("POST", "/diagnostics/run")]
    assert json.loads(requests[0].content) == args
    assert len(backend.get("/comparisons").json()) == 1
    assert not (tmp_path / "reports").exists()


@pytest.mark.parametrize("tool", ["compare_experiments", "run_3dgs_diagnostic"])
async def test_missing_experiment(session, tool):
    message = await error(session, tool, baseline_id=BASELINE, current_id="missing")
    assert "404" in message and "找不到实验" in message


async def test_backend_503_is_sanitized(session, llm, monkeypatch, tmp_path):
    def failed(system, user):
        raise RuntimeError("Traceback private-marker")

    monkeypatch.setattr(llm, "complete", failed)
    message = await error(session, "run_3dgs_diagnostic", **PAIR)
    assert "503" in message and "暂不可用" in message
    assert not (tmp_path / "reports").exists()


async def test_backend_422_is_sanitized():
    def handler(request):
        return httpx.Response(422, json={"detail": [{"msg": "Traceback private-marker"}]})

    async with connect(_server(handler)) as session:
        message = await error(session, "run_3dgs_diagnostic", **PAIR)
        assert "422" in message and "校验" in message


@pytest.mark.parametrize("exception,hint", [(httpx.ConnectError, "无法连接"), (httpx.ReadTimeout, "超时")])
async def test_offline_and_timeout(exception, hint):
    def handler(request):
        raise exception("private-marker", request=request)

    async with connect(_server(handler)) as session:
        assert hint in await error(session, "run_3dgs_diagnostic", **PAIR)


@pytest.mark.parametrize("override,base", [(None, "http://127.0.0.1:8000"), ("http://local.test:9001/", "http://local.test:9001")])
async def test_mcp_default_and_configured_api(monkeypatch, override, base):
    if override is None:
        monkeypatch.delenv("SPLATOPS_API_URL", raising=False)
    else:
        monkeypatch.setenv("SPLATOPS_API_URL", override)

    def send(client, request, **kwargs):
        assert str(request.url) == f"{base}/experiments?view=summary"
        return httpx.Response(200, json=[], request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    async with connect(create_mcp_server()) as session:
        assert (await call(session, "list_experiments"))["total_count"] == 0
