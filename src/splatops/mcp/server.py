"""SplatOps MCP 服务。所有数据操作均由 FastAPI 后端执行。"""

import argparse
import asyncio
from typing import Annotated, Any

import httpx
from mcp import types
from pydantic import Field

from splatops.ui.client import SplatOpsAPIError, SplatOpsClient, SplatOpsConnectionError

try:
    from mcp.server.fastmcp import FastMCP
    from mcp.server.fastmcp.exceptions import ToolError
except ModuleNotFoundError as exc:
    if exc.name != "mcp.server.fastmcp":
        raise
    # 官方 SDK 2.x 将 FastMCP 更名为 MCPServer。
    from mcp.server.mcpserver import MCPServer as FastMCP
    from mcp.server.mcpserver.exceptions import ToolError


BaselineID = Annotated[str, Field(description="基线实验 ID / Baseline experiment ID")]
CurrentID = Annotated[str, Field(description="候选实验 ID / Candidate experiment ID")]
TopK = Annotated[int, Field(ge=1, description="视角或检索结果数量上限 / Maximum views or hits")]
SUMMARY_FIELDS = ("exp_id", "scene", "psnr", "ssim", "lpips", "num_gaussians", "peak_vram_mb", "created_at")
DIAGNOSTIC_FIELDS = (
    "thread_id", "status", "awaiting_approval", "export_status", "report",
    "citations", "trace", "llm_calls", "total_tokens",
)
REVIEW_NOTICE = (
    "为防止外部 Agent 越权写本地磁盘，MCP 不提供批准写盘工具，"
    "请由工程师在 SplatOps 工作台或审批 API 手动确认。"
)


def _hints(read_only: bool) -> dict:
    if not hasattr(types, "ToolAnnotations"):  # 早期 1.x 尚未支持工具注解
        return {}
    return {"annotations": types.ToolAnnotations.model_validate({
        "readOnlyHint": read_only, "destructiveHint": False, "idempotentHint": read_only,
    })}


async def _request(method, *args, **kwargs):
    """同步 HTTP 调用放到工作线程，错误仅返回可公开的提示。"""
    try:
        return await asyncio.to_thread(method, *args, **kwargs)
    except SplatOpsConnectionError as err:
        if isinstance(err.__cause__, httpx.TimeoutException):
            raise ToolError("请求 SplatOps 后端超时，请检查服务负载或稍后重试。") from None
        raise ToolError("无法连接 SplatOps 后端，请确认 FastAPI 已启动并检查 SPLATOPS_API_URL。") from None
    except SplatOpsAPIError as err:
        message = {
            404: "找不到实验或接口，请检查实验 ID 和后端地址。",
            422: "请求参数未通过校验，请检查实验 ID 和 top_k 等参数。",
            503: "诊断服务暂不可用，请检查后端模型配置或稍后重试。",
        }.get(err.status_code, "后端响应异常，请检查 SplatOps 服务。")
        prefix = f"HTTP {err.status_code} " if err.status_code else ""
        raise ToolError(prefix + message) from None


def create_mcp_server(client: SplatOpsClient | None = None) -> FastMCP:
    api = client if client is not None else SplatOpsClient()
    server = FastMCP("SplatOps", instructions="3DGS 实验诊断。报告归档须由工程师手动确认。")

    @server.tool(**_hints(True))
    async def list_experiments(
        scene: Annotated[str | None, Field(description="按场景筛选 / Optional scene filter")] = None,
        limit: Annotated[int, Field(ge=1, le=100, description="最多返回条数 / Maximum summaries")] = 20,
    ) -> dict[str, Any]:
        """按 PSNR 降序列出轻量实验摘要。List compact experiment summaries by descending PSNR."""
        rows = await _request(api.list_experiment_summaries, scene=scene)
        items = [{k: row[k] for k in SUMMARY_FIELDS if k in row} for row in rows[:limit]]
        return {"total_count": len(rows), "returned_count": len(items),
                "truncated": len(rows) > len(items), "experiments": items}

    @server.tool(**_hints(True))
    async def compare_experiments(
        baseline_id: BaselineID, current_id: CurrentID, top_k: TopK = 3,
    ) -> dict[str, Any]:
        """只读预览指标、超参变化和退步视角。Compare two runs without saving a comparison."""
        return await _request(api.preview_comparison, baseline_id, current_id, top_k=top_k)

    @server.tool(**_hints(True))
    async def search_3dgs_runbook(
        query: Annotated[str, Field(description="故障描述或超参名 / Symptom or hyperparameter")],
        top_k: TopK = 3,
    ) -> dict[str, Any]:
        """检索 3DGS 排障手册，未命中时明确拒答。Search cited runbooks and flag missing evidence."""
        rows = await _request(api.search_knowledge, query, top_k=top_k)
        hits = [{
            "rank": rank, "source": f"[{row['doc_name']} § {row['section_title']}]",
            "score": row["score"], "bm25_rank": row.get("bm25_rank"), "vector_rank": row.get("vector_rank"),
            "content": row["content"],
        } for rank, row in enumerate(rows, 1)]
        return {"query": query, "hit_count": len(hits), "honest_refusal": not hits, "hits": hits}

    @server.tool(**_hints(False))
    async def run_3dgs_diagnostic(
        baseline_id: BaselineID, current_id: CurrentID, top_k: TopK = 3,
        thread_id: Annotated[str | None, Field(description="可选诊断会话 ID / Optional diagnostic thread ID")] = None,
    ) -> dict[str, Any]:
        """运行诊断并记录对比，报告归档须人工确认。Run and record a diagnosis. A human must confirm report export."""
        state = await _request(api.run_diagnostic, baseline_id, current_id, top_k=top_k, thread_id=thread_id)
        result = {key: state[key] for key in DIAGNOSTIC_FIELDS}
        if result["awaiting_approval"]:
            result["next_action"] = REVIEW_NOTICE
        return result

    return server


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m splatops.mcp.server",
        description="通过 stdio 启动 SplatOps MCP 服务。SPLATOPS_API_URL 默认指向 http://127.0.0.1:8000。",
    )
    parser.parse_args()
    create_mcp_server().run(transport="stdio")


if __name__ == "__main__":
    main()
