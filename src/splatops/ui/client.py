"""工作台和 MCP 共用的 HTTP/SSE 客户端，仅依赖 httpx 与标准库。"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from typing import Any, Literal
from urllib.parse import quote

import httpx

DEFAULT_API_URL = "http://127.0.0.1:8000"
ReviewAction = Literal["approve", "reject", "revise"]

_STATUS_FALLBACK_MESSAGES: dict[int, str] = {
    400: "请求参数或上传文件格式有误",
    404: "请求的资源不存在",
    409: "当前状态冲突，无法执行该操作",
    422: "提交的数据未通过校验",
    503: "后端诊断服务暂不可用（请检查 LLM 环境变量配置）",
}


class SplatOpsAPIError(RuntimeError):
    """后端返回非 2xx 错误或响应格式异常时抛出的友好中文异常。"""

    def __init__(self, message: str, status_code: int | None = None, detail: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.detail = detail


class SplatOpsConnectionError(SplatOpsAPIError):
    """无法连接后端服务或请求超时时抛出的异常。"""


def resolve_api_url(api_url: str | None = None) -> str:
    """解析后端地址：优先使用传入值，其次读取环境变量 SPLATOPS_API_URL，最后回退默认本地地址。"""
    raw = api_url if api_url is not None else os.getenv("SPLATOPS_API_URL", DEFAULT_API_URL)
    cleaned = raw.strip().rstrip("/")
    return cleaned or DEFAULT_API_URL


def _diagnostic_payload(baseline_id: str, current_id: str, top_k: int, thread_id: str | None) -> dict[str, Any]:
    payload = {"baseline_id": baseline_id, "current_id": current_id, "top_k": top_k}
    if thread_id:
        payload["thread_id"] = thread_id
    return payload


def _format_validation_detail(items: list[Any]) -> str:
    parts: list[str] = []
    for item in items:
        if isinstance(item, dict):
            loc = ".".join(str(seg) for seg in item.get("loc", ()))
            msg = str(item.get("msg") or "字段不合法")
            parts.append(f"{loc}: {msg}" if loc else msg)
        else:
            parts.append(str(item))
    return "；".join(parts)


def _extract_error_message(status_code: int, body_text: str) -> tuple[str, Any]:
    detail: Any = None
    extracted = ""
    stripped = body_text.strip()
    if stripped:
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict) and "detail" in payload:
            detail = payload["detail"]
            if isinstance(detail, str):
                extracted = detail.strip()
            elif isinstance(detail, list):
                extracted = _format_validation_detail(detail)
            elif detail is not None:
                extracted = str(detail)
        elif payload is not None:
            detail = payload
            extracted = str(payload)
        else:
            detail = stripped
            extracted = stripped[:300]

    fallback = _STATUS_FALLBACK_MESSAGES.get(status_code, f"后端请求失败（HTTP {status_code}）")
    if extracted:
        return f"HTTP {status_code}：{extracted}", detail
    return f"HTTP {status_code}：{fallback}", detail


def iter_sse_events(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    """逐帧解析 SSE `data: {...}` 文本行流，实时产出 JSON 事件字典。"""
    data_lines: list[str] = []

    def flush() -> dict[str, Any]:
        raw = "\n".join(data_lines)
        data_lines.clear()
        try:
            event = json.loads(raw)
        except json.JSONDecodeError as err:
            raise SplatOpsAPIError(
                f"解析 SSE 事件流失败：服务端返回了非法 JSON（{raw[:120]}）",
                detail=raw,
            ) from err
        if not isinstance(event, dict):
            raise SplatOpsAPIError(
                "解析 SSE 事件流失败：事件载荷必须是 JSON 对象",
                detail=event,
            )
        return event

    for line in lines:
        if line == "":
            if data_lines:
                yield flush()
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            value = line[5:]
            if value.startswith(" "):
                value = value[1:]
            data_lines.append(value)

    if data_lines:
        yield flush()


class _BorrowedTransport(httpx.BaseTransport):
    """代理外部传入的 transport，避免单次请求退出上下文时关闭调用方的传输层。"""

    def __init__(self, transport: httpx.BaseTransport) -> None:
        self._transport = transport

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return self._transport.handle_request(request)


class SplatOpsClient:
    """面向 FastAPI 后端的轻量 HTTP/SSE 客户端。"""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = 30.0,
        stream_timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = resolve_api_url(base_url)
        self.timeout = timeout
        self.stream_timeout = stream_timeout
        self._transport = _BorrowedTransport(transport) if transport is not None else None

    def _build_client(self, timeout: float) -> httpx.Client:
        try:
            return httpx.Client(
                base_url=self.base_url,
                timeout=timeout,
                transport=self._transport,
            )
        except httpx.InvalidURL as err:
            raise SplatOpsConnectionError(
                f"后端 API 地址格式无效：{self.base_url}，请输入合法的 http(s):// 地址。"
            ) from err

    def _wrap_transport_error(self, err: httpx.HTTPError) -> SplatOpsConnectionError:
        if isinstance(err, httpx.TimeoutException):
            return SplatOpsConnectionError(
                f"请求后端服务超时（{self.base_url}），请检查服务负载或稍后重试。"
            )
        if isinstance(err, httpx.ConnectError):
            return SplatOpsConnectionError(
                f"无法连接后端服务（{self.base_url}），请确认 FastAPI 后端已启动。"
            )
        return SplatOpsConnectionError(
            f"连接后端服务失败（{self.base_url}）：{err}"
        )

    def _raise_for_status(self, response: httpx.Response) -> None:
        if response.is_success:
            return
        message, detail = _extract_error_message(response.status_code, response.text)
        raise SplatOpsAPIError(message, status_code=response.status_code, detail=detail)

    def _request_json(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            with self._build_client(self.timeout) as client:
                response = client.request(method, path, **kwargs)
        except SplatOpsAPIError:
            raise
        except httpx.HTTPError as err:
            raise self._wrap_transport_error(err) from err

        self._raise_for_status(response)
        try:
            return response.json()
        except ValueError as err:
            raise SplatOpsAPIError(
                f"后端返回了非 JSON 响应（HTTP {response.status_code}）",
                status_code=response.status_code,
                detail=response.text[:300],
            ) from err

    def health(self) -> dict[str, str]:
        return self._request_json("GET", "/health")

    def get_cache_stats(self) -> dict[str, Any]:
        return self._request_json("GET", "/knowledge/cache/stats")

    def list_experiment_summaries(self, scene: str | None = None) -> list[dict[str, Any]]:
        params: dict[str, str] = {"view": "summary"}
        if scene and scene.strip():
            params["scene"] = scene.strip()
        return self._request_json("GET", "/experiments", params=params)

    def get_experiment(self, exp_id: str) -> dict[str, Any]:
        safe_id = quote(exp_id, safe="")
        return self._request_json("GET", f"/experiments/{safe_id}")

    def upload_experiment(
        self,
        filename: str,
        content: bytes,
        content_type: str = "application/json",
    ) -> dict[str, Any]:
        return self._request_json(
            "POST",
            "/experiments/upload",
            files={"file": (filename, content, content_type)},
        )

    def preview_comparison(
        self,
        baseline_id: str,
        current_id: str,
        top_k: int = 3,
    ) -> dict[str, Any]:
        return self._request_json(
            "POST",
            "/comparisons",
            params={"persist": "false"},
            json={"baseline_id": baseline_id, "current_id": current_id, "top_k": top_k},
        )

    def list_comparisons(self, only_anomalies: bool = False) -> list[dict[str, Any]]:
        params = {"only_anomalies": "true" if only_anomalies else "false"}
        return self._request_json("GET", "/comparisons", params=params)

    def run_diagnostic(
        self,
        baseline_id: str,
        current_id: str,
        top_k: int = 3,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        """同步运行诊断，返回最终结果或等待人工审批的状态。"""
        payload = _diagnostic_payload(baseline_id, current_id, top_k, thread_id)
        return self._request_json("POST", "/diagnostics/run", json=payload)

    def stream_diagnostic(
        self,
        baseline_id: str,
        current_id: str,
        top_k: int = 3,
        thread_id: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        payload = _diagnostic_payload(baseline_id, current_id, top_k, thread_id)
        try:
            with self._build_client(self.stream_timeout) as client:
                with client.stream("POST", "/diagnostics/stream", json=payload) as response:
                    if not response.is_success:
                        body_text = response.read().decode("utf-8", errors="replace")
                        message, detail = _extract_error_message(response.status_code, body_text)
                        raise SplatOpsAPIError(message, status_code=response.status_code, detail=detail)
                    yield from iter_sse_events(response.iter_lines())
        except SplatOpsAPIError:
            raise
        except httpx.HTTPError as err:
            raise self._wrap_transport_error(err) from err

    def approve_diagnostic(
        self,
        thread_id: str,
        action: ReviewAction,
        filename: str | None = None,
        comment: str = "",
        feedback: str = "",
    ) -> dict[str, Any]:
        safe_thread = quote(thread_id, safe="")
        payload: dict[str, Any] = {
            "action": action,
            "comment": comment,
            "feedback": feedback,
        }
        if filename is not None and filename.strip():
            payload["filename"] = filename.strip()
        return self._request_json("POST", f"/diagnostics/{safe_thread}/approve", json=payload)

    def search_knowledge(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        return self._request_json(
            "GET",
            "/knowledge/search",
            params={"query": query, "top_k": top_k},
        )

    def upload_knowledge(
        self,
        filename: str,
        content: bytes,
        content_type: str = "text/markdown",
    ) -> dict[str, Any]:
        return self._request_json(
            "POST",
            "/knowledge/upload",
            files={"file": (filename, content, content_type)},
        )
