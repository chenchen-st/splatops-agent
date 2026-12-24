"""SplatOps 前端客户端与工作台包（顶层不导入 streamlit/plotly，保证核心与 CI 轻量可用）。"""

from .client import (
    DEFAULT_API_URL,
    SplatOpsAPIError,
    SplatOpsClient,
    SplatOpsConnectionError,
    iter_sse_events,
    resolve_api_url,
)

__all__ = [
    "DEFAULT_API_URL",
    "SplatOpsAPIError",
    "SplatOpsClient",
    "SplatOpsConnectionError",
    "iter_sse_events",
    "resolve_api_url",
]
