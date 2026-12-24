"""SplatOps Agent — Streamlit 工业级 3DGS 实验诊断与 MLOps 可视化工作台。"""

from __future__ import annotations

import html
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from splatops.ui.client import (
    DEFAULT_API_URL,
    SplatOpsAPIError,
    SplatOpsClient,
    resolve_api_url,
)

# 与后端 analyzer.py 保持一致的告警阈值（纯展示常量，避免前端强耦合后端域模块）
AVG_PSNR_DROP_THRESHOLD = -1.0
VIEW_PSNR_DROP_THRESHOLD = -3.0

MAIN_PIPELINE_NODES = [
    ("compare", "指标对比"),
    ("retrieve_rag", "混合检索"),
    ("rewrite_query", "查询改写"),
    ("diagnose", "根因诊断"),
    ("verify", "出处核验"),
    ("approve_export", "人工审批"),
]

NAV_OVERVIEW = "📊 实验总览与排行榜"
NAV_DIAGNOSTICS = "🩺 退化对比与 AI 诊断"
NAV_KNOWLEDGE = "📚 知识库与缓存看板"

BACKEND_START_CMD = (
    "uvicorn splatops.api.app:app --host 127.0.0.1 --port 8000"
)

_STATUS_LABELS: dict[str, tuple[str, str]] = {
    "passed": ("指标达标", "pass"),
    "diagnosed": ("已完成诊断", "info"),
    "needs_review": ("需人工复核", "warn"),
    "insufficient_knowledge": ("知识库不足 · 拒答", "warn"),
}

_EXPORT_LABELS: dict[str, tuple[str, str]] = {
    "pending": ("待人工审批", "warn"),
    "exported": ("已批准导出", "pass"),
    "rejected": ("已驳回不导出", "danger"),
    "not_applicable": ("无需导出", "muted"),
    "revising": ("修订重写中", "info"),
}


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.35rem;
            padding-bottom: 2.2rem;
            max-width: 1440px;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0D1528 0%, #09101E 100%);
            border-right: 1px solid #1E2D4A;
        }
        .ops-brand {
            padding: 0.75rem 0.9rem;
            border-radius: 12px;
            background: linear-gradient(135deg, rgba(56,189,248,0.14), rgba(16,185,129,0.06));
            border: 1px solid rgba(56,189,248,0.28);
            margin-bottom: 0.85rem;
        }
        .ops-brand-title {
            font-size: 1.18rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: 0.01em;
            margin: 0;
        }
        .ops-brand-sub {
            font-size: 0.78rem;
            color: #94A3B8;
            margin: 0.18rem 0 0 0;
        }
        .ops-hero {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.9rem 1.25rem;
            border-radius: 14px;
            background: linear-gradient(120deg, #111A2E 0%, #0F223D 65%, #112A3A 100%);
            border: 1px solid #1E3254;
            margin-bottom: 0.95rem;
        }
        .ops-hero-title {
            font-size: 1.42rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0;
        }
        .ops-hero-desc {
            font-size: 0.84rem;
            color: #94A3B8;
            margin: 0.2rem 0 0 0;
        }
        .ops-kpi {
            background: #111A2E;
            border: 1px solid #1E2D4A;
            border-top: 2px solid #38BDF8;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            min-height: 92px;
        }
        .ops-kpi.accent-green { border-top-color: #10B981; }
        .ops-kpi.accent-amber { border-top-color: #F59E0B; }
        .ops-kpi.accent-rose { border-top-color: #F43F5E; }
        .ops-kpi-label {
            font-size: 0.76rem;
            color: #94A3B8;
            letter-spacing: 0.03em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }
        .ops-kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #F8FAFC;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
        }
        .ops-kpi-sub {
            font-size: 0.75rem;
            color: #64748B;
            margin-top: 0.25rem;
            font-variant-numeric: tabular-nums;
        }
        .ops-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.32rem;
            padding: 0.2rem 0.62rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            line-height: 1.3;
            border: 1px solid transparent;
            white-space: nowrap;
        }
        .ops-badge-pass {
            color: #34D399; background: rgba(16,185,129,0.14); border-color: rgba(16,185,129,0.35);
        }
        .ops-badge-info {
            color: #38BDF8; background: rgba(56,189,248,0.14); border-color: rgba(56,189,248,0.35);
        }
        .ops-badge-warn {
            color: #FBBF24; background: rgba(245,158,11,0.15); border-color: rgba(245,158,11,0.38);
        }
        .ops-badge-danger {
            color: #FB7185; background: rgba(244,63,94,0.15); border-color: rgba(244,63,94,0.38);
        }
        .ops-badge-muted {
            color: #94A3B8; background: rgba(148,163,184,0.12); border-color: rgba(148,163,184,0.28);
        }
        .ops-mini-card {
            background: #0F172A;
            border: 1px solid #1E2D4A;
            border-radius: 10px;
            padding: 0.7rem 0.85rem;
            margin-top: 0.6rem;
            font-size: 0.82rem;
        }
        .ops-mini-row {
            display: flex;
            justify-content: space-between;
            padding: 0.18rem 0;
            color: #CBD5E1;
            font-variant-numeric: tabular-nums;
        }
        .ops-mini-row span:first-child { color: #64748B; }
        .ops-stepper {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            align-items: center;
            margin: 0.6rem 0 0.8rem 0;
        }
        .ops-step {
            padding: 0.34rem 0.72rem;
            border-radius: 9px;
            font-size: 0.78rem;
            font-weight: 600;
            border: 1px solid #1E2D4A;
            background: #0F172A;
            color: #64748B;
        }
        .ops-step.done {
            border-color: rgba(16,185,129,0.45);
            background: rgba(16,185,129,0.12);
            color: #34D399;
        }
        .ops-step.active {
            border-color: rgba(56,189,248,0.65);
            background: rgba(56,189,248,0.16);
            color: #7DD3FC;
        }
        .ops-step.waiting {
            border-color: rgba(245,158,11,0.65);
            background: rgba(245,158,11,0.16);
            color: #FCD34D;
        }
        .ops-step-arrow { color: #334155; font-size: 0.85rem; }
        .ops-citation {
            display: inline-block;
            padding: 0.22rem 0.58rem;
            margin: 0.18rem 0.28rem 0.18rem 0;
            border-radius: 8px;
            background: rgba(56,189,248,0.12);
            border: 1px solid rgba(56,189,248,0.32);
            color: #7DD3FC;
            font-size: 0.78rem;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        }
        .ops-rag-card {
            background: #111A2E;
            border: 1px solid #1E2D4A;
            border-left: 3px solid #38BDF8;
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.75rem;
        }
        .ops-rag-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.45rem;
        }
        .ops-rag-body {
            color: #CBD5E1;
            font-size: 0.88rem;
            line-height: 1.55;
            white-space: pre-wrap;
        }
        .ops-approval-banner {
            border-radius: 12px;
            padding: 0.75rem 1rem;
            background: rgba(245,158,11,0.1);
            border: 1px solid rgba(245,158,11,0.42);
            margin-bottom: 0.7rem;
            color: #FDE68A;
            font-size: 0.88rem;
        }
        .ops-report-box {
            background: #0F172A;
            border: 1px solid #1E2D4A;
            border-radius: 10px;
            padding: 0.95rem 1.15rem;
            margin: 0.45rem 0 0.75rem 0;
        }
        .ops-section-title {
            font-size: 1rem;
            font-weight: 650;
            color: #E2E8F0;
            margin: 0.5rem 0 0.55rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _badge_html(text: str, variant: str = "muted") -> str:
    return f'<span class="ops-badge ops-badge-{_esc(variant)}">{_esc(text)}</span>'


def _kpi_card_html(label: str, value: str, sub: str = "", accent: str = "") -> str:
    cls = f"ops-kpi {accent}".strip()
    return (
        f'<div class="{cls}">'
        f'<div class="ops-kpi-label">{_esc(label)}</div>'
        f'<div class="ops-kpi-value">{_esc(value)}</div>'
        f'<div class="ops-kpi-sub">{_esc(sub)}</div>'
        f"</div>"
    )


def _chart_layout(title: str, xaxis_title: str, yaxis_title: str, height: int = 360) -> dict[str, Any]:
    return {
        "title": {"text": title, "font": {"size": 14, "color": "#E2E8F0"}},
        "paper_bgcolor": "#111A2E",
        "plot_bgcolor": "#0F172A",
        "font": {"color": "#CBD5E1", "size": 12},
        "height": height,
        "margin": {"l": 56, "r": 24, "t": 46, "b": 48},
        "xaxis": {"title": xaxis_title, "gridcolor": "#1E2D4A", "zerolinecolor": "#334155"},
        "yaxis": {"title": yaxis_title, "gridcolor": "#1E2D4A", "zerolinecolor": "#334155"},
        "legend": {"bgcolor": "rgba(15,23,42,0.5)", "bordercolor": "#1E2D4A", "borderwidth": 1},
    }


def _render_stepper_html(
    executed_nodes: list[str],
    active_node: str | None = None,
    awaiting_approval: bool = False,
) -> str:
    done_set = set(executed_nodes)
    parts: list[str] = []
    for idx, (node_key, label) in enumerate(MAIN_PIPELINE_NODES):
        if idx > 0:
            parts.append('<span class="ops-step-arrow">→</span>')
        if node_key == "approve_export" and awaiting_approval:
            cls = "ops-step waiting"
            mark = "⏸ "
        elif node_key == active_node:
            cls = "ops-step active"
            mark = "● "
        elif node_key in done_set:
            cls = "ops-step done"
            mark = "✓ "
        else:
            cls = "ops-step"
            mark = ""
        parts.append(f'<span class="{cls}">{mark}{_esc(node_key)} · {_esc(label)}</span>')

    extras = [
        node for node in ("pass_report", "refuse_report") if node in done_set
    ]
    for extra in extras:
        label = "达标直出" if extra == "pass_report" else "诚实拒答"
        parts.append('<span class="ops-step-arrow">|</span>')
        parts.append(f'<span class="ops-step done">✓ {_esc(extra)} · {_esc(label)}</span>')

    return f'<div class="ops-stepper">{"".join(parts)}</div>'


def _format_created_at(value: Any) -> str:
    text = str(value or "")
    return text.replace("T", " ")[:19] if text else "—"


def _init_session_state() -> None:
    st.session_state.setdefault("api_url", resolve_api_url())
    st.session_state.setdefault("preview_result", None)
    st.session_state.setdefault("diagnostic_result", None)
    st.session_state.setdefault("stream_trace", [])
    st.session_state.setdefault("stream_error", None)
    st.session_state.setdefault("approval_error", None)
    st.session_state.setdefault("approval_notice", None)
    st.session_state.setdefault("exp_upload_notice", None)
    st.session_state.setdefault("kb_upload_notice", None)
    st.session_state.setdefault("kb_search_query", "")
    st.session_state.setdefault("kb_search_hits", None)


def _render_sidebar() -> tuple[str, SplatOpsClient, bool, dict[str, Any] | None]:
    with st.sidebar:
        st.markdown(
            """
            <div class="ops-brand">
                <p class="ops-brand-title">◆ SplatOps Agent</p>
                <p class="ops-brand-sub">3DGS 智能实验诊断平台</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        api_url = st.text_input(
            "后端 API 地址",
            value=st.session_state["api_url"],
            help=f"默认读取环境变量 SPLATOPS_API_URL（当前回退：{DEFAULT_API_URL}）",
            key="api_url_input",
        )
        st.session_state["api_url"] = api_url.strip() or DEFAULT_API_URL
        client = SplatOpsClient(base_url=st.session_state["api_url"])

        online = False
        offline_reason = ""
        cache_stats: dict[str, Any] | None = None
        try:
            client.health()
            online = True
        except SplatOpsAPIError as err:
            offline_reason = str(err)

        if online:
            st.markdown(
                _badge_html("● 后端在线 · FastAPI", "pass"),
                unsafe_allow_html=True,
            )
            try:
                cache_stats = client.get_cache_stats()
            except SplatOpsAPIError:
                cache_stats = None
        else:
            st.markdown(
                _badge_html("● 后端离线", "danger"),
                unsafe_allow_html=True,
            )
            st.caption(offline_reason)
            st.code(BACKEND_START_CMD, language="powershell")

        st.divider()
        workspace = st.radio(
            "工作区导航",
            options=[NAV_OVERVIEW, NAV_DIAGNOSTICS, NAV_KNOWLEDGE],
            label_visibility="collapsed",
            key="workspace_nav",
        )

        st.divider()
        if cache_stats:
            hit_rate_pct = f"{cache_stats.get('hit_rate', 0.0) * 100:.1f}%"
            backend = cache_stats.get("backend", "unknown")
            kb_version = cache_stats.get("kb_version", 0)
            st.markdown(
                '<div class="ops-mini-card">'
                '<div style="color:#94A3B8;font-size:0.74rem;margin-bottom:0.35rem;">缓存与知识库状态</div>'
                f'<div class="ops-mini-row"><span>缓存后端</span><strong>{_esc(backend)}</strong></div>'
                f'<div class="ops-mini-row"><span>知识库版本</span><strong>v{_esc(kb_version)}</strong></div>'
                f'<div class="ops-mini-row"><span>命中率</span><strong>{_esc(hit_rate_pct)}</strong></div>'
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="ops-mini-card">'
                '<div style="color:#94A3B8;font-size:0.74rem;">缓存与知识库状态</div>'
                '<div style="color:#64748B;margin-top:0.25rem;">等待后端连接…</div>'
                "</div>",
                unsafe_allow_html=True,
            )

        if st.button("刷新状态", width="stretch", key="sidebar_refresh"):
            st.rerun()

    return workspace, client, online, cache_stats


def _render_top_kpis(
    online: bool,
    summaries: list[dict[str, Any]],
    anomaly_count: int | None,
    cache_stats: dict[str, Any] | None,
) -> None:
    badge = (
        _badge_html("API Connected", "pass")
        if online
        else _badge_html("API Offline", "danger")
    )
    st.markdown(
        '<div class="ops-hero">'
        "<div>"
        '<p class="ops-hero-title">SplatOps 3DGS 实验诊断驾驶舱</p>'
        '<p class="ops-hero-desc">多视角退化检测 · 混合检索 RAG · LangGraph 流式编排 · 人机协同审批</p>'
        "</div>"
        f"<div>{badge}</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    exp_val = str(len(summaries)) if online else "—"
    exp_sub = (
        f"覆盖 {len({r['scene'] for r in summaries})} 个场景"
        if online and summaries
        else ("暂无实验记录" if online else "后端未连接")
    )
    anom_val = str(anomaly_count) if (online and anomaly_count is not None) else "—"
    anom_sub = "历史持久化告警对比" if online else "后端未连接"
    if cache_stats:
        hits = int(cache_stats.get("hits", 0))
        misses = int(cache_stats.get("misses", 0))
        rate_val = f"{float(cache_stats.get('hit_rate', 0.0)) * 100:.1f}%"
        rate_sub = f"命中 {hits} / 未命中 {misses}"
        ver_val = f"v{cache_stats.get('kb_version', 0)}"
        ver_sub = f"后端：{cache_stats.get('backend', 'unknown')}"
    else:
        rate_val, rate_sub = "—", "后端未连接"
        ver_val, ver_sub = "—", "后端未连接"

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_kpi_card_html("实验总数", exp_val, exp_sub), unsafe_allow_html=True)
    c2.markdown(
        _kpi_card_html(
            "历史异常对比数",
            anom_val,
            anom_sub,
            accent="accent-rose" if (anomaly_count or 0) > 0 else "accent-green",
        ),
        unsafe_allow_html=True,
    )
    c3.markdown(
        _kpi_card_html("检索缓存命中率", rate_val, rate_sub, accent="accent-green"),
        unsafe_allow_html=True,
    )
    c4.markdown(
        _kpi_card_html("知识库版本", ver_val, ver_sub, accent="accent-amber"),
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)


def _render_offline_panel(api_url: str) -> None:
    st.error(
        f"当前无法连接到 FastAPI 后端（`{api_url}`）。请先在终端启动后端服务，再点击左侧「刷新状态」。"
    )
    st.code(BACKEND_START_CMD, language="powershell")
    st.caption(
        "若使用本地离线 Embedding 模式测试，可在启动前设置环境变量 "
        "`$env:SPLATOPS_EMBEDDER='hash'`。"
    )


def _render_overview_workspace(client: SplatOpsClient, all_summaries: list[dict[str, Any]]) -> None:
    st.markdown('<div class="ops-section-title">实验排行榜（summary 轻量视图）</div>', unsafe_allow_html=True)

    if notice := st.session_state.pop("exp_upload_notice", None):
        kind, text = notice
        if kind == "success":
            st.success(text)
        else:
            st.error(text)

    scenes = sorted({str(item["scene"]) for item in all_summaries if item.get("scene")})
    f1, f2 = st.columns([2, 1])
    with f1:
        selected_scene = st.selectbox(
            "按场景筛选",
            options=["全部场景", *scenes],
            key="overview_scene_filter",
        )
    with f2:
        x_metric_label = st.radio(
            "权衡图横轴",
            options=["峰值显存 (MB)", "高斯点数"],
            horizontal=True,
            key="overview_scatter_axis",
        )

    scene_param = None if selected_scene == "全部场景" else selected_scene
    try:
        rows = (
            all_summaries
            if scene_param is None
            else client.list_experiment_summaries(scene=scene_param)
        )
    except SplatOpsAPIError as err:
        st.error(f"读取实验摘要失败：{err}")
        rows = []

    if rows:
        table_data = [
            {
                "排名": idx,
                "实验 ID": row["exp_id"],
                "场景": row["scene"],
                "PSNR (dB)": round(float(row["psnr"]), 3),
                "SSIM": round(float(row["ssim"]), 4),
                "LPIPS": round(float(row["lpips"]), 4),
                "高斯点数": int(row["num_gaussians"]),
                "峰值显存 (MB)": int(row["peak_vram_mb"]),
                "创建时间": _format_created_at(row.get("created_at")),
            }
            for idx, row in enumerate(rows, start=1)
        ]
        st.dataframe(table_data, width="stretch", hide_index=True)

        # Plotly 质量 vs 显存/高斯点数 权衡散点图
        x_key = "peak_vram_mb" if "显存" in x_metric_label else "num_gaussians"
        palette = ["#38BDF8", "#10B981", "#F59E0B", "#A78BFA", "#FB7185", "#2DD4BF"]
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            grouped.setdefault(str(row["scene"]), []).append(row)

        fig = go.Figure()
        for idx, (scene_name, group_rows) in enumerate(sorted(grouped.items())):
            color = palette[idx % len(palette)]
            fig.add_trace(
                go.Scatter(
                    x=[r[x_key] for r in group_rows],
                    y=[r["psnr"] for r in group_rows],
                    mode="markers+text",
                    name=scene_name,
                    text=[r["exp_id"] for r in group_rows],
                    textposition="top center",
                    textfont={"size": 11, "color": "#E2E8F0"},
                    marker={
                        "size": 14,
                        "color": color,
                        "line": {"width": 1.5, "color": "#0B1120"},
                    },
                    customdata=[
                        [
                            r["exp_id"],
                            r["scene"],
                            r["psnr"],
                            r["ssim"],
                            r["lpips"],
                            r["num_gaussians"],
                            r["peak_vram_mb"],
                        ]
                        for r in group_rows
                    ],
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "场景：%{customdata[1]}<br>"
                        "PSNR：%{customdata[2]:.3f} dB<br>"
                        "SSIM：%{customdata[3]:.4f}<br>"
                        "LPIPS：%{customdata[4]:.4f}<br>"
                        "高斯点数：%{customdata[5]:,}<br>"
                        "峰值显存：%{customdata[6]:,} MB<extra></extra>"
                    ),
                )
            )
        fig.update_layout(
            **_chart_layout(
                f"质量（PSNR）vs {x_metric_label} 权衡分布",
                x_metric_label,
                "PSNR (dB)",
                height=370,
            )
        )
        st.plotly_chart(fig, width="stretch")

        st.markdown('<div class="ops-section-title">单条实验详情（按需拉取完整超参与逐视角）</div>', unsafe_allow_html=True)
        selected_exp = st.selectbox(
            "选择要查看的实验",
            options=[r["exp_id"] for r in rows],
            key="overview_selected_exp",
        )
        try:
            detail = client.get_experiment(selected_exp)
        except SplatOpsAPIError as err:
            st.error(f"拉取实验详情失败：{err}")
            detail = None

        if detail:
            d1, d2 = st.columns([1, 1.45])
            with d1:
                st.caption("超参数配置（hyperparams）")
                hp_rows = [
                    {"参数名": k, "数值": str(v)}
                    for k, v in sorted(detail.get("hyperparams", {}).items())
                ]
                st.dataframe(hp_rows, width="stretch", hide_index=True)
            with d2:
                per_view = detail.get("per_view", {})
                st.caption(f"逐视角指标（共 {len(per_view)} 个视角）")
                pv_rows = [
                    {
                        "视角": view_id,
                        "PSNR (dB)": round(float(m["psnr"]), 3),
                        "SSIM": round(float(m["ssim"]), 4),
                        "LPIPS": round(float(m["lpips"]), 4),
                    }
                    for view_id, m in sorted(per_view.items())
                ]
                if pv_rows:
                    view_fig = go.Figure(
                        go.Bar(
                            x=[r["视角"] for r in pv_rows],
                            y=[r["PSNR (dB)"] for r in pv_rows],
                            marker_color="#38BDF8",
                            hovertemplate="%{x}<br>PSNR: %{y:.3f} dB<extra></extra>",
                        )
                    )
                    view_fig.update_layout(
                        **_chart_layout(
                            f"{selected_exp} · 逐视角 PSNR",
                            "视角编号",
                            "PSNR (dB)",
                            height=250,
                        )
                    )
                    st.plotly_chart(view_fig, width="stretch")
                st.dataframe(pv_rows, width="stretch", hide_index=True)
    else:
        st.info("当前筛选条件下暂无实验记录，可在下方上传 `.json` 实验文件入库。")

    st.divider()
    st.markdown('<div class="ops-section-title">上传新实验（JSON）</div>', unsafe_allow_html=True)
    u_col1, u_col2 = st.columns([2.2, 1])
    with u_col1:
        uploaded = st.file_uploader(
            "拖拽或选择 .json 实验文件",
            type=["json"],
            key="overview_json_uploader",
        )
    with u_col2:
        st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
        submit_upload = st.button(
            "上传并入库",
            type="primary",
            disabled=uploaded is None,
            width="stretch",
            key="overview_upload_btn",
        )

    if submit_upload and uploaded is not None:
        try:
            res = client.upload_experiment(uploaded.name, uploaded.getvalue())
        except SplatOpsAPIError as err:
            st.error(f"上传校验未通过：{err}")
        else:
            st.session_state["exp_upload_notice"] = (
                "success",
                f"实验 `{res.get('exp_id')}`（场景：`{res.get('scene')}`）已成功入库！",
            )
            st.rerun()


def _render_preview_result(preview: dict[str, Any]) -> None:
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:0.6rem;margin:0.4rem 0 0.65rem 0;">'
        f'<span class="ops-section-title" style="margin:0;">对比预览结果：'
        f'{_esc(preview["baseline_id"])} → {_esc(preview["current_id"])}</span>'
        f'{_badge_html("只读预览 · 未写入数据库 (persist=false)", "info")}'
        f"</div>",
        unsafe_allow_html=True,
    )

    psnr_d = float(preview.get("avg_psnr_diff", 0.0))
    ssim_d = float(preview.get("avg_ssim_diff", 0.0))
    lpips_d = float(preview.get("avg_lpips_diff", 0.0))
    has_anomaly = bool(preview.get("has_anomaly"))

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(
        _kpi_card_html(
            "平均 PSNR 变化",
            f"{psnr_d:+.3f} dB",
            f"阈值 {AVG_PSNR_DROP_THRESHOLD:+.1f} dB",
            accent="accent-rose" if psnr_d < AVG_PSNR_DROP_THRESHOLD else "accent-green",
        ),
        unsafe_allow_html=True,
    )
    m2.markdown(
        _kpi_card_html(
            "平均 SSIM 变化",
            f"{ssim_d:+.4f}",
            "越大越好",
            accent="accent-rose" if ssim_d < -0.02 else "",
        ),
        unsafe_allow_html=True,
    )
    m3.markdown(
        _kpi_card_html(
            "平均 LPIPS 变化",
            f"{lpips_d:+.4f}",
            "越小越好",
            accent="accent-rose" if lpips_d > 0.02 else "",
        ),
        unsafe_allow_html=True,
    )
    m4.markdown(
        _kpi_card_html(
            "异常判定",
            "发现异常" if has_anomaly else "指标达标",
            f"场景：{preview.get('scene', '—')}",
            accent="accent-rose" if has_anomaly else "accent-green",
        ),
        unsafe_allow_html=True,
    )

    reasons = preview.get("anomaly_reasons") or []
    if has_anomaly:
        st.error("**异常告警原因：**\n" + "\n".join(f"- {r}" for r in reasons))
    else:
        st.success("各项指标均在健康阈值内，未触发异常告警。")

    left, right = st.columns([1, 1.45])
    with left:
        st.caption("超参数 Diff（仅显示发生变化的参数）")
        changed = preview.get("changed_hyperparams") or {}
        if changed:
            hp_diff_rows = [
                {
                    "参数名": key,
                    "基准值 (baseline)": str(vals.get("baseline")),
                    "候选值 (current)": str(vals.get("current")),
                }
                for key, vals in sorted(changed.items())
            ]
            st.dataframe(hp_diff_rows, width="stretch", hide_index=True)
        else:
            st.info("两组实验的超参数完全一致。")

    with right:
        worst = preview.get("worst_regressions") or []
        if worst:
            min_diff = min(float(v["psnr_diff"]) for v in worst)
            colors = []
            for v in worst:
                diff = float(v["psnr_diff"])
                if diff < VIEW_PSNR_DROP_THRESHOLD or (diff < 0 and diff == min_diff):
                    colors.append("#F43F5E")
                elif diff < 0:
                    colors.append("#F59E0B")
                else:
                    colors.append("#10B981")

            fig = go.Figure(
                go.Bar(
                    x=[v["view_id"] for v in worst],
                    y=[float(v["psnr_diff"]) for v in worst],
                    marker_color=colors,
                    text=[f"{float(v['psnr_diff']):+.2f} dB" for v in worst],
                    textposition="outside",
                    customdata=[
                        [
                            v["baseline_psnr"],
                            v["current_psnr"],
                            v["psnr_diff"],
                            v["ssim_diff"],
                            v["lpips_diff"],
                        ]
                        for v in worst
                    ],
                    hovertemplate=(
                        "<b>%{x}</b><br>"
                        "基准 PSNR：%{customdata[0]:.3f} dB<br>"
                        "候选 PSNR：%{customdata[1]:.3f} dB<br>"
                        "PSNR Δ：%{customdata[2]:+.3f} dB<br>"
                        "SSIM Δ：%{customdata[3]:+.4f}<br>"
                        "LPIPS Δ：%{customdata[4]:+.4f}<extra></extra>"
                    ),
                )
            )
            fig.add_hline(
                y=VIEW_PSNR_DROP_THRESHOLD,
                line_dash="dash",
                line_color="#F43F5E",
                annotation_text=f"单视角告警阈值 ({VIEW_PSNR_DROP_THRESHOLD:+.1f} dB)",
                annotation_position="bottom right",
                annotation_font_color="#FB7185",
            )
            fig.update_layout(
                **_chart_layout(
                    "多视角 PSNR 退化排行（红色为最严重退化视角）",
                    "视角 ID",
                    "PSNR 变化 (dB)",
                    height=330,
                )
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("无共同视角可供对比。")


def _render_approval_panel(client: SplatOpsClient, diag: dict[str, Any]) -> None:
    thread_id = str(diag["thread_id"])
    proposal = diag.get("approval_proposal") or {}
    revision_count = int(diag.get("revision_count", proposal.get("revision_count", 0)) or 0)
    proposed_filename = str(proposal.get("proposed_filename") or "")

    st.markdown(
        '<div class="ops-approval-banner">'
        f"<strong>人机协同审批中断（thread_id: <code>{_esc(thread_id)}</code>）</strong><br>"
        f"诊断提案已就绪（当前修订轮次：第 <strong>{revision_count}</strong> 轮），"
        "请选择批准导出、提意见打回重写，或驳回不导出。"
        "</div>",
        unsafe_allow_html=True,
    )

    if app_err := st.session_state.get("approval_error"):
        st.error(f"审批提交失败（已保留当前会话与输入，请修改后重试）：{app_err}")

    key_suffix = f"{thread_id}_{revision_count}"
    f_col1, f_col2 = st.columns([1, 1])
    with f_col1:
        filename = st.text_input(
            "导出文件名（.md）",
            value=proposed_filename,
            help="仅允许单个 .md 文件名，不可包含路径分隔符或 ..",
            key=f"approve_filename_{key_suffix}",
        )
    with f_col2:
        comment = st.text_input(
            "审批备注（comment，可选）",
            value="",
            placeholder="例如：确认归档 / 建议补充验证实验",
            key=f"approve_comment_{key_suffix}",
        )

    feedback = st.text_area(
        "修订意见（feedback，选择「打回重写」时必填）",
        value="",
        height=88,
        placeholder="例如：请重点检索 COLMAP 位姿漂移 重影，补充几何排查建议。",
        key=f"approve_feedback_{key_suffix}",
    )

    b1, b2, b3 = st.columns(3)
    do_approve = b1.button(
        "✅ 批准并导出报告（approve）",
        type="primary",
        width="stretch",
        key=f"btn_approve_{key_suffix}",
    )
    do_revise = b2.button(
        "✏️ 提意见打回重写（revise）",
        width="stretch",
        key=f"btn_revise_{key_suffix}",
    )
    do_reject = b3.button(
        "⛔ 驳回不导出（reject）",
        width="stretch",
        key=f"btn_reject_{key_suffix}",
    )

    action: str | None = None
    if do_approve:
        action = "approve"
    elif do_revise:
        action = "revise"
    elif do_reject:
        action = "reject"

    if action is None:
        return

    with st.spinner("正在提交审批指令并等待后端处理…"):
        try:
            updated = client.approve_diagnostic(
                thread_id=thread_id,
                action=action,  # type: ignore[arg-type]
                filename=filename if action == "approve" else None,
                comment=comment,
                feedback=feedback if action == "revise" else "",
            )
        except SplatOpsAPIError as err:
            # 失败时绝不清掉 diagnostic_result 与 thread_id，保留用户修改重提能力。
            st.session_state["approval_error"] = str(err)
            st.rerun()
        else:
            st.session_state["diagnostic_result"] = updated
            st.session_state["stream_trace"] = list(updated.get("trace") or [])
            st.session_state["approval_error"] = None
            if action == "approve":
                st.session_state["approval_notice"] = (
                    f"报告已批准并导出至：`{updated.get('exported_path')}`"
                )
            elif action == "revise":
                st.session_state["approval_notice"] = (
                    f"已按反馈完成第 {updated.get('revision_count', 1)} 轮修订重写，请再次审阅新提案。"
                )
            else:
                st.session_state["approval_notice"] = "已驳回本次提案，未写入报告文件。"
            st.rerun()


def _render_diagnostic_result(client: SplatOpsClient, diag: dict[str, Any]) -> None:
    if notice := st.session_state.pop("approval_notice", None):
        st.success(notice)

    status_key = str(diag.get("status") or "")
    export_key = str(diag.get("export_status") or "")
    status_label, status_var = _STATUS_LABELS.get(status_key, (status_key or "未知", "muted"))
    export_label, export_var = _EXPORT_LABELS.get(export_key, (export_key or "未知", "muted"))

    thread_label = f"thread_id: {diag.get('thread_id', '—')}"
    st.markdown(
        '<div style="display:flex;flex-wrap:wrap;align-items:center;gap:0.5rem;margin:0.5rem 0;">'
        '<span class="ops-section-title" style="margin:0;">AI 诊断报告</span>'
        f'{_badge_html(status_label, status_var)}'
        f'{_badge_html(export_label, export_var)}'
        f'{_badge_html(thread_label, "muted")}'
        "</div>",
        unsafe_allow_html=True,
    )

    trace = list(diag.get("trace") or [])
    awaiting = bool(diag.get("awaiting_approval"))
    st.markdown(
        _render_stepper_html(trace, awaiting_approval=awaiting),
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("LLM 调用次数", int(diag.get("llm_calls", 0) or 0))
    c2.metric("总 Token 消耗", int(diag.get("total_tokens", 0) or 0))
    c3.metric("修订轮次", int(diag.get("revision_count", 0) or 0))
    c4.metric("命中出处数", len(diag.get("citations") or []))

    report_text = str(diag.get("report") or "")
    with st.container(border=True):
        st.markdown(report_text or "*（暂无诊断正文）*")

    citations = diag.get("citations") or []
    if citations:
        chips = "".join(f'<span class="ops-citation">{_esc(tag)}</span>' for tag in citations)
        st.markdown(f"**高亮引用出处：** {chips}", unsafe_allow_html=True)

    if export_key == "exported" and diag.get("exported_path"):
        st.success(
            f"报告已归档导出：`{diag['exported_path']}`"
            + (f"（备注：{diag['review_comment']}）" if diag.get("review_comment") else "")
        )
    elif export_key == "rejected":
        st.warning(
            "本次诊断提案已被人工驳回，未导出文件。"
            + (f"（备注：{diag['review_comment']}）" if diag.get("review_comment") else "")
        )

    if awaiting:
        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        _render_approval_panel(client, diag)


def _render_diagnostics_workspace(client: SplatOpsClient, summaries: list[dict[str, Any]]) -> None:
    st.markdown(
        '<div class="ops-section-title">多视角退化对比 · SSE 流式诊断 · 人工审批闭环</div>',
        unsafe_allow_html=True,
    )

    exp_ids = [str(r["exp_id"]) for r in summaries]
    if not exp_ids:
        st.info("暂无可用实验记录，请先在「实验总览与排行榜」工作区上传实验 JSON。")
        return

    default_base_idx = exp_ids.index("gear_baseline_v1") if "gear_baseline_v1" in exp_ids else 0
    if "gear_specular_v2" in exp_ids:
        default_curr_idx = exp_ids.index("gear_specular_v2")
    else:
        default_curr_idx = 1 if len(exp_ids) > 1 else 0

    s1, s2, s3 = st.columns([2, 2, 1])
    with s1:
        baseline_id = st.selectbox(
            "基准实验 (baseline_id)",
            options=exp_ids,
            index=default_base_idx,
            key="diag_baseline_id",
        )
    with s2:
        current_id = st.selectbox(
            "候选实验 (current_id)",
            options=exp_ids,
            index=default_curr_idx,
            key="diag_current_id",
        )
    with s3:
        top_k = int(
            st.number_input("Top-K 视角/检索", min_value=1, max_value=10, value=3, key="diag_top_k")
        )

    btn1, btn2 = st.columns(2)
    run_preview = btn1.button(
        "🔍 只读对比预览（不落库）",
        width="stretch",
        key="btn_preview_compare",
    )
    run_stream = btn2.button(
        "🚀 启动 AI 流式诊断（SSE）",
        type="primary",
        width="stretch",
        key="btn_start_stream",
    )

    if run_preview:
        try:
            st.session_state["preview_result"] = client.preview_comparison(
                baseline_id, current_id, top_k=top_k
            )
        except SplatOpsAPIError as err:
            st.error(f"只读对比预览失败：{err}")

    if preview := st.session_state.get("preview_result"):
        _render_preview_result(preview)

    if run_stream:
        st.session_state["diagnostic_result"] = None
        st.session_state["stream_error"] = None
        st.session_state["approval_error"] = None
        st.session_state["approval_notice"] = None
        st.session_state["stream_trace"] = []
        stepper_slot = st.empty()
        status_box = st.status("正在连接 SSE 流式诊断通道…", expanded=True)
        executed: list[str] = []
        try:
            for event in client.stream_diagnostic(baseline_id, current_id, top_k=top_k):
                etype = event.get("event")
                if etype == "node":
                    node = str(event.get("node") or "")
                    if node:
                        executed.append(node)
                        st.session_state["stream_trace"] = list(executed)
                        status_box.write(f"✓ 节点完成：`{node}`")
                        stepper_slot.markdown(
                            _render_stepper_html(executed, active_node=node),
                            unsafe_allow_html=True,
                        )
                elif etype == "interrupt":
                    status_box.write("⏸ 触发 `approve_export` 人机协同中断，等待人工审批。")
                    stepper_slot.markdown(
                        _render_stepper_html(executed, awaiting_approval=True),
                        unsafe_allow_html=True,
                    )
                elif etype == "error":
                    detail = str(event.get("detail") or "流式诊断执行失败")
                    st.session_state["stream_error"] = detail
                    status_box.update(label=f"流式诊断中断：{detail}", state="error", expanded=True)
                elif etype == "done":
                    result = event.get("result")
                    if isinstance(result, dict):
                        st.session_state["diagnostic_result"] = result
                        st.session_state["stream_trace"] = list(result.get("trace") or executed)
                    status_box.update(label="流式诊断执行完成", state="complete", expanded=False)
                    stepper_slot.empty()
        except SplatOpsAPIError as err:
            st.session_state["stream_error"] = str(err)
            status_box.update(label=f"流式诊断请求失败：{err}", state="error", expanded=True)
        else:
            if st.session_state.get("diagnostic_result") and not st.session_state.get("stream_error"):
                st.rerun()

    if stream_err := st.session_state.get("stream_error"):
        st.error(f"AI 流式诊断失败：{stream_err}")

    if diag := st.session_state.get("diagnostic_result"):
        st.divider()
        _render_diagnostic_result(client, diag)

    st.divider()
    with st.expander("📜 历史对比流水（持久化记录）", expanded=False):
        only_anomalies = st.toggle("仅看异常", value=False, key="history_only_anomalies")
        try:
            history = client.list_comparisons(only_anomalies=only_anomalies)
        except SplatOpsAPIError as err:
            st.error(f"获取历史对比流水失败：{err}")
            history = []

        if history:
            hist_rows = [
                {
                    "基准实验": h["baseline_id"],
                    "候选实验": h["current_id"],
                    "场景": h["scene"],
                    "PSNR Δ (dB)": round(float(h["avg_psnr_diff"]), 3),
                    "SSIM Δ": round(float(h["avg_ssim_diff"]), 4),
                    "LPIPS Δ": round(float(h["avg_lpips_diff"]), 4),
                    "是否异常": "异常" if h.get("has_anomaly") else "达标",
                    "异常原因": "；".join(h.get("anomaly_reasons") or []) or "—",
                }
                for h in history
            ]
            st.dataframe(hist_rows, width="stretch", hide_index=True)
        else:
            st.info("暂无符合筛选条件的历史对比记录。")


def _render_knowledge_workspace(
    client: SplatOpsClient,
    cache_stats: dict[str, Any] | None,
) -> None:
    if notice := st.session_state.pop("kb_upload_notice", None):
        st.success(notice)

    st.markdown('<div class="ops-section-title">检索缓存与版本状态看板</div>', unsafe_allow_html=True)
    if cache_stats:
        k1, k2, k3, k4, k5, k6, k7 = st.columns(7)
        k1.metric("backend", str(cache_stats.get("backend", "unknown")))
        k2.metric("kb_version", f"v{cache_stats.get('kb_version', 0)}")
        k3.metric("hits", int(cache_stats.get("hits", 0)))
        k4.metric("misses", int(cache_stats.get("misses", 0)))
        k5.metric("empty_hits", int(cache_stats.get("empty_hits", 0)))
        k6.metric("fallbacks", int(cache_stats.get("fallbacks", 0)))
        k7.metric("hit_rate", f"{float(cache_stats.get('hit_rate', 0.0)) * 100:.1f}%")

        hits = int(cache_stats.get("hits", 0))
        empty_hits = int(cache_stats.get("empty_hits", 0))
        misses = int(cache_stats.get("misses", 0))
        if hits + misses > 0:
            non_empty_hits = max(hits - empty_hits, 0)
            donut = go.Figure(
                go.Pie(
                    labels=["有效命中 (hits)", "空结果命中 (empty_hits)", "未命中 (misses)"],
                    values=[non_empty_hits, empty_hits, misses],
                    hole=0.58,
                    marker={"colors": ["#10B981", "#F59E0B", "#38BDF8"]},
                )
            )
            donut.update_layout(
                title={"text": "缓存请求分布", "font": {"size": 14, "color": "#E2E8F0"}},
                paper_bgcolor="#111A2E",
                font={"color": "#CBD5E1"},
                height=240,
                margin={"l": 20, "r": 20, "t": 44, "b": 16},
                legend={"orientation": "h", "y": -0.08},
            )
            st.plotly_chart(donut, width="stretch")
    else:
        st.warning("暂无法读取缓存统计信息。")

    st.divider()
    st.markdown('<div class="ops-section-title">混合检索（BM25 + 向量检索 + RRF + 精排）</div>', unsafe_allow_html=True)
    with st.form("kb_search_form"):
        q1, q2, q3 = st.columns([3.5, 0.8, 1])
        query = q1.text_input(
            "输入诊断关键词或故障现象",
            value=st.session_state["kb_search_query"],
            placeholder="例如：局部视角 PSNR 暴跌 sh_degree / COLMAP 位姿漂移 重影",
        )
        top_k = int(q2.number_input("Top-K", min_value=1, max_value=10, value=3))
        q3.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
        submitted = q3.form_submit_button("执行混合检索", type="primary", width="stretch")

    if submitted:
        st.session_state["kb_search_query"] = query
        try:
            st.session_state["kb_search_hits"] = client.search_knowledge(query, top_k=top_k)
        except SplatOpsAPIError as err:
            st.error(f"知识库检索失败：{err}")
            st.session_state["kb_search_hits"] = None
        else:
            st.rerun()

    hits_result = st.session_state.get("kb_search_hits")
    if hits_result is not None:
        if not hits_result:
            st.warning(
                "知识库未命中相关排查方案（诚实拒答）：当前查询未达到相关性门槛，"
                "系统拒绝无依据作答。请尝试调整关键词，或在下方上传新的排错手册。"
            )
        else:
            st.caption(f"共命中 {len(hits_result)} 条证据切片")
            for hit in hits_result:
                source_tag = f"[{hit['doc_name']} § {hit['section_title']}]"
                score = float(hit.get("score", 0.0))
                bm25_rank = hit.get("bm25_rank")
                vec_rank = hit.get("vector_rank")
                bm25_text = f"BM25 #{bm25_rank}" if bm25_rank is not None else "BM25 未召回"
                vec_text = f"Vector #{vec_rank}" if vec_rank is not None else "Vector 未召回"
                badges = (
                    _badge_html(f"精排得分 {score:.4f}", "info")
                    + " "
                    + _badge_html(bm25_text, "pass" if bm25_rank is not None else "muted")
                    + " "
                    + _badge_html(vec_text, "pass" if vec_rank is not None else "muted")
                )
                st.markdown(
                    '<div class="ops-rag-card">'
                    '<div class="ops-rag-header">'
                    f'<span class="ops-citation">{_esc(source_tag)}</span>'
                    f"<div>{badges}</div>"
                    "</div>"
                    f'<div class="ops-rag-body">{_esc(hit.get("content", ""))}</div>'
                    "</div>",
                    unsafe_allow_html=True,
                )

    st.divider()
    st.markdown('<div class="ops-section-title">上传新排查手册（.md / .txt）</div>', unsafe_allow_html=True)
    ku1, ku2 = st.columns([2.2, 1])
    with ku1:
        kb_file = st.file_uploader(
            "选择 UTF-8 编码的 Markdown 或文本手册",
            type=["md", "txt"],
            key="kb_file_uploader",
        )
    with ku2:
        st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
        kb_submit = st.button(
            "上传并刷新索引",
            type="primary",
            disabled=kb_file is None,
            width="stretch",
            key="kb_upload_btn",
        )

    if kb_submit and kb_file is not None:
        mime = "text/plain" if kb_file.name.lower().endswith(".txt") else "text/markdown"
        try:
            uploaded = client.upload_knowledge(kb_file.name, kb_file.getvalue(), content_type=mime)
            latest_stats = client.get_cache_stats()
        except SplatOpsAPIError as err:
            st.error(f"知识库上传失败：{err}")
        else:
            st.session_state["kb_upload_notice"] = (
                f"手册 `{uploaded.get('doc_name')}` 上传成功，已切分索引 "
                f"**{uploaded.get('chunks_indexed')}** 个切片，"
                f"当前知识库版本已递增至 **v{latest_stats.get('kb_version', 0)}**。"
            )
            st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="SplatOps Agent · 3DGS 智能实验诊断平台",
        page_icon="◆",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()
    _init_session_state()

    workspace, client, online, cache_stats = _render_sidebar()

    summaries: list[dict[str, Any]] = []
    anomaly_count: int | None = None
    if online:
        try:
            summaries = client.list_experiment_summaries()
        except SplatOpsAPIError as err:
            st.warning(f"获取实验摘要失败：{err}")
        try:
            anomaly_count = len(client.list_comparisons(only_anomalies=True))
        except SplatOpsAPIError:
            anomaly_count = None

    _render_top_kpis(online, summaries, anomaly_count, cache_stats)

    if not online:
        _render_offline_panel(client.base_url)
        return

    if workspace == NAV_OVERVIEW:
        _render_overview_workspace(client, summaries)
    elif workspace == NAV_DIAGNOSTICS:
        _render_diagnostics_workspace(client, summaries)
    else:
        _render_knowledge_workspace(client, cache_stats)


if __name__ == "__main__":
    main()
