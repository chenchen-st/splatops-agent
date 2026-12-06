# SplatOps-Agent

**Industrial 3D Gaussian Splatting (3DGS) Experiment Diagnostics & MLOps Agent Platform**

面向工业三维重建与智能装备场景的 **3DGS 多视角实验诊断、混合检索排错与可控工作流后端平台**。

## Roadmap

- [ ] **v0.1**: Layered scaffold, multi-view 3DGS metrics & hyperparameter diff engine, SQLite repository, `pytest` CI
- [ ] **v0.2**: `FastAPI` RESTful backend (experiment ingestion, comparison API, unified error handling)
- [ ] **v0.3**: Hybrid RAG engine (`BM25 + Vector Search + RRF + Rerank`) with section-level citations
- [ ] **v0.4**: `LangGraph` hybrid state machine + SSE streaming + Human-in-the-loop approval interrupt
- [ ] **v0.5**: `Streamlit` diagnostic workbench + `MCP Server` exposure + `Redis` caching
- [ ] **v1.0**: 50-case offline evaluation benchmark + `Docker Compose` deployment

## Quickstart (v0.1)

```powershell
.\.venv\Scripts\pytest.exe -v
```
