import json
import os
from contextlib import ExitStack, asynccontextmanager, closing
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, ValidationError

from splatops.agent.diagnostic_graph import build_diagnostic_graph
from splatops.agent.harness import SqliteCheckpointerStore
from splatops.agent.llm import LLMClient, LazyAnthropicChatClient
from splatops.api.diagnostics import router as diagnostics_router
from splatops.domain.analyzer import compare_experiments
from splatops.domain.models import ComparisonResult, ExperimentRun, ExperimentSummaryItem
from splatops.rag.chunker import load_knowledge_dir
from splatops.rag.hybrid import (
    Embedder, FastCrossEncoderReranker, FastEmbedder, HashEmbedder, HybridSearchService, Reranker, SearchHit,
)
from splatops.repositories.cache import CacheBackend, InMemoryTTLCache, RedisCache
from splatops.repositories.experiment_repo import ExperimentRepository


class CompareRequest(BaseModel):
    baseline_id: str
    current_id: str
    top_k: int = 3


def reject_json_constant(value: str):
    raise ValueError(f"Invalid JSON constant: {value}")


def create_app(
    database_url: str = "sqlite:///data/runtime/splatops.db",
    knowledge_dir: Path | str = "data/knowledge_base",
    qdrant_location: Path | str = "data/runtime/qdrant",
    embedder: Embedder | None = None,
    checkpoints_path: Path | str = "data/runtime/checkpoints.db",
    reports_dir: Path | str = "reports",
    llm: LLMClient | None = None,
    reranker: Reranker | None = None,
    min_score: float | None = None,
    cache: CacheBackend | None = None,
    redis_url: str | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with ExitStack() as stack:
            app.state.repo = stack.enter_context(closing(ExperimentRepository(database_url)))
            model = embedder
            ranker = reranker
            if model is None:
                use_hash = os.getenv("SPLATOPS_EMBEDDER", "fastembed").strip().lower() == "hash"
                model = HashEmbedder() if use_hash else FastEmbedder()
                # 手动注入的测试组件不受宿主机精排配置影响。
                if ranker is None and not use_hash:
                    mode = os.getenv("SPLATOPS_RERANKER", "heuristic").strip().lower()
                    if mode == "cross_encoder":
                        ranker = FastCrossEncoderReranker()
                    elif mode != "heuristic":
                        raise ValueError("SPLATOPS_RERANKER 仅支持 heuristic 或 cross_encoder")
            location = str(qdrant_location)
            if location != ":memory:" and not location.startswith(("http://", "https://")):
                Path(location).mkdir(parents=True, exist_ok=True)
            chunks = load_knowledge_dir(Path(knowledge_dir))
            backend = cache
            if backend is None:
                url = (redis_url if redis_url is not None else os.getenv("REDIS_URL", "")).strip()
                backend = RedisCache(url) if url else InMemoryTTLCache()
            stack.callback(backend.close)
            app.state.search = stack.enter_context(closing(
                HybridSearchService(chunks, model, location, min_score=min_score, reranker=ranker, cache=backend)
            ))
            checkpoints = stack.enter_context(SqliteCheckpointerStore(checkpoints_path))
            app.state.approval_lock = Lock()
            app.state.diagnostic_graph = build_diagnostic_graph(
                app.state.repo, app.state.search, llm if llm is not None else LazyAnthropicChatClient(),
                checkpointer=checkpoints.saver, reports_dir=reports_dir,
            )
            yield

    app = FastAPI(title="SplatOps", lifespan=lifespan)
    app.include_router(diagnostics_router)

    def require_experiment(exp_id: str) -> ExperimentRun:
        run = app.state.repo.get_experiment(exp_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"找不到实验 {exp_id}")
        return run

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/experiments")
    def save_experiment(run: ExperimentRun) -> dict[str, str]:
        app.state.repo.save_experiment(run)
        return {"exp_id": run.exp_id}

    @app.post("/experiments/upload")
    def upload_experiment(file: UploadFile = File(...)) -> dict[str, str]:
        try:#第一层安检门，检查是不是合法json（看看能不能转成合法json文件）
            content = file.file.read().decode("utf-8")
            raw_data = json.loads(content, parse_constant=reject_json_constant)
        except ValueError as err:
            raise HTTPException(status_code=400, detail="上传文件不是合法的 UTF-8 JSON") from err
        try:#第二层安检门，检查字段对不对（已经转成了json文件，看看json文件里面的字段是不是存在问题，比如psnr不是数字之类的）
            run = ExperimentRun.model_validate(raw_data)
        except ValidationError as err:
            raise HTTPException(status_code=422, detail=err.errors()) from err
        app.state.repo.save_experiment(run)
        return {"exp_id": run.exp_id, "scene": run.scene}

    @app.get("/experiments")
    def list_experiments(
        scene: str | None = None, view: Literal["full", "summary"] = "full",
    ) -> list[ExperimentRun] | list[ExperimentSummaryItem]:
        if view == "summary":
            return app.state.repo.list_experiment_summaries(scene=scene)
        return app.state.repo.list_experiments(scene=scene)

    @app.get("/experiments/{exp_id}")
    def get_experiment(exp_id: str) -> ExperimentRun:
        return require_experiment(exp_id)

    @app.post("/comparisons")
    def save_comparison(request: CompareRequest, persist: bool = True) -> ComparisonResult:
        baseline = require_experiment(request.baseline_id)
        current = require_experiment(request.current_id)
        result = compare_experiments(baseline, current, top_k=request.top_k)
        if persist:
            app.state.repo.save_comparison(result)
        return result

    @app.get("/comparisons")
    def list_comparisons(only_anomalies: bool = False) -> list[ComparisonResult]:
        return app.state.repo.list_comparisons(only_anomalies=only_anomalies)

    @app.post("/knowledge/upload")
    def upload_knowledge(file: UploadFile = File(...)) -> dict[str, str | int]:
        doc_name = Path((file.filename or "").replace("\\", "/")).name
        if Path(doc_name).suffix.lower() not in {".md", ".txt"}:
            raise HTTPException(status_code=400, detail="仅支持 .md 或 .txt 文件")
        try:
            text = file.file.read().decode("utf-8-sig")
        except UnicodeDecodeError as err:
            raise HTTPException(status_code=400, detail="知识库文件必须使用 UTF-8 编码") from err
        if not text.strip():
            raise HTTPException(status_code=400, detail="知识库文件内容不能为空")
        count = app.state.search.add_markdown(text, doc_name)
        return {"doc_name": doc_name, "chunks_indexed": count}

    @app.get("/knowledge/search")
    def search_knowledge(query: str, top_k: int = 3) -> list[SearchHit]:
        if not query.strip() or top_k <= 0:
            return []
        return app.state.search.search(query, top_k=top_k)

    @app.get("/knowledge/cache/stats")
    def cache_stats():
        return app.state.search.cache_stats()

    return app


app = create_app()
