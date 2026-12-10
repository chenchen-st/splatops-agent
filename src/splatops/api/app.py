from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from splatops.domain.analyzer import compare_experiments
from splatops.domain.models import ComparisonResult, ExperimentRun
from splatops.repositories.experiment_repo import ExperimentRepository


class CompareRequest(BaseModel):
    baseline_id: str
    current_id: str
    top_k: int = 3


def create_app(database_url: str = "sqlite:///data/runtime/splatops.db") -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        repo = ExperimentRepository(database_url)
        app.state.repo = repo
        try:
            yield
        finally:
            repo.close()

    app = FastAPI(title="SplatOps", lifespan=lifespan)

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

    @app.get("/experiments")
    def list_experiments(scene: str | None = None) -> list[ExperimentRun]:
        return app.state.repo.list_experiments(scene=scene)

    @app.get("/experiments/{exp_id}")
    def get_experiment(exp_id: str) -> ExperimentRun:
        return require_experiment(exp_id)

    @app.post("/comparisons")
    def save_comparison(request: CompareRequest) -> ComparisonResult:
        baseline = require_experiment(request.baseline_id)
        current = require_experiment(request.current_id)
        result = compare_experiments(baseline, current, top_k=request.top_k)
        app.state.repo.save_comparison(result)
        return result

    @app.get("/comparisons")
    def list_comparisons(only_anomalies: bool = False) -> list[ComparisonResult]:
        return app.state.repo.list_comparisons(only_anomalies=only_anomalies)

    return app


app = create_app()
