import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, ValidationError

from splatops.domain.analyzer import compare_experiments
from splatops.domain.models import ComparisonResult, ExperimentRun
from splatops.repositories.experiment_repo import ExperimentRepository


class CompareRequest(BaseModel):
    baseline_id: str
    current_id: str
    top_k: int = 3


def reject_json_constant(value: str):
    raise ValueError(f"Invalid JSON constant: {value}")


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
