from datetime import datetime

from pydantic import BaseModel


class ViewMetrics(BaseModel):
    psnr: float
    ssim: float
    lpips: float


class ExperimentSummary(BaseModel):
    psnr: float
    ssim: float
    lpips: float
    num_gaussians: int
    peak_vram_mb: int


class ExperimentSummaryItem(ExperimentSummary):
    exp_id: str
    scene: str
    created_at: datetime


class ExperimentRun(BaseModel):
    exp_id: str
    scene: str
    summary: ExperimentSummary
    hyperparams: dict[str, int | float | str | bool]
    per_view: dict[str, ViewMetrics]


class ViewRegression(BaseModel):
    view_id: str
    baseline_psnr: float
    current_psnr: float
    psnr_diff: float
    ssim_diff: float
    lpips_diff: float


class ComparisonResult(BaseModel):
    baseline_id: str
    current_id: str
    scene: str
    avg_psnr_diff: float
    avg_ssim_diff: float
    avg_lpips_diff: float
    changed_hyperparams: dict[str, dict[str, int | float | str | bool | None]]
    worst_regressions: list[ViewRegression]
    has_anomaly: bool
    anomaly_reasons: list[str]
