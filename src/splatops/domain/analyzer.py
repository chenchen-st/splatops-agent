import json
from pathlib import Path
from splatops.domain.models import ComparisonResult, ExperimentRun, ViewRegression

AVG_PSNR_DROP_THRESHOLD = -1.0
VIEW_PSNR_DROP_THRESHOLD = -3.0


def load_experiment(file_path: Path) -> ExperimentRun:
    """从 JSON 文件加载并校验 3DGS 实验数据。"""
    raw_data = json.loads(file_path.read_text(encoding="utf-8"))
    return ExperimentRun.model_validate(raw_data)


def diff_hyperparams(
    base_cfg: dict[str, int | float | str | bool],
    curr_cfg: dict[str, int | float | str | bool],
) -> dict[str, dict[str, int | float | str | bool | None]]:
    """对比两组实验的超参数字典，只挑出值发生变化的超参。

    例如 base_cfg={"sh_degree": 2, "iterations": 30000}，
         curr_cfg={"sh_degree": 3, "iterations": 30000}
    应返回：{"sh_degree": {"baseline": 2, "current": 3}}
    """
    changed = {}
    all_keys = sorted(set(base_cfg.keys()) | set(curr_cfg.keys()))

    # ================== 👇 TODO 1（练字典遍历与对比，约 5 行） ==================
    # 遍历 all_keys 中的每个 key：
    # 1) 用 base_val = base_cfg.get(key) 和 curr_val = curr_cfg.get(key) 取出两边的值
    # 2) 如果 base_val != curr_val：
    #    往 changed 字典里存入 changed[key] = {"baseline": base_val, "current": curr_val}
    # =========================================================================
    for key in all_keys:
        base_val = base_cfg.get(key)
        curr_val = curr_cfg.get(key)
        if base_val != curr_val:
           changed[key] = {"baseline":base_val,"current":curr_val}
    return changed


def rank_view_regressions(
    baseline: ExperimentRun,
    current: ExperimentRun,
    top_k: int = 3,
) -> list[ViewRegression]:
    """逐视角计算差值，并按 PSNR 退步最严重（psnr_diff 从小到大）排序返回前 top_k 个视角。"""
    regressions = []
    common_views = sorted(set(baseline.per_view.keys()) & set(current.per_view.keys()))

    for view_id in common_views:
        b_view = baseline.per_view[view_id]
        c_view = current.per_view[view_id]
        card = ViewRegression(
            view_id=view_id,
            baseline_psnr=b_view.psnr,
            current_psnr=c_view.psnr,
            psnr_diff=round(c_view.psnr - b_view.psnr, 3),
            ssim_diff=round(c_view.ssim - b_view.ssim, 4),
            lpips_diff=round(c_view.lpips - b_view.lpips, 4),
            )
        regressions.append(card)
    def get_diff(item):
        return item.psnr_diff
    regressions.sort(key=get_diff)    
    return regressions[:top_k]


def compare_experiments(
    baseline: ExperimentRun,
    current: ExperimentRun,
    top_k: int = 3,
) -> ComparisonResult:
    """执行确定性全视角对比，识别整体退步与单视角局部异常（0 Token 消耗）。"""
    avg_psnr_diff = round(current.summary.psnr - baseline.summary.psnr, 3)
    avg_ssim_diff = round(current.summary.ssim - baseline.summary.ssim, 4)
    avg_lpips_diff = round(current.summary.lpips - baseline.summary.lpips, 4)

    changed_cfg = diff_hyperparams(baseline.hyperparams, current.hyperparams)
    worst_views = rank_view_regressions(baseline, current, top_k=top_k)

    reasons: list[str] = []

    # ================== 👇 TODO 2（练双阈值异常判定，约 7 行） ==================
    # 1) 如果 avg_psnr_diff < AVG_PSNR_DROP_THRESHOLD (-1.0)：
    #    往 reasons 列表 append 一条说明，例如 f"平均 PSNR 退步 {avg_psnr_diff:+.2f} dB，超过 -1.0 dB 阈值"
    # 2) 如果 worst_views 不为空，且最差视角 worst_views[0].psnr_diff < VIEW_PSNR_DROP_THRESHOLD (-3.0)：
    #    往 reasons 列表 append 一条说明，例如 f"单视角 {worst_views[0].view_id} 骤降 {worst_views[0].psnr_diff:+.2f} dB，超过 -3.0 dB 阈值"
    # =========================================================================
    if avg_psnr_diff < AVG_PSNR_DROP_THRESHOLD:
        reasons.append(f"平均 PSNR 退步 {avg_psnr_diff:+.2f} dB,超过 -1.0 dB 阈值")
    if worst_views and worst_views[0].psnr_diff < VIEW_PSNR_DROP_THRESHOLD:
        reasons.append(f"单视角 {worst_views[0].view_id} 骤降 {worst_views[0].psnr_diff:+.2f} dB，超过 -3.0 dB 阈值")
    
    return ComparisonResult(
        baseline_id=baseline.exp_id,
        current_id=current.exp_id,
        scene=current.scene,
        avg_psnr_diff=avg_psnr_diff,
        avg_ssim_diff=avg_ssim_diff,
        avg_lpips_diff=avg_lpips_diff,
        changed_hyperparams=changed_cfg,
        worst_regressions=worst_views,
        has_anomaly=len(reasons) > 0,
        anomaly_reasons=reasons,
    )
