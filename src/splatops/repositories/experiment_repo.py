from sqlalchemy import select
from splatops.domain.models import ComparisonResult, ExperimentRun, ExperimentSummaryItem
from splatops.repositories.database import (
    ComparisonTable,
    ExperimentTable,
    create_db_session_factory,
)


class ExperimentRepository:
    """仓储层（Repository）：把所有 SQL 读写操作封装在这里，上层业务不直接碰数据库。"""

    def __init__(self, database_url: str = "sqlite:///data/runtime/splatops.db"):
        self.engine, self.SessionLocal = create_db_session_factory(database_url)

    def close(self) -> None:
        self.engine.dispose()

    def save_experiment(self, run: ExperimentRun) -> None:
        """保存或更新（Upsert）一条 3DGS 实验记录。"""
        with self.SessionLocal() as session:
            row = ExperimentTable(
                exp_id=run.exp_id,
                scene=run.scene,
                avg_psnr=run.summary.psnr,
                avg_ssim=run.summary.ssim,
                avg_lpips=run.summary.lpips,
                num_gaussians=run.summary.num_gaussians,
                peak_vram_mb=run.summary.peak_vram_mb,
                payload_json=run.model_dump_json(),
            )
            session.merge(row)  # 主键不存在就插入，已存在就更新
            session.commit()

    def get_experiment(self, exp_id: str) -> ExperimentRun | None:
        """按主键 exp_id 查询单条实验记录；不存在返回 None。"""
        with self.SessionLocal() as session:
            # ================== 👇 TODO 1（练主键查询，约 4 行） ==================
            # 1) 用 row = session.get(ExperimentTable, exp_id) 按主键查出这一行
            # 2) 如果 row is None，直接 return None
            # 3) 否则 return ExperimentRun.model_validate_json(row.payload_json)
            # ===================================================================
            row = session.get(ExperimentTable, exp_id)
            if row is None:
                return None
            return ExperimentRun.model_validate_json(row.payload_json)

    def list_experiments(self, scene: str | None = None) -> list[ExperimentRun]:
        """查询实验列表，支持按场景名 scene 精准筛选，按平均 PSNR 从高到低排序。"""
        with self.SessionLocal() as session:
            stmt = select(ExperimentTable).order_by(ExperimentTable.avg_psnr.desc())
            if scene is not None:
                stmt = stmt.where(ExperimentTable.scene == scene)
            rows = session.scalars(stmt).all()
            return [ExperimentRun.model_validate_json(r.payload_json) for r in rows]

    def list_experiment_summaries(self, scene: str | None = None) -> list[ExperimentSummaryItem]:
        """列表摘要只读取索引和指标列，避免加载完整逐视角数据。"""
        table = ExperimentTable
        stmt = select(
            table.exp_id, table.scene, table.avg_psnr.label("psnr"),
            table.avg_ssim.label("ssim"), table.avg_lpips.label("lpips"),
            table.num_gaussians, table.peak_vram_mb, table.created_at,
        ).order_by(table.avg_psnr.desc())
        if scene is not None:
            stmt = stmt.where(table.scene == scene)
        with self.SessionLocal() as session:
            return [ExperimentSummaryItem.model_validate(row) for row in session.execute(stmt).mappings()]

    def save_comparison(self, result: ComparisonResult) -> int:
        """把一次对比结果持久化进 comparison_records 表，并返回自增记录 ID。"""
        with self.SessionLocal() as session:
            record = ComparisonTable(
                baseline_id=result.baseline_id,
                current_id=result.current_id,
                avg_psnr_diff=result.avg_psnr_diff,
                has_anomaly=result.has_anomaly,
                result_json=result.model_dump_json(),
            )
            session.add(record)
            session.commit()
            session.refresh(record)
            return record.id

    def list_comparisons(self, only_anomalies: bool = False) -> list[ComparisonResult]:
        """查询历史对比记录（最新在前）；当 only_anomalies=True 时只返回触发过异常的记录。"""
        with self.SessionLocal() as session:
            # ================== 👇 TODO 2（练条件筛选查询，约 6 行） ==================
            # 1) 构造查询语句：stmt = select(ComparisonTable).order_by(ComparisonTable.id.desc())
            # 2) 如果 only_anomalies 为 True：
            #        stmt = stmt.where(ComparisonTable.has_anomaly.is_(True))
            # 3) 执行查询拿到所有行：rows = session.scalars(stmt).all()
            # 4) 用 for 循环或列表推导，把每行 r 转成 ComparisonResult.model_validate_json(r.result_json) 返回
            # =========================================================================
            stmt = select(ComparisonTable).order_by(ComparisonTable.id.desc())
            if only_anomalies is True:
                stmt = stmt.where(ComparisonTable.has_anomaly.is_(True))
            rows = session.scalars(stmt).all()
            results=[]
            for r in rows:
                results.append(ComparisonResult.model_validate_json(r.result_json))
            return results
