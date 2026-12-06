from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class ExperimentTable(Base):
    """3DGS 实验主表：保存核心数值指标（方便 SQL 排序/筛选）+ 完整 JSON 明细。"""

    __tablename__ = "experiments"

    exp_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    scene: Mapped[str] = mapped_column(String(128), index=True)
    avg_psnr: Mapped[float] = mapped_column(Float)
    avg_ssim: Mapped[float] = mapped_column(Float)
    avg_lpips: Mapped[float] = mapped_column(Float)
    num_gaussians: Mapped[int] = mapped_column(Integer)
    peak_vram_mb: Mapped[int] = mapped_column(Integer)
    payload_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )


class ComparisonTable(Base):
    """实验对比历史表：持久化每次诊断结果，支持快速筛选历史异常记录。"""

    __tablename__ = "comparison_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    baseline_id: Mapped[str] = mapped_column(String(128), index=True)
    current_id: Mapped[str] = mapped_column(String(128), index=True)
    avg_psnr_diff: Mapped[float] = mapped_column(Float)
    has_anomaly: Mapped[bool] = mapped_column(Boolean, index=True)
    result_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )


def create_db_session_factory(database_url: str = "sqlite:///data/runtime/splatops.db"):
    """初始化数据库引擎、自动建表，并返回 Session 工厂。"""
    engine = create_engine(database_url, echo=False)
    Base.metadata.create_all(engine)
    return engine, sessionmaker(bind=engine, expire_on_commit=False)
