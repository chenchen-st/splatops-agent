import re
import sqlite3
from pathlib import Path, PureWindowsPath
from typing import Self

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from splatops.domain.models import ComparisonResult
from splatops.rag.hybrid import SearchHit


def default_report_filename(baseline_id: str, current_id: str) -> str:
    def clean(exp_id: str) -> str:
        return re.sub(r"[^\w-]+", "_", exp_id)[:40]

    return f"{clean(baseline_id)}_vs_{clean(current_id)}.md"


def safe_report_path(reports_dir: Path | str, filename: str) -> Path:
    """只允许报告目录下的单个 Markdown 文件，拒绝 Windows 设备名和备用数据流。"""
    if not isinstance(filename, str) or not filename.strip() or ".." in filename:
        raise ValueError("报告文件名不能为空或包含 ..")
    name = PureWindowsPath(filename)
    if re.search(r'[<>:"/\\|?*\x00-\x1f]', filename) or name.is_reserved() or name.suffix != ".md":
        raise ValueError("请提供不含路径或非法字符的 .md 文件名")

    root = Path(reports_dir).resolve()
    target = root / filename
    if target.is_symlink() or target.resolve().parent != root:
        raise ValueError("报告路径不能指向链接或越出报告目录")
    root.mkdir(parents=True, exist_ok=True)
    return target


class SqliteCheckpointerStore:
    """管理 LangGraph 检查点连接，退出时释放 SQLite 文件锁。"""

    def __init__(self, db_path: Path | str = "data/runtime/checkpoints.db"):
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        try:
            serde = JsonPlusSerializer(allowed_msgpack_modules=[ComparisonResult, SearchHit])
            self.saver = SqliteSaver(self._conn, serde=serde)
            self.saver.setup()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
