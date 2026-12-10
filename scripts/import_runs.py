import argparse
import sys
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError

from splatops.domain.analyzer import load_experiment
from splatops.repositories.experiment_repo import ExperimentRepository


def import_runs(input_dir: Path, database_url: str) -> tuple[int, int]:
    if not input_dir.is_dir():
        raise NotADirectoryError(input_dir)
    paths = sorted(path for path in input_dir.glob("*.json") if path.is_file())
    succeeded = failed = 0
    repo = ExperimentRepository(database_url)
    try:
        for path in paths:
            try:
                run = load_experiment(path)
                repo.save_experiment(run)
            except (OSError, ValueError, OverflowError, SQLAlchemyError) as err:
                print(f"{path.name}: {err}", file=sys.stderr)
                failed += 1
            else:
                succeeded += 1
    finally:
        repo.close()
    print(f"导入完成：成功 {succeeded}，失败 {failed}")
    return succeeded, failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="将目录中的实验 JSON 批量导入数据库")
    parser.add_argument("--input-dir", type=Path, default="data/sample_runs")
    parser.add_argument("--database-url", default="sqlite:///data/runtime/splatops.db")
    args = parser.parse_args()
    _, failed = import_runs(args.input_dir, args.database_url)
    sys.exit(1 if failed else 0)
