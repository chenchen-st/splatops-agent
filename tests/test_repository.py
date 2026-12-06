from pathlib import Path
from splatops.domain.analyzer import compare_experiments, load_experiment
from splatops.repositories.experiment_repo import ExperimentRepository

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_runs"


def test_save_and_get_experiment_roundtrip(tmp_path: Path):
    repo = ExperimentRepository(f"sqlite:///{tmp_path / 'test.db'}")
    try:
        run = load_experiment(SAMPLE_DIR / "gear_baseline_v1.json")
        repo.save_experiment(run)

        loaded = repo.get_experiment("gear_baseline_v1")
        assert loaded is not None
        assert loaded.exp_id == "gear_baseline_v1"
        assert loaded.summary.psnr == 28.95
        assert repo.get_experiment("nonexistent_exp") is None
    finally:
        repo.close()


def test_list_experiments_sorted_by_psnr_and_filtered_by_scene(tmp_path: Path):
    repo = ExperimentRepository(f"sqlite:///{tmp_path / 'test.db'}")
    try:
        base = load_experiment(SAMPLE_DIR / "gear_baseline_v1.json")
        spec = load_experiment(SAMPLE_DIR / "gear_specular_v2.json")
        drift = load_experiment(SAMPLE_DIR / "gear_colmap_drift_v3.json")

        for item in (drift, spec, base):
            repo.save_experiment(item)

        all_runs = repo.list_experiments(scene="industrial_steel_gear")
        assert [r.exp_id for r in all_runs] == [
            "gear_baseline_v1",
            "gear_specular_v2",
            "gear_colmap_drift_v3",
        ]
        assert repo.list_experiments(scene="unknown_scene") == []
    finally:
        repo.close()


def test_save_and_filter_comparison_records(tmp_path: Path):
    repo = ExperimentRepository(f"sqlite:///{tmp_path / 'test.db'}")
    try:
        base = load_experiment(SAMPLE_DIR / "gear_baseline_v1.json")
        spec = load_experiment(SAMPLE_DIR / "gear_specular_v2.json")

        ok_res = compare_experiments(base, base)
        bad_res = compare_experiments(base, spec)

        id1 = repo.save_comparison(ok_res)
        id2 = repo.save_comparison(bad_res)
        assert id2 > id1

        all_records = repo.list_comparisons(only_anomalies=False)
        assert len(all_records) == 2
        assert all_records[0].current_id == "gear_specular_v2"  # 最新记录排在最前

        only_bad = repo.list_comparisons(only_anomalies=True)
        assert len(only_bad) == 1
        assert only_bad[0].has_anomaly is True
    finally:
        repo.close()
