from pathlib import Path
from splatops.domain.analyzer import compare_experiments, diff_hyperparams, load_experiment

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_runs"


def test_diff_hyperparams_detects_only_changed_keys():
    base_cfg = {"sh_degree": 2, "iterations": 30000}
    curr_cfg = {"sh_degree": 3, "iterations": 30000}
    diff = diff_hyperparams(base_cfg, curr_cfg)
    assert diff == {"sh_degree": {"baseline": 2, "current": 3}}


def test_specular_run_catches_local_view_anomaly_even_when_avg_ok():
    """关键工业场景：平均 PSNR 只掉了 0.85 dB（未超 1.0），但反光视角 view_04 暴跌 4.2 dB！"""
    base = load_experiment(SAMPLE_DIR / "gear_baseline_v1.json")
    spec = load_experiment(SAMPLE_DIR / "gear_specular_v2.json")

    res = compare_experiments(base, spec, top_k=2)

    assert res.avg_psnr_diff == -0.85
    assert res.changed_hyperparams == {"sh_degree": {"baseline": 2, "current": 3}}
    assert res.worst_regressions[0].view_id == "view_04"
    assert res.worst_regressions[0].psnr_diff == -4.2
    assert res.has_anomaly is True
    assert len(res.anomaly_reasons) == 1


def test_colmap_drift_catches_global_avg_anomaly():
    """关键工业场景：单视角只掉了 1.6~1.7 dB（未超 3.0），但全视角系统性退步导致平均掉 1.65 dB！"""
    base = load_experiment(SAMPLE_DIR / "gear_baseline_v1.json")
    drift = load_experiment(SAMPLE_DIR / "gear_colmap_drift_v3.json")

    res = compare_experiments(base, drift)

    assert res.avg_psnr_diff == -1.65
    assert res.changed_hyperparams == {}
    assert res.has_anomaly is True
    assert len(res.anomaly_reasons) == 1


def test_baseline_self_comparison_has_no_anomaly():
    base = load_experiment(SAMPLE_DIR / "gear_baseline_v1.json")
    res = compare_experiments(base, base)
    assert res.has_anomaly is False
    assert res.anomaly_reasons == []
