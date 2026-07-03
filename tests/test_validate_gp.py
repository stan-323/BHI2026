from bhi2026.validate_gp import loo_report


def test_loo_runs_and_reports_coverage():
    rep = loo_report("data/anchors_raw.csv", 13.56)
    assert rep["rmse_gp"] >= 0.0 and rep["rmse_plain"] >= 0.0
    assert 0.0 <= rep["coverage_1sigma"] <= 1.0
    # 物理约束 GP 不应显著劣于无先验普通 GP（如失败，论文如实报告）
    assert rep["rmse_gp"] <= rep["rmse_plain"] * 1.10
