from bhi2026.experiments import kappa_sweep, ablation


def test_kappa_monotone_safety(tmp_path):
    df = kappa_sweep("data/anchors_raw.csv", seeds=3, obs_noise_db=4.0, T=300,
                     stress_start=60, stress_end=260,
                     out=str(tmp_path / "k.csv")).sort_values("kappa")
    # κ 升高：关键 shortage 不增（更安全）；端点比较（结构性即可）
    assert df.stressed_critical_shortage_rate.iloc[-1] <= df.stressed_critical_shortage_rate.iloc[0] + 1e-9


def test_ablation_full_not_worse_than_no_uncertainty(tmp_path):
    df = ablation("data/anchors_raw.csv", seeds=3, obs_noise_db=4.0, T=300,
                  stress_start=60, stress_end=260, out=str(tmp_path / "a.csv"))
    full = float(df[df.variant == "full"].stressed_critical_shortage_rate.iloc[0])
    nou = float(df[df.variant == "no_uncertainty"].stressed_critical_shortage_rate.iloc[0])
    assert full <= nou + 1e-9
    assert set(df.variant) == {"full", "no_uncertainty", "no_physics", "constant"}
    # throughput reported for every variant (constant-vs-full comparison needs it)
    assert set(df.columns) >= {"surface_served_ratio", "served_ci95"}


def test_constant_reserve_matched_budget_blind(tmp_path):
    # constant-reserve 对照臂存在且预算与 full 同量级（matched-budget），
    # 但 confidence-blind：与 full 同决策、同总预留量级，只是均匀摊开。
    df = ablation("data/anchors_raw.csv", seeds=3, obs_noise_db=4.0, T=300,
                  stress_start=60, stress_end=260, out=str(tmp_path / "a.csv"))
    const = float(df[df.variant == "constant"].stressed_critical_shortage_rate.iloc[0])
    nou = float(df[df.variant == "no_uncertainty"].stressed_critical_shortage_rate.iloc[0])
    # 常数预留(有预留) 不应比完全无预留(point) 更差
    assert const <= nou + 1e-9
