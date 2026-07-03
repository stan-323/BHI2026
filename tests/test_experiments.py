from bhi2026.experiments import money_experiment


def test_money_curve_shapes(tmp_path):
    # 短 T 结构性 smoke（完整 money 曲线用全 T；见 README money 体制）
    df = money_experiment("data/anchors_raw.csv", seeds=3, noises=(0.0, 4.0),
                          kappa=0.4, T=300, stress_start=60, stress_end=260,
                          out=str(tmp_path / "money.csv"))
    rob = df[df.arm == "robust"].sort_values("obs_noise_db")
    point = df[df.arm == "point"].sort_values("obs_noise_db")
    assert set(df.columns) >= {"obs_noise_db", "arm", "stressed_critical_shortage_rate",
                               "shortage_ci95", "empirical_fn_rate"}
    # 同噪声下 robust 关键 shortage 不高于 point（结构性：预留只会增不会减保护）
    for n in rob.obs_noise_db.unique():
        a = float(rob[rob.obs_noise_db == n].stressed_critical_shortage_rate.iloc[0])
        b = float(point[point.obs_noise_db == n].stressed_critical_shortage_rate.iloc[0])
        assert a <= b + 1e-9
    # 误判率随噪声上升（观测越差越易误判）；noise=0 时应几乎无误判
    assert point.empirical_fn_rate.iloc[-1] >= point.empirical_fn_rate.iloc[0] - 1e-9
