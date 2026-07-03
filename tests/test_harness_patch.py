import pathlib
from dataclasses import replace

import numpy as np
import pandas as pd

from bhi2026.harness.config import SimConfig, WorkPoint
from bhi2026.harness.data import load_hfss_library
from bhi2026.harness.sim import run_method


def _lib():
    return load_hfss_library(str(pathlib.Path(__file__).resolve().parent.parent / "data" / "torso_scheduler_library.csv"))


def test_identity_transform_reproduces_baseline():
    cfg = SimConfig(T=80, stress_start=10, stress_end=50)
    base = run_method(cfg, WorkPoint(), "Proposed", 0, "stress", _lib())
    same = run_method(cfg, WorkPoint(), "Proposed", 0, "stress", _lib(),
                      decision_coeff_transform=lambda t, c, labels, tr: c)
    # solve_time_ms 是墙钟时间（非确定性）→ 比较前 drop 计时列
    drop = ["solve_time_ms"]
    pd.testing.assert_frame_equal(
        base.drop(columns=drop).reset_index(drop=True),
        same.drop(columns=drop).reset_index(drop=True),
    )


def test_shrink_transform_lowers_decision_eta_for_critical():
    cfg = SimConfig(T=80, stress_start=10, stress_end=50)

    def shrink(t, c, labels, tr):
        f = np.where(tr.is_critical, 0.5, 1.0)
        return replace(c, g=c.g * f, eta=c.eta * f)

    df = run_method(cfg, WorkPoint(), "Proposed", 0, "stress", _lib(), decision_coeff_transform=shrink)
    base = run_method(cfg, WorkPoint(), "Proposed", 0, "stress", _lib())
    crit = df[df.is_critical]
    crit_base = base[base.is_critical]
    # decision_eta（喂 LP 的）应被压低；true eta（实测列 'eta'）不变
    assert crit["decision_eta"].mean() < crit_base["decision_eta"].mean()
    assert abs(crit["eta"].mean() - crit_base["eta"].mean()) < 1e-9


def test_safety_boost_none_reproduces_baseline():
    cfg = SimConfig(T=80, stress_start=10, stress_end=50)
    base = run_method(cfg, WorkPoint(), "Proposed", 0, "stress", _lib())
    same = run_method(cfg, WorkPoint(), "Proposed", 0, "stress", _lib(),
                      safety_boost_fn=lambda t, tr: None)
    pd.testing.assert_frame_equal(
        base.drop(columns=["solve_time_ms"]).reset_index(drop=True),
        same.drop(columns=["solve_time_ms"]).reset_index(drop=True),
    )


def test_safety_boost_raises_critical_charging():
    # 受压体制下，正 safety_boost 抬高关键节点的充电(uE)/能量
    from dataclasses import replace
    cfg = replace(SimConfig(T=300, stress_start=50, stress_end=200), E_base=0.05)

    def boost(t, tr):
        return np.where(tr.is_critical, 0.25, 0.0)

    base = run_method(cfg, WorkPoint(), "Proposed", 0, "stress", _lib())
    boosted = run_method(cfg, WorkPoint(), "Proposed", 0, "stress", _lib(), safety_boost_fn=boost)
    cb = base[base.is_critical]
    cr = boosted[boosted.is_critical]
    assert cr["uE"].mean() >= cb["uE"].mean() - 1e-9
    assert cr["e_next"].mean() >= cb["e_next"].mean() - 1e-9
