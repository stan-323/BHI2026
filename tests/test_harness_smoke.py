import pathlib

import pandas as pd

from bhi2026.harness.config import SimConfig, WorkPoint
from bhi2026.harness.data import load_hfss_library
from bhi2026.harness.sim import run_method


def _lib():
    data = pathlib.Path(__file__).resolve().parent.parent / "data" / "torso_scheduler_library.csv"
    return load_hfss_library(str(data))


def test_proposed_runs_and_records_critical_dynamics():
    # 缩小 stress 窗到 T 内，保证有 stress-标签时隙（默认窗口是 [500,650)）
    cfg = SimConfig(T=60, stress_start=10, stress_end=40)
    df = run_method(cfg, WorkPoint(), "Proposed", seed=0, scenario="stress", library=_lib())
    assert isinstance(df, pd.DataFrame) and len(df) == 60 * cfg.num_nodes
    # 关键列存在（后续指标依赖）
    for col in ("is_critical", "is_stressed", "e_next", "E_min", "xi", "label_true", "label_decision", "decision_g", "g"):
        assert col in df.columns
    assert df["is_critical"].any()
    # 窗口内确有 stress 标签（证明 stress 场景生效，非空跑）
    assert df["label_true"].astype(str).str.endswith("_stress").any()


def test_label_estimator_hook_flips_decision_label():
    # 用内联估计器验证 label_estimator 钩子（不依赖 harness/run.py 的重量级导入链）
    cfg = SimConfig(T=60, stress_start=10, stress_end=40)

    def fn_estimator(t, true_labels, trace, library):
        return [l.replace("_stress", "_rest") for l in true_labels]   # 把 stress 全误判为 rest

    df = run_method(cfg, WorkPoint(), "Proposed", 0, "stress", _lib(), label_estimator=fn_estimator)
    stressed = df[df.label_true.astype(str).str.endswith("_stress")]
    assert len(stressed) > 0                                # 非空：窗口内确有 stress 真标签
    assert (stressed.label_decision.astype(str).str.endswith("_rest")).all()  # 全被误判为 rest
