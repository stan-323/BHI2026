import pathlib

import numpy as np
from dataclasses import replace

from bhi2026.anchors import load_anchors
from bhi2026.observation_gp import PhysicsConstrainedGP
from bhi2026.harness.config import SimConfig, WorkPoint
from bhi2026.harness.data import load_hfss_library
from bhi2026.harness.sim import run_method, generate_trace
from bhi2026.harness.scenarios import stress_window_labels
from bhi2026.gp_adapter import GPController


def _lib():
    return load_hfss_library(str(pathlib.Path(__file__).resolve().parent.parent / "data" / "torso_scheduler_library.csv"))


def _gp():
    return PhysicsConstrainedGP().fit(load_anchors("data/anchors_raw.csv", 13.56))


def _run(ctrl, cfg):
    return run_method(cfg, WorkPoint(), "Proposed", 0, "stress", _lib(),
                      label_estimator=ctrl.label_estimator,
                      safety_boost_fn=ctrl.safety_boost)


def _boost_at(ctrl, cfg, t):
    trace = generate_trace(cfg, 0, "stress")
    labels = stress_window_labels(t, cfg.num_nodes, affected_nodes=cfg.stress_nodes,
                                  start=cfg.stress_start, end=cfg.stress_end, num_critical=cfg.num_critical)
    ctrl.label_estimator(t, labels, trace, _lib())
    return ctrl.safety_boost(t, trace), trace


def test_point_controller_zero_boost():
    cfg = SimConfig(T=80, stress_start=10, stress_end=50)
    ctrl = GPController(_gp(), 13.56, obs_noise_db=2.0, kappa=0.3, point=True)
    boost, _ = _boost_at(ctrl, cfg, 20)
    assert np.allclose(boost, 0.0)


def test_robust_positive_boost_on_critical_under_noise():
    cfg = SimConfig(T=80, stress_start=10, stress_end=50)
    ctrl = GPController(_gp(), 13.56, obs_noise_db=3.0, kappa=0.3, point=False)
    boost, trace = _boost_at(ctrl, cfg, 20)
    # 噪声下不确定 → 关键节点有正预留；surface 节点为 0
    assert (boost[trace.is_critical] >= 0).all()
    assert boost[trace.is_critical].max() > 0.0
    assert np.allclose(boost[~trace.is_critical], 0.0)


def test_robust_protects_critical_in_pressured_regime():
    # 加压(E_base↑, 紧预算) + 噪声：robust 应让受压关键节点能量不低于 point
    cfg = replace(SimConfig(T=400, stress_start=60, stress_end=260), E_base=0.05)
    wp = replace(WorkPoint(), B_EM_ref=0.55)
    gp = _gp()
    point = GPController(gp, 13.56, obs_noise_db=4.0, kappa=0.0, point=True)
    robust = GPController(gp, 13.56, obs_noise_db=4.0, kappa=0.30, point=False)
    dfp = run_method(cfg, wp, "Proposed", 0, "stress", _lib(),
                     label_estimator=point.label_estimator, safety_boost_fn=point.safety_boost)
    dfr = run_method(cfg, wp, "Proposed", 0, "stress", _lib(),
                     label_estimator=robust.label_estimator, safety_boost_fn=robust.safety_boost)
    wp_p = dfp[(dfp.is_stressed)]
    wp_r = dfr[(dfr.is_stressed)]
    # 同决策（同 seed_offset）
    assert (wp_p.label_decision.values == wp_r.label_decision.values).all()
    # robust 受压关键节点平均能量 >= point（前瞻预留更安全）
    assert wp_r.e_next.mean() >= wp_p.e_next.mean() - 1e-9


def test_label_estimator_returns_valid_labels():
    cfg = SimConfig(T=40, stress_start=5, stress_end=30)
    ctrl = GPController(_gp(), 13.56, obs_noise_db=0.5, kappa=0.2)
    df = _run(ctrl, cfg)
    assert set(df.label_decision.unique()).issubset(set(_lib().rows.keys()))
