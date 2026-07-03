import pathlib

import numpy as np

from bhi2026.anchors import load_anchors
from bhi2026.certificate import certificate_from_run, summarize_certificate
from bhi2026.gp_adapter import GPController
from bhi2026.harness.config import SimConfig, WorkPoint
from bhi2026.harness.data import load_hfss_library
from bhi2026.harness.sim import run_method
from bhi2026.observation_gp import PhysicsConstrainedGP

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _lib():
    return load_hfss_library(str(ROOT / "data" / "torso_scheduler_library.csv"))


def _gp():
    return PhysicsConstrainedGP().fit(load_anchors(str(ROOT / "data" / "anchors_raw.csv"), 13.56))


def _run(noise, kappa, point, T=120):
    cfg = SimConfig(T=T, stress_start=20, stress_end=90, E_base=0.05)
    wp = WorkPoint(B_EM_ref=0.60)
    ctrl = GPController(_gp(), 13.56, noise, kappa, point=point,
                        boost_scale=cfg.E_max - cfg.E_min_critical, audit=True)
    df = run_method(cfg, wp, "Proposed", 0, "stress", _lib(),
                    label_estimator=ctrl.label_estimator,
                    safety_boost_fn=ctrl.safety_boost, lp_mode="lex")
    return cfg, wp, df, ctrl


def test_selected_certificate_clean_regime_mostly_certified():
    cfg, wp, df, _ = _run(noise=0.0, kappa=0.6, point=False)
    slots = certificate_from_run(df, cfg, wp.P_H, _lib(), variant="selected")
    assert len(slots) == cfg.T
    # noise-free regime: the scheduler-facing model matches reality; no realized
    # shortage and the certificate should overwhelmingly certify.
    assert not slots.realized_shortage.any()
    assert slots.certified.mean() > 0.9


def test_posterior_certificate_at_least_as_conservative():
    cfg, wp, df, ctrl = _run(noise=4.0, kappa=0.6, point=False)
    sel = certificate_from_run(df, cfg, wp.P_H, _lib(), variant="selected")
    post = certificate_from_run(df, cfg, wp.P_H, _lib(), variant="posterior",
                                pstress=ctrl._pstress, alpha=0.05)
    # the posterior-plausible state set contains the MAP state, so the
    # conservative certificate can only warn on a superset of slots.
    assert post.warn.sum() >= sel.warn.sum()
    summ = summarize_certificate(post)
    assert set(summ) >= {"warning_rate", "recall", "precision", "false_positive_rate"}


def test_conservative_rx_cap_removes_realized_violations():
    cfg = SimConfig(T=200, stress_start=20, stress_end=170, E_base=0.05)
    wp = WorkPoint(B_EM_ref=0.60)

    def run(cons):
        ctrl = GPController(_gp(), 13.56, 4.0, 0.6, point=False,
                            boost_scale=cfg.E_max - cfg.E_min_critical,
                            conservative_rx=cons)
        return run_method(cfg, wp, "Proposed", 3, "stress", _lib(),
                          label_estimator=ctrl.label_estimator,
                          safety_boost_fn=ctrl.safety_boost,
                          decision_coeff_transform=(ctrl.rx_transform if cons else None),
                          lp_mode="lex")

    base = run(False)
    cons = run(True)
    # posterior-robust cap: no realized receiver-cap violations, and the cap is
    # a restriction, so violations cannot increase relative to the MAP-row run.
    assert cons.rx_cap_violation.sum() == 0
    assert cons.rx_cap_violation.sum() <= base.rx_cap_violation.sum()
    assert float(cons.rx_cap_ratio.max()) <= 1.0 + 1e-8


def test_gp_controller_audit_and_boost_scale():
    cfg, wp, df, ctrl = _run(noise=4.0, kappa=0.6, point=False, T=60)
    assert len(ctrl.audit_records) == 60 * 3  # three implant nodes per slot
    # boost bounded by kappa * boost_scale and zero for surface nodes
    boosts = np.stack([ctrl._boost[(0, t)] for t in range(60)])
    assert boosts[:, 3:].max() == 0.0
    assert boosts.max() <= 0.6 * (cfg.E_max - cfg.E_min_critical) + 1e-12
    conf = ctrl.confidence_at(0, 10)
    assert conf is not None and np.isfinite(conf[:3]).all() and np.isnan(conf[3:]).all()
