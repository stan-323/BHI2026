import pathlib

import numpy as np
import pandas as pd

from bhi2026.harness.config import SimConfig, WorkPoint
from bhi2026.harness.data import load_hfss_library
from bhi2026.harness.sim import (
    Coefficients,
    coefficients_for_labels,
    generate_trace,
    run_method,
    solve_slot_lp,
    solve_slot_lp_lex,
)


def _lib():
    return load_hfss_library(str(pathlib.Path(__file__).resolve().parent.parent / "data" / "torso_scheduler_library.csv"))


def _slot_inputs(e_scale=1.0):
    cfg = SimConfig(T=10, E_base=0.05)
    wp = WorkPoint(B_EM_ref=0.60)
    trace = generate_trace(cfg, 0, "stress")
    labels = ["implant10_rest", "implant30_stress", "implant30_rest"] + ["surface_rest"] * 9
    coeff = coefficients_for_labels(_lib(), cfg, wp, trace, labels)
    e = trace.initial_energy * e_scale
    q = trace.initial_queue + 2.0
    return cfg, wp, coeff, e, q, trace


def test_lex_default_weighted_unchanged():
    # run_method default must stay the weighted LP (regression guardrail)
    cfg = SimConfig(T=60, stress_start=10, stress_end=50)
    base = run_method(cfg, WorkPoint(), "Proposed", 0, "stress", _lib())
    same = run_method(cfg, WorkPoint(), "Proposed", 0, "stress", _lib(), lp_mode="weighted")
    drop = ["solve_time_ms", "t_stage1_ms", "t_stage2_ms", "t_stage3_ms"]
    pd.testing.assert_frame_equal(
        base.drop(columns=drop).reset_index(drop=True),
        same.drop(columns=drop).reset_index(drop=True),
    )
    assert (base.lp_mode == "weighted").all()


def test_lex_solver_stagewise_optimality():
    cfg, wp, coeff, e, q, trace = _slot_inputs()
    lex = solve_slot_lp_lex("Proposed", cfg, wp, coeff, e, q, trace.rho, trace.is_critical)
    wgt = solve_slot_lp("Proposed", cfg, wp, coeff, e, q, trace.rho, trace.is_critical)
    assert lex.success and wgt.success
    assert lex.backend == "lp_lex"
    assert len(lex.stage_times_ms) == 3 and len(lex.stage_objectives) == 3
    # Stage 1 is the *global* minimum of predicted shortage: no other feasible
    # allocation (e.g. the weighted optimum) can have lower total xi.
    e_min = cfg.E_min_critical
    assert lex.xi.sum() / e_min <= wgt.xi.sum() / e_min + 1e-6


def test_lex_zero_shortage_when_feasible():
    # With healthy energies the lexicographic solver must certify xi ~ 0.
    cfg, wp, coeff, e, q, trace = _slot_inputs(e_scale=1.0)
    lex = solve_slot_lp_lex("Proposed", cfg, wp, coeff, e, q, trace.rho, trace.is_critical)
    assert lex.success
    assert lex.xi.max() <= 1e-6


def test_lex_run_method_records_stage_times():
    cfg = SimConfig(T=40, stress_start=5, stress_end=30, E_base=0.05)
    df = run_method(cfg, WorkPoint(B_EM_ref=0.60), "Proposed", 0, "stress", _lib(), lp_mode="lex")
    assert (df.allocation_backend == "lp_lex").all()
    assert (df.lp_mode == "lex").all()
    assert not df.lp_failed.any()
    assert (df.t_stage1_ms > 0).all() and (df.t_stage3_ms > 0).all()
    assert np.allclose(df.solve_time_ms, df.t_stage1_ms + df.t_stage2_ms + df.t_stage3_ms, atol=1e-6)


def test_lex_safety_boost_raises_critical_charging():
    from dataclasses import replace
    cfg = replace(SimConfig(T=300, stress_start=50, stress_end=200), E_base=0.05)

    def boost(t, tr):
        return np.where(tr.is_critical, 0.25, 0.0)

    base = run_method(cfg, WorkPoint(), "Proposed", 0, "stress", _lib(), lp_mode="lex")
    boosted = run_method(cfg, WorkPoint(), "Proposed", 0, "stress", _lib(), lp_mode="lex",
                         safety_boost_fn=boost)
    cb = base[base.is_critical]
    cr = boosted[boosted.is_critical]
    assert cr["uE"].mean() >= cb["uE"].mean() - 1e-9
    assert cr["e_next"].mean() >= cb["e_next"].mean() - 1e-9
