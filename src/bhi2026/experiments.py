from __future__ import annotations

import os
import pathlib

import numpy as np
import pandas as pd

from bhi2026.anchors import load_anchors
from bhi2026.observation_gp import PhysicsConstrainedGP
from bhi2026.certificate import certificate_from_run, summarize_certificate
from bhi2026.harness.config import SimConfig, WorkPoint
from bhi2026.harness.data import load_hfss_library
from bhi2026.harness.sim import run_suite
from bhi2026.gp_adapter import GPController

_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        root = pathlib.Path(__file__).resolve().parents[2]   # .../bhi2026 (project root)
        _LIB = load_hfss_library(str(root / "data" / "torso_scheduler_library.csv"))
    return _LIB


# Money regime (chosen via diagnostics; see README/plan): high duty-cycle idle drain so the
# stressed implant depends on harvest, and an EM budget where a well-prioritized schedule
# protects it but a point-estimate one (misclassifying stress->rest) under-protects it.
# Integrity check: at obs_noise=0 the point arm has ~0 shortage -> the effect is
# misclassification-driven, not raw scarcity.
E_BASE_MONEY = 0.050
B_EM_MONEY = 0.60

# Paper reserve-boost units: b_i = kappa * (1 - c_i) * (E_max - E_min).
# BOOST_SCALE converts the paper's dimensionless kappa into energy units.
BOOST_SCALE = SimConfig().E_max - SimConfig().E_min_critical   # 0.65
KAPPA_STAR = 0.6            # recommended operating point (paper units)
KAPPA_MONEY = KAPPA_STAR    # backwards-compatible alias
LP_MODE_PAPER = "lex"       # paper pipeline: 3-stage lexicographic LP


def _make_cfg(T, stress_start, stress_end, e_base=E_BASE_MONEY):
    base = SimConfig()
    return SimConfig(
        T=T, E_base=e_base,
        stress_start=stress_start if stress_start is not None else base.stress_start,
        stress_end=stress_end if stress_end is not None else base.stress_end,
    )


def _stressed_critical_shortage_rate(df: pd.DataFrame) -> float:
    win = df[(df.is_critical) & (df.is_stressed)]      # 受压窗口内的关键(起搏器)节点
    if len(win) == 0:
        return 0.0
    return float((win["e_next"] < win["E_min"] - 1e-12).mean())


def _stressed_shortage_severity(df: pd.DataFrame) -> float:
    win = df[(df.is_critical) & (df.is_stressed)]
    if len(win) == 0:
        return 0.0
    return float((win["xi"] / win["E_min"]).mean())


def _empirical_fn_rate(df: pd.DataFrame) -> float:
    s = df[df.label_true.astype(str).str.endswith("_stress")]
    if len(s) == 0:
        return 0.0
    return float((s.label_decision.astype(str).str.endswith("_rest")).mean())


def _surface_served_ratio(df):
    surf = df[~df.is_critical]
    arrived = float(surf["arrived"].sum())
    return float(surf["served"].sum() / arrived) if arrived > 1e-9 else 0.0


def _mean_ci95(xs):
    a = np.asarray(xs, float)
    m = float(a.mean())
    ci = float(1.96 * a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0
    return m, ci


def _make_ctrl(gp, freq, obs_noise, kappa, point, *, const_boost=None,
               noise_schedule=None, boost_scale=BOOST_SCALE, audit=False,
               conservative_rx=None):
    # Proposed policy: every reserve-bearing (uncertainty-aware) arm also uses
    # the posterior-conservative receiver-cap rows; the point-estimate baseline
    # stays a pure point-estimate scheduler.
    if conservative_rx is None:
        conservative_rx = not point
    return GPController(gp, freq, obs_noise, kappa, point=point, const_boost=const_boost,
                        noise_schedule=noise_schedule, boost_scale=boost_scale, audit=audit,
                        conservative_rx=conservative_rx)


def _run_ctrl(ctrl, cfg, wp, seed, lp_mode=LP_MODE_PAPER):
    return run_suite(cfg, wp, ["Proposed"], [seed], "stress", _lib(),
                     label_estimator=ctrl.label_estimator,
                     safety_boost_fn=ctrl.safety_boost,
                     decision_coeff_transform=(ctrl.rx_transform if ctrl.conservative_rx else None),
                     lp_mode=lp_mode)


def _run_arm(gp, cfg, wp, freq, obs_noise, kappa, point, seed, lp_mode=LP_MODE_PAPER,
             audit=False):
    ctrl = _make_ctrl(gp, freq, obs_noise, kappa, point, audit=audit)
    df = _run_ctrl(ctrl, cfg, wp, seed, lp_mode=lp_mode)
    return df, ctrl


# --------------------------------------------------------------------------- #
# Compliance / solve-time collectors (accumulated during the main runs so the  #
# reported constraint behaviour is that of the *published* experiments).       #
# --------------------------------------------------------------------------- #
class _ComplianceAcc:
    def __init__(self):
        self._rows = []

    def add(self, experiment, arm, df):
        per_slot = df.groupby(["seed", "t"], sort=False).agg(
            em_util=("em_utilization", "first"), em_vio=("em_violation", "first"))
        em = per_slot["em_util"].to_numpy(float)
        rx = df["rx_cap_ratio"].to_numpy(float)
        self._rows.append({
            "experiment": experiment, "arm": arm,
            "em_violation_rate": float(per_slot["em_vio"].mean()),
            "rx_violation_rate": float(df["rx_cap_violation"].mean()),
            "max_em_util": float(em.max()), "p95_em_util": float(np.percentile(em, 95)),
            "max_rx_ratio": float(rx.max()), "p95_rx_ratio": float(np.percentile(rx, 95)),
            "slots": int(len(per_slot)),
        })

    def frame(self):
        if not self._rows:
            return pd.DataFrame()
        df = pd.DataFrame(self._rows)
        return df.groupby(["experiment", "arm"], as_index=False).agg(
            em_violation_rate=("em_violation_rate", "mean"),
            rx_violation_rate=("rx_violation_rate", "mean"),
            max_em_util=("max_em_util", "max"), p95_em_util=("p95_em_util", "mean"),
            max_rx_ratio=("max_rx_ratio", "max"), p95_rx_ratio=("p95_rx_ratio", "mean"),
            slots=("slots", "sum"))


class _SolveTimeAcc:
    def __init__(self):
        self._total, self._s1, self._s2, self._s3 = [], [], [], []

    def add(self, df):
        per_slot = df.groupby(["seed", "t"], sort=False).agg(
            total=("solve_time_ms", "first"), s1=("t_stage1_ms", "first"),
            s2=("t_stage2_ms", "first"), s3=("t_stage3_ms", "first"))
        self._total.append(per_slot["total"].to_numpy(float))
        self._s1.append(per_slot["s1"].to_numpy(float))
        self._s2.append(per_slot["s2"].to_numpy(float))
        self._s3.append(per_slot["s3"].to_numpy(float))

    def frame(self):
        rows = []
        for name, chunks in (("total", self._total), ("stage1", self._s1),
                             ("stage2", self._s2), ("stage3", self._s3)):
            if not chunks:
                continue
            a = np.concatenate(chunks)
            rows.append({"stage": name, "mean_ms": float(a.mean()),
                         "median_ms": float(np.median(a)),
                         "p95_ms": float(np.percentile(a, 95)),
                         "max_ms": float(a.max()), "n_slots": int(a.size)})
        return pd.DataFrame(rows)


def _write(df, out):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    df.to_csv(out, index=False)
    return df


# --------------------------------------------------------------------------- #
# Main experiments (all on the lexicographic LP = paper pipeline)              #
# --------------------------------------------------------------------------- #
def money_experiment(anchor_path, seeds=10, noises=(0.0, 1.0, 2.0, 3.0, 4.0, 5.0),
                     kappa=KAPPA_STAR, T=1200, freq=13.56, stress_start=None, stress_end=None,
                     e_base=E_BASE_MONEY, b_em=B_EM_MONEY, out="results/money.csv",
                     lp_mode=LP_MODE_PAPER, compliance_out=None, solvetime_out=None,
                     reliability_out=None, compliance_noise=4.0):
    gp = PhysicsConstrainedGP().fit(load_anchors(anchor_path, freq))
    cfg = _make_cfg(T, stress_start, stress_end, e_base=e_base)
    wp = WorkPoint(B_EM_ref=b_em)
    comp = _ComplianceAcc()
    st = _SolveTimeAcc()
    audit_rows = []
    rows = []
    for noise in noises:
        for arm, kap, point in (("point", 0.0, True), ("robust", kappa, False)):
            audit = (reliability_out is not None) and arm == "robust"
            sr, sv, fn, ss = [], [], [], []
            for s in range(seeds):
                raw, ctrl = _run_arm(gp, cfg, wp, freq, float(noise), kap, point, s,
                                     lp_mode=lp_mode, audit=audit)
                sr.append(_stressed_critical_shortage_rate(raw))
                sv.append(_stressed_shortage_severity(raw))
                fn.append(_empirical_fn_rate(raw))
                ss.append(_surface_served_ratio(raw))
                if audit:
                    audit_rows.extend(ctrl.audit_records)
                if compliance_out is not None and abs(float(noise) - compliance_noise) < 1e-9:
                    comp.add("money", arm, raw)
                if solvetime_out is not None and arm == "robust" and abs(float(noise) - compliance_noise) < 1e-9:
                    st.add(raw)
            m, ci = _mean_ci95(sr)
            m_sv, ci_sv = _mean_ci95(sv)
            m_ss, ci_ss = _mean_ci95(ss)
            rows.append(dict(obs_noise_db=float(noise), arm=arm, kappa=kap,
                             stressed_critical_shortage_rate=m, shortage_ci95=ci,
                             shortage_severity=m_sv, severity_ci95=ci_sv,
                             surface_served_ratio=m_ss, served_ci95=ci_ss,
                             empirical_fn_rate=float(np.mean(fn))))
    df = _write(pd.DataFrame(rows), out)
    if compliance_out is not None:
        _write(comp.frame(), compliance_out)
    if solvetime_out is not None:
        _write(st.frame(), solvetime_out)
    if reliability_out is not None:
        _write(_reliability_table(audit_rows), reliability_out)
    return df


def _reliability_table(audit_rows, bins=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0 + 1e-9)):
    """Bin per-slot GP decisions by reported confidence; misclassification per bin.
    audit rows: (seed, t, node, depth, sigma_o, true_stress, decided_stress, p_stress, conf)."""
    if not audit_rows:
        return pd.DataFrame()
    arr = pd.DataFrame(audit_rows, columns=[
        "seed", "t", "node", "depth", "sigma_o", "true_stress", "decided_stress",
        "p_stress", "confidence"])
    arr["correct"] = arr.true_stress == arr.decided_stress
    rows = []
    for sig, g_sig in arr.groupby("sigma_o"):
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (g_sig.confidence >= lo) & (g_sig.confidence < hi)
            if not m.any():
                continue
            rows.append({"sigma_o": float(sig), "conf_lo": float(lo), "conf_hi": float(min(hi, 1.0)),
                         "n": int(m.sum()), "misclass_rate": float(1.0 - g_sig.correct[m].mean())})
    pooled = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (arr.confidence >= lo) & (arr.confidence < hi)
        if not m.any():
            continue
        pooled.append({"sigma_o": -1.0, "conf_lo": float(lo), "conf_hi": float(min(hi, 1.0)),
                       "n": int(m.sum()), "misclass_rate": float(1.0 - arr.correct[m].mean())})
    return pd.DataFrame(rows + pooled)


def timevarying_experiment(anchor_path, seeds=30, sig_clean=0.0, sig_noisy=4.0,
                           kappa=KAPPA_STAR, T=1200, freq=13.56,
                           stress_start=None, stress_end=None,
                           e_base=E_BASE_MONEY, b_em=B_EM_MONEY,
                           out="results/timevarying.csv", lp_mode=LP_MODE_PAPER,
                           compliance_out=None):
    """Heterogeneous (time-varying) observation quality: reads are clean at rest
    (sig_clean) and noisy during the stress window (sig_noisy), as stressed states
    are physiologically harder to read. This is the regime where *targeting* the
    reserve by confidence should beat a confidence-blind matched constant reserve:
    the weighted arm concentrates reserve in the noisy window and releases it when
    reads are clean, while the matched constant arm dilutes the same budget across
    the whole episode and therefore under-reserves exactly when it matters.
    Reports shortage AND surface throughput for point / weighted / constant.
    """
    gp = PhysicsConstrainedGP().fit(load_anchors(anchor_path, freq))
    cfg = _make_cfg(T, stress_start, stress_end, e_base=e_base)
    wp = WorkPoint(B_EM_ref=b_em)
    s0, s1 = cfg.stress_start, cfg.stress_end
    comp = _ComplianceAcc()

    def sched(t):
        return sig_noisy if (s0 <= int(t) < s1) else sig_clean

    order = ["point", "weighted", "constant"]
    acc = {v: {"sr": [], "sv": [], "ss": []} for v in order}
    for s in range(seeds):
        # weighted: confidence-driven reserve under time-varying reads
        ctrl_w = _make_ctrl(gp, freq, sig_noisy, kappa, False, noise_schedule=sched)
        raw_w = _run_ctrl(ctrl_w, cfg, wp, s, lp_mode=lp_mode)
        # constant: same reads/decisions, matched per-seed budget, spread uniformly
        c0 = ctrl_w.mean_critical_boost()
        ctrl_c = _make_ctrl(gp, freq, sig_noisy, kappa, False, const_boost=c0, noise_schedule=sched)
        raw_c = _run_ctrl(ctrl_c, cfg, wp, s, lp_mode=lp_mode)
        # point: same reads, no reserve
        ctrl_p = _make_ctrl(gp, freq, sig_noisy, 0.0, True, noise_schedule=sched)
        raw_p = _run_ctrl(ctrl_p, cfg, wp, s, lp_mode=lp_mode)
        for v, raw in (("weighted", raw_w), ("constant", raw_c), ("point", raw_p)):
            acc[v]["sr"].append(_stressed_critical_shortage_rate(raw))
            acc[v]["sv"].append(_stressed_shortage_severity(raw))
            acc[v]["ss"].append(_surface_served_ratio(raw))
            if compliance_out is not None:
                comp.add("timevarying", v, raw)
    rows = []
    for v in order:
        m_sr, ci_sr = _mean_ci95(acc[v]["sr"])
        m_sv, ci_sv = _mean_ci95(acc[v]["sv"])
        m_ss, ci_ss = _mean_ci95(acc[v]["ss"])
        rows.append(dict(variant=v, stressed_critical_shortage_rate=m_sr, shortage_ci95=ci_sr,
                         shortage_severity=m_sv, severity_ci95=ci_sv,
                         surface_served_ratio=m_ss, served_ci95=ci_ss))
    df = _write(pd.DataFrame(rows), out)
    if compliance_out is not None:
        _write(comp.frame(), compliance_out)
    return df


class _PlainGP:
    """no-physics ablation: GP fit on measured_db with NO HFSS prior mean. Only needs .predict."""

    def __init__(self, anchor_path, freq):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
        anchors = load_anchors(anchor_path, freq)
        X = np.array([a.features for a in anchors])
        y = np.array([a.measured_db for a in anchors])
        alpha = np.array([a.noise_db ** 2 for a in anchors]) + 0.05 ** 2
        k = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(0.5, (1e-2, 1e1)) + WhiteKernel(1e-3, (1e-6, 1e0))
        self._g = GaussianProcessRegressor(kernel=k, alpha=alpha, normalize_y=True, random_state=0).fit(X, y)
        self._floor = 0.05 ** 2

    def predict(self, x):
        x = np.asarray(x, float).reshape(1, -1)
        m, s = self._g.predict(x, return_std=True)
        return float(m[0]), float((s[0] ** 2 + self._floor) ** 0.5)


def kappa_sweep(anchor_path, seeds=10, obs_noise_db=4.0,
                kappas=(0.0, 0.1, 0.2, 0.4, 0.6, 0.8),
                T=1200, freq=13.56, stress_start=None, stress_end=None,
                e_base=E_BASE_MONEY, b_em=B_EM_MONEY, out="results/kappa.csv",
                lp_mode=LP_MODE_PAPER):
    gp = PhysicsConstrainedGP().fit(load_anchors(anchor_path, freq))
    cfg = _make_cfg(T, stress_start, stress_end, e_base=e_base)
    wp = WorkPoint(B_EM_ref=b_em)
    rows = []
    for kap in kappas:
        point = (float(kap) == 0.0)
        sr, sv, ss = [], [], []
        for s in range(seeds):
            raw, _ = _run_arm(gp, cfg, wp, freq, float(obs_noise_db), float(kap), point, s,
                              lp_mode=lp_mode)
            sr.append(_stressed_critical_shortage_rate(raw))
            sv.append(_stressed_shortage_severity(raw))
            ss.append(_surface_served_ratio(raw))
        m_sr, ci_sr = _mean_ci95(sr)
        m_sv, ci_sv = _mean_ci95(sv)
        m_ss, ci_ss = _mean_ci95(ss)
        rows.append(dict(kappa=float(kap), stressed_critical_shortage_rate=m_sr, shortage_ci95=ci_sr,
                         shortage_severity=m_sv, severity_ci95=ci_sv,
                         surface_served_ratio=m_ss, served_ci95=ci_ss))
    return _write(pd.DataFrame(rows), out)


def ablation(anchor_path, seeds=10, obs_noise_db=4.0, kappa=KAPPA_STAR, T=1200, freq=13.56,
             stress_start=None, stress_end=None, e_base=E_BASE_MONEY, b_em=B_EM_MONEY,
             out="results/ablation.csv", lp_mode=LP_MODE_PAPER, compliance_out=None):
    """Ablation at fixed (obs_noise, kappa). Reports BOTH critical shortage and
    surface throughput so the *targeting* value of confidence is visible.
    Variants:
      full           confidence-driven reserve  b_i = kappa*(1-c_i)*(E_max-E_min)
      no_uncertainty point estimate             b_i = 0
      no_physics     plain-GP confidence reserve (no HFSS prior)
      constant       matched-budget constant reserve: same GP decisions, same per-seed
                     *average* reserve as `full`, but spread uniformly across slots
                     (confidence-blind). Isolates whether targeting reserve by c_i
                     matters vs. reserving the same total amount uniformly.
    """
    cfg = _make_cfg(T, stress_start, stress_end, e_base=e_base)
    wp = WorkPoint(B_EM_ref=b_em)
    gp_full = PhysicsConstrainedGP().fit(load_anchors(anchor_path, freq))
    gp_plain = _PlainGP(anchor_path, freq)
    comp = _ComplianceAcc()
    order = ["full", "no_uncertainty", "no_physics", "constant"]
    acc = {v: {"sr": [], "ss": []} for v in order}
    for s in range(seeds):
        # full: confidence-driven; also yields this seed's matched reserve budget c0
        ctrl_full = _make_ctrl(gp_full, freq, float(obs_noise_db), kappa, False)
        raw_full = _run_ctrl(ctrl_full, cfg, wp, s, lp_mode=lp_mode)
        c0 = ctrl_full.mean_critical_boost()
        # constant: same GP decisions, confidence-blind, matched per-seed budget c0
        ctrl_const = _make_ctrl(gp_full, freq, float(obs_noise_db), kappa, False, const_boost=c0)
        raw_const = _run_ctrl(ctrl_const, cfg, wp, s, lp_mode=lp_mode)
        # no_uncertainty: point estimate
        raw_nu, _ = _run_arm(gp_full, cfg, wp, freq, float(obs_noise_db), 0.0, True, s, lp_mode=lp_mode)
        # no_physics: plain GP, confidence-driven
        raw_np, _ = _run_arm(gp_plain, cfg, wp, freq, float(obs_noise_db), kappa, False, s, lp_mode=lp_mode)
        for v, raw in (("full", raw_full), ("constant", raw_const),
                       ("no_uncertainty", raw_nu), ("no_physics", raw_np)):
            acc[v]["sr"].append(_stressed_critical_shortage_rate(raw))
            acc[v]["ss"].append(_surface_served_ratio(raw))
            if compliance_out is not None:
                comp.add("ablation", v, raw)
    rows = []
    for v in order:
        m_sr, ci_sr = _mean_ci95(acc[v]["sr"])
        m_ss, ci_ss = _mean_ci95(acc[v]["ss"])
        rows.append(dict(variant=v, stressed_critical_shortage_rate=m_sr, shortage_ci95=ci_sr,
                         surface_served_ratio=m_ss, served_ci95=ci_ss))
    df = _write(pd.DataFrame(rows), out)
    if compliance_out is not None:
        _write(comp.frame(), compliance_out)
    return df


# --------------------------------------------------------------------------- #
# Certificate behaviour at the operating point                                 #
# --------------------------------------------------------------------------- #
def certificate_experiment(anchor_path, seeds=30, obs_noise_db=4.0, kappa=KAPPA_STAR,
                           T=1200, freq=13.56, stress_start=None, stress_end=None,
                           e_base=E_BASE_MONEY, b_em=B_EM_MONEY, alpha=0.05,
                           out="results/certificate.csv", lp_mode=LP_MODE_PAPER):
    """Selected-state vs posterior-conservative closed-form certificate on the
    deployed (uncertainty-aware) arm. Reports slot-level warning statistics
    against realized shortage, over all slots and stress-window slots only."""
    gp = PhysicsConstrainedGP().fit(load_anchors(anchor_path, freq))
    cfg = _make_cfg(T, stress_start, stress_end, e_base=e_base)
    wp = WorkPoint(B_EM_ref=b_em)
    slot_frames = {"selected": [], "posterior": []}
    for s in range(seeds):
        raw, ctrl = _run_arm(gp, cfg, wp, freq, float(obs_noise_db), kappa, False, s,
                             lp_mode=lp_mode)
        slot_frames["selected"].append(
            certificate_from_run(raw, cfg, wp.P_H, _lib(), variant="selected"))
        slot_frames["posterior"].append(
            certificate_from_run(raw, cfg, wp.P_H, _lib(), variant="posterior",
                                 pstress=ctrl._pstress, alpha=alpha))
    rows = []
    for variant, frames in slot_frames.items():
        pooled = pd.concat(frames, ignore_index=True)
        for scope, sub in (("all", pooled), ("stress_window", pooled[pooled.in_stress])):
            summ = summarize_certificate(sub)
            summ.update({"variant": variant, "scope": scope, "alpha": alpha,
                         "obs_noise_db": float(obs_noise_db), "kappa": float(kappa)})
            rows.append(summ)
    return _write(pd.DataFrame(rows), out)


# --------------------------------------------------------------------------- #
# Mechanism trajectory (energy + confidence + reserve boost + uE, both arms)   #
# --------------------------------------------------------------------------- #
def trajectory_export(anchor_path, obs_noise_db=4.0, kappa=KAPPA_STAR, T=1200, freq=13.56,
                      stress_start=None, stress_end=None, e_base=E_BASE_MONEY,
                      b_em=B_EM_MONEY, seed=None, max_scan=10,
                      out="results/trajectory.csv", lp_mode=LP_MODE_PAPER,
                      timevarying=False, sig_clean=0.0):
    """Per-slot mechanism trace of the primary stressed implant for one
    representative seed (default: the first seed on which the point arm incurs
    shortage, so the mechanism is visible). With timevarying=True the reads use
    the heterogeneous-noise schedule (sig_clean at rest, obs_noise_db inside the
    stress window), the regime where the confidence dip and targeted reserve
    boost are visible."""
    gp = PhysicsConstrainedGP().fit(load_anchors(anchor_path, freq))
    cfg = _make_cfg(T, stress_start, stress_end, e_base=e_base)
    wp = WorkPoint(B_EM_ref=b_em)
    node = cfg.primary_stress_node
    schedule = None
    if timevarying:
        s0, s1 = cfg.stress_start, cfg.stress_end
        schedule = lambda t: float(obs_noise_db) if (s0 <= int(t) < s1) else float(sig_clean)

    def arm(s, point):
        ctrl = _make_ctrl(gp, freq, float(obs_noise_db), 0.0 if point else kappa, point,
                          noise_schedule=schedule)
        return _run_ctrl(ctrl, cfg, wp, s, lp_mode=lp_mode), ctrl

    chosen = seed
    raw_p = ctrl_p = None
    if chosen is None:
        for s in range(max_scan):
            raw_p, ctrl_p = arm(s, True)
            if _stressed_critical_shortage_rate(raw_p) > 0.0:
                chosen = s
                break
        if chosen is None:
            chosen = 0
            raw_p, ctrl_p = arm(0, True)
    else:
        raw_p, ctrl_p = arm(chosen, True)
    raw_r, ctrl_r = arm(chosen, False)

    p1 = raw_p[raw_p.node == node].sort_values("t")
    r1 = raw_r[raw_r.node == node].sort_values("t")
    ts = p1.t.to_numpy(int)
    conf = np.array([np.nan if ctrl_r.confidence_at(chosen, t) is None
                     else float(ctrl_r.confidence_at(chosen, t)[node]) for t in ts])
    boost = np.array([float(ctrl_r._boost[(int(chosen), int(t))][node])
                      if (int(chosen), int(t)) in ctrl_r._boost else 0.0 for t in ts])
    df = pd.DataFrame({
        "t": ts,
        "in_stress": p1.is_stressed.to_numpy(bool),
        "e_point": p1.e_next.to_numpy(float),
        "e_robust": r1.e_next.to_numpy(float),
        "uE_point": p1.uE.to_numpy(float),
        "uE_robust": r1.uE.to_numpy(float),
        "confidence": conf,
        "reserve_boost": boost,
        "E_min": p1.E_min.to_numpy(float),
        "seed": chosen,
        "obs_noise_db": float(obs_noise_db),
        "kappa": float(kappa),
        "timevarying": bool(timevarying),
    })
    return _write(df, out)
