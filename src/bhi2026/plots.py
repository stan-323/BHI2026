from __future__ import annotations

import os
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bhi2026.experiments import money_experiment, kappa_sweep, ablation, timevarying_experiment  # noqa: E402
from bhi2026.validate_gp import loo_report  # noqa: E402
from bhi2026.anchors import load_anchors  # noqa: E402
from bhi2026.observation_gp import PhysicsConstrainedGP  # noqa: E402

# ---- IEEE Trans single-column style (vendored as a package asset) ----
_STYLE = pathlib.Path(__file__).resolve().parent / "ieee_trans.mplstyle"

# ---- Scheme A: Role Hierarchy palette ----
# Colour encodes a method's *identity role*; line style separates members of a role.
#   uncertainty-aware (our method) -> saturated deep blue (hero, solid)
#   point estimate    (competitor) -> warm red          (dashed)
#   ablation variants  (degraded Proposed) -> lighter blue / blue-grey
C_PROPOSED = "#1B4F8A"   # hero: uncertainty-aware / "full"
C_BASELINE = "#B03A2E"   # competitor: point estimate
C_ABL_1    = "#6FA3D0"   # ablation: no-uncertainty
C_ABL_2    = "#9DB8CE"   # ablation: no-physics
C_CONST    = "#C8862E"   # alternative policy: confidence-blind constant reserve (amber)
C_REF      = "#333333"   # reference lines (E_min, diagonal)
C_SPAN     = "#E8E8E8"   # stress-window shading


def setup_style():
    plt.style.use(str(_STYLE))


def _save(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    png = os.path.join(outdir, f"{name}.png")
    pdf = os.path.join(outdir, f"{name}.pdf")
    fig.savefig(png)
    fig.savefig(pdf)
    plt.close(fig)
    return [png, pdf]


# --------------------------------------------------------------------------- #
# Pure plotters: take a dataframe (numbers already produced) and render.       #
# Keeping plot separate from compute lets us re-render the *published* CSVs    #
# without re-running the experiments (integrity: paper numbers stay fixed).    #
# --------------------------------------------------------------------------- #
def _plot_money(df, outdir):
    """Two stacked panels: (a) critical shortage rate and (b) surface served
    ratio against observation noise, so the safety gain and its service cost
    are visible together."""
    has_served = "surface_served_ratio" in df.columns
    n_rows = 2 if has_served else 1
    fig, axes = plt.subplots(n_rows, 1, figsize=(3.5, 3.9 if has_served else 2.3),
                             sharex=True, gridspec_kw={"hspace": 0.12})
    axes = axes if has_served else [axes]
    arms = (
        ("point",  "point estimate",    C_BASELINE, "o", "--"),
        ("robust", "uncertainty-aware", C_PROPOSED, "s", "-"),
    )
    ax = axes[0]
    for arm, label, color, mk, ls in arms:
        d = df[df.arm == arm].sort_values("obs_noise_db")
        ax.errorbar(d.obs_noise_db, d.stressed_critical_shortage_rate, yerr=d.shortage_ci95,
                    marker=mk, linestyle=ls, color=color, ecolor=color,
                    capsize=2, label=label, zorder=3)
    ax.set_ylabel("critical shortage rate")
    ax.set_ylim(bottom=-0.005)
    ax.legend(loc="upper left")
    if has_served:
        ax = axes[1]
        for arm, label, color, mk, ls in arms:
            d = df[df.arm == arm].sort_values("obs_noise_db")
            ax.errorbar(d.obs_noise_db, d.surface_served_ratio, yerr=d.served_ci95,
                        marker=mk, linestyle=ls, color=color, ecolor=color,
                        capsize=2, zorder=3)
        ax.set_ylabel("surface served ratio")
    axes[-1].set_xlabel(r"observation noise $\sigma_o$ (dB)")
    return _save(fig, outdir, "fig_money")


def _plot_kappa(df, outdir):
    df = df.sort_values("kappa")
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    ax.plot(df.surface_served_ratio, df.stressed_critical_shortage_rate,
            "-o", color=C_PROPOSED, zorder=3)
    for _, r in df.iterrows():
        ax.annotate(rf"$\kappa={r.kappa:g}$",
                    (r.surface_served_ratio, r.stressed_critical_shortage_rate),
                    textcoords="offset points", xytext=(4, 3), fontsize=6, color=C_REF)
    ax.set_xlabel("surface served ratio")
    ax.set_ylabel("critical shortage rate")
    ax.set_ylim(bottom=-0.005)
    return _save(fig, outdir, "fig_kappa_pareto")


def _plot_timevarying(df, outdir):
    """Heterogeneous (time-varying) noise: weighted reserve reaches ~0 shortage
    while a budget-matched constant reserve fails (~point). Shortage bars +
    throughput markers (twin axis) for point / weighted / constant."""
    order = ["point", "weighted", "constant"]
    labels = {"point": "point", "weighted": "weighted\n(ours)", "constant": "constant\nreserve"}
    colors = {"point": C_BASELINE, "weighted": C_PROPOSED, "constant": C_CONST}
    order = [v for v in order if v in set(df.variant)]
    df = df.set_index("variant").reindex(order).reset_index()
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    x = range(len(df))
    ax.bar(x, df.stressed_critical_shortage_rate, yerr=df.shortage_ci95,
           color=[colors[v] for v in df.variant], capsize=3,
           edgecolor="white", linewidth=0.5, zorder=3, width=0.62)
    ax.set_xticks(list(x))
    ax.set_xticklabels([labels[v] for v in df.variant])
    ax.set_ylabel("critical shortage rate")
    ax.set_ylim(bottom=0)
    ax.grid(axis="x", visible=False)
    ax2 = ax.twinx()
    ax2.plot(list(x), df.surface_served_ratio, "D", ms=4, color=C_REF, zorder=4,
             label="throughput")
    ax2.set_ylabel("surface served ratio", color=C_REF)
    ax2.tick_params(axis="y", labelcolor=C_REF)
    return _save(fig, outdir, "fig_timevarying")


def _plot_ablation(df, outdir):
    order = ["full", "no_uncertainty", "no_physics", "constant"]
    labels = {"full": "full", "no_uncertainty": "no\nuncertainty",
              "no_physics": "no\nphysics", "constant": "constant\nreserve"}
    colors = {"full": C_PROPOSED, "no_uncertainty": C_ABL_1,
              "no_physics": C_ABL_2, "constant": C_CONST}
    order = [v for v in order if v in set(df.variant)]   # tolerate older CSVs w/o constant
    df = df.set_index("variant").reindex(order).reset_index()
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    ax.bar(range(len(df)), df.stressed_critical_shortage_rate, yerr=df.shortage_ci95,
           color=[colors[v] for v in df.variant], capsize=3,
           edgecolor="white", linewidth=0.5, zorder=3, width=0.62)
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels([labels[v] for v in df.variant])
    ax.set_ylabel("critical shortage rate")
    ax.set_ylim(bottom=0)
    ax.grid(axis="x", visible=False)
    return _save(fig, outdir, "fig_ablation")


# --------------------------------------------------------------------------- #
# Compute wrappers (run experiments, then plot). Used by tests / full regen.   #
# --------------------------------------------------------------------------- #
def fig_money(outdir, anchor, seeds, T):
    df = money_experiment(anchor, seeds=seeds, T=T, out=os.path.join(outdir, "money.csv"))
    return _plot_money(df, outdir)


def fig_kappa(outdir, anchor, seeds, T):
    df = kappa_sweep(anchor, seeds=seeds, T=T, out=os.path.join(outdir, "kappa.csv"))
    return _plot_kappa(df, outdir)


def fig_ablation(outdir, anchor, seeds, T):
    df = ablation(anchor, seeds=seeds, T=T, out=os.path.join(outdir, "ablation.csv"))
    return _plot_ablation(df, outdir)


def fig_timevarying(outdir, anchor, seeds, T):
    df = timevarying_experiment(anchor, seeds=seeds, T=T,
                                out=os.path.join(outdir, "timevarying.csv"))
    return _plot_timevarying(df, outdir)


def fig_calibration(outdir, anchor):
    rep = loo_report(anchor, 13.56)
    anchors = load_anchors(anchor, 13.56)
    gp = PhysicsConstrainedGP().fit(anchors)
    pred = [gp.predict(a.features) for a in anchors]
    m = np.array([p[0] for p in pred])
    s = np.array([p[1] for p in pred])
    y = np.array([a.measured_db for a in anchors])
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    lim = [min(y.min(), m.min()) - 1, max(y.max(), m.max()) + 1]
    ax.plot(lim, lim, ls="--", lw=0.8, color=C_REF, zorder=1, label="ideal")
    ax.errorbar(y, m, yerr=s, fmt="o", color=C_PROPOSED, ecolor=C_PROPOSED,
                capsize=2, zorder=3, label="physics-GP")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"measured $\Delta S_{21}$ (dB)")
    ax.set_ylabel(r"GP mean $\pm 1\sigma$ (dB)")
    ax.set_title(rf"LOO RMSE: physics {rep['rmse_gp']:.2f} vs plain {rep['rmse_plain']:.2f} dB",
                 fontsize=6)
    ax.legend(loc="upper left")
    return _save(fig, outdir, "fig_gp_calibration")


def fig_energy_trace(outdir, anchor, T=1200, noise=4.0, seed=0):
    """Stressed-implant energy trajectory: point dips below E_min, robust holds above."""
    from bhi2026.harness.config import SimConfig, WorkPoint
    from bhi2026.harness.sim import run_method
    from bhi2026.gp_adapter import GPController
    from bhi2026.experiments import _lib, E_BASE_MONEY, B_EM_MONEY, KAPPA_MONEY
    gp = PhysicsConstrainedGP().fit(load_anchors(anchor, 13.56))
    cfg = SimConfig(T=T, E_base=E_BASE_MONEY)
    wp = WorkPoint(B_EM_ref=B_EM_MONEY)
    pt = GPController(gp, 13.56, noise, 0.0, point=True)
    rb = GPController(gp, 13.56, noise, KAPPA_MONEY, point=False)
    dfp = run_method(cfg, wp, "Proposed", seed, "stress", _lib(),
                     label_estimator=pt.label_estimator, safety_boost_fn=pt.safety_boost)
    dfr = run_method(cfg, wp, "Proposed", seed, "stress", _lib(),
                     label_estimator=rb.label_estimator, safety_boost_fn=rb.safety_boost)
    np1 = dfp[dfp.node == 1]; nr1 = dfr[dfr.node == 1]
    emin = float(np1.E_min.iloc[0])
    w0, w1 = cfg.stress_start, cfg.stress_end
    sl = slice(max(w0 - 40, 0), min(w1 + 60, T))
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    ax.axvspan(w0, w1, color=C_SPAN, lw=0, zorder=0)
    ax.plot(np1.t.values[sl], np1.e_next.values[sl], color=C_BASELINE, ls="--",
            label="point estimate", zorder=3)
    ax.plot(nr1.t.values[sl], nr1.e_next.values[sl], color=C_PROPOSED, ls="-",
            label="uncertainty-aware", zorder=3)
    ax.axhline(emin, color=C_REF, ls=":", lw=0.8, zorder=2)
    ax.text(np1.t.values[sl][0], emin + 0.012, r"$E_{\min}$", fontsize=6, color=C_REF)
    ax.set_xlabel(r"slot $t$")
    ax.set_ylabel("implant energy")
    ax.legend(loc="lower left")
    return _save(fig, outdir, "fig_energy_trace")


# --------------------------------------------------------------------------- #
# v2 (lexicographic-LP paper) plotters                                         #
# --------------------------------------------------------------------------- #
def _plot_mechanism(df, outdir):
    """Three stacked panels around the stress window: (a) implant energy for both
    arms, (b) GP confidence + reserve boost, (c) allocated energy share uE."""
    w0 = int(df[df.in_stress].t.min())
    w1 = int(df[df.in_stress].t.max()) + 1
    lo, hi = max(w0 - 60, int(df.t.min())), min(w1 + 80, int(df.t.max()))
    d = df[(df.t >= lo) & (df.t <= hi)]
    emin = float(df.E_min.iloc[0])
    fig, axes = plt.subplots(3, 1, figsize=(3.5, 4.8), sharex=True,
                             gridspec_kw={"height_ratios": [1.25, 1.0, 1.0], "hspace": 0.12})
    for ax in axes:
        ax.axvspan(w0, w1, color=C_SPAN, lw=0, zorder=0)
    ax = axes[0]
    ax.plot(d.t, d.e_point, color=C_BASELINE, ls="--", lw=0.9, label="point estimate", zorder=3)
    ax.plot(d.t, d.e_robust, color=C_PROPOSED, ls="-", lw=0.9, label="uncertainty-aware", zorder=3)
    ax.axhline(emin, color=C_REF, ls=":", lw=0.8, zorder=2)
    ax.text(lo + 3, emin + 0.015, r"$E_{\min}$", fontsize=6, color=C_REF)
    ax.set_ylabel("implant energy")
    ax.legend(loc="lower left", fontsize=5)
    def _roll(s, w=15):
        return s.rolling(w, center=True, min_periods=1).mean()

    ax = axes[1]
    ax.plot(d.t, _roll(d.confidence), color=C_PROPOSED, ls="-", lw=1.1, zorder=3)
    ax.set_ylabel(r"confidence $c_i$", color=C_PROPOSED)
    ax.tick_params(axis="y", labelcolor=C_PROPOSED)
    ax.set_ylim(-0.05, 1.05)
    ax2 = ax.twinx()
    ax2.plot(d.t, _roll(d.reserve_boost), color=C_CONST, ls="-", lw=1.1, zorder=2)
    ax2.set_ylabel(r"boost $b_i$", color=C_CONST)
    ax2.tick_params(axis="y", labelcolor=C_CONST)
    ax2.set_ylim(bottom=-0.01)
    ax = axes[2]
    ax.plot(d.t, d.uE_point, color=C_BASELINE, ls="--", lw=0.4, alpha=0.15, zorder=2)
    ax.plot(d.t, d.uE_robust, color=C_PROPOSED, ls="-", lw=0.4, alpha=0.15, zorder=2)
    ax.plot(d.t, _roll(d.uE_point), color=C_BASELINE, ls="--", lw=1.1, zorder=3)
    ax.plot(d.t, _roll(d.uE_robust), color=C_PROPOSED, ls="-", lw=1.1, zorder=3)
    ax.set_ylabel(r"energy share $u^E_i$")
    ax.set_xlabel(r"slot $t$")
    return _save(fig, outdir, "fig_mechanism")


def _plot_energy_trace_v2(df, outdir):
    """Single-panel stressed-implant energy trajectory (uniform-noise operating
    point): point dips below E_min, uncertainty-aware holds above."""
    w0 = int(df[df.in_stress].t.min())
    w1 = int(df[df.in_stress].t.max()) + 1
    lo, hi = max(w0 - 40, int(df.t.min())), min(w1 + 60, int(df.t.max()))
    d = df[(df.t >= lo) & (df.t <= hi)]
    emin = float(df.E_min.iloc[0])
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    ax.axvspan(w0, w1, color=C_SPAN, lw=0, zorder=0)
    ax.plot(d.t, d.e_point, color=C_BASELINE, ls="--", label="point estimate", zorder=3)
    ax.plot(d.t, d.e_robust, color=C_PROPOSED, ls="-", label="uncertainty-aware", zorder=3)
    ax.axhline(emin, color=C_REF, ls=":", lw=0.8, zorder=2)
    ax.text(lo + 3, emin + 0.012, r"$E_{\min}$", fontsize=6, color=C_REF)
    ax.set_xlabel(r"slot $t$")
    ax.set_ylabel("implant energy")
    ax.legend(loc="lower left")
    return _save(fig, outdir, "fig_energy_trace")


def _plot_reliability(df, outdir):
    """Pooled confidence-binned misclassification: low-confidence decisions are
    empirically less reliable, which is what makes c_i schedulable."""
    pooled = df[df.sigma_o < 0].sort_values("conf_lo")
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    x = np.arange(len(pooled))
    ax.bar(x, pooled.misclass_rate, color=C_PROPOSED, width=0.62,
           edgecolor="white", linewidth=0.5, zorder=3)
    for xi_, (_, r) in zip(x, pooled.iterrows()):
        ax.annotate(f"n={int(r.n)}", (xi_, r.misclass_rate), textcoords="offset points",
                    xytext=(0, 2), ha="center", fontsize=5, color=C_REF)
    ax.set_xticks(x)
    labels = [f"[{r.conf_lo:.1f},{r.conf_hi:.1f})" for _, r in pooled.iterrows()]
    if labels:
        labels[-1] = labels[-1][:-1] + "]"
    ax.set_xticklabels(labels, fontsize=5.5)
    ax.set_xlabel(r"reported decision confidence $c_i$")
    ax.set_ylabel("misclassification rate")
    ax.grid(axis="x", visible=False)
    return _save(fig, outdir, "fig_reliability")


def _plot_gp_loo(samples, outdir):
    """Unseen-condition LOO generalization: measured vs LOO-predicted response
    for the plain GP and the EQS-prior GP (both bands pooled). Deliberately NOT
    the near-perfect anchor-consistency scatter: this shows honest held-out
    generalization, where the EQS prior tightens predictions toward y=x."""
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    y = samples.true_db.to_numpy(float)
    preds = {
        "plain GP": (samples.plain_gp_pred_db.to_numpy(float), C_BASELINE, "^"),
        "EQS-prior GP": (samples.eqs_prior_gp_unseen_pred_db.to_numpy(float), C_PROPOSED, "o"),
    }
    allv = np.concatenate([y] + [p[0] for p in preds.values()])
    lim = [allv.min() - 1.5, allv.max() + 1.5]
    ax.plot(lim, lim, ls="--", lw=0.8, color=C_REF, zorder=1, label="ideal")
    for name, (m, color, mk) in preds.items():
        rmse = float(np.sqrt(np.mean((m - y) ** 2)))
        ax.plot(y, m, mk, ms=3.6, color=color, zorder=3,
                label=f"{name} (RMSE {rmse:.1f} dB)")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"measured $\Delta S_{21}$ (dB)")
    ax.set_ylabel(r"LOO-predicted $\Delta S_{21}$ (dB)")
    ax.legend(loc="upper left", fontsize=5.5)
    return _save(fig, outdir, "fig_gp_loo")


def render_paper_figures_v2(figdir="paper/figures_v2", results="results"):
    """Render all figures for the lexicographic-LP paper from the published CSVs
    (no experiment re-run), and copy the source CSVs next to the figures for
    provenance."""
    import shutil
    setup_style()
    os.makedirs(figdir, exist_ok=True)
    used = ["money.csv", "kappa.csv", "ablation.csv", "timevarying.csv",
            "trajectory.csv", "trajectory_tv.csv", "reliability.csv",
            "gp_validation_loo.csv", "gp_validation_summary.csv", "gp_crossband.csv",
            "certificate.csv", "compliance_money.csv", "compliance_timevarying.csv",
            "compliance_ablation.csv", "solvetime.csv"]
    for name in used:
        src = os.path.join(results, name)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(figdir, name))
    paths = []
    paths += _plot_money(pd.read_csv(os.path.join(figdir, "money.csv")), figdir)
    paths += _plot_kappa(pd.read_csv(os.path.join(figdir, "kappa.csv")), figdir)
    paths += _plot_ablation(pd.read_csv(os.path.join(figdir, "ablation.csv")), figdir)
    paths += _plot_timevarying(pd.read_csv(os.path.join(figdir, "timevarying.csv")), figdir)
    paths += _plot_mechanism(pd.read_csv(os.path.join(figdir, "trajectory_tv.csv")), figdir)
    paths += _plot_reliability(pd.read_csv(os.path.join(figdir, "reliability.csv")), figdir)
    paths += _plot_gp_loo(pd.read_csv(os.path.join(figdir, "gp_validation_loo.csv")), figdir)
    return paths


# --------------------------------------------------------------------------- #
# Entry points                                                                 #
# --------------------------------------------------------------------------- #
def render_paper_figures(figdir="paper/figures", anchor="data/anchors_raw.csv"):
    """Re-render the published figures from the committed CSVs WITHOUT re-running
    the experiments, so the paper's reported numbers are guaranteed unchanged.
    Calibration and the energy trace are deterministic (no seed dependence)."""
    setup_style()
    paths = []
    paths += _plot_money(pd.read_csv(os.path.join(figdir, "money.csv")), figdir)
    paths += _plot_kappa(pd.read_csv(os.path.join(figdir, "kappa.csv")), figdir)
    paths += _plot_ablation(pd.read_csv(os.path.join(figdir, "ablation.csv")), figdir)
    tv = os.path.join(figdir, "timevarying.csv")
    if os.path.exists(tv):
        paths += _plot_timevarying(pd.read_csv(tv), figdir)
    paths += fig_calibration(figdir, anchor)
    paths += fig_energy_trace(figdir, anchor)
    return paths


def make_all_figures(outdir="paper/figures", anchor="data/anchors_raw.csv", seeds=10, T=1200):
    setup_style()
    paths = []
    paths += fig_money(outdir, anchor, seeds, T)
    paths += fig_kappa(outdir, anchor, seeds, T)
    paths += fig_calibration(outdir, anchor)
    paths += fig_ablation(outdir, anchor, seeds, T)
    paths += fig_timevarying(outdir, anchor, seeds, T)
    return paths


if __name__ == "__main__":
    import sys
    figdir = sys.argv[1] if len(sys.argv) > 1 else "paper/figures"
    for p in render_paper_figures(figdir):
        print(p)
