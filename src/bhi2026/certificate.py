from __future__ import annotations

"""Closed-form per-slot zero-shortage certificate (paper Prop. 1).

For a fixed data decision {u_i^D}, zero critical shortage is certifiable if
  (i)   g_high_i * P_H * d_i <= prx_low_i          for all critical i,
  (ii)  sum_i d_i <= 1,
  (iii) sum_i chi_high_i * d_i <= B_EM,
where d_i = [E_min - e_hat_i + rho_i u_i^D]_+ / (eta_low_i * P_H) is the minimum
energy-support share needed to reach the hard floor under the conservative
harvest coefficient.

Two variants:
  selected   -- all bounds collapse to the maximum-posterior (decision) state,
                i.e. the scheduler-facing model.
  posterior  -- bounds taken over the posterior-plausible state set
                {s : P(s|o) >= alpha}: eta_low/g from the weakest plausible
                coupling, g_high from the strongest, chi_high / prx_low from the
                worst plausible field-load / receiver-cap rows.

Both are computed post-hoc from a run_method trace; the posterior variant
additionally needs the GPController's cached per-slot P(stress).
"""

import numpy as np
import pandas as pd

from bhi2026.harness.scenarios import node_type


def _plausible_labels(depth: int, p_stress: float, alpha: float) -> list[str]:
    rest, stress = f"implant{depth}_rest", f"implant{depth}_stress"
    if np.isnan(p_stress):
        return [rest]
    if p_stress >= 1.0 - alpha:
        return [stress]
    if p_stress <= alpha:
        return [rest]
    return [rest, stress]


def certificate_from_run(df: pd.DataFrame, cfg, p_h: float, library, *,
                         variant: str = "selected", pstress: dict | None = None,
                         alpha: float = 0.05, tol: float = 1e-9) -> pd.DataFrame:
    """Per-slot certificate for a single-seed, single-method trace.

    Returns one row per slot: seed, t, in_stress, certified, warn,
    realized_shortage, d_total, em_need.
    """
    if variant not in ("selected", "posterior"):
        raise ValueError(f"unknown certificate variant: {variant!r}")
    if variant == "posterior" and pstress is None:
        raise ValueError("posterior variant needs the GPController pstress cache")

    crit = df[df.is_critical].copy()
    seeds = crit.seed.unique()
    if len(seeds) != 1:
        raise ValueError("certificate_from_run expects a single-seed trace")
    seed = int(seeds[0])
    e_min = float(cfg.E_min_critical)
    rows = []
    for t, g in crit.groupby("t", sort=True):
        d_list, rx_ok, em_need = [], True, 0.0
        for _, r in g.iterrows():
            node = int(r["node"])
            depth = 10 if node_type(node, cfg.num_critical) == "implant10" else 30
            if variant == "selected":
                labels = [str(r["label_decision"])]
            else:
                ps = pstress.get((seed, int(t)))
                p1 = float(ps[node]) if ps is not None else np.nan
                labels = _plausible_labels(depth, p1, alpha)
            g_norms = np.array([library.coeff(lbl).g_norm for lbl in labels], dtype=float)
            chi_norms = np.array([library.coeff(lbl).chi_norm for lbl in labels], dtype=float)
            pcap_norms = np.array([library.coeff(lbl).p_rx_cap_norm for lbl in labels], dtype=float)
            dec_g = float(r["decision_g"])
            eta_ref = float(r["decision_eta"]) / max(dec_g, 1e-12)
            dec_label = str(r["label_decision"])
            chi_ref = float(r["decision_chi"]) / max(library.coeff(dec_label).chi_norm, 1e-12)

            g_low = float(g_norms.min())
            g_high = float(g_norms.max())
            chi_high = chi_ref * float(chi_norms.max())
            prx_low = float(cfg.P_rx_ref) * float(pcap_norms.min())

            e_hat = max(float(r["e"]) - cfg.E_base, 0.0)
            deficit = max(e_min - e_hat + float(r["c_tx"]), 0.0)
            d_i = deficit / max(eta_ref * g_low * p_h, 1e-12)
            d_list.append(d_i)
            em_need += chi_high * d_i
            if g_high * p_h * d_i > prx_low + tol:
                rx_ok = False
        d_total = float(sum(d_list))
        b_em = float(g["B_EM"].iloc[0])
        certified = bool(rx_ok and d_total <= 1.0 + tol and em_need <= b_em + tol)
        realized = bool((g["e_next"] < e_min - 1e-12).any())
        rows.append({
            "seed": seed, "t": int(t),
            "in_stress": bool(g["is_stressed"].any()),
            "certified": certified, "warn": not certified,
            "realized_shortage": realized,
            "d_total": d_total, "em_need": float(em_need),
        })
    return pd.DataFrame(rows)


def summarize_certificate(slot_df: pd.DataFrame) -> dict:
    """Aggregate warning/shortage agreement over per-slot certificate rows."""
    n = len(slot_df)
    warn = slot_df["warn"].to_numpy(bool)
    short = slot_df["realized_shortage"].to_numpy(bool)
    tp = int((warn & short).sum())
    fp = int((warn & ~short).sum())
    fn = int((~warn & short).sum())
    return {
        "slots": n,
        "warning_rate": float(warn.mean()) if n else 0.0,
        "shortage_rate": float(short.mean()) if n else 0.0,
        "recall": float(tp / max(tp + fn, 1)),
        "precision": float(tp / max(tp + fp, 1)),
        "false_positive_rate": float(fp / max((~short).sum(), 1)),
    }
