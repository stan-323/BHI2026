"""Dump every number the Results section cites, straight from results/*.csv."""
from __future__ import annotations

import os
import sys

import pandas as pd

os.chdir(os.path.join(os.path.dirname(__file__), ".."))
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda v: f"{v:.4f}")


def section(title):
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


def show(path, **kw):
    if not os.path.exists(path):
        print(f"[missing] {path}")
        return None
    df = pd.read_csv(path)
    print(df.to_string(index=False))
    return df


section("A. GP validation (results/gp_validation_summary.csv)")
show("results/gp_validation_summary.csv")

section("A2. Confidence reliability (results/reliability.csv, pooled sigma_o=-1)")
df = show("results/reliability.csv")

section("B. Main noise sweep (results/money.csv)")
show("results/money.csv")

section("C. Kappa frontier (results/kappa.csv)")
show("results/kappa.csv")

section("D. Mechanism trajectories")
for p in ("results/trajectory.csv", "results/trajectory_tv.csv"):
    if os.path.exists(p):
        t = pd.read_csv(p)
        w = t[t.in_stress]
        print(f"{p}: seed={t.seed.iloc[0]} tv={t.get('timevarying', pd.Series([False])).iloc[0]}")
        print(f"  point : min E in window {w.e_point.min():.3f}, slots<floor {(w.e_point < w.E_min - 1e-12).sum()}")
        print(f"  robust: min E in window {w.e_robust.min():.3f}, slots<floor {(w.e_robust < w.E_min - 1e-12).sum()}")
        print(f"  confidence in/out: {w.confidence.mean():.3f} / {t[~t.in_stress].confidence.mean():.3f}")
        print(f"  boost      in/out: {w.reserve_boost.mean():.3f} / {t[~t.in_stress].reserve_boost.mean():.3f}")

section("E. Heterogeneous noise (results/timevarying.csv)")
show("results/timevarying.csv")

section("E2. Ablation, uniform noise (results/ablation.csv)")
show("results/ablation.csv")

section("F. Certificate (results/certificate.csv)")
show("results/certificate.csv")

section("F2. Compliance")
for p in ("results/compliance_money.csv", "results/compliance_timevarying.csv",
          "results/compliance_ablation.csv"):
    print(f"-- {p}")
    show(p)

section("G. Solve time (results/solvetime.csv)")
show("results/solvetime.csv")
