"""Paper experiment runner (lexicographic-LP pipeline).

Every number reported in the paper comes from CSVs produced by this script.
Shardable so the sweeps can run in parallel; merge shards with `merge`.

Usage examples (from the bhi2026/ project root):
  python scripts/run_paper_experiments.py money --noises 4.0 --out results/shards/money_4.csv \
      --compliance results/shards/compliance_money.csv --solvetime results/shards/solvetime.csv \
      --reliability results/shards/reliability_4.csv
  python scripts/run_paper_experiments.py kappa --kappas 0.0 0.1 --out results/shards/kappa_a.csv
  python scripts/run_paper_experiments.py timevarying
  python scripts/run_paper_experiments.py ablation
  python scripts/run_paper_experiments.py certificate
  python scripts/run_paper_experiments.py trajectory
  python scripts/run_paper_experiments.py gpval
  python scripts/run_paper_experiments.py merge
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(var, "1")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

ANCHOR = "data/anchors_raw.csv"
SEEDS = 30


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["money", "kappa", "timevarying", "ablation",
                                   "certificate", "trajectory", "gpval", "merge"])
    p.add_argument("--noises", type=float, nargs="+", default=None)
    p.add_argument("--kappas", type=float, nargs="+", default=None)
    p.add_argument("--seeds", type=int, default=SEEDS)
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--compliance", type=str, default=None)
    p.add_argument("--solvetime", type=str, default=None)
    p.add_argument("--reliability", type=str, default=None)
    p.add_argument("--timevarying", action="store_true")
    args = p.parse_args()

    if args.cmd == "money":
        from bhi2026.experiments import money_experiment
        money_experiment(ANCHOR, seeds=args.seeds,
                         noises=tuple(args.noises or (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)),
                         out=args.out or "results/money.csv",
                         compliance_out=args.compliance,
                         solvetime_out=args.solvetime,
                         reliability_out=args.reliability)
    elif args.cmd == "kappa":
        from bhi2026.experiments import kappa_sweep
        kappa_sweep(ANCHOR, seeds=args.seeds,
                    kappas=tuple(args.kappas or (0.0, 0.1, 0.2, 0.4, 0.6, 0.8)),
                    out=args.out or "results/kappa.csv")
    elif args.cmd == "timevarying":
        from bhi2026.experiments import timevarying_experiment
        timevarying_experiment(ANCHOR, seeds=args.seeds,
                               out=args.out or "results/timevarying.csv",
                               compliance_out=args.compliance or "results/compliance_timevarying.csv")
    elif args.cmd == "ablation":
        from bhi2026.experiments import ablation
        ablation(ANCHOR, seeds=args.seeds, out=args.out or "results/ablation.csv",
                 compliance_out=args.compliance or "results/compliance_ablation.csv")
    elif args.cmd == "certificate":
        from bhi2026.experiments import certificate_experiment
        certificate_experiment(ANCHOR, seeds=args.seeds,
                               out=args.out or "results/certificate.csv")
    elif args.cmd == "trajectory":
        from bhi2026.experiments import trajectory_export
        trajectory_export(ANCHOR, out=args.out or "results/trajectory.csv",
                          timevarying=args.timevarying)
    elif args.cmd == "gpval":
        from bhi2026.validate_gp import validation_report, cross_band_report
        validation_report(ANCHOR,
                          out_samples="results/gp_validation_loo.csv",
                          out_summary="results/gp_validation_summary.csv")
        cross_band_report(ANCHOR, out="results/gp_crossband.csv")
    elif args.cmd == "merge":
        import pandas as pd
        shards = sorted(glob.glob("results/shards/money_*.csv"))
        if shards:
            df = pd.concat([pd.read_csv(s) for s in shards], ignore_index=True)
            df = df.sort_values(["obs_noise_db", "arm"]).reset_index(drop=True)
            df.to_csv("results/money.csv", index=False)
            print("money.csv <-", len(shards), "shards")
        shards = sorted(glob.glob("results/shards/kappa_*.csv"))
        if shards:
            df = pd.concat([pd.read_csv(s) for s in shards], ignore_index=True)
            df = df.sort_values("kappa").reset_index(drop=True)
            df.to_csv("results/kappa.csv", index=False)
            print("kappa.csv <-", len(shards), "shards")
        shards = sorted(glob.glob("results/shards/reliability_*.csv"))
        if shards:
            df = pd.concat([pd.read_csv(s) for s in shards], ignore_index=True)
            df = df[df.sigma_o >= 0]  # drop per-shard pooled rows
            pooled = (df.assign(w=df.n * df.misclass_rate)
                        .groupby(["conf_lo", "conf_hi"], as_index=False)
                        .agg(n=("n", "sum"), w=("w", "sum")))
            pooled["misclass_rate"] = pooled.w / pooled.n
            pooled = pooled.drop(columns="w").assign(sigma_o=-1.0)
            out = pd.concat([df.drop(columns=[], errors="ignore"), pooled], ignore_index=True)
            out.to_csv("results/reliability.csv", index=False)
            print("reliability.csv <-", len(shards), "shards")
        for name in ("compliance_money", "solvetime"):
            src = f"results/shards/{name}.csv"
            if os.path.exists(src):
                pd.read_csv(src).to_csv(f"results/{name}.csv", index=False)
                print(f"{name}.csv <- shard")
    print("done:", args.cmd)


if __name__ == "__main__":
    main()
