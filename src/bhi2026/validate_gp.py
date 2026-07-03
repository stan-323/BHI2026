from __future__ import annotations

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

from bhi2026.anchors import load_anchors
from bhi2026.observation_gp import PhysicsConstrainedGP


def loo_report(path, freq):
    anchors = load_anchors(path, freq)
    err_gp, err_plain, hits = [], [], 0
    for i in range(len(anchors)):
        train = anchors[:i] + anchors[i + 1:]
        test = anchors[i]
        gp = PhysicsConstrainedGP().fit(train)
        m, s = gp.predict(test.features)
        err_gp.append(m - test.measured_db)
        if abs(m - test.measured_db) <= s + test.noise_db:
            hits += 1
        X = np.array([a.features for a in train])
        y = np.array([a.measured_db for a in train])
        k = ConstantKernel(1.0) * RBF(0.5) + WhiteKernel(1e-2)
        pg = GaussianProcessRegressor(kernel=k, alpha=1e-6, random_state=0).fit(X, y)
        err_plain.append(float(pg.predict(test.features.reshape(1, -1))[0]) - test.measured_db)
    rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
    return {"rmse_gp": rmse(err_gp), "rmse_plain": rmse(err_plain),
            "coverage_1sigma": hits / len(anchors)}


def _fit_plain_hetero(train):
    """Plain GP baseline on the *same* heteroscedastic noise model as the
    physics-constrained GP; only the HFSS prior mean is removed, so the
    comparison isolates the value of the EQS prior."""
    X = np.array([a.features for a in train])
    y = np.array([a.measured_db for a in train])
    alpha = np.array([a.noise_db ** 2 for a in train]) + 0.05 ** 2
    k = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(0.5, (1e-2, 1e1)) + WhiteKernel(1e-3, (1e-6, 1e0))
    return GaussianProcessRegressor(kernel=k, alpha=alpha, normalize_y=True,
                                    n_restarts_optimizer=5, random_state=0).fit(X, y)


def validation_report(path, freqs=(13.56, 40.0), out_samples=None, out_summary=None):
    """Leave-one-out comparison of observation models per frequency band.

    Two protocols, reported side by side:
      * deployment-faithful: the held-out anchor's *measurement* is withheld but
        its HFSS solution stays available (HFSS is a solver output, available for
        every candidate state in the proxy library, not a scarce measurement).
        Models: hfss_only, plain_gp (no prior, must learn the response from the
        remaining measurements), eqs_prior_gp (HFSS prior at the test state +
        residual GP fit on the remaining anchors).
      * unseen-condition (harsher generalization check): the HFSS value of the
        held-out condition is also withheld and the prior is interpolated from
        the remaining states -> eqs_prior_gp_unseen.
    Writes per-sample rows and an RMSE/MAE/coverage summary."""
    import pandas as pd

    sample_rows, summary_rows = [], []
    for freq in freqs:
        anchors = load_anchors(path, freq)
        for i, test in enumerate(anchors):
            train = anchors[:i] + anchors[i + 1:]
            gp = PhysicsConstrainedGP().fit(train)
            # unseen-condition: prior interpolated from remaining states
            m_unseen, s_unseen = gp.predict(test.features)
            # deployment-faithful: exact HFSS prior at the test state + LOO residual
            rm, rs = gp.gp.predict(test.features.reshape(1, -1), return_std=True)
            m_dep = float(test.hfss_db) + float(rm[0])
            s_dep = float(np.sqrt(rs[0] ** 2 + gp.noise_floor))
            pg = _fit_plain_hetero(train)
            m_pl, s_pl = pg.predict(test.features.reshape(1, -1), return_std=True)
            sample_rows.append({
                "sample_id": f"{freq:g}MHz_{test.condition.replace(' ', '_')}",
                "freq_MHz": float(freq), "state_label": test.condition,
                "true_db": float(test.measured_db), "errorbar_db": float(test.noise_db),
                "hfss_pred_db": float(test.hfss_db),
                "plain_gp_pred_db": float(m_pl[0]), "plain_gp_std_db": float(s_pl[0]),
                "eqs_prior_gp_pred_db": float(m_dep), "eqs_prior_gp_std_db": float(s_dep),
                "eqs_prior_gp_unseen_pred_db": float(m_unseen),
                "eqs_prior_gp_unseen_std_db": float(s_unseen),
            })
        sub = [r for r in sample_rows if abs(r["freq_MHz"] - freq) < 1e-9]
        y = np.array([r["true_db"] for r in sub])
        for model, key, skey in (
                ("hfss_only", "hfss_pred_db", None),
                ("plain_gp", "plain_gp_pred_db", "plain_gp_std_db"),
                ("eqs_prior_gp", "eqs_prior_gp_pred_db", "eqs_prior_gp_std_db"),
                ("eqs_prior_gp_unseen", "eqs_prior_gp_unseen_pred_db", "eqs_prior_gp_unseen_std_db")):
            e = np.array([r[key] for r in sub]) - y
            row = {"freq_MHz": float(freq), "model": model,
                   "rmse_db": float(np.sqrt(np.mean(e ** 2))),
                   "mae_db": float(np.mean(np.abs(e))), "n": len(sub)}
            if skey is not None:
                hits = sum(1 for r in sub
                           if abs(r[key] - r["true_db"]) <= r[skey] + r["errorbar_db"])
                row["coverage_1sigma"] = hits / len(sub)
            summary_rows.append(row)
    samples = pd.DataFrame(sample_rows)
    summary = pd.DataFrame(summary_rows)
    import os
    for df, out in ((samples, out_samples), (summary, out_summary)):
        if out is not None:
            os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
            df.to_csv(out, index=False)
    return samples, summary


def cross_band_report(path, out=None):
    """Held-out-frequency (OOD) transfer: fit on one band's anchors, predict the
    other band. The EQS-prior GP keeps the target band's HFSS solution as its
    prior mean (deployment protocol) and transfers only the learned residual;
    the plain GP must extrapolate the whole response across frequency."""
    import pandas as pd

    rows = []
    for train_f, test_f in ((13.56, 40.0), (40.0, 13.56)):
        train = load_anchors(path, train_f)
        test = load_anchors(path, test_f)
        gp = PhysicsConstrainedGP().fit(train)
        pg = _fit_plain_hetero(train)
        y = np.array([a.measured_db for a in test])
        m_eqs = np.array([float(a.hfss_db)
                          + float(gp.gp.predict(a.features.reshape(1, -1))[0]) for a in test])
        m_pl = np.array([float(pg.predict(a.features.reshape(1, -1))[0]) for a in test])
        rmse = lambda m: float(np.sqrt(np.mean((m - y) ** 2)))
        rows.append({"train_MHz": train_f, "test_MHz": test_f, "n": len(test),
                     "rmse_eqs_prior_db": rmse(m_eqs), "rmse_plain_db": rmse(m_pl),
                     "mae_eqs_prior_db": float(np.mean(np.abs(m_eqs - y))),
                     "mae_plain_db": float(np.mean(np.abs(m_pl - y)))})
    df = pd.DataFrame(rows)
    if out is not None:
        import os
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        df.to_csv(out, index=False)
    return df
