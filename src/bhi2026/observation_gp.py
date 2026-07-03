from __future__ import annotations

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

from bhi2026.physics_prior import HFSSPrior


class PhysicsConstrainedGP:
    def __init__(self, noise_floor_db: float = 0.05):
        self.noise_floor = noise_floor_db ** 2
        self.prior = None
        self.gp = None

    def fit(self, anchors):
        self.prior = HFSSPrior(anchors)
        X = np.array([a.features for a in anchors])
        r = np.array([a.measured_db - self.prior.prior_mean(a.features) for a in anchors])
        alpha = np.array([a.noise_db ** 2 for a in anchors]) + self.noise_floor
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(0.5, (1e-2, 1e1)) \
            + WhiteKernel(1e-3, (1e-6, 1e0))
        self.gp = GaussianProcessRegressor(
            kernel=kernel, alpha=alpha, normalize_y=False, n_restarts_optimizer=5, random_state=0
        ).fit(X, r)
        return self

    def predict(self, x):
        x = np.asarray(x, float).reshape(1, -1)
        rm, rs = self.gp.predict(x, return_std=True)
        mean = self.prior.prior_mean(x.ravel()) + float(rm[0])
        std = float(np.sqrt(rs[0] ** 2 + self.noise_floor))
        return mean, std

    def infer_stress(self, obs_db, obs_noise_db, depth_mm, freq_MHz, prior_barrier=0.5):
        return stress_posterior(self.predict, obs_db, obs_noise_db, depth_mm, freq_MHz, prior_barrier)


def _state_features(depth_mm, stress, freq_MHz):
    return np.array([depth_mm / 30.0, float(stress), 0, 0, 0, freq_MHz / 40.0])


def stress_posterior(predict, obs_db, obs_noise_db, depth_mm, freq_MHz, prior_barrier=0.5):
    """Bayesian rest/stress posterior from a hub-side observation.
    predict: callable x->(mean_db, std_db). Returns posterior + the two predictive (m,s).
    """
    pred = {s: predict(_state_features(depth_mm, s, freq_MHz)) for s in (0, 1)}

    def like(s):
        m, sd = pred[s]
        var = sd ** 2 + obs_noise_db ** 2
        return float(np.exp(-0.5 * (obs_db - m) ** 2 / var) / np.sqrt(2 * np.pi * var))

    l0 = like(0) * (1.0 - prior_barrier)
    l1 = like(1) * prior_barrier
    p1 = l1 / (l0 + l1 + 1e-300)
    return {"P_barrier": float(p1), "P_rest": float(1.0 - p1),
            "confidence": float(abs(2.0 * p1 - 1.0)),
            "pred_rest": pred[0], "pred_stress": pred[1]}
