from __future__ import annotations

import numpy as np


class HFSSPrior:
    """GP prior mean = HFSS solution (a numerical EQS-PDE solution)."""

    def __init__(self, anchors):
        self._X = np.array([a.features for a in anchors])
        self._y = np.array([a.hfss_db for a in anchors])

    def prior_mean(self, x) -> float:
        x = np.asarray(x, float)
        d = np.linalg.norm(self._X - x, axis=1)
        j = int(np.argmin(d))
        if d[j] < 1e-9:
            return float(self._y[j])
        idx = np.argsort(d)[:3]
        w = 1.0 / (d[idx] + 1e-9)
        return float(np.sum(w * self._y[idx]) / np.sum(w))

    def prior_mean_batch(self, X) -> np.ndarray:
        return np.array([self.prior_mean(x) for x in np.asarray(X, float)])


def check_physical_ordering(anchors) -> bool:
    by = {}
    for a in anchors:
        key = (a.depth_mm, a.stress)
        by.setdefault(key, []).append(a.hfss_db)
    ok = True
    for depth in (10, 30):
        if (depth, 1) in by and (depth, 0) in by:
            # barrier/stress 耦合应 <= rest（更负/更弱），用均值比较
            ok &= (np.mean(by[(depth, 1)]) <= np.mean(by[(depth, 0)]) + 1e-9)
    return bool(ok)
