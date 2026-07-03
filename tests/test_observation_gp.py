import numpy as np

from bhi2026.anchors import load_anchors
from bhi2026.observation_gp import PhysicsConstrainedGP


def test_gp_reproduces_anchor_mean_within_noise():
    anchors = load_anchors("data/anchors_raw.csv", 13.56)
    gp = PhysicsConstrainedGP().fit(anchors)
    for a in anchors:
        m, s = gp.predict(a.features)
        assert abs(m - a.measured_db) <= 3 * a.noise_db + 0.5   # within ~3σ + 容差
        assert s > 0


def test_uncertainty_positive_everywhere():
    anchors = load_anchors("data/anchors_raw.csv", 13.56)
    gp = PhysicsConstrainedGP().fit(anchors)
    for a in anchors:
        _, s = gp.predict(a.features)
        assert s >= gp.noise_floor ** 0.5 - 1e-9
