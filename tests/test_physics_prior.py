from bhi2026.anchors import load_anchors
from bhi2026.physics_prior import HFSSPrior, check_physical_ordering


def test_prior_mean_returns_hfss_at_anchor():
    anchors = load_anchors("data/anchors_raw.csv", 13.56)
    prior = HFSSPrior(anchors)
    a = anchors[0]
    assert abs(prior.prior_mean(a.features) - a.hfss_db) < 1e-6


def test_barrier_attenuates_more_than_rest():
    anchors = load_anchors("data/anchors_raw.csv", 13.56)
    assert check_physical_ordering(anchors) is True
