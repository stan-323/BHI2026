from bhi2026.anchors import load_anchors
from bhi2026.observation_gp import PhysicsConstrainedGP


def test_infer_stress_consistent_for_barrier_anchor():
    anchors = load_anchors("data/anchors_raw.csv", 13.56)
    gp = PhysicsConstrainedGP().fit(anchors)
    a = [x for x in anchors if x.depth_mm == 30 and x.stress == 1][0]
    post = gp.infer_stress(obs_db=a.measured_db, obs_noise_db=a.noise_db, depth_mm=30, freq_MHz=13.56)
    assert post["P_barrier"] > 0.5
    assert 0.0 <= post["P_barrier"] <= 1.0
    assert abs(post["P_barrier"] + post["P_rest"] - 1.0) < 1e-9
