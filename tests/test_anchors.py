import numpy as np

from bhi2026.anchors import load_anchors, Anchor


def test_load_anchors_parses_conditions():
    rows = load_anchors("data/anchors_raw.csv", freq_MHz=13.56)
    by = {r.condition: r for r in rows}
    assert any(c.startswith("implant30") for c in by)
    # depth 编码: surface=0, implant10=10, implant30=30 mm
    a30 = [r for r in rows if r.condition.startswith("implant30")][0]
    assert a30.depth_mm == 30
    a_surf = [r for r in rows if r.condition.startswith("surface")][0]
    assert a_surf.depth_mm == 0
    # stress flag: barrier/stress=1 else 0
    bar = [r for r in rows if "barrier" in r.condition][0]
    assert bar.stress == 1
    # 异方差噪声 = errorbar(dB) 严格为正
    assert all(r.noise_db > 0 for r in rows)
    # 特征向量有限
    assert all(np.all(np.isfinite(r.features)) for r in rows)


def test_features_dim_consistent():
    rows = load_anchors("data/anchors_raw.csv", 13.56)
    dims = {len(r.features) for r in rows}
    assert len(dims) == 1   # 所有锚点同维特征
