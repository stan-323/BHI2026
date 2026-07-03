import os

from bhi2026.plots import make_all_figures


def test_figures_written(tmp_path):
    paths = make_all_figures(outdir=str(tmp_path), seeds=2, T=150)
    assert len(paths) >= 5 * 2   # 5 figures (money/kappa/calib/ablation/timevarying) x {png, pdf}
    for pth in paths:
        assert os.path.exists(pth) and os.path.getsize(pth) > 1000
