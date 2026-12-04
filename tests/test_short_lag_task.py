"""The giants' own white noise from their short-lag pairs (``tasks.short_lag``, study 124): a planted white noise under a
signal that wanders over hours is recovered at zero lag between the linear and quadratic extrapolations, while the
pairs at either lag alone read it high; the tasks run on the simulated campaign's clean files."""
import json

import numpy as np
import pytest
from test_dr4_campaign import project, run_campaign  # noqa: F401  (the fixture and the campaign's driver)

from gaia_asteroseismology.tasks import short_lag as sl


def _star(rng, j, walk, sigma=5e-4, n=400):
    """Epochs in pairs at both lags (FoV 1 then FoV 2, 106.5 min; the next FoV 1 253.5 min later), with white noise
    σ and j and a random walk of ``walk`` rms per √day."""
    t, fov = [], []
    for k in range(n // 3):
        t0 = 10.0 * k
        t += [t0, t0 + sl.LAGS["short"], t0 + sl.LAGS["short"] + sl.LAGS["next"]]
        fov += [1, 2, 1]
    t, fov = np.array(t), np.array(fov)
    signal = np.zeros(t.size)
    for k in range(0, t.size, 3):                   # a walk within each visit (visits 10 days apart: independent)
        steps = np.diff(t[k:k + 3], prepend=t[k])
        signal[k:k + 3] = np.cumsum(rng.normal(0, walk * np.sqrt(np.maximum(steps, 1e-9))))
    y = signal + rng.normal(0, np.hypot(sigma, j), t.size)
    return t, y, np.full(t.size, sigma), fov


def test_zero_lag_recovers_the_white_noise_under_a_wandering_signal():
    rng = np.random.default_rng(1)
    j, walk = 8e-4, 3e-3
    stars = {"G": np.full(200, 11.0), "bp_rp": np.full(200, 2.0), "sigma": np.full(200, 5e-4),
             "j_applied": np.full(200, 7e-4), "short": [], "next": []}
    for _ in range(200):
        p = sl.star_pairs(*_star(rng, j, walk))
        stars["short"].append(p["short"])
        stars["next"].append(p["next"])
    table = sl.fit_bins(stars, g_edges=(10.0, 12.0), colour_edges=(1.0, 3.0))
    assert table["stars"][0] == 200
    assert table["j_short"][0] > j * 1.05 and table["j_next"][0] > table["j_short"][0]      # the walk adds with lag
    assert table["j0_linear"][0] <= j * 1.08 and table["j0_quadratic"][0] >= j * 0.92          # brackets the truth
    assert abs(table["j0_linear"][0] - j) / j < 0.1


def test_zero_lag_is_exact_for_a_linear_variance():
    l1, l2 = sl.LAGS["short"], sl.LAGS["next"]
    j0, slope = 1e-3, 4e-6
    lin, _ = sl.zero_lag(np.sqrt(j0**2 + slope * l1), np.sqrt(j0**2 + slope * l2))
    assert abs(lin - j0) < 1e-12


@pytest.mark.slow
def test_the_tasks_run_on_the_campaign_s_clean_files(project, tmp_path, monkeypatch):  # noqa: F811
    """Through the simulated campaign's clean-list and instrument: every giant inside the band (a thermometer file
    putting them all there) gives its pairs; the summary fits the bins that hold stars."""
    from gaia_asteroseismology.tasks.runner import execute
    out, _, _ = run_campaign(project, monkeypatch, through="instrument")
    sid = np.sort(project["giants"]["source_id"])
    np.savez(tmp_path / "thermometer.npz", source_id=sid, status=np.zeros(sid.size, int),
             ell=np.full(sid.size, 2.8), tau=np.full(sid.size, np.log10(4000.0)))
    opts = {"clean": str(out / "clean-list"), "batches": 1, "thermometer": str(tmp_path / "thermometer.npz"),
            "instrument": str(out / "instrument" / "instrument.npz"), "min_pairs": 1}
    r = execute("short-lag", run="s", stage="short-lag", index=0, count=1, output_root=tmp_path / "run", options=opts)
    r = r["result"]
    assert r["kept"] >= 1, r
    z = dict(np.load(tmp_path / "run" / "short-lag" / "short_lag_0000.npz"))
    assert z["short_count"].sum() == z["short_d"].size and np.all(np.isfinite(z["short_d"]))
    execute("short-lag-summary", run="s", stage="summary", index=0, count=1, output_root=tmp_path / "run",
            options={"from_stage": "short-lag", "from_count": 1})
    s = json.loads((tmp_path / "run" / "summary" / "summary.json").read_text())
    assert s["stars"] == r["kept"]
