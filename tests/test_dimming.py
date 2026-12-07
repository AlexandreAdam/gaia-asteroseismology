"""One-sided dimming (``observations.dimming``, tasks ``dip-flags``): a planted eclipse is flagged clear, symmetric
variability and large-amplitude sinusoids are not; the running median follows a slow trend; the tasks run on the
simulated campaign's clean files."""
import json

import numpy as np
import pytest
from test_dr4_campaign import project, run_campaign  # noqa: F401  (the fixture and the campaign's driver)

from gaia_asteroseismology.observations import dimming


def _times(rng, visits=40):
    """Gaia-like: a visit every ~45 days, each a few transits over two days."""
    return np.sort(np.concatenate([v * 45.0 + rng.uniform(0, 2, rng.integers(3, 6)) for v in range(visits)]))


def test_an_eclipse_is_flagged_clear():
    rng = np.random.default_rng(0)
    t = _times(rng)
    y = rng.normal(0, 1e-3, t.size)
    period, width = 37.3, 3.0                     # days: ~8 % of the epochs fall in eclipse
    y[(t % period) < width] -= 0.02
    r = dimming.one_sided(t, y)
    assert r["flag"] == dimming.FLAGS["clear"] and r["n_low"] >= 5 and r["deepest"] < -0.015 and r["mirror"] == 0


def test_symmetric_variability_is_not_flagged():
    rng = np.random.default_rng(1)
    flags = []
    for _ in range(300):
        t = _times(rng)
        y = 0.05 * np.sin(2 * np.pi * t / 400.0) + rng.standard_t(3, t.size) * 1e-3   # an LSP and heavy tails
        flags.append(dimming.one_sided(t, y)["flag"])
    flags = np.array(flags)
    assert np.mean(flags == dimming.FLAGS["clear"]) < 0.01 and np.mean(flags == dimming.FLAGS["candidate"]) < 0.05


def test_the_running_median_follows_a_slow_trend():
    t = np.linspace(0, 1000, 400)
    y = 1e-5 * t
    r = dimming.residuals(t, y)
    assert np.nanmax(np.abs(r)) < 0.0015 and np.isnan(dimming.residuals(np.array([0.0, 100.0]), np.zeros(2))).all()


@pytest.mark.slow
def test_the_tasks_run_on_the_campaign_s_clean_files(project, tmp_path, monkeypatch):  # noqa: F811
    from gaia_asteroseismology.tasks.runner import execute
    out, _, _ = run_campaign(project, monkeypatch, through="clean-list")
    sid = np.sort(project["giants"]["source_id"])
    np.savez(tmp_path / "thermometer.npz", source_id=sid, status=np.zeros(sid.size, int),
             ell=np.full(sid.size, 2.8), tau=np.full(sid.size, np.log10(4000.0)))
    opts = {"clean": str(out / "clean-list"), "batches": 1, "thermometer": str(tmp_path / "thermometer.npz")}
    r = execute("dip-flags", run="d", stage="dip-flags", index=0, count=1, output_root=tmp_path / "run", options=opts)
    assert r["result"]["kept"] >= 1
    z = dict(np.load(tmp_path / "run" / "dip-flags" / "dips_0000.npz"))
    assert set(z) >= {"source_id", "n_low", "n_high", "ratio", "p", "flag", "mirror"}
    execute("dip-flags-summary", run="d", stage="summary", index=0, count=1, output_root=tmp_path / "run",
            options={"from_stage": "dip-flags", "from_count": 1})
    s = json.loads((tmp_path / "run" / "summary" / "summary.json").read_text())
    assert s["stars"] == r["result"]["kept"]
