"""The calibration term shared by all stars and linear in colour (``star_inference.shared_colour``; the tasks
``shared-colour-table``, ``shared-colour-giants``; study 133): a planted term recovered, its subtraction, the
response of another star class, and the study's run."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gaia_asteroseismology.star_inference import shared_colour as sc

ROOT = Path(__file__).resolve().parents[1]


def _quiet(n_stars=400, n_epochs=60, days=200, amp=5e-4, noise=3e-4, seed=1):
    """Quiet stars with a planted shared slope δ_f(day) and white noise; arrays (star, epoch)."""
    rng = np.random.default_rng(seed)
    colour = rng.uniform(0.5, 1.7, n_stars)
    t = np.sort(rng.uniform(0, days, (n_stars, n_epochs)), axis=1)
    fov = rng.integers(1, 3, (n_stars, n_epochs))
    delta = amp * rng.standard_normal((2, days + 1))
    day = np.floor(t).astype(int)
    shared = delta[fov - 1, day] * (colour[:, None] - 1.1)
    y = 1e-3 + shared + noise * rng.standard_normal(t.shape)
    return {"t": t, "fov": fov, "y": y, "sigma": np.full(t.shape, noise), "mask": np.ones(t.shape, bool),
            "colour": colour, "delta": delta, "shared": shared}


def _flat(q):
    r, m = sc.residuals(q["y"], q["sigma"], q["mask"])
    k, j = np.nonzero(m)
    return q["t"][k, j], q["fov"][k, j], r[k, j], q["sigma"][k, j], q["colour"][k], k


def test_a_planted_shared_slope_is_recovered_and_its_subtraction_removes_it():
    q = _quiet()
    t, f, r, s, c, _ = _flat(q)
    tab = sc.SharedColour.measure(t, f, r, s, c, t0=0.0)
    for i in (0, 1):
        ok = np.isfinite(tab.delta[i])
        assert ok.sum() > 150
        assert np.corrcoef(tab.delta[i][ok], q["delta"][i][: ok.size][ok])[0, 1] > 0.95
    s_hat = tab.correction(q["t"], q["fov"], np.repeat(q["colour"][:, None], q["t"].shape[1], 1))
    left = q["shared"] - s_hat
    assert np.std(left - left.mean()) < 0.3 * np.std(q["shared"])


def test_the_halves_agree_on_a_planted_term_and_not_without_one():
    for amp, lo, hi in ((5e-4, 0.8, 1.0), (0.0, -0.3, 0.3)):
        q = _quiet(amp=amp)
        t, f, r, s, c, k = _flat(q)
        half = np.random.default_rng(0).integers(0, 2, q["colour"].size)[k]
        chk = sc.split_halves(t, f, r, s, c, half, min_epochs=10)
        for field in sc.FIELDS:
            assert lo < chk[field]["corr"] < hi


def test_outside_the_table_or_an_unknown_field_there_is_no_correction(tmp_path):
    q = _quiet(days=20)
    t, f, r, s, c, _ = _flat(q)
    tab = sc.SharedColour.measure(t, f, r, s, c, t0=0.0)
    tab.to_npz(tmp_path / "x.npz")
    back = sc.SharedColour.from_npz(tmp_path / "x.npz")
    assert np.array_equal(back.delta, tab.delta, equal_nan=True) and back.t0 == 0.0
    out = back.correction(np.array([-5.0, 500.0, 3.5, 3.5]), np.array([1, 1, 0, 1]), np.full(4, 2.0))
    assert out[0] == out[1] == out[2] == 0.0 and out[3] != 0.0
    with pytest.raises(ValueError, match="before t0"):
        sc.SharedColour.measure(t, f, r, s, c, t0=1.0)


def test_a_class_that_follows_the_line_answers_kappa_one_and_one_that_does_not_less():
    q = _quiet(amp=8e-4)
    t, f, r, s, c, _ = _flat(q)
    tab = sc.SharedColour.measure(t, f, r, s, c, t0=0.0)
    rng = np.random.default_rng(3)
    stars = []
    for colour, gain in ((2.0, 1.0), (2.1, 1.0), (3.0, 0.5)):
        for _ in range(30):
            tt = np.sort(rng.uniform(0, 200, 80))
            ff = rng.integers(1, 3, 80)
            x = tab.correction(tt, ff, np.full(80, colour))
            stars.append((colour, tt, gain * x + 2e-3 * rng.standard_normal(80), ff))
    rows = sc.response(stars, tab, [1.8, 2.6, 4.0])
    assert rows[0]["stars"] == 60 and abs(rows[0]["kappa"] - 1) < 3 * rows[0]["kappa_error"] + 0.1
    assert abs(rows[1]["kappa"] - 0.5) < 3 * rows[1]["kappa_error"] + 0.1


def test_the_colourless_mean_is_kept_per_g_range(tmp_path):
    q = _quiet(days=20)
    t, f, r, s, c, _ = _flat(q)
    tab = sc.SharedColour.measure(t, f, r, s, c, t0=0.0)
    lo = sc.SharedColour.measure(t, f, r + 1e-3, s, c, t0=0.0)
    hi = sc.SharedColour.measure(t, f, r - 1e-3, s, c, t0=0.0)
    both = tab.with_mean_by_g([9.5, 12.0, 13.5], [lo, hi])
    both.to_npz(tmp_path / "x.npz")
    back = sc.SharedColour.from_npz(tmp_path / "x.npz")
    tt, ff = np.array([3.5, 3.5]), np.array([1, 2])
    assert np.all(back.common(tt, ff, 10.0) > back.common(tt, ff) + 5e-4)
    assert np.all(back.common(tt, ff, 13.0) < back.common(tt, ff) - 5e-4)
    assert np.allclose(back.common(tt, ff, 20.0), back.common(tt, ff, 13.0))      # the nearest beyond the edges


def test_the_table_task_writes_its_table_and_checks(tmp_path):
    from gaia_asteroseismology.tasks.shared_colour import shared_colour_table
    q = _quiet(n_stars=300)
    np.savez(tmp_path / "epochs.npz", source_id=np.arange(300), G=np.linspace(9.6, 13.4, 300), bp_rp=q["colour"],
             y=q["y"], sigma=q["sigma"], mask=q["mask"], t=q["t"] + 100.0, fov=q["fov"].astype(np.int8))
    ctx = SimpleNamespace(output_root=str(tmp_path / "run"), output_dir=tmp_path / "run" / "table", index=0)
    shared_colour_table(ctx, epochs=str(tmp_path / "epochs.npz"), min_epochs=10)
    chk = json.loads((tmp_path / "run" / "table" / "checks.json").read_text())
    assert chk["stars"] == 300 and chk["t0"] == 100.0
    assert chk["halves"]["2"]["corr"] > 0.7
    rows = chk["by_colour"]["2"]
    assert all(abs(x["response"] - x["line"]) < 0.15 for x in rows if "response" in x)   # planted as a straight line
    assert sc.SharedColour.from_npz(tmp_path / "run" / "table" / "shared_colour.npz").delta.shape[0] == 2
    with pytest.raises(ValueError, match="--epochs"):
        shared_colour_table(ctx)


def test_the_study_s_run_is_four_genx_jobs_after_the_table():
    spec = importlib.util.spec_from_file_location("s133", ROOT / "studies" / "133_shared_colour.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    run = m.run()
    names = [s.name for s in run.stages]
    assert names == ["table", "star-fit", "star-fit-colour", "giants"]
    st = {s.name: s for s in run.stages}
    assert [st[n].count for n in names] == [1, 10, 10, 1]
    for s in run.stages:
        assert s.resources["partition"] == "genx" and s.resources["cpus_per_task"] == 1
    for n in names[1:]:
        assert tuple(st[n].depends_on) == ("table",)
    assert st["star-fit"].config["shared_colour"] == m.TABLE and "arms" not in st["star-fit"].config
    assert st["star-fit-colour"].config["arms"] == "colour"
    assert "scan_law" not in st["star-fit"].config
    assert st["giants"].config["lightcurves"].count("clean_") == m.GIANT_BATCHES
