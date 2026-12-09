"""T1's population as the rehearsal draws it (audit B3c): the list's table, the population model's ``t1_list`` and
``large_amplitudes``, ``rehearsal-survey --t1`` (T1's cut on the measured values) and ``population-fit`` reading each
star's covariance from the truth."""
import json

import numpy as np
import pytest

from gaia_asteroseismology.population_inference import t1_list_table as table
from gaia_asteroseismology.population_inference.population_model import default_population


def test_the_table_covers_t1s_box_with_a_margin():
    """The simulated list covers the box before the band (``T1_BOX``; the band reaches ℓ 2.0, below the table's 2.2:
    the table is regenerated from DR4's list before the rehearsal's survey takes the band, 2026-12-02)."""
    from gaia_asteroseismology.stars.selection import T1_BOX
    edges = np.asarray(table.LOG_L_EDGES)
    assert edges[0] < T1_BOX.log_l[0] - 0.2 and edges[-1] > T1_BOX.log_l[1] + 0.2           # stars scatter in across the box
    assert len(table.DENSITY) == len(table.VARIABLE) == len(table.PAIRS) == edges.size - 1
    assert abs(sum(table.DENSITY) - 1) < 1e-3 and np.all(np.asarray(table.PAIRS)[..., 1] > 0)
    assert 0 < table.LPV_SHARE < 1 and table.LPV_LOG_RMS_SD > 0


def test_t1s_population_follows_the_list():
    pop = default_population(template=True, metallicity=True, t1_list=True, large_amplitudes=True)
    s = pop.sample(40000, np.random.default_rng(1))
    edges, density = np.asarray(table.LOG_L_EDGES), np.asarray(table.DENSITY)
    got = np.histogram(s["l"], edges)[0] / s["l"].size
    np.testing.assert_allclose(got, density / density.sum(), atol=0.006)          # the list's luminosity function
    assert set(np.round(s["G"], 3)) <= {g for b in table.PAIRS for g, _ in b}      # a list star's G at its luminosity
    sl = np.sqrt(s["R_obs"][:, 0, 0])
    np.testing.assert_allclose(sl, np.sqrt((0.8686 / s["parallax_snr"]) ** 2 + 0.03**2))
    r = (s["L_obs"] - s["l"])[~s["outlier"]] / sl[~s["outlier"]]
    assert abs(np.std(r) - 1) < 0.03                                               # ℓ̂ drawn with each star's σ
    b = np.clip(np.searchsorted(edges, s["l"], side="right") - 1, 0, edges.size - 2)
    want = np.asarray(table.VARIABLE)[b] * table.LPV_SHARE
    assert abs(s["large_amplitude"].mean() - want.mean()) < 0.01                   # T1's share of large amplitudes
    big = s["large_amplitude"]
    assert np.median(np.log10(s["amplitude"][big])) > np.median(np.log10(s["amplitude"][~big])) + 1


def test_without_the_options_the_population_is_unchanged():
    a = default_population(template=True).sample(50, np.random.default_rng(2))
    assert "R_obs" not in a and "G" not in a and np.all((a["l"] >= 2.5) & (a["l"] <= 4.3))


@pytest.fixture(scope="module")
def t1_survey(tmp_path_factory):
    from gaia_asteroseismology.tasks.runner import execute
    root = tmp_path_factory.mktemp("t1survey")
    execute("rehearsal-survey", run="r", stage="survey", index=0, count=1, output_root=root / "run",
            options={"n_stars": 200, "t1": True, "n_positions": 200, "seed": 5})
    return root / "run" / "survey"


def test_the_t1_survey_keeps_only_stars_that_pass_t1s_cut(t1_survey):
    from gaia_asteroseismology.observations.hdf5_files import read_lightcurves
    from gaia_asteroseismology.population_inference.scaling_relations import LOG_TEFF_SUN
    from gaia_asteroseismology.stars.selection import T1_BOX
    info = json.loads((t1_survey / "survey.json").read_text())
    with np.load(t1_survey / "truth.npz") as f:
        t = {k: f[k] for k in f.files}
    n = len(t["source_id"])
    assert info["t1"] and info["kept"] == n and n + sum(info["cut"].values()) == 200
    assert info["cut"]["luminosity"] > 0                                           # the box cuts on measured ℓ̂
    assert np.all((t["L_obs"] >= T1_BOX.log_l[0]) & (t["L_obs"] <= T1_BOX.log_l[1]))
    teff = 10 ** (t["T_obs"] + LOG_TEFF_SUN)
    assert np.all(T1_BOX.inside(t["L_obs"], teff) & (t["G"] >= 8) & (t["G"] <= 13))
    assert np.all(t["scale"] <= T1_BOX.max_scale) and np.all(t["n_g"] >= T1_BOX.min_rows)
    assert t["R_obs"].shape == (n, 3, 3) and np.all(np.linalg.eigvalsh(t["R_obs"]) > 0)
    lcf = read_lightcurves(t1_survey / "lightcurves.h5")
    assert sorted(s.source_id for s in lcf.sources) == sorted(t["source_id"].tolist())


def test_the_population_fit_takes_each_stars_covariance_from_the_truth(t1_survey, monkeypatch, tmp_path):
    """``population-fit --truth`` on T1's survey: the truth's ``R_obs`` and, with ``--domain t1``, the box reach the fit."""
    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.star_inference import star_stage as ss
    from gaia_asteroseismology.tasks.runner import execute
    with np.load(t1_survey / "truth.npz") as f:
        t = {k: f[k] for k in f.files}
    n = len(t["source_id"])
    stage = {"stars": {"source_id": t["source_id"], "status": np.array([b"ok"] * n, dtype="S8"),
                       "numax_50": t["logy"][:, 0], "numax_16": t["logy"][:, 0] - 0.01,
                       "numax_84": t["logy"][:, 0] + 0.01}, "attrs": {"u_edges": np.array([0.0, 1.0])}}
    monkeypatch.setattr(ss, "read", lambda path: stage)
    monkeypatch.setattr(ef, "pieces_from_cells", lambda cells, u: np.array([[0.0, 1.0, 0.0, 1.0, 0.0]]))
    monkeypatch.setattr(ss, "star_cells", lambda st, i: None)
    seen = []
    monkeypatch.setattr(ef, "fit", lambda data, **kw: seen.append(data) or
                        {"theta": dict.fromkeys(ef.NAMES, 0.0), "error": dict.fromkeys(ef.NAMES, 1.0),
                         "covariance": np.eye(len(ef.NAMES))})
    (tmp_path / "stars.h5").write_text("")
    execute("population-fit", run="r", stage="fit", index=0, count=1, output_root=tmp_path / "run",
            options={"stars": str(tmp_path / "stars.h5"), "truth": str(t1_survey / "truth.npz"), "domain": "t1-box"})
    assert len(seen) == 2                                                          # the cells' fit and the truth's
    for data in seen:
        np.testing.assert_allclose(data.R_obs, t["R_obs"])
        np.testing.assert_allclose(data.box[0, :2], [2.5, 3.7])


def test_without_the_selection_term_the_fit_keeps_the_same_stars(t1_survey, monkeypatch, tmp_path):
    """``--no-selection-term`` (the law's fit-nosel arm): the stars inside the domain's cut as with the term, the box
    left out; without it the arm would also change the sample (audit, 2026-12-04)."""
    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.star_inference import star_stage as ss
    from gaia_asteroseismology.tasks.runner import execute
    with np.load(t1_survey / "truth.npz") as f:
        t = {k: f[k] for k in f.files}
    n = len(t["source_id"])
    stage = {"stars": {"source_id": t["source_id"], "status": np.array([b"ok"] * n, dtype="S8")},
             "attrs": {"u_edges": np.array([0.0, 1.0])}}
    monkeypatch.setattr(ss, "read", lambda path: stage)
    monkeypatch.setattr(ef, "pieces_from_cells", lambda cells, u: np.array([[0.0, 1.0, 0.0, 1.0, 0.0]]))
    monkeypatch.setattr(ss, "star_cells", lambda st, i: None)
    seen = []
    monkeypatch.setattr(ef, "fit", lambda data, **kw: seen.append(data) or
                        {"theta": dict.fromkeys(ef.NAMES, 0.0), "error": dict.fromkeys(ef.NAMES, 1.0),
                         "covariance": np.eye(len(ef.NAMES))})
    (tmp_path / "stars.h5").write_text("")
    for k, extra in enumerate(({}, {"no_selection_term": True})):
        execute("population-fit", run="r", stage=f"fit{k}", index=0, count=1, output_root=tmp_path / "run",
                options={"stars": str(tmp_path / "stars.h5"), "truth": str(t1_survey / "truth.npz"), "domain": "t1-box",
                         "no_truth_fit": True, **extra})
    with_term, without = seen
    assert with_term.box is not None and without.box is None
    np.testing.assert_allclose(without.R_obs, with_term.R_obs)                   # the same stars, in the same order


def test_the_held_out_check_refuses_an_empty_sky_on_real_data(monkeypatch, tmp_path):
    """On real data, ``population-predictive --hold-out-sky`` with no star of the stage file in that sky raises (the
    pilots skip it before measuring anything): an empty score is no check (audit, 2026-12-04)."""
    from gaia_asteroseismology.star_inference import star_stage as ss
    from gaia_asteroseismology.tasks import rehearsal
    from gaia_asteroseismology.tasks.runner import execute
    sid = np.arange(1, 6, dtype=np.int64)
    monkeypatch.setattr(ss, "read", lambda path: {"stars": {"source_id": sid, "status": np.array([b"ok"] * 5, "S8")},
                                                  "attrs": {}})
    monkeypatch.setattr(rehearsal, "held_out_by_sky", lambda s, region: np.zeros(len(s), bool))
    np.savez(tmp_path / "fit.npz", source_id=sid[:3])
    np.savez(tmp_path / "th.npz", source_id=sid, status=np.zeros(5, int))
    (tmp_path / "stars.h5").write_text("")
    options = {"stars": str(tmp_path / "stars.h5"), "fit": str(tmp_path / "fit.npz"),
               "measurements": str(tmp_path / "th.npz"), "hold_out_sky": "test"}
    with pytest.raises(ValueError, match="held-out sky"):
        execute("population-predictive", run="r", stage="pred", index=0, count=1, output_root=tmp_path / "run",
                options=options)
