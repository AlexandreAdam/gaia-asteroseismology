"""The rehearsal v1 (study 66 v1, PLAN T1.21): light curves richer than the model, the held-out predictive check, the
LSP-capture flag, and the whole chain on a few stars, from simulated DR4 batches to the law's held-out predictions."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from test_npe_stage import Head

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SPECTRA, DONORS = DATA / "template_injection" / "mocks.npz", DATA / "lsp_injection" / "mocks.npz"
needs_donors = pytest.mark.skipif(not (SPECTRA.exists() and DONORS.exists()),
                                  reason="studies 77 and 78's inputs (data/template_injection, data/lsp_injection)")


def test_a_donor_s_comb_lands_on_the_star_s_numax_and_spacing():
    from gaia_asteroseismology.simulation.richer_truths import map_terms
    terms = np.array([[1.0, 0.9, 20.0], [2.0, 1.0, 20.0], [1.0, 1.1, 20.0], [0.5, 0.2, 0.7]])   # a comb and background
    out = np.array(map_terms(terms, nu=0.5, dnu=0.05, nu_donor=1.0, dnu_donor=0.1, amplitude=3e-3))
    np.testing.assert_allclose(out[:3, 1], [0.45, 0.5, 0.55])                    # stretched to Δν around ν
    assert out[3, 1] == pytest.approx(0.1)                                        # the background scaled with ν
    assert np.sqrt(np.sum(out[:, 0] ** 2)) == pytest.approx(3e-3)                 # the total rms is A
    np.testing.assert_array_equal(out[:, 2], terms[:, 2])


@needs_donors
def test_the_richer_population_draws_spectra_at_the_law_s_values():
    from gaia_asteroseismology.simulation.richer_truths import (
        RicherPopulation,
        SpectrumSignal,
        TruthLibrary,
    )
    from gaia_asteroseismology.tasks.rehearsal import survey_population
    pop = RicherPopulation(survey_population(0.4, True), TruthLibrary.from_npz(SPECTRA, DONORS))
    rng = np.random.default_rng(0)
    stars = pop.sample(60, rng)
    sigs = [pop.signal({k: v[j] for k, v in stars.items()}, rng) for j in range(60)]
    spectra = [s for s in sigs if isinstance(s, SpectrumSignal)]
    assert 30 <= len(spectra) <= 58 and {s.kind for s in spectra} == {"N", "P"}
    for s, j in ((s, sigs.index(s)) for s in spectra):
        assert s.numax == stars["numax"][j] and s.dnu == stars["dnu"][j]
        assert s.amplitude == pytest.approx(stars["amplitude"][j])
    lsp = [s for s in sigs if getattr(s, "lsp_sigma", 0) > 0]
    assert 10 <= len(lsp) <= 40
    assert any(getattr(s, "lsp_source", "") == "ogle" for s in lsp)


def _synthetic(n, seed=1):
    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.population_inference.population_model import default_population
    pop = default_population(template=True, log_l_range=(2.5, 3.7), anchor_fraction=0.05, metallicity=True)
    s = pop.sample(n, np.random.default_rng(seed))
    rng = np.random.default_rng(seed + 1)
    truth = ef.truth_theta(pop.hyper, population=pop)
    return pop, s, rng, np.array([truth[k] for k in ef.NAMES])


@pytest.mark.parametrize("form", ["mixture", "draws"])
@pytest.mark.parametrize("model_name", ["", "baseline+contamination"])
def test_the_scores_and_the_measurements_evidence_sum_to_the_fit_s_likelihood(form, model_name):
    import jax
    jax.config.update("jax_enable_x64", True)
    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.population_inference import predictive as pr
    from gaia_asteroseismology.population_inference.law_models import MODELS
    pop, s, rng, th = _synthetic(40)
    if form == "mixture":
        lik = [("mixture", ef.components_from_truth(y + rng.normal(0, 0.01, 2), 0.01)) for y in s["logy"]]
    else:
        lik = [("draws", np.concatenate([y + rng.normal(0, 0.01, (100, 2)), np.zeros((100, 1))], 1))
               for y in s["logy"]]
    data = ef.Survey.from_stars(lik, s["L_obs"], s["T_obs"], s["M_obs"], s["feh_obs"], pop.feh_error)
    model = MODELS[model_name] if model_name else None
    if model is not None:
        th = np.concatenate([th, model.extra_start()])
    total = float(ef.log_likelihood(th, data, model))
    assert pr.scores(th, data, model, normalized=False).sum() == pytest.approx(total, rel=1e-9)


def test_the_true_law_s_predictions_are_calibrated():
    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.population_inference import predictive as pr
    pop, s, rng, th = _synthetic(3000, seed=4)
    comps = [ef.components_from_truth(y, 0.01) for y in s["logy"]]
    data = ef.Survey.build(comps, s["L_obs"], s["T_obs"], s["M_obs"], s["feh_obs"], pop.feh_error)
    cov = pr.coverage(pr.pit(th, data, s["logy"]))
    for level, key in ((0.5, "central50"), (0.9, "central90")):
        np.testing.assert_allclose(cov[key], level, atol=0.035)
    assert max(cov["ks"]) < 0.04
    wrong = th.copy()
    wrong[ef.NAMES.index("f_nu")] += 0.1                          # a law offset by 0.1 dex: the PIT leans
    assert pr.coverage(pr.pit(wrong, data, s["logy"]))["ks"][0] > 0.2


def test_the_capture_probability_from_draws_and_from_cells():
    from gaia_asteroseismology.star_inference import star_stage as ss
    n = 4
    z = np.zeros((n, 7))
    z[:, 0] = [-1.0, -1.0, -1.0, -1.0]
    z[:, 5] = [-1.2, -1.3, -2.0, -2.5]                       # two within 0.6 dex of ν_c, two beyond
    stage = {"stars": {"draws_count": np.array([n]), "draws_start": np.array([0])},
             "draws": {"z": z, "log_l": np.zeros(n), "log_q": np.zeros(n), "log_pi": np.zeros(n)}}
    assert ss.lsp_capture(stage, 0) == pytest.approx(0.5)
    stage["draws"]["log_l"] = np.array([0.0, 0.0, -50.0, -50.0])
    assert ss.lsp_capture(stage, 0) == pytest.approx(1.0)


def _study(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "studies" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "studies"))
    spec.loader.exec_module(mod)
    return mod


def test_every_size_plans_within_the_cluster_s_limits():
    s = _study("66_rehearsal_v1")
    for size in s.SIZES:
        r = s.run(size=size)
        assert len(r.stages) <= 50 and sum(st.count for st in r.stages) <= 500
        for st in r.stages:
            res = st.resources
            assert res.get("partition") in ("genx", "gpu")
            if res["partition"] == "gpu":
                assert res["cpus_per_task"] == 1
        bins = [st for st in r.stages if st.name.startswith("fit-g")]     # the S/N-split check, brightest first
        assert [st.config["g_bin"] for st in bins] == [f"{k}/{s.SIZES[size]['g_bins']}"
                                                       for k in range(1, s.SIZES[size]["g_bins"] + 1)]


@needs_donors
@pytest.mark.slow
def test_the_chain_runs_from_dr4_batches_to_held_out_predictions(tmp_path, monkeypatch):
    from gaia_asteroseismology.tasks import star_stage as task
    from gaia_asteroseismology.tasks.runner import run_index
    s = _study("66_rehearsal_v1")
    run = s.run(local=True, root=str(tmp_path), size="pilot")     # two G bins for the few local stars
    out = tmp_path / run.name
    head = {}
    monkeypatch.setattr(task, "load_head", lambda p, prior=None: head["h"])
    for stage in run.stages:
        if stage.name == "stars":
            with np.load(out / "survey" / "truth.npz") as f:
                head["h"] = Head({int(i): y for i, y in zip(f["source_id"], f["logy"], strict=True)})
        for i in range(stage.count):
            run_index(run, stage.name, i, out)
        if stage.name == "survey":                    # exactly the share drawn on the test lune (a quarter here)
            with np.load(out / "survey" / "truth.npz") as f:
                assert int(f["held_out"].sum()) == 4 and f["held_out"].size == 16
    survey = json.loads((out / "survey" / "survey.json").read_text())
    assert survey["dr4_files"] and survey["batches"]["list"] >= 1
    with np.load(out / "survey" / "truth.npz") as f:
        assert f["held_out"].dtype == bool and "spectrum_kind" in f.files
    from gaia_asteroseismology.star_inference import star_stage as ss
    merged = ss.read(out / "merge1" / "stars.h5")["stars"]
    assert "lsp_capture" in merged and np.all(np.isfinite(merged["lsp_capture"][merged["draws_count"] > 0]))
    fit = json.loads((out / "fit" / "fit.json").read_text())
    assert fit["hold_out"] and fit["stars_used"] >= 1
    assert (out / "fit" / "fit.npz").exists() and (out / "fit-contam" / "fit.npz").exists()
    pred = json.loads((out / "predictive" / "predictive.json").read_text())
    assert pred["stars"] == 0 or (np.isfinite(pred["score_mean"]) and "coverage" in pred)
    assert json.loads((out / "pred-contam" / "predictive.json").read_text())["model"] == "baseline+contamination"
    written = {}
    monkeypatch.setattr(s.support if hasattr(s, "support") else __import__("study_support"), "FIGURES", tmp_path)
    monkeypatch.setattr(__import__("study_support"), "replace_numbers", lambda prefix, d: written.update(d))
    res = s.read(path=out)                                       # the reading, on the chain's own outputs
    assert set(res["bias"]) == {"fit", "fit-truth", "fit-nosel", "fit-contam"}
    assert (tmp_path / "br01_rehearsal_bias.pdf").exists() and (tmp_path / "br02_rehearsal_predictive.pdf").exists()
    assert {"rhvBOneStageBias", "rhvPredNuNinety", "rhvRetried", "rhvPredScoreContam"} <= set(written)
    g1 = json.loads((out / "fit-g1" / "fit.json").read_text())     # the S/N split: equal-count bins, brightest first
    g2 = json.loads((out / "fit-g2" / "fit.json").read_text())
    assert g1["g_range"][1] <= g2["g_range"][0] and abs(g1["stars_used"] - g2["stars_used"]) <= 1
    assert (tmp_path / "br04_rehearsal_split.pdf").exists() and {"rhvSplitWorstStage", "rhvSplitAgree"} <= set(written)


def test_the_library_draws_an_exact_mix_of_skies():
    from gaia_asteroseismology.simulation.epoch_library import SPLITS, build_epoch_library
    lib = build_epoch_library(3000, np.random.default_rng(66), split_seed=2026)
    for n in (10, 101, 3000):
        split = lib.split[lib.sample(n, "train:0.9,test:0.1", np.random.default_rng(n))]
        assert np.sum(split == SPLITS["test"]) == round(0.1 * n) and np.sum(split == SPLITS["validation"]) == 0
    assert np.all(lib.split[lib.sample(500, "all", np.random.default_rng(0))] >= 0)
    with pytest.raises(ValueError):
        lib.sample(10, "train:0.5,test:0.2", np.random.default_rng(0))


def test_the_survey_s_giants_carry_gaia_like_ids():
    """Every source_id decodes to the giant's own HEALPix level-12 pixel (the fitted instrument reads its sky term
    from it), the same renaming in the sources, rows and truth."""
    from gaia_asteroseismology.simulation.quiet_stars import level12_pixel
    from gaia_asteroseismology.star_inference.instrument_fit import pixel_of
    from gaia_asteroseismology.tasks.rehearsal import gaia_like_ids
    rng = np.random.default_rng(3)
    n = 50
    ra, dec = rng.uniform(0, 360, n), np.rad2deg(np.arcsin(rng.uniform(-1, 1, n)))
    ids = 3_000_000 + np.arange(n)
    sources = {"source_id": ids, "ra": ra, "dec": dec}
    rows = {"source_id": np.repeat(ids, 3), "time": np.arange(3 * n)}
    truth = {"source_id": ids[::-1].copy(), "x": np.arange(n)}
    s2, r2, t2 = gaia_like_ids(sources, rows, truth)
    u = np.stack([np.cos(np.deg2rad(dec)) * np.cos(np.deg2rad(ra)), np.cos(np.deg2rad(dec)) * np.sin(np.deg2rad(ra)),
                  np.sin(np.deg2rad(dec))], -1)
    np.testing.assert_array_equal(pixel_of(s2["source_id"], level=12), level12_pixel(u))
    assert np.unique(s2["source_id"]).size == n
    np.testing.assert_array_equal(r2["source_id"], np.repeat(s2["source_id"], 3))
    np.testing.assert_array_equal(t2["source_id"], s2["source_id"][::-1])


def test_real_data_hold_out_a_fixed_share_by_source_id():
    """Study 84 (the law from DR4's pilot): with no truth to mark them, the held-out stars are a fixed share by a hash
    of the source_id, the same whatever the stars' order, close to the share asked."""
    from gaia_asteroseismology.validation.held_out_sky import held_out_by_id
    sid = np.random.default_rng(0).integers(10**15, 6 * 10**18, 20_000)
    held = held_out_by_id(sid, 0.1)
    assert abs(held.mean() - 0.1) < 0.01
    perm = np.random.default_rng(1).permutation(sid.size)
    np.testing.assert_array_equal(held_out_by_id(sid[perm], 0.1), held[perm])
    assert not held_out_by_id(sid, 0.0).any()


@needs_donors
def test_lsp_periods_drawn_within_the_prior_s_support():
    from gaia_asteroseismology.simulation.richer_truths import RicherPopulation, TruthLibrary
    from gaia_asteroseismology.stars.seismic_prior import T1_DR4
    from gaia_asteroseismology.tasks.rehearsal import survey_population
    lib = TruthLibrary.from_npz(SPECTRA, DONORS)
    pop = RicherPopulation(survey_population(1.0, True), lib, ogle_share=1.0, lsp_support=T1_DR4)
    rng = np.random.default_rng(5)
    nu = np.exp(rng.uniform(np.log(0.02), np.log(1.0), 400))                 # ν_c [d⁻¹]
    period = np.array([pop._lsp(float(v), 1e-3, rng)["lsp_period"] for v in nu])
    lo = np.clip(T1_DR4.lsp_cycles / nu, *T1_DR4.lsp_period_clip)
    assert np.all(period >= lo * (1 - 1e-9)) and np.all(period <= T1_DR4.lsp_period_core[1])
    donors = RicherPopulation(survey_population(1.0, True), lib, ogle_share=1.0)
    assert np.median(period) < np.median([donors._lsp(float(v), 1e-3, rng)["lsp_period"] for v in nu])


def test_the_chain_cuts_where_its_table_covers_and_says_so():
    s = _study("66_rehearsal_v1")
    stages = {st.name: st.config for st in s.run(size="pilot").stages}
    assert stages["select"]["domain"] == stages["fit"]["domain"] == stages["predictive"]["domain"] == "t1-box"
    assert stages["select"]["thermometer"].endswith("survey/thermometer.npz")    # the (ℓ̂, τ̂) cut at selection
    assert stages["fit-nosel"]["domain"] == "none"
    dr4 = {st.name: st.config for st in s.run(size="pilot", survey_options={"t1_table": "dr4"}).stages}
    assert dr4["select"]["domain"] == dr4["fit"]["domain"] == "t1"
    with pytest.raises(ValueError, match="does not cover"):          # the December list's table stops at ℓ 2.2
        s.run(size="pilot", fit_options={"domain": "t1"})
