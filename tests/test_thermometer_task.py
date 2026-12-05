"""The thermometer as tasks (``tasks.thermometer``): synthetic giants from the thermometer's own model, written as the
campaign's files (DR4's rows, the list's DR3 magnitudes, the 2MASS match, the dust priors, the metallicities'
validation), fitted in two shards and gathered: (ℓ, τ) recovered, each star's [Fe/H] from the ladder with its
inflated error or, without one, the population's, every failure counted, and the result the population fit's input."""
import json

import numpy as np
import pytest

from gaia_asteroseismology.tasks import get_task
from gaia_asteroseismology.tasks.registry import TaskContext


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    from gaia_asteroseismology.stars import thermometer as th
    from gaia_asteroseismology.stars.synthetic_photometry import SyntheticPhotometry
    root = tmp_path_factory.mktemp("thermo")
    model = th.PhotometricModel(SyntheticPhotometry())
    rng = np.random.default_rng(0)
    n = 8
    teff, a0, ell, plx = rng.uniform(3700, 4800, n), rng.uniform(0.1, 1.0, n), rng.uniform(2.6, 3.5, n), np.full(n, 0.6)
    mags = [th.synthetic_star(model, t, a, l, p, feh=-0.2) for t, a, l, p in zip(teff, a0, ell, plx, strict=True)]
    sid = np.arange(100, 100 + n, dtype=np.int64) * 7
    dr3 = sid + 1
    flags_clean, flags_bad = "0" * 41, "1" + "0" * 40
    src = {"source_id": sid, "dr3_source_id": dr3, "parallax": plx.copy(), "parallax_error": np.full(n, 0.01),
           "mh_gspspec": np.full(n, -0.2), "mh_gspspec_lower": np.full(n, -0.25), "mh_gspspec_upper": np.full(n, -0.15),
           "flags_gspspec": np.array([flags_clean] * n), "mh_gspphot": np.full(n, -0.1),
           "mh_gspphot_lower": np.full(n, -0.3), "mh_gspphot_upper": np.full(n, 0.1),
           "phot_g_mean_flux": np.full(n, 1e6), "phot_g_mean_flux_error": np.full(n, 50.0), "phot_g_n_obs": np.full(n, 400)}
    src["flags_gspspec"][1] = flags_bad                        # star 1: GSP-Spec flagged: the population's (no GSP-Phot)
    src["mh_gspspec"][2] = src["mh_gspphot"][2] = np.nan       # star 2: no measurement, the population's
    src["parallax"][3] = -0.1                                  # star 3: no usable parallax
    lst = {"source_id": dr3[np.arange(n) != 4],                # star 4: not in the list (no DR3 magnitudes)
           **{c: np.array([m[b] for m in mags])[np.arange(n) != 4] for b, c in
              (("G", "phot_g_mean_mag"), ("BP", "phot_bp_mean_mag"), ("RP", "phot_rp_mean_mag"))}}
    match = {"source_id": sid}
    for b, (mc, ec) in {"J": ("wise_j_m_2mass", "wise_j_msig_2mass"), "H": ("wise_h_m_2mass", "wise_h_msig_2mass"),
                        "Ks": ("wise_k_m_2mass", "wise_k_msig_2mass")}.items():
        match[mc], match[ec] = np.array([m[b] for m in mags]), np.full(n, 0.02)
    match["wise_k_m_2mass"][5] = np.nan                        # star 5: no K_s
    dust = {"source_id": sid, "mean": a0.copy(), "sd": np.full(n, 0.2)}
    summary = {"sources": {"mh_gspspec_clean": {"against": {"apogee": {"all": {"pull": 2.0}}}},
                           "mh_gspphot": {"against": {"apogee": {"all": {"pull": 0.8}}}}}}
    for name, d in (("sources", src), ("list", lst), ("match", match), ("dust", dust)):
        np.savez(root / f"{name}.npz", **d)
    (root / "metallicity.json").write_text(json.dumps(summary))
    return {"root": root, "teff": teff, "ell": ell, "sid": sid}


def test_the_thermometer_task_fits_the_campaigns_stars(files):
    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.tasks.thermometer import FEH_PRIOR, STATUS
    root = files["root"]
    opts = {k: str(root / f"{k if k != 'list_file' else 'list'}.npz") for k in ("sources", "list_file", "match", "dust")}
    opts.update(metallicity=str(root / "metallicity.json"), zero_point="0.0")
    from gaia_asteroseismology.tasks.runner import execute
    for i in range(2):
        execute("thermometer", run="r", stage="thermometer", index=i, count=2, output_root=root / "run", options=opts)
    execute("thermometer-summary", run="r", stage="summary", index=0, count=1, output_root=root / "run",
            options={"from_stage": "thermometer", "from_count": 2})
    with np.load(root / "run" / "summary" / "thermometer.npz") as f:
        t = {k: f[k] for k in f.files}
    assert t["source_id"].tolist() == files["sid"].tolist()
    status = t["status"].tolist()
    assert status[3] == STATUS["no_parallax"] and status[4] == STATUS["no_gaia"] and status[5] == STATUS["no_Ks"]
    ok = t["status"] == STATUS["fitted"]
    assert ok.sum() == 5
    sd = np.sqrt(t["cov"][ok, 0, 0])
    assert np.all(np.abs(t["ell"][ok] - files["ell"][ok]) < 3 * sd)
    assert np.all(np.abs(10 ** t["tau"][ok] - files["teff"][ok]) < 3 * t["teff_sd"][ok] + 30)
    assert t["feh_source"].tolist()[:3] == [1, 0, 0]                           # GSP-Phot never used (2026-12-02)
    np.testing.assert_allclose(t["cov"][0, 2, 2], (0.05 * 2.0) ** 2)            # GSP-Spec's error × its pull
    assert np.isnan(t["feh_measured"][1]) and t["feh"][1] == FEH_PRIOR[0]       # flagged GSP-Spec: the prior
    assert np.isnan(t["feh_measured"][2]) and t["feh"][2] == FEH_PRIOR[0]       # the population's, recorded as such
    np.testing.assert_allclose(t["cov"][2, 2, 2], FEH_PRIOR[1] ** 2)           # its spread carried into (ℓ, τ)
    assert np.all(t["cov"][2, :2, 2] != 0)                                      # through the Jacobian
    summary = json.loads((root / "run" / "summary" / "summary.json").read_text())
    assert summary["status"]["fitted"] == 5 and summary["feh_source"]["none"] == 2
    m = ef.measurements_from_thermometer(t["ell"][ok], t["tau"][ok], t["cov"][ok], t["feh_measured"][ok])
    ef.Survey.build([ef.components_from_truth([1.5, 0.5])] * int(ok.sum()), m["L_obs"], m["T_obs"],
                    np.full(ok.sum(), np.nan), m["F_obs"], m["F_err"], R_obs=m["R_obs"])   # the fit's input


def test_the_thermometer_needs_a_stated_zero_point(files):
    with pytest.raises(ValueError, match="zero-point"):
        get_task("thermometer").function(TaskContext("r", "t", 0, 1, files["root"] / "run"), sources="a",
                                         list_file="b", match="c")


def test_the_population_fit_reads_the_thermometer_and_counts_whom_it_leaves_out(tmp_path, monkeypatch):
    """``population-fit --measurements``: stage stars as grid cells (the stage's reader stood in), the thermometer's
    (ℓ, τ, φ) and covariances, no truth; a star the stage failed, one the thermometer has no row for, one it could
    not fit and one outside T1's luminosities (``--domain t1``: the cut, and its probability in the fit; audit B3) are
    each counted, the rest fitted."""
    from gaia_asteroseismology.population_inference.scaling_relations import LOG_TEFF_SUN
    from gaia_asteroseismology.star_inference import adaptive_grid as ag
    from gaia_asteroseismology.star_inference import star_stage as ss
    from gaia_asteroseismology.tasks.runner import execute
    n = 12
    grids = [ag.refine(lambda x, u, cx=cx: -0.5 * ((x - cx) / 0.02) ** 2, ss.X_RANGE, ss.U_RANGE, max_cells=600)
             for cx in np.linspace(-1.3, -0.7, n)]
    sid = np.arange(1, n + 1, dtype=np.int64)
    status = np.array([b"ok"] * n, dtype="S8")
    status[0] = b"failed"
    stage = {"stars": {"source_id": sid, "status": status}, "attrs": {"u_edges": grids[0].u_edges}}
    monkeypatch.setattr(ss, "read", lambda path: stage)
    monkeypatch.setattr(ss, "star_cells", lambda st, i: ss._cells_of(grids[i], np.arange(grids[i].n_cells), 0.0))
    keep = sid != 2                                                   # star 2: no thermometer row
    cov = np.tile(np.diag([0.04**2, 0.005**2, 0.1**2]), (n, 1, 1))
    th = {"source_id": sid[keep], "ell": np.linspace(2.6, 3.4, n)[keep], "tau": np.full(n, LOG_TEFF_SUN - 0.15)[keep],
          "cov": cov[keep], "feh_measured": np.full(n, np.nan)[keep], "status": np.zeros(n, int)[keep]}
    th["status"][1] = 4                                               # star 3: the thermometer failed
    th["ell"][3] = 3.9                                                # star 5: brighter than T1's log L 3.7
    np.savez(tmp_path / "thermometer.npz", **th)
    (tmp_path / "stars.h5").write_text("")
    execute("population-fit", run="r", stage="fit", index=0, count=1, output_root=tmp_path / "run",
            options={"stars": str(tmp_path / "stars.h5"), "measurements": str(tmp_path / "thermometer.npz"),
                     "domain": "t1-box", "maxiter": 20})
    out = json.loads((tmp_path / "run" / "fit" / "fit.json").read_text())
    assert out["measurements"] == "thermometer" and out["stars_used"] == n - 4
    assert out["left_out"] == {"held_out": 0, "stage_failed": 1, "no_thermometer_row": 1, "thermometer_not_fitted": 1,
                               "outside_domain": 1}
    assert out["selection"]["domain"] == "t1-box" and out["selection"]["box"][:2] == [2.5, 3.7]
    assert "fit_truth" not in out and np.isfinite(out["fit_cells"]["neg_log_post"])


def test_gspphot_is_never_a_measurement():
    """GSP-Phot is not used (2026-12-02: 0.24 dex above GSP-Spec on DR4's band, piled at its grid's edge): a star with
    GSP-Phot alone, or GSP-Spec flagged, takes the population prior; clean GSP-Spec stands."""
    from gaia_asteroseismology.tasks.thermometer import SOURCES, metallicity_ladder
    cols = {"source_id": np.arange(3), "mh_gspphot": np.array([0.8, 0.2, 0.2]),
            "mh_gspphot_lower": np.array([0.7, 0.1, 0.1]), "mh_gspphot_upper": np.array([0.9, 0.3, 0.3]),
            "mh_gspspec": np.array([np.nan, -0.3, -0.3]), "mh_gspspec_lower": np.array([np.nan, -0.4, -0.4]),
            "mh_gspspec_upper": np.array([np.nan, -0.2, -0.2]),
            "flags_gspspec": np.array(["0" * 41, "0" * 41, "1" + "0" * 40])}
    feh, err, src = metallicity_ladder(cols, {"mh_gspspec_clean": 1.5})
    assert src.tolist() == [SOURCES["none"], SOURCES["gspspec"], SOURCES["none"]] and "gspphot" not in SOURCES
    assert np.isnan(feh[0]) and feh[1] == -0.3 and np.isclose(err[1], 0.15) and np.isnan(feh[2])


def test_a_t_eff_on_the_grid_s_end_is_not_a_fit(tmp_path):
    """A fitted star whose T_eff sits within EDGE_K of the grid's ends (a star hotter than a giant fits the last node)
    gets status grid_edge, its values kept: from a shard's own flag, and again in the summary from the stored T_eff,
    for shards made before the status; other statuses and stars inside the grid are left alone."""
    from gaia_asteroseismology.stars.thermometer import TEFF_GRID
    from gaia_asteroseismology.tasks.runner import execute
    from gaia_asteroseismology.tasks.thermometer import STATUS, edge_status
    teff = np.array([TEFF_GRID[-1], TEFF_GRID[-1] - 10, 4500.0, TEFF_GRID[0], TEFF_GRID[-1]])
    status = np.array([0, 0, 0, 0, STATUS["no_Ks"]])
    got = edge_status(status, teff)
    assert got.tolist() == [STATUS["grid_edge"]] * 2 + [0, STATUS["grid_edge"], STATUS["no_Ks"]]
    assert status.tolist() == [0, 0, 0, 0, STATUS["no_Ks"]]                    # not changed in place
    shard = tmp_path / "run" / "thermometer"
    shard.mkdir(parents=True)
    n = teff.size
    np.savez(shard / "thermometer_0000.npz", source_id=np.arange(n), ell=np.full(n, 2.5), tau=np.log10(teff),
             feh=np.zeros(n), feh_measured=np.full(n, np.nan), feh_source=np.zeros(n, int),
             cov=np.tile(np.eye(3) * 1e-4, (n, 1, 1)), teff=teff, teff_sd=np.full(n, 30.0), a0=np.zeros(n),
             a0_sd=np.zeros(n), chi2=np.ones(n), n_bands=np.full(n, 6), status=status)
    from gaia_asteroseismology.tasks.provenance import write_marker
    write_marker(shard, 0, run="r", stage="thermometer", stage_hash="h", code="test", seconds=0.0)
    execute("thermometer-summary", run="r", stage="summary", index=0, count=1, output_root=tmp_path / "run",
            options={"from_count": 1})
    summary = json.loads((tmp_path / "run" / "summary" / "summary.json").read_text())
    assert summary["status"]["grid_edge"] == 3 and summary["status"]["fitted"] == 1
    with np.load(tmp_path / "run" / "summary" / "thermometer.npz") as f:
        assert f["teff"][0] == TEFF_GRID[-1]                                    # the values kept


def test_a_pool_of_workers_gives_the_same_shard(files):
    """--workers 2 --chunk 2 (a pool of processes, each its own model, stars dealt in chunks of the [Fe/H] order) writes
    exactly the shard one worker writes: every column, every star, every status."""
    from gaia_asteroseismology.tasks.runner import execute
    root = files["root"]
    opts = {k: str(root / f"{k if k != 'list_file' else 'list'}.npz") for k in ("sources", "list_file", "match", "dust")}
    opts.update(metallicity=str(root / "metallicity.json"), zero_point="0.0")
    shards = {}
    for w in (1, 2):
        out = root / f"pool{w}"
        execute("thermometer", run="r", stage="thermometer", index=0, count=1, output_root=out,
                options={**opts, "workers": w, "chunk": 2})
        with np.load(out / "thermometer" / "thermometer_0000.npz") as f:
            shards[w] = {k: f[k] for k in f.files}
    assert shards[1].keys() == shards[2].keys()
    for k in shards[1]:
        np.testing.assert_array_equal(shards[1][k], shards[2][k], err_msg=k)
    assert np.sum(shards[2]["status"] == 0) >= 3


def test_a_rerun_starts_from_the_checkpoint(files):
    """A checkpoint left by a run cut short (some stars done) is read back: those stars keep its values and are not
    fitted again, the rest are fitted as in a run from the start, and the finished shard removes the checkpoint."""
    from gaia_asteroseismology.tasks.runner import execute
    root = files["root"]
    opts = {k: str(root / f"{k if k != 'list_file' else 'list'}.npz") for k in ("sources", "list_file", "match", "dust")}
    opts.update(metallicity=str(root / "metallicity.json"), zero_point="0.0")
    full = root / "full"
    execute("thermometer", run="r", stage="thermometer", index=0, count=1, output_root=full, options=opts)
    with np.load(full / "thermometer" / "thermometer_0000.npz") as f:
        ref = {k: f[k] for k in f.files}
    fitted = np.flatnonzero(ref["status"] == 0)
    assert fitted.size >= 2
    cut = root / "cut"
    (cut / "thermometer").mkdir(parents=True)
    done = np.zeros(ref["status"].size, bool)
    done[fitted[0]] = True
    marked = {k: v.copy() for k, v in ref.items()}
    marked["teff"][fitted[0]] = 1234.0                       # a value no fit gives: kept only if read back
    np.savez(cut / "thermometer" / "thermometer_0000.checkpoint.npz", **marked, done=done)
    execute("thermometer", run="r", stage="thermometer", index=0, count=1, output_root=cut,
            options={**opts, "checkpoint_minutes": 1e-6})
    with np.load(cut / "thermometer" / "thermometer_0000.npz") as f:
        got = {k: f[k] for k in f.files}
    assert got["teff"][fitted[0]] == 1234.0
    expect = ref["teff"].copy()
    expect[fitted[0]] = 1234.0
    np.testing.assert_array_equal(got["teff"], expect)
    for k in ref:
        if k != "teff":
            np.testing.assert_array_equal(got[k], ref[k], err_msg=k)
    assert not (cut / "thermometer" / "thermometer_0000.checkpoint.npz").exists()


def test_v4_takes_the_spectra_s_t_eff_and_metallicity(files, tmp_path):
    """Thermometer v4 (``--labels``): a star with usable labels gets the spectra's T_eff (σ 30 K) and [M/H]
    (``feh_source`` 3), the photometry giving A₀ and L; a star whose labels have spikes keeps the photometric T_eff and
    GSP-Spec; one the spectra put off the grid takes status 6; the summary counts the T_eff sources."""
    from gaia_asteroseismology.tasks.runner import execute
    from gaia_asteroseismology.tasks.thermometer import SOURCES, STATUS, TEFF_SOURCES
    root, teff, sid = files["root"], files["teff"], files["sid"]
    n = sid.size
    labels = {"source_id": sid, "rvsxp_teff": teff + 15.0, "rvsxp_m_h": np.full(n, -0.1),
              "rvsxp_m_h_err": np.full(n, 0.02), "rvsxp_is_contaminated": np.zeros(n, bool),
              "rvsxp_has_spikes": np.zeros(n, bool)}
    labels["rvsxp_has_spikes"][6] = True                       # star 6: spikes, not usable
    labels["rvsxp_teff"][7] = 6200.0                           # star 7: a hot star, off the grid
    np.savez(tmp_path / "labels.npz", **labels)
    opts = {k: str(root / f"{k if k != 'list_file' else 'list'}.npz") for k in ("sources", "list_file", "match", "dust")}
    opts.update(metallicity=str(root / "metallicity.json"), zero_point="0.0", labels=str(tmp_path / "labels.npz"))
    execute("thermometer", run="r4", stage="thermometer", index=0, count=1, output_root=tmp_path / "run", options=opts)
    z = dict(np.load(tmp_path / "run" / "thermometer" / "thermometer_0000.npz"))
    ok = z["status"] == STATUS["fitted"]
    spectra = ok & (z["teff_source"] == TEFF_SOURCES["spectra"])
    assert spectra.sum() >= 2 and z["teff_source"][6] == TEFF_SOURCES["photometry"]
    assert np.all(np.abs(z["teff"][spectra] - (teff[spectra] + 15.0)) < 5.0)          # the spectra's T_eff
    assert np.allclose(np.sqrt(z["cov"][spectra, 1, 1]) * np.log(10) * z["teff"][spectra], 30.0, rtol=0.1)
    assert np.all(z["feh_source"][spectra] == SOURCES["rvsxp"]) and np.allclose(z["feh_measured"][spectra], -0.1)
    assert np.isclose(z["cov"][spectra, 2, 2], 0.03 ** 2).all()                        # 1.2 × 0.02 below the floor
    if ok[6]:
        assert z["feh_source"][6] == SOURCES["gspspec"]
    assert z["status"][7] == STATUS["grid_edge"]
    execute("thermometer-summary", run="r4", stage="summary", index=0, count=1, output_root=tmp_path / "run",
            options={"from_stage": "thermometer", "from_count": 1})
    s = json.loads((tmp_path / "run" / "summary" / "summary.json").read_text())
    assert s["teff_source"]["spectra"] == int(spectra.sum())
