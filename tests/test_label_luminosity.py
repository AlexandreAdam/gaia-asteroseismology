"""Thermometer v5 (``stars.label_luminosity``, task ``thermometer-labels``): ℓ from K_s and the parallax given the
spectra's labels. A synthetic giant's K_s from the thermometer's own model gives back its ℓ; a star in MARCS's hole at
low log g takes the nearest log g's tables, flagged and with the hole's error; the covariance has the analytic τ terms
and is positive definite; the task writes the thermometer's shard, every star without usable labels status 7."""
import numpy as np
import pytest

from gaia_asteroseismology.stars import label_luminosity as ll
from gaia_asteroseismology.stars import thermometer as th


@pytest.fixture(scope="module")
def photometry():
    from gaia_asteroseismology.stars.synthetic_photometry import SyntheticPhotometry
    return SyntheticPhotometry()


def _logg(teff, ell):
    g = float(np.clip(th.LOGG_SUN + np.log10(th.MASS) + 4 * np.log10(teff / th.TEFF_SUN) - ell, -0.5, 3.0))
    return round(g * 4) / 4


def test_k_s_and_the_parallax_give_back_the_luminosity(photometry):
    """The thermometer's model makes K_s for (T, A₀, ℓ, ϖ) on its grid's nodes; ℓ_of returns ℓ to rounding."""
    model = th.PhotometricModel(photometry)
    for teff, a0, ell, plx in ((4200.0, 0.5, 2.8, 0.4), (3600.0, 1.2, 3.3, 0.25), (4700.0, 0.0, 2.2, 1.0)):
        ks = th.synthetic_star(model, teff, a0, ell, plx, feh=-0.2)["Ks"]
        got, filled = ll.ell_of(photometry, [teff], [a0], [_logg(teff, ell)], [-0.2], [ks], [plx])
        assert not filled[0] and abs(got[0] - ell) < 1e-6


def test_a_star_in_marcs_hole_takes_the_nearest_log_g(photometry):
    """At log g −0.5 MARCS has no 5 000 K model (solar [Fe/H]): ℓ comes from the nearest log g that has one, flagged,
    and its variance carries ``HOLE_SD``."""
    assert np.isnan(photometry.bc("Ks", 5000.0, -0.5, 0.0, 0.0))
    common = dict(teff_sd=[30.0, 30.0], a0=[0.6, 0.6], a0_sd=[0.05, 0.05], feh=[0.0, 0.0], feh_sd=[0.05, 0.05],
                  ks=[5.0, 5.0], ks_sd=[0.02, 0.02], parallax=[0.3, 0.3], parallax_sd=[0.01, 0.01])
    r = ll.luminosity(photometry, teff=[5000.0, 4000.0], logg=[-0.5, 1.0], **common)
    assert r["filled"].tolist() == [True, False] and np.all(np.isfinite(r["ell"]))
    near = None
    for g in np.arange(-0.25, 3.0, 0.25):                       # the nearest log g above with a model
        if np.isfinite(photometry.bc("Ks", 5000.0, g, 0.0, 0.0)):
            near = g
            break
    ref, _ = ll.ell_of(photometry, [5000.0], [0.6], [near], [0.0], [5.0], [0.3])
    assert abs(r["ell"][0] - ref[0]) < 1e-9


def test_the_covariance_carries_each_input(photometry):
    """σ_τ = σ_T/(T ln 10); Cov(ℓ, τ) from ∂ℓ/∂T (positive: BC_K falls as T rises); σ_ℓ grows with the parallax's
    error as 2/ln 10 · σ_ϖ/ϖ; the matrix is positive definite; A₀ = 0 still gives a finite derivative."""
    n = 3
    base = dict(teff=np.array([3500.0, 4000.0, 4500.0]), teff_sd=np.full(n, 30.0), a0=np.array([0.0, 0.8, 2.5]),
                a0_sd=np.full(n, 0.1), logg=np.array([0.5, 1.2, 2.0]), feh=np.full(n, -0.1), feh_sd=np.full(n, 0.05),
                ks=np.full(n, 6.0), ks_sd=np.full(n, 0.02), parallax=np.full(n, 0.5), parallax_sd=np.full(n, 0.0))
    r = ll.luminosity(photometry, **base)
    assert np.allclose(np.sqrt(r["cov"][:, 1, 1]), 30.0 / (base["teff"] * np.log(10)))
    assert np.all(r["cov"][:, 0, 1] > 0) and np.all(np.isfinite(r["jacobian"]))
    assert np.all(np.linalg.eigvalsh(r["cov"]) > 0)
    r2 = ll.luminosity(photometry, **{**base, "parallax_sd": np.full(n, 0.05)})
    extra = r2["cov"][:, 0, 0] - r["cov"][:, 0, 0]
    assert np.allclose(extra, (2 / np.log(10) * 0.1) ** 2)
    assert np.all(np.abs(r["jacobian"][:, 1]) < 0.06)            # ∂ℓ/∂A₀ ≈ 0.4 A_K/A₀ ≈ 0.05: K_s barely cares


def test_the_task_writes_the_thermometer_s_shard(tmp_path, photometry):
    """``thermometer-labels``: ℓ for every star with usable labels, K_s and a parallax; statuses 1, 2 and 7 for the
    rest; the summary reads the shard as v4's."""
    import json

    from gaia_asteroseismology.tasks.runner import execute
    from gaia_asteroseismology.tasks.thermometer import SOURCES, STATUS, TEFF_SOURCES
    model = th.PhotometricModel(photometry)
    teff, a0, ell, plx = np.array([4200.0, 3800.0, 4500.0, 4000.0, 4100.0, 3900.0]), np.full(6, 0.5), \
        np.full(6, 2.9), np.full(6, 0.4)
    ks = np.array([th.synthetic_star(model, t, a, e, p, feh=0.0)["Ks"] for t, a, e, p in
                   zip(teff, a0, ell, plx, strict=True)])
    sid = np.arange(6, dtype=np.int64) * 11 + 3
    src = {"source_id": sid, "parallax": plx.copy(), "parallax_error": np.full(6, 0.01),
           "phot_g_mean_flux": np.full(6, 1e6), "phot_g_mean_flux_error": np.full(6, 50.0),
           "phot_g_n_obs": np.full(6, 400)}
    src["parallax"][3] = -0.2                                    # star 3: no usable parallax
    match = {"source_id": sid, "wise_k_m_2mass": ks.copy(), "wise_k_msig_2mass": np.full(6, 0.02)}
    match["wise_k_m_2mass"][4] = np.nan                          # star 4: no K_s
    labels = {"source_id": sid, "rvsxp_teff": teff, "rvsxp_m_h": np.zeros(6), "rvsxp_m_h_err": np.full(6, 0.02),
              "rvsxp_is_contaminated": np.zeros(6, bool), "rvsxp_has_spikes": np.zeros(6, bool),
              "rvsxp_ebv": a0 / 3.1, "rvsxp_ebv_err": np.full(6, 0.01),
              "rvsxp_logg": np.array([_logg(t, e) for t, e in zip(teff, ell, strict=True)])}
    labels["rvsxp_is_contaminated"][5] = True                    # star 5: contaminated, no usable labels
    for name, d in (("sources", src), ("match", match), ("labels", labels)):
        np.savez(tmp_path / f"{name}.npz", **d)
    opts = {k: str(tmp_path / f"{k}.npz") for k in ("sources", "match", "labels")}
    execute("thermometer-labels", run="r5", stage="thermometer", index=0, count=1, output_root=tmp_path / "run",
            options={**opts, "zero_point": "0.0"})
    z = dict(np.load(tmp_path / "run" / "thermometer" / "thermometer_0000.npz"))
    assert z["status"].tolist() == [STATUS[k] for k in ("fitted", "fitted", "fitted", "no_parallax", "no_Ks",
                                                         "no_labels")]
    ok = z["status"] == STATUS["fitted"]
    assert np.allclose(z["ell"][ok], 2.9, atol=1e-6) and np.allclose(10 ** z["tau"][ok], teff[ok])
    assert np.all(z["feh_source"][ok] == SOURCES["rvsxp"]) and np.all(z["teff_source"][ok] == TEFF_SOURCES["spectra"])
    assert np.allclose(z["a0"][ok], 0.5) and np.allclose(z["a0_sd"][ok], 0.031)      # max(3.1 × 0.01, 0.05 × 0.5)
    execute("thermometer-summary", run="r5", stage="summary", index=0, count=1, output_root=tmp_path / "run",
            options={"from_stage": "thermometer", "from_count": 1})
    s = json.loads((tmp_path / "run" / "summary" / "summary.json").read_text())
    assert s["status"]["fitted"] == 3 and s["status"]["no_labels"] == 1
