"""Study 128's figures and numbers from planted caches: the refit, the fit in use, the fine-colour fit, the drift per
colour group and the giants' table, read back and summarised without writing."""
import json

import numpy as np
from test_dr4_campaign import study

from gaia_asteroseismology.star_inference.instrument_fit import NPIX, InstrumentFit


def _fit(colour_edges, eps, j0, eta_sd, rng):
    g = np.array([7.5, 8.5, 9.5, 10.5, 10.8, 11.6, 12.5, 13.5])
    shape = (g.size - 1, len(colour_edges) - 1)
    edges = np.linspace(5000.0, 7000.0, 21)
    return InstrumentFit(g, np.asarray(colour_edges, float), np.full(shape, j0), np.full(shape, 0.02),
                         np.full(shape, eps) * (1 + 0.1 * rng.random(shape)), np.full(shape, 100),
                         eta=rng.normal(0, eta_sd, NPIX), eta_error=np.full(NPIX, 0.05),
                         n_pixel=np.full(NPIX, 30), drift_edges=edges, drift=rng.normal(0, 1e-4, 20),
                         drift_error=np.full(20, 1e-5), variable=np.full(shape, 0.4))


def test_the_figures_read_the_caches(tmp_path, monkeypatch):
    lo = study("128_likelihood_outliers_noise")
    rng = np.random.default_rng(1)
    monkeypatch.setattr(lo, "OUT", tmp_path)
    monkeypatch.setattr(lo, "IN_USE", tmp_path / "in_use.npz")
    _fit((-np.inf, 0.85, 1.3, np.inf), 0.05, 7e-4, 0.3, rng).to_npz(tmp_path / "in_use.npz")
    _fit((-np.inf, 0.85, 1.3, np.inf), 0.01, 9e-4, 0.1, rng).to_npz(tmp_path / "refit.npz")
    _fit(lo.FINE_COLOURS, 0.01, 9e-4, 0.0, rng).to_npz(tmp_path / "fine_colour.npz")
    drift = {f"{a},{b}": {"stars": 10, "edges": np.linspace(5000, 7000, 21).tolist(),
                          "drift": rng.normal(0, 1e-4, 20).tolist(), "error": [1e-5] * 20}
             for a, b in lo.COLOUR_GROUPS}
    (tmp_path / "drift_colour.json").write_text(json.dumps(drift))
    giants = {"stars": 9, "bins": [{"G": [a, b], "colour": [c, d], "stars": 1, "colour_median": 0.5 * (c + d),
                                    "pairs": 10, "eps_pair": 0.01, "eps_epoch": lo.fit.epoch_outlier_rate(0.01)}
                                   for a, b in zip(lo.GIANT_G[:-1], lo.GIANT_G[1:], strict=False)
                                   for c, d in zip(lo.GIANT_COLOURS[:-1], lo.GIANT_COLOURS[1:], strict=False)]}
    (tmp_path / "giants.json").write_text(json.dumps(giants))
    num = lo.figures(write=False)
    assert 1.0 <= num["EpsLow"] <= num["EpsHigh"] <= 1.1 and 5.0 <= num["UseEpsLow"] <= 5.5
    assert np.isclose(num["JitterRatioLow"], 9 / 7) and num["EtaRms"] < num["UseEtaRms"]
    assert num["GiantStars"] == 9 and np.isclose(num["GiantEpsLow"], 100 * (1 - np.sqrt(0.99)))
