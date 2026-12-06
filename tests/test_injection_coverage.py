"""Study 93's coverage task (``tasks.injection_coverage``): the x posterior from a grid's cells and the truth's rank."""
from types import SimpleNamespace

import numpy as np
import pytest

from gaia_asteroseismology.tasks.injection_coverage import hpd_rank, smooth_bins, x_posterior


def test_a_grid_s_cells_give_the_x_posterior_and_a_uniform_rank_when_calibrated():
    """Two cells, one twice the other's mass and half its width: the x posterior puts the mass where the cells say,
    and the truth's highest-density rank is the mass denser than its bin; truths drawn from the posterior itself give
    ranks uniform on [0, 1] (the calibrated case)."""
    grid = SimpleNamespace(x_lo=np.array([0.0, 0.5]), x_hi=np.array([0.5, 0.75]),
                           log_mass=np.log(np.array([1.0, 2.0])))
    edges = np.linspace(0.0, 1.0, 101)
    p = x_posterior(grid, edges)
    assert np.isclose(p.sum(), 1.0)
    assert np.isclose(p[:50].sum(), 1 / 3, atol=0.01) and np.isclose(p[50:75].sum(), 2 / 3, atol=0.01)
    assert p[80:].sum() == 0.0
    assert hpd_rank(p, 60) == 0.0 and np.isclose(hpd_rank(p, 10), 2 / 3, atol=0.01)
    assert np.isclose(hpd_rank(p, 60, 1.0), 2 / 3, atol=0.01)              # the tied mass, all of it at u = 1
    rng = np.random.default_rng(0)
    q = smooth_bins(np.exp(-0.5 * ((np.arange(100) - 50) / 8.0) ** 2), 1.0)
    truths = rng.choice(100, 4000, p=q)
    ranks = np.array([hpd_rank(q, b, u) for b, u in zip(truths, rng.random(truths.size), strict=True)])
    for a in (0.25, 0.5, 0.9):
        assert abs(np.mean(ranks < a) - a) < 0.04


def _study93():
    import importlib.util
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "studies"))
    spec = importlib.util.spec_from_file_location("s93", root / "studies" / "93_injection_coverage.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v1_s_reading_is_calibrated_when_truths_come_from_the_prior(tmp_path, monkeypatch):
    """Truths drawn from a population, each mock's likelihood a noisy Gaussian bump plus an alias: scored under the
    population's own (leave-one-out) prior, the coverage is the diagonal."""
    s93 = _study93()
    rng = np.random.default_rng(3)
    n_stars, n = 199, 400
    numax = 10 ** rng.normal(0.2, 0.2, n_stars)                      # µHz: inside the grid's x range
    from gaia_asteroseismology.tasks.template_injection import MICROHERTZ_PER_DAY
    inp = {"numax_yu": numax, "nu_N": numax / MICROHERTZ_PER_DAY, "has_N": np.ones(n_stars, bool)}
    np.savez(tmp_path / "mocks.npz", **inp)
    edges = np.arange(-3.0, -0.3 + 0.002, 0.002)
    c = 0.5 * (edges[1:] + edges[:-1])
    star = rng.integers(0, n_stars, n)
    x = np.log10(numax[star] / MICROHERTZ_PER_DAY)
    width = rng.uniform(0.02, 0.3, n)
    obs = x + width * rng.standard_normal(n)
    p = np.exp(-0.5 * ((c[None, :] - obs[:, None]) / width[:, None]) ** 2)
    p = p / p.sum(axis=1, keepdims=True)
    np.savez(tmp_path / "results.npz", kind=np.zeros(n, int), star=star, x_true=x, snr=1 / width, rank=np.zeros(n),
             p=p.astype(np.float32), edges=edges)
    import study_support as support
    monkeypatch.setattr(support, "FIGURES", tmp_path)
    monkeypatch.setattr(support, "replace_numbers", lambda prefix, d: None)
    res = s93.read_v1(tmp_path / "results.npz", tmp_path / "mocks.npz")
    for a in (0.5, 0.9):
        assert abs(np.mean(res["rank"] < a) - a) < 0.07


def _synthetic_v1(tmp_path, overconfidence: float, seed: int = 7, n: int = 400):
    """Mocks as study 93 v1 stores them, truths from a population; each likelihood a Gaussian of stated width
    true width / ``overconfidence`` around a draw of true width (1: calibrated)."""
    from gaia_asteroseismology.tasks.template_injection import MICROHERTZ_PER_DAY
    rng = np.random.default_rng(seed)
    numax = 10 ** rng.normal(0.2, 0.2, 199)
    np.savez(tmp_path / "mocks.npz", numax_yu=numax, nu_N=numax / MICROHERTZ_PER_DAY, has_N=np.ones(199, bool))
    edges = np.arange(-3.0, -0.3 + 0.002, 0.002)
    c = 0.5 * (edges[1:] + edges[:-1])
    star = rng.integers(0, 199, n)
    x = np.log10(numax[star] / MICROHERTZ_PER_DAY)
    width = rng.uniform(0.02, 0.3, n)
    obs = x + width * rng.standard_normal(n)
    stated = width / overconfidence
    p = np.exp(-0.5 * ((c[None, :] - obs[:, None]) / stated[:, None]) ** 2)
    p /= p.sum(axis=1, keepdims=True)
    np.savez(tmp_path / "results.npz", kind=np.zeros(n, int), star=star, x_true=x, snr=1 / width, rank=np.zeros(n),
             p=p.astype(np.float32), edges=edges)


@pytest.mark.parametrize("overconfidence, beta_max, beta_min", [(1.0, 1.0, 1.0), (2.0, 0.35, 0.15)])
def test_the_sweep_finds_the_wash_out_a_likelihood_needs(tmp_path, monkeypatch, overconfidence, beta_max, beta_min):
    s93 = _study93()
    _synthetic_v1(tmp_path, overconfidence)
    import study_support as support
    monkeypatch.setattr(support, "FIGURES", tmp_path)
    monkeypatch.setattr(support, "replace_numbers", lambda prefix, d: None)
    res = s93.sweep_v1(tmp_path / "results.npz", tmp_path / "mocks.npz")
    beta = res["numbers"]["cvsBetaAll"]
    assert beta != "none" and beta_min <= float(beta) <= beta_max
    first = res["table"][0]                                   # w = 0, β = 1: the likelihood as it is
    assert first["all"]["ok"] == (overconfidence == 1.0)
    if overconfidence == 1.0:
        assert res["numbers"]["cvsSmoothAll"] == "0"


def test_sbc_rank_is_the_mass_below_the_truth_and_uniform_for_truths_drawn_from_the_posterior():
    """Study 103's rank: the posterior's mass below the truth, linear within a bin; truths drawn from the posterior
    itself give ranks uniform on [0, 1]. The prior draw stays inside the grid's box and follows GridPriors."""
    from gaia_asteroseismology.star_inference.grid_evaluator import GridPriors
    from gaia_asteroseismology.tasks.injection_coverage import cdf_rank, prior_draw
    edges = np.linspace(0.0, 1.0, 11)
    p = np.full(10, 0.1)
    assert np.isclose(cdf_rank(p, edges, 0.35), 0.35) and cdf_rank(p, edges, -1.0) == 0.0
    rng = np.random.default_rng(1)
    q = np.exp(-0.5 * ((np.arange(50) - 20) / 5.0) ** 2)
    q /= q.sum()
    e = np.linspace(0.0, 5.0, 51)
    b = rng.choice(50, 4000, p=q)
    truths = e[b] + 0.1 * rng.random(b.size)
    ranks = np.array([cdf_rank(q, e, v) for v in truths])
    for a in (0.1, 0.5, 0.9):
        assert abs(np.mean(ranks < a) - a) < 0.03
    draws = [prior_draw(rng, GridPriors(), (-3.0, -0.3), (0.08, 1.17)) for _ in range(2000)]
    x = np.array([d["x"] for d in draws])
    assert x.min() >= -3.0 and x.max() <= -0.3
    log_a = np.log([d["amplitude"] for d in draws])                  # flat in ln A over the prior's core
    assert GridPriors().u_range[0] <= log_a.min() and log_a.max() <= GridPriors().u_range[1]
    assert abs(np.median(log_a) - np.mean(GridPriors().u_range)) < 0.4
    assert all(0.0 <= d["s"] <= 1.0 for d in draws)
