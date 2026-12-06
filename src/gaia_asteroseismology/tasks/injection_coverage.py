"""Does the likelihood's posterior cover the truth? The grid's exact posterior on study 77's injected light curves
(study 93; lab notebook A54, "Can we trust the likelihood?", and the open questions).

On real Kepler light curves read at DR4's epochs, and on draws of the richer model N, each mock's posterior in
x = log₁₀ ν_c is computed with the pipeline's own pointwise likelihood (``CellEvaluator``: the template, the amplitude
by Laplace, the outlier EM) on an adaptive grid of at most ``max_cells`` cells over (x, u) (``adaptive_grid.refine``),
under the interim prior, uniform in (x, u):

    p(x | D) ∝ Σ_cells m_c 1[x_lo,c ≤ x < x_hi,c] / (x_hi,c − x_lo,c),      m_c = ∫_c L π,

on bins of ``bin_dex``. The truth's highest-density rank is the posterior mass of the bins denser than the truth's,

    r = Σ_b p_b 1[p_b > p_b*] + U Σ_b p_b 1[p_b = p_b*],      U ~ Uniform(0, 1),

uniform on [0, 1] if the posterior is calibrated (U breaks the ties of equal-density bins): the truth inside the α region of highest density in a fraction α of
the mocks. Too many small r: the posterior is too wide; too many r near 1: too narrow, confidently wrong. The same rank
on the posterior smoothed over the scanning law's alias spacing (a Gaussian of ``smooth_dex``) measures the robust
variant that trusts the comb's envelope, not its teeth.

* ``injection-coverage --mocks-file F``: index i of N takes every N-th mock of a seeded sample of ``n_mocks`` from study
  77's list (``kinds`` at epoch error ``sigma``, realization ``realization``), each rebuilt exactly as study 77 drew it
  (the same seed), and writes ``rows_<i>.npz``: per mock the truth, the rank r raw and smoothed, the posterior's
  median and width, the largest bin's share, an S/N, the cells and the seconds; with ``--likelihood``, the binned
  posterior itself (the likelihood in x, u integrated under the uniform interim prior), so that the reading can score
  each mock under the prior its truth came from (study 93 v1). The Kepler truths' x is Yu et al.'s
  ν_max (ν_c ≈ ν_max at Gaia's resolution, A58), model N's its own ν_c. ``template-injection-summary`` gathers the shards.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``x``               x           log₁₀ ν_c [d⁻¹]
``rank``            r           the truth's highest-density rank, raw posterior
``rank_smooth``     r_s         the same on the posterior smoothed over ``smooth_dex``
``post_sd``         —           the posterior's standard deviation in x [dex]
``peak_share``      —           the posterior mass of its densest bin
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A54, "Can we trust the likelihood?"; PLAN T1.6V.
"""
from __future__ import annotations

import time

import numpy as np

from .registry import task
from .template_injection import (
    KINDS,
    MASKED,
    MICROHERTZ_PER_DAY,
    _path,
    floats,
    load_input,
    make_mock,
    mocks,
)


def x_posterior(grid, edges: np.ndarray) -> np.ndarray:
    """The posterior's mass per x bin (``edges``) from a grid's cells, each cell's mass spread uniformly over its span
    in x (a difference array over the bins: one pass over the cells)."""
    centres = 0.5 * (edges[1:] + edges[:-1])
    mass = np.exp(grid.log_mass - np.max(grid.log_mass))
    dens = mass / np.maximum(grid.x_hi - grid.x_lo, 1e-12)
    diff = np.zeros(centres.size + 1)
    np.add.at(diff, np.searchsorted(centres, grid.x_lo), dens)
    np.add.at(diff, np.searchsorted(centres, grid.x_hi), -dens)
    p = np.maximum(np.cumsum(diff)[:-1], 0.0)
    return p / max(p.sum(), 1e-300)


def hpd_rank(p: np.ndarray, b: int, u: float = 0.0) -> float:
    """The truth's highest-density rank: the mass of the bins denser than bin ``b`` (module docstring), plus a fraction
    ``u`` of the mass tied with it (u uniform on [0, 1): the randomized rank, exactly uniform when calibrated; without
    it, a binned posterior's equal-density bins, the two flanks of a peak, make the rank jump in steps)."""
    return float(np.sum(p[p > p[b]]) + u * np.sum(p[p == p[b]]))


def smooth_bins(p: np.ndarray, width_bins: float) -> np.ndarray:
    """``p`` convolved with a Gaussian of ``width_bins`` bins, renormalized."""
    k = np.arange(-int(4 * width_bins) - 1, int(4 * width_bins) + 2)
    kern = np.exp(-0.5 * (k / width_bins) ** 2)
    q = np.convolve(p, kern / kern.sum(), mode="same")
    return q / max(q.sum(), 1e-300)


def sample(inp: dict, kinds, sigma_index: int, realization: int, n: int, seed: int, sigmas) -> list[tuple]:
    """A seeded sample of ``n`` of study 77's mocks of the given kinds, σ index and realization (its list's order)."""
    keep = [m for m in mocks(inp, sigmas, realization + 1) if KINDS[m[0]] in kinds and m[3] == sigma_index
            and m[4] == realization]
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(len(keep), size=min(n, len(keep)), replace=False))
    return [keep[i] for i in pick]


@task("injection-coverage")
def injection_coverage(ctx, mocks_file: str = "", kinds: str = "kepler,N", sigmas: str = "0.001,0.004,0.016",
                       sigma: float = 0.004, realization: int = 0, n_mocks: int = 300, sample_seed: int = 93,
                       seed: int = 77, max_cells: int = 5000, bin_dex: float = 0.002, smooth_dex: float = 0.02,
                       limit: int = 0, likelihood: bool = False, prior: str = ""):
    """This index's share of the sample (module docstring); ``limit`` > 0 only the first ``limit`` mocks (tests);
    ``likelihood``: each mock's binned posterior under the interim prior is stored as well (``p``, float32, with the
    bins' ``edges``): uniform in (x, u), it is the likelihood in x with u integrated, so the reading can score the mock
    under any prior in x (study 93 v1: the truths' own)."""
    from ..star_inference import adaptive_grid as ag
    from ..star_inference.grid_evaluator import CellEvaluator, GridPriors
    from ..star_inference.star_likelihood import StarData
    from ..star_inference.star_stage import U_RANGE
    from ..stars.seismic_prior import seismic_prior
    if not mocks_file:
        raise ValueError("injection-coverage needs --mocks-file (study 77's mocks.npz)")
    sp = seismic_prior(prior)
    xr = sp.core_x
    inp = load_input(_path(ctx, mocks_file))
    sig_list = floats(sigmas)
    q_index = int(np.argmin(np.abs(np.asarray(sig_list) - sigma)))
    todo = sample(inp, set(kinds.split(",")), q_index, realization, n_mocks, sample_seed, sig_list)
    todo = todo[ctx.index::ctx.count][:limit if limit > 0 else None]
    sets = [str(s) for s in inp["sets"]]
    edges = np.arange(xr[0], xr[1] + bin_dex, bin_dex)
    rows = []
    for k, star_i, j, q, r in todo:
        t0 = time.time()
        kind = KINDS[k]
        mock_seed = seed * 1_000_003 + (((k * 1000 + star_i) * 100 + j) * 10 + q) * 100 + r   # study 77's draw
        t, y, sig, truth_nu = make_mock(inp, kind, star_i, sets[j], sig_list[q], mock_seed)
        numax = float(inp["numax_yu"][star_i])
        x_true = float(np.log10(numax / MICROHERTZ_PER_DAY)) if kind == "kepler" else float(np.log10(truth_nu))
        ok = sig < MASKED / 10
        star = StarData(t[ok], np.zeros(int(ok.sum()), int), y[ok], sig[ok])
        grid = ag.refine(CellEvaluator(star, GridPriors.from_seismic(sp)), xr, U_RANGE,
                         seeds=ag.periodogram_seeds(star.t, star.y, xr), seed_resolution=1.0 / float(np.ptp(star.t)),
                         max_cells=max_cells)
        p = x_posterior(grid, edges)
        centres = 0.5 * (edges[1:] + edges[:-1])
        b = int(np.clip(np.searchsorted(edges, x_true) - 1, 0, p.size - 1))
        ps = smooth_bins(p, smooth_dex / bin_dex)
        u = float(np.random.default_rng(mock_seed).random())                    # the randomized rank's draw
        mean = float(p @ centres)
        rows.append({"kind": k, "star": star_i, "set": j, "sigma": sig_list[q], "realization": r, "x_true": x_true,
                     "numax_yu": numax, "epochs": int(ok.sum()), "snr": float(np.std(star.y) / np.median(star.sigma)),
                     "rank": hpd_rank(p, b, u), "rank_smooth": hpd_rank(ps, b, u),
                     "post_median": float(centres[np.searchsorted(np.cumsum(p), 0.5)]),
                     "post_sd": float(np.sqrt(p @ (centres - mean) ** 2)), "peak_share": float(p.max()),
                     "cells": int(grid.n_cells), "seconds": time.time() - t0,
                     **({"p": p.astype(np.float32)} if likelihood else {})})
        print(f"{kind} star {star_i} {sets[j]}: rank {rows[-1]['rank']:.3f} (smoothed {rows[-1]['rank_smooth']:.3f}), "
              f"sd {rows[-1]['post_sd']:.3f} dex, {grid.n_cells} cells, {rows[-1]['seconds']:.0f} s", flush=True)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    table = {key: np.array([row[key] for row in rows]) for key in rows[0]} if rows else {"kind": np.zeros(0, int)}
    if likelihood:
        table["edges"] = edges
    tmp = ctx.output_dir / f"rows_{ctx.index:03d}.tmp.npz"
    np.savez(tmp, **table)
    tmp.replace(ctx.output_dir / f"rows_{ctx.index:03d}.npz")
    return {"mocks": len(rows)}


def u_posterior(grid, edges: np.ndarray) -> np.ndarray:
    """The posterior's mass per u bin, as ``x_posterior`` in x."""
    centres = 0.5 * (edges[1:] + edges[:-1])
    mass = np.exp(grid.log_mass - np.max(grid.log_mass))
    dens = mass / np.maximum(grid.u_hi - grid.u_lo, 1e-12)
    diff = np.zeros(centres.size + 1)
    np.add.at(diff, np.searchsorted(centres, grid.u_lo), dens)
    np.add.at(diff, np.searchsorted(centres, grid.u_hi), -dens)
    p = np.maximum(np.cumsum(diff)[:-1], 0.0)
    return p / max(p.sum(), 1e-300)


def cdf_rank(p: np.ndarray, edges: np.ndarray, value: float) -> float:
    """The posterior's mass below ``value`` (linear inside its bin): uniform on [0, 1] over mocks drawn from the prior
    when the posterior is calibrated (simulation-based calibration's rank, as a fraction)."""
    c = np.concatenate([[0.0], np.cumsum(p)])
    return float(np.interp(value, edges, c))


def prior_draw(rng, priors, x_range, u_range) -> dict:
    """One draw of every parameter the grid's inference integrates or scans, from the inference's own interim priors
    (``GridPriors``, the module docstring of ``grid_evaluator``): x and u uniform over the grid's box, log₁₀ Q uniform
    over ``q_range``, s uniform on [0, 1], ln A uniform over ``amplitude_range``."""
    x, u = rng.uniform(*x_range), rng.uniform(*u_range)
    log_q = rng.uniform(*np.log10(priors.q_range))
    return {"x": x, "u": u, "log_q": log_q, "s": rng.uniform(0.0, 1.0),
            "amplitude": float(np.exp(rng.uniform(*priors.u_range)))}


@task("sbc-coverage")
def sbc_coverage(ctx, mocks_file: str = "", n_mocks: int = 300, sigma: float = 0.004, seed: int = 103,
                 max_cells: int = 5000, bin_dex: float = 0.002, u_bins: int = 200, limit: int = 0, prior: str = ""):
    """Simulation-based calibration of the grid's posterior (study 103; lab notebook A66, check 3's sequel). Mock m of
    ``n_mocks`` (this index takes every N-th): every parameter drawn from the inference's own prior (``prior_draw``),
    the nested template's light curve simulated at those values on one of study 77's six DR4 epoch sets (its ``t_<set>``,
    drawn with the mock), white noise of ``sigma`` per epoch; then the same grid as study 93 (``CellEvaluator``,
    ``GridPriors``, ``adaptive_grid.refine`` over the same box) and the truth's rank in the posterior's marginals of x
    and u (``cdf_rank``), and its highest-density rank in x (study 93's). Calibrated inference: every rank uniform, in
    every S/N third. Writes ``rows_<i>.npz`` with the binned posteriors (``p_x``, ``p_u``) and their edges."""
    from ..star_inference import adaptive_grid as ag
    from ..star_inference.grid_evaluator import CellEvaluator, GridPriors
    from ..star_inference.signal_models import NestedTemplate
    from ..star_inference.star_likelihood import StarData
    from ..star_inference.star_stage import U_RANGE
    from ..stars.seismic_prior import seismic_prior
    from ..stars.solar_like import large_separation
    if not mocks_file:
        raise ValueError("sbc-coverage needs --mocks-file (study 77's mocks.npz, for its epoch sets)")
    sp = seismic_prior(prior)
    xr = sp.core_x
    inp = load_input(_path(ctx, mocks_file))
    sets = [str(s) for s in inp["sets"]]
    priors = GridPriors.from_seismic(sp)
    model = NestedTemplate()
    x_edges = np.arange(xr[0], xr[1] + bin_dex, bin_dex)
    u_edges = np.linspace(U_RANGE[0], U_RANGE[1], u_bins + 1)
    todo = list(range(n_mocks))[ctx.index::ctx.count][:limit if limit > 0 else None]
    rows = []
    for m in todo:
        t0 = time.time()
        rng = np.random.default_rng(seed * 1_000_003 + m)
        d = prior_draw(rng, priors, xr, U_RANGE)
        j = int(rng.integers(len(sets)))
        t = np.asarray(inp[f"t_{sets[j]}"], float)
        nu_c = 10 ** d["x"]
        c = nu_c / 10 ** d["u"] / float(large_separation(nu_c))
        kernel = model.kernel((nu_c, nu_c / 10 ** d["log_q"], d["s"], c), d["amplitude"])
        K = _kernel_matrix(kernel, t)
        L = np.linalg.cholesky(K + 1e-12 * np.eye(t.size))
        y = L @ rng.standard_normal(t.size) + sigma * rng.standard_normal(t.size)
        sig = np.full(t.size, sigma)
        star = StarData(t, np.zeros(t.size, int), y, sig)
        grid = ag.refine(CellEvaluator(star, priors), xr, U_RANGE,
                         seeds=ag.periodogram_seeds(star.t, star.y, xr), seed_resolution=1.0 / float(np.ptp(star.t)),
                         max_cells=max_cells)
        px, pu = x_posterior(grid, x_edges), u_posterior(grid, u_edges)
        b = int(np.clip(np.searchsorted(x_edges, d["x"]) - 1, 0, px.size - 1))
        centres = 0.5 * (x_edges[1:] + x_edges[:-1])
        rows.append({"mock": m, "set": j, **{f"true_{k}": v for k, v in d.items()},
                     "snr": float(d["amplitude"] / sigma), "snr_data": float(np.std(y) / sigma),
                     "rank_x": cdf_rank(px, x_edges, d["x"]), "rank_u": cdf_rank(pu, u_edges, d["u"]),
                     "hpd_x": hpd_rank(px, b, float(rng.random())),
                     "post_median_x": float(centres[np.searchsorted(np.cumsum(px), 0.5)]),
                     "cells": int(grid.n_cells), "seconds": time.time() - t0,
                     "p_x": px.astype(np.float32), "p_u": pu.astype(np.float32)})
        print(f"mock {m}: x {d['x']:.2f} rank {rows[-1]['rank_x']:.3f}, u rank {rows[-1]['rank_u']:.3f}, "
              f"S/N {rows[-1]['snr']:.2f}, {grid.n_cells} cells, {rows[-1]['seconds']:.0f} s", flush=True)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    table = {key: np.array([row[key] for row in rows]) for key in rows[0]} if rows else {"mock": np.zeros(0, int)}
    table.update(edges=x_edges, u_edges=u_edges)
    table["kind"] = np.full(len(rows), -1)                     # template-injection-summary keys its shards on "kind"
    tmp = ctx.output_dir / f"rows_{ctx.index:03d}.tmp.npz"
    np.savez(tmp, **table)
    tmp.replace(ctx.output_dir / f"rows_{ctx.index:03d}.npz")
    return {"mocks": len(rows)}


def _kernel_matrix(kernel, t) -> np.ndarray:
    """K_ij = k(|t_i − t_j|) of a tinygp kernel on epochs t."""
    from ..star_inference.signal_models import kernel_values
    tau = np.abs(t[:, None] - t[None, :])
    return np.asarray(kernel_values(kernel, tau.ravel()), float).reshape(tau.shape)
