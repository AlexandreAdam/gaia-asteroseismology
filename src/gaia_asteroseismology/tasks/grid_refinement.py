"""The adaptive grid on simulated T1 stars with the real evaluator, against a far stricter reference run (study 45;
lab notebook A41).

* ``grid-refine``: index i refines star i of the study's selection (``select_star``) twice with the cell evaluator
  (``grid_evaluator.CellEvaluator``: the amplitude by Laplace with the outlier EM re-run at Â, ``n_q`` nodes in log Q,
  ``n_s`` Lobatto nodes in s), seeds from the periodogram and ``seed_resolution`` = 1/T:

  - the **grid**: ``adaptive_grid.refine`` with its defaults (what the pipeline will run);
  - the **reference**: every column that matters refined in u (``flat_tol`` = 0), reach 25 nats, ``tol`` 0.25 nat,
    ``mass_tol`` 10⁻⁴, no stop at the population's resolution, up to ``reference_cells`` cells or
    ``reference_minutes``.

  Each star's term in the population fit, log I(Λ) = log Σ_cells ∫_cell L p_Λ dy (``adaptive_grid.integrate``), is
  computed for both on a grid of population densities around the star's truth,

      p_Λ(x, u) = N(x; x* + o_x, w_x²) N(x − u; d* + o_d, w_d²),      x = log₁₀ ν_c,  x − u = log₁₀ Δν,

  o_x over ``offsets_x`` (dex), o_d over ``offsets_d``, w_x = 0.05 and w_d = 0.02 dex (the scaling relation's
  scatter). Writes ``star_<i>.npz``: both grids' cells, coarse maps, histories and terms, and the star's truth.
* ``grid-summary --from-stage S --from-count N``: every ``star_<i>.npz`` into ``grids.npz`` (the grids' cells in single
  precision; the references' bounds and masses only) and ``summary.json`` (one row per star): what is fetched.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``x``, ``u``        x, u        log₁₀ ν_c and log₁₀ n, n = ν_c/Δν
``offsets_x``       o_x         the population density's shifts in log ν_c from the truth [dex]
``offsets_d``       o_d         its shifts in log Δν from the truth [dex]
``terms``           log I(Λ)    the star's term for each population density
``snr``             —           the signal-to-noise A/median σ
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A41, "The grid's refinement".
"""
from __future__ import annotations

import functools
import json
import time

import numpy as np

from ..star_inference.star_stage import COARSE_CELLS, U_RANGE
from ..stars.seismic_prior import seismic_prior
from .registry import task

WIDTH_X, WIDTH_D = 0.05, 0.02
FLOW_FORMS = "none,tmpd,noised,dps,matched"     # the guided flow's arms (A53)
FLOW_ARMS = {"none": "flow", "tmpd": "tmpd", "noised": "noised", "dps": "dps", "matched": "matched", "mix": "mix"}
FLOW_BATCH = 1024                               # the guided flow's draws compiled per batch
A40_STARS = 8


def _library():
    from ..simulation.epoch_library import build_epoch_library
    return build_epoch_library(300, np.random.default_rng(5), split_seed=2026)


def select_star(i: int, n_stars: int, snr_lo: float = 0.05, snr_hi: float = 30.0, n_draw: int = 3000, *, prior: str):
    """Star i of the selection: the first eight are lab notebook A40's (400 validation draws of seed 5, in T1's
    domain, nearest to S/N 0.3 … 30 log-spaced); the others are ``n_stars`` − 8 more (``n_draw`` draws of seed 6, in
    T1's domain, nearest to S/N ``snr_lo`` … ``snr_hi`` log-spaced, each star once). G band only, the outlier
    mixture of the reference likelihood; drawn from the training prior of version ``prior``. Returns (S/N, θ (7,),
    StarData)."""
    from ..amortized.domain import T1_BOX as T1  # the simulated box (2026-12-02)
    from ..amortized.domain import in_domain, observables
    from ..amortized.stream import challenge_config, draw_stars, stream_rng
    from ..simulation.template_prior import TemplatePrior
    from ..star_inference.evidence_pipeline import star_data
    from ..star_inference.instrument_model import likelihood_instrument
    a40 = i < A40_STARS
    n, seed = (400, 5) if a40 else (n_draw, 6)
    tokens, lcf, _ = draw_stars(n, stream_rng(seed, "validation", 0), library=_library(), split="validation",
                                prior=TemplatePrior.from_seismic(seismic_prior(prior)))
    snr = np.array([t.theta[0] / np.median(t.values[:, 1]) for t in tokens])
    ok = np.flatnonzero(in_domain(observables(tokens), T1))
    targets = np.geomspace(0.3, 30, A40_STARS) if a40 else np.geomspace(snr_lo, snr_hi, n_stars - A40_STARS)
    j = i if a40 else i - A40_STARS
    if a40:
        k = ok[np.argmin(np.abs(np.log(snr[ok]) - np.log(targets[j])))]
    else:                                                    # nearest unused, in order of the targets
        used, k = set(), None
        for t in targets[:j + 1]:
            free = np.array([q for q in ok if q not in used and snr[q] > 0])
            k = free[np.argmin(np.abs(np.log(snr[free]) - np.log(t)))]
            used.add(int(k))
    inst = likelihood_instrument(challenge_config(1).outlier_rate)
    star = star_data(lcf.lightcurves[k], lcf.sources[k], instrument=inst, bands=("G",))
    return float(snr[k]), np.asarray(tokens[k].theta, float), star


ARMS = {"grid": {}, "cap5k": {"max_cells": 5000}, "settled": {"settle_tol": 0.01, "settle_rounds": 2}}
# the LSP branch's keys kept by the terms-only summary besides the terms
LSP_KEEP = ("z", "log_weights", "phi_bar", "se", "ess_population")
# The gold sample's LSP stars (study 84, lab notebook A54 "v3"): physical, with a few adversarial. OGLE_LOG_RATIO is the
# quantiles 0, 5, ..., 100 % of log₁₀(σ_L/σ_osc) over study 73's 300 N+L fits of OGLE-III LMC giants (T1's luminosities;
# the band cancels in the ratio): median 0.37, 5 % above 1. Position j of a cell is adversarial when j % 6 == 1 (one star
# in six: the next in draw order with σ_L/A > 3, the training prior's strong LSPs); every other position takes the cell's
# unused star nearest in log ratio to OGLE's quantile u_m (the m-th physical position, u the base-2 van der Corput
# sequence 1/2, 1/4, 3/4, 1/8, ...): any count fills OGLE's distribution evenly and contains every smaller count.
OGLE_LOG_RATIO = (-3.176, -1.921, -1.094, -0.774, -0.700, -0.643, -0.594, -0.545, -0.518, -0.475, -0.437, -0.388,
                  -0.341, -0.292, -0.253, -0.222, -0.188, -0.137, -0.084, -0.004, 0.551)
ADVERSARIAL_EVERY, ADVERSARIAL_AT, ADVERSARIAL_RATIO = 6, 1, 3.0


def stratum_slot(i: int, per_stratum) -> tuple[int, int]:
    """(stratum k, position j in it) of star i: ``per_stratum`` an int (equal strata, k = i // per_stratum) or one count
    per stratum (the strata in order, each filled before the next): the first stars of each stratum are the same
    whatever the counts, so a larger selection contains a smaller one."""
    if isinstance(per_stratum, int):
        return divmod(i, per_stratum)
    edges = np.cumsum([0, *per_stratum])
    if i >= edges[-1]:
        raise ValueError(f"star {i}: only {edges[-1]} stars in strata of {list(per_stratum)}")
    k = int(np.searchsorted(edges, i, side="right") - 1)
    return k, int(i - edges[k])


@functools.lru_cache(maxsize=4)
def selection_pool(n_draw: int = 6000, seed: int = 55, lsp: bool = False, donors: str = "", donor_kind: str = "", *,
                   prior: str):
    """The stratified selections' pool: ``n_draw`` validation draws of ``seed`` (the training prior, the small epoch
    library's validation positions), each star's S/N (A / median σ over its rows), whether it is in T1's domain, and its
    number of G epochs. ``lsp``: every star drawn with a long secondary period from the training prior's
    (``TemplatePrior(lsp=True)``: σ_L from 10⁻⁴ to 0.5, uniform in log in its core), the one model's stars (gold's LSP
    cells). ``donors``, ``donor_kind``: the out-of-distribution pool (study 104): each star's signal a Kepler giant's
    (``simulation.donor_signals``: its light curve, "kepler", or its model N, "N", at the amplitude the training prior
    draws), the rows Kepler cannot give dropped (``donor_rows``); ``donors`` the donors' file (absolute). Computed once
    per process. ``prior``: the training prior's version (``stars.seismic_prior``)."""
    from ..amortized.domain import T1_BOX as T1  # the simulated box (2026-12-02)
    from ..amortized.domain import in_domain, observables
    from ..amortized.stream import draw_stars, stream_rng
    from ..simulation.template_prior import TemplatePrior
    base = TemplatePrior.from_seismic(seismic_prior(prior), lsp)
    if donors:
        tokens, lcf = donor_pool(n_draw, seed, donors, donor_kind, base)
    else:
        tokens, lcf, _ = draw_stars(n_draw, stream_rng(seed, "validation", 0), library=_library(), split="validation",
                                    prior=base)
    snr = np.array([t.theta[0] / np.median(t.values[:, 1]) for t in tokens])
    ok = in_domain(observables(tokens), T1)
    g_epochs = np.array([int(np.sum(t.values[:, 2] > 0.5)) for t in tokens])
    return tokens, lcf, snr, ok, g_epochs


def project_path(ctx, path: str) -> str:
    """``path`` as an absolute path: relative ones under the project's folder (the results root's parent); "" kept."""
    from pathlib import Path
    if not path:
        return ""
    return str(Path(path) if Path(path).is_absolute() else Path(ctx.output_root).parent / path)


def donor_rows(rows: dict) -> dict:
    """A challenge's rows without those whose value is missing (a donor's light curve has no point there)."""
    keep = np.isfinite(np.asarray(rows["value"], float))
    return {k: np.asarray(v)[keep] for k, v in rows.items()}


def donor_pool(n_draw: int, seed: int, donors: str, donor_kind: str, base):
    """The out-of-distribution pool's tokens and light-curve file (``selection_pool``): the gold pool's draws (same
    library, split and seed) with each star's signal a donor's, its missing rows dropped before tokens are made; ``base``
    the training prior the donors' amplitudes are drawn from."""
    import dataclasses

    from ..amortized.stream import challenge_config, draw_tokens, stream_rng
    from ..simulation.donor_signals import DonorPrior, Donors
    from ..validation.self_challenge import draw_challenge
    prior = DonorPrior(Donors.from_npz(donors), donor_kind, base)
    challenge = draw_challenge(challenge_config(n_draw, library=_library(), split="validation", prior=prior),
                               stream_rng(seed, "validation", 0))
    challenge = dataclasses.replace(challenge, rows=donor_rows(challenge.rows))
    return draw_tokens(challenge, with_file=True)


def selection_index(i: int, edges, per_stratum, n_draw: int = 6000, seed: int = 55, epoch_edges=None,
                    lsp: bool = False, donors: str = "", donor_kind: str = "", *, prior: str):
    """(the pool index q, the cell k, the position j) of star i of a stratified selection: cell k and position j from
    ``stratum_slot``; without ``epoch_edges`` the cells are the S/N strata of ``edges``; with them (study 70 v2, lab
    notebook A62: the sampling decides what a star can tell), the cells are (epoch stratum e, S/N stratum), e-major,
    k = e × (len(edges) − 1) + the S/N stratum, the epochs counted in G. The j-th star of the cell in draw order.
    ``lsp``: the pool of stars with an LSP (``selection_pool``), the cell's stars picked so that their LSPs follow
    OGLE's giants, one in six adversarial (``lsp_order``) instead of in draw order."""
    tokens, _, snr, ok, g = selection_pool(n_draw, seed, lsp, donors, donor_kind, prior=prior)
    k, j = stratum_slot(i, per_stratum)
    n_snr = len(edges) - 1
    e, ks = divmod(k, n_snr) if epoch_edges is not None else (0, k)
    if ks >= n_snr or (epoch_edges is not None and e >= len(epoch_edges) - 1):
        raise ValueError(f"star {i}: cell {k} beyond the strata")
    mask = ok & (snr >= edges[ks]) & (snr < edges[ks + 1])
    if epoch_edges is not None:
        mask &= (g >= epoch_edges[e]) & (g < epoch_edges[e + 1])
    pool = np.flatnonzero(mask)
    if j >= pool.size:
        raise ValueError(f"cell {k} has {pool.size} stars in {n_draw} draws, fewer than {j + 1}")
    if lsp:                                          # physical LSPs, a few adversarial (lsp_order)
        ratio = np.array([tokens[q].theta[7] / tokens[q].theta[0] for q in pool])
        return int(pool[lsp_order(np.log10(ratio), j + 1)[j]]), int(k), int(j)
    return int(pool[j]), int(k), int(j)


def van_der_corput(m: int) -> float:
    """The m-th point (m ≥ 0) of the base-2 van der Corput sequence: 1/2, 1/4, 3/4, 1/8, 5/8, ..."""
    u, f, n = 0.0, 0.5, m + 1
    while n:
        n, b = divmod(n, 2)
        u += f * b
        f /= 2
    return u


def lsp_role(j: int) -> str:
    """A cell's position j in the gold sample's LSP cells: ``adversarial`` or ``physical`` (OGLE_LOG_RATIO's note)."""
    return "adversarial" if j % ADVERSARIAL_EVERY == ADVERSARIAL_AT else "physical"


def lsp_order(log_ratio, n: int) -> list[int]:
    """The first n picks of a cell whose stars (in draw order) have log₁₀(σ_L/A) ``log_ratio``: position j adversarial or
    physical (``lsp_role``), each pick among the stars not yet picked, ties to the earlier draw."""
    log_ratio = np.asarray(log_ratio, float)
    used = np.zeros(log_ratio.size, bool)
    grid = np.linspace(0.0, 1.0, len(OGLE_LOG_RATIO))
    out, m = [], 0
    for j in range(n):
        if lsp_role(j) == "adversarial":
            free = np.flatnonzero(~used & (log_ratio > np.log10(ADVERSARIAL_RATIO)))
            if free.size == 0:
                raise ValueError(f"position {j}: no star left with an LSP above {ADVERSARIAL_RATIO} times its oscillation")
            pick = int(free[0])
        else:
            free = np.flatnonzero(~used)
            if free.size == 0:
                raise ValueError(f"position {j}: no star left")
            target = np.interp(van_der_corput(m), grid, OGLE_LOG_RATIO)
            pick = int(free[np.argmin(np.abs(log_ratio[free] - target))])
            m += 1
        used[pick] = True
        out.append(pick)
    return out


def select_stratified(i: int, edges, per_stratum, n_draw: int = 6000, seed: int = 55, epoch_edges=None,
                      lsp: bool = False, donors: str = "", donor_kind: str = "", *, prior: str):
    """Star i of a stratified selection (T1.15 (b); ``selection_index``): S/N strata of ``edges``, and with
    ``epoch_edges`` also strata of the number of G epochs; ``per_stratum`` a count for every cell, or one per cell; the
    j-th star of its cell among ``n_draw`` validation draws of ``seed`` kept in T1's domain, in draw order (so a cell's
    stars are T1's own mix of ν_max and Q). G band only, the outlier mixture of the reference likelihood. Returns (S/N,
    θ (7,), StarData, cell, the star's tokens for a network head)."""
    from ..amortized.stream import challenge_config
    from ..star_inference.evidence_pipeline import star_data
    from ..star_inference.instrument_model import likelihood_instrument
    tokens, lcf, snr, _, _ = selection_pool(n_draw, seed, lsp, donors, donor_kind, prior=prior)
    q, k, _ = selection_index(i, edges, per_stratum, n_draw, seed, epoch_edges, lsp, donors, donor_kind, prior=prior)
    inst = likelihood_instrument(challenge_config(1).outlier_rate)
    star = star_data(lcf.lightcurves[q], lcf.sources[q], instrument=inst, bands=("G",))
    return float(snr[q]), np.asarray(tokens[q].theta, float), star, int(k), tokens[q]


def population_gaussian(theta, ox: float = 0.0, oy: float = 0.0):
    """The population density at offsets (o_x, o_d) as a Gaussian in (x, x − u) = (log₁₀ ν_c, log₁₀ Δν): its mean and
    covariance (``population_densities``' densities, for the population-informed proposal)."""
    from ..stars.solar_like import large_separation
    x_true = float(np.log10(theta[1]))
    d_true = float(np.log10(theta[4] * large_separation(theta[1])))
    return np.array([x_true + ox, d_true + oy]), np.diag([WIDTH_X**2, WIDTH_D**2])


def population_densities(theta, offsets_x, offsets_d):
    """The grid of population densities around the truth (module docstring): a list of (o_x, o_d, log p(x, u))."""
    from ..stars.solar_like import large_separation
    x_true = float(np.log10(theta[1]))
    d_true = float(np.log10(theta[4] * large_separation(theta[1])))
    norm = np.log(2 * np.pi * WIDTH_X * WIDTH_D)

    def make(ox, od):
        return lambda x, u: (-0.5 * ((x - x_true - ox) / WIDTH_X) ** 2 - 0.5 * ((x - u - d_true - od) / WIDTH_D) ** 2
                             - norm)
    return [(ox, od, make(ox, od)) for ox in offsets_x for od in offsets_d]


def _grid_arrays(prefix, g, full=True):
    out = {f"{prefix}/{k}": getattr(g, k) for k in ("x_lo", "x_hi", "u_lo", "u_hi", "log_mass")}
    out[f"{prefix}/log_like"] = g.log_like
    out[f"{prefix}/coarse"] = g.coarse
    out[f"{prefix}/x_edges"], out[f"{prefix}/u_edges"] = g.x_edges, g.u_edges
    if full:
        for k, v in g.extra.items():
            out[f"{prefix}/extra/{k}"] = v
    return out


def _grid_row(g, seconds):
    return {"representation": g.representation, "cells": g.n_cells, "evaluations": g.n_evaluations,
            "rounds": g.n_rounds, "cap": g.hit_cap, "floor": g.hit_floor, "time": g.hit_time, "settled": g.settled,
            "columns_2d": g.columns_2d, "log_z": g.log_evidence, "seconds": seconds, "history": g.history}


def _progress_line(name, h):
    return (f"{name}: {h['cells']} cells, {h['split']} split, {h['evaluations']} evaluations, {h['seconds']:.0f} s, "
            f"{1e3 * h['rate']:.1f} ms per evaluation, log Z {h['log_z']:.2f}")


def _save(ctx, arrays):
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    tmp = ctx.output_dir / f"star_{ctx.index:03d}.tmp.npz"
    np.savez(tmp, **arrays)
    tmp.replace(ctx.output_dir / f"star_{ctx.index:03d}.npz")


def _inject_lsp(star, theta, spec, seed):
    """The star with an LSP added: an SHO draw of rms ratio × θ's amplitude, period and quality from ``spec``."""
    import dataclasses

    from ..validation.misspecification import sho_covariance
    ratio, period, quality = spec
    sigma = ratio * float(theta[0])
    K = np.asarray(sho_covariance(star.t, [(sigma, 1.0 / period, quality)]))
    draw = np.random.default_rng(seed).multivariate_normal(np.zeros(star.t.size), K + 1e-14 * np.eye(star.t.size))
    return dataclasses.replace(star, y=star.y + draw), {"sigma": sigma, "period": period, "quality": quality}


def _lsp_branch(star, priors, chunk, g_a, kw, n_points, dens, out, rows, one, seeds, baseline, bands=1, x_range=None,
                tie=5.0, merge=1.0):
    """The star's model with its LSP (T1.13; ``grid_refine``'s docstring): ``star_stage.lsp_grid`` (the references among
    ``bands`` bands of x, those within ``tie`` nats kept unless their LSP is within ``merge`` nats of a kept
    one's, one grid each), its reference pass ``g_a`` (a template-only
    arm's grid, also kept for comparison) or, without one, a coarse template-only pass (its cells not kept)."""
    from ..star_inference import adaptive_grid as ag
    from ..star_inference import lsp_marginal as lm
    from ..star_inference.grid_evaluator import CellEvaluator
    from ..star_inference.star_stage import lsp_grid, star_grid
    t0 = time.time()
    compare = g_a is not None
    if not compare:
        g_a = ag.refine(CellEvaluator(star, priors, chunk=chunk), x_range, U_RANGE, seeds=seeds,
                        seed_resolution=1 / baseline, max_cells=COARSE_CELLS)
    refine_kw = {**kw, "seeds": seeds, "seed_resolution": 1 / baseline}
    res = lsp_grid(star, priors, g_a, refine_kw, x_range, U_RANGE, bands, tie, n_points, chunk, merge)
    m, ev_l = res["refs"][0], res["evaluator"]
    dist = np.hypot((g_a.x_lo + g_a.x_hi) / 2 - m.cell[0], (g_a.u_lo + g_a.u_hi) / 2 - m.cell[1])
    top = [((g_a.x_lo[i] + g_a.x_hi[i]) / 2, (g_a.u_lo[i] + g_a.u_hi[i]) / 2) for i in np.argsort(dist)[1:6]]
    shifts, below = lm.separability(ev_l, m, top) if top else (np.zeros(0), np.zeros(0))
    seconds = time.time() - t0
    g = star_grid(res["cells"], res["u_edges"])
    rows["lsp"] = {**_grid_row(res["grids"][0], seconds), "cells": int(res["cells"]["log_mass"].size),
                   "log_z": float(np.logaddexp.reduce(res["cells"]["log_mass"])),
                   "time": any(gr.hit_time for gr in res["grids"]),
                   "log_k": m.log_k, "ess": m.ess, "marginal_seconds": seconds,
                   "separability_error": lm.separability_error(shifts, below), "phi_bar": m.phi_bar.tolist(),
                   "references": [[float(r.cell[0]), float(r.log_k), float(r.log_z_ref)] for r in res["refs"]],
                   "candidates": res["candidates"]}
    out.update({f"lsp/{k}": res["cells"][k] for k in ("x_lo", "x_hi", "u_lo", "u_hi", "log_mass", "u_profile")})
    out["lsp/u_edges"] = res["u_edges"]
    out["lsp/terms"] = np.array([ag.integrate(g, lp) for _, _, lp in dens])     # log K inside each cell's mass
    out["lsp/z"], out["lsp/log_weights"], out["lsp/phi_bar"] = res["z"], res["log_weights"], m.phi_bar
    if compare:                     # a diagnostic only (one model since 2026-11-24): the LSP's evidence over none
        rows["lsp"]["log_evidence_ratio"] = float(rows["lsp"]["log_z"] - np.logaddexp.reduce(g_a.log_mass))
    print(f"lsp: {len(res['refs'])} reference(s) at x {[round(float(r.cell[0]), 2) for r in res['refs']]}, "
          f"σ_L {m.phi_bar[0]:.2g}, period {1 / m.phi_bar[1]:.0f} d, ESS {m.ess:.0f}", flush=True)


def _random_arms(ctx, star, token, priors, chunk, head, head_draws, head_steps, is_draws, hybrid_cells, hybrid_draws,
                 baseline, budget, seed, dens, out, rows, head_widths="", width_draws=4096, pop_draws="",
                 pop_pilot="0,0", theta=None, x_range=None, guided_draws="", guided_form="noised", flow_draws="",
                 flow_forms=FLOW_FORMS, temper_particles=0, temper_seed=FLOW_BATCH):
    """T1.15 (c)'s importance-sampling and hybrid arms (``grid_refine``'s docstring)."""
    from pathlib import Path

    import jax

    from ..amortized import guided_flow as gf
    from ..amortized import importance_terms as it
    from ..amortized import population_guidance as pg
    from ..amortized.checkpoints import load_portable
    from ..amortized.stream import pack
    from ..star_inference import adaptive_grid as ag
    from ..star_inference.grid_evaluator import BATCH_LADDER, CellEvaluator
    if token is None:
        raise ValueError("the random arms need a stratified star (--strata): the head reads its tokens")
    path = Path(head) if Path(head).is_absolute() else Path(ctx.output_root).parent / head

    models = {}

    def model_of(file):
        if file not in models:
            model, _ = load_portable(file)
            if "dnu_factor" not in model.space.names or "shape" not in model.space.names:
                raise ValueError(f"{file} is not a template head (it infers {model.space.names}): train with --template")
            models[file] = model
        return models[file]

    def head_draws_of(file, extra=None):
        draws = model_of(file).sample(pack([token]), jax.random.PRNGKey(seed), head_draws, steps=head_steps,
                                      method="heun", extra_score=extra)
        zh = it.z_of_theta(*(np.asarray(draws[n])[0] for n in ("frequency", "linewidth", "shape", "dnu_factor")))
        return zh[np.all(np.isfinite(zh), axis=1)]

    def guidance(z_unguided):
        model = model_of(path)
        mean, cov = population_gaussian(theta, *(float(v) for v in pop_pilot.split(",")))
        return pg.extra_score(model.space, model.head.sde, mean, cov, guided_form,
                              post_pairs=pg.phi_pair_of_z(model.space, z_unguided))

    # warm-up: every compiled shape before any arm is timed (study 59's times had to be rebuilt around compilation;
    # study 55's first arm paid it): the head's sampler, guided too, and the likelihood at each batch size used
    z_head = head_draws_of(path)
    if guided_draws:
        head_draws_of(path, guidance(z_head))
    ev = CellEvaluator(star, priors, chunk=chunk)
    box = it.Box.of(x_range, U_RANGE, priors.q_range)
    sizes = {int(v) for lst in (is_draws, pop_draws, guided_draws) for v in lst.split(",") if v.strip()}
    sizes |= {width_draws} if head_widths else set()
    sizes |= {hybrid_draws} if hybrid_cells else set()
    flow_ks = [int(v) for v in flow_draws.split(",") if v.strip()]
    sizes |= set(flow_ks)
    sizes |= {temper_particles, temper_seed, 256} if temper_particles else set()   # T's subsets pad to 256
    for size in sorted({next((b for b in BATCH_LADDER if b >= k), k) for k in sizes}):
        ev.likelihoods(it.theta_of_z(it.head_proposal(z_head, box).sample(size, np.random.default_rng(0))))
    forms = [f.strip() for f in flow_forms.split(",") if f.strip()] if flow_ks else []
    if forms or temper_particles:
        model = model_of(path)
        encoding = model.encoder.encode(pack([token]))[0]
        mean, cov = population_gaussian(theta, *(float(v) for v in pop_pilot.split(",")))
        pairs = pg.phi_pair_of_z(model.space, z_head)
        guides = {f: gf.guidance(f, model.space, model.head.sde, mean, cov, post_pairs=pairs)
                  for f in set(forms) | ({"tmpd"} if temper_particles else set())}

        def flow_draws_of(guide, k, key):
            """k draws of the guided flow and their exact densities, in batches of at most FLOW_BATCH (one compiled
            shape), carried to z."""
            phis, lqs = [], []
            for b in range(0, k, FLOW_BATCH):
                n = min(FLOW_BATCH, k - b)
                p, lq = gf.sample_with_density(model.head, encoding, guide, jax.random.fold_in(key, b), n, head_steps)
                phis.append(np.asarray(p))
                lqs.append(np.asarray(lq))
            return gf.to_z(model.space, np.concatenate(phis), np.concatenate(lqs))
        seed_ks = flow_ks + ([temper_seed] if temper_particles else [])
        for f in guides:                                                  # warm-up: each guidance's compiled shapes
            for n in sorted({min(FLOW_BATCH, k) for k in seed_ks} | {k % FLOW_BATCH for k in seed_ks if k % FLOW_BATCH}):
                gf.sample_with_density(model.head, encoding, guides[f], jax.random.PRNGKey(0), n, head_steps)
    t0 = time.time()
    z_head = head_draws_of(path)
    head_seconds = time.time() - t0
    densities = [lp for _, _, lp in dens]
    rng = np.random.default_rng(seed)
    out["head/z"] = z_head
    print(f"head: {len(z_head)} draws in {head_seconds:.0f} s", flush=True)

    def record(name, r, seconds, cells=0, capped=False):
        out[f"{name}/terms"], out[f"{name}/se"] = r.terms, r.se
        out[f"{name}/ess_population"] = r.ess_population
        rows[name] = {"seconds": seconds, "cells": cells, "time": capped, "cap": False, "representation": "draws",
                      "evaluations": r.n_evaluations, "ess": r.ess, "k_hat": r.k_hat, "log_z": r.log_z,
                      "se_max": float(np.max(r.se)), "head_seconds": head_seconds}
        print(f"{name}: log Z {r.log_z:.2f}, ESS {r.ess:.0f}, k̂ {r.k_hat:.2f}, se ≤ {np.max(r.se):.3f} nat, "
              f"{seconds:.0f} s", flush=True)

    for k in (int(v) for v in is_draws.split(",") if v.strip()):
        t0 = time.time()
        r = it.estimate(ev, it.head_proposal(z_head, box), box, k, densities, rng)
        record(f"is{k}", r, time.time() - t0 + head_seconds)
    if pop_draws:
        mean, cov = population_gaussian(theta, *(float(v) for v in pop_pilot.split(",")))
        proposal = it.population_proposal(z_head, box, mean, cov)
        for k in (int(v) for v in pop_draws.split(",") if v.strip()):
            t0 = time.time()
            r = it.estimate(ev, proposal, box, k, densities, rng)
            record(f"pop{k}", r, time.time() - t0 + head_seconds)
    if guided_draws:
        t0 = time.time()
        z_guided = head_draws_of(path, guidance(z_head))
        guided_seconds = time.time() - t0
        out["guided/z"] = z_guided
        proposal = it.guided_proposal(z_guided, z_head, box)
        for k in (int(v) for v in guided_draws.split(",") if v.strip()):
            t0 = time.time()
            r = it.estimate(ev, proposal, box, k, densities, rng)
            record(f"guided{k}", r, time.time() - t0 + head_seconds + guided_seconds)
    for f in forms:
        for k in flow_ks:
            t0 = time.time()
            zf, lqz = flow_draws_of(guides[f], k, jax.random.PRNGKey(seed + 7))
            r = it.estimate_from_draws(ev, zf, lqz, box, densities)
            name = f"{FLOW_ARMS[f]}{k}"
            record(name, r, time.time() - t0)
            rows[name]["head_seconds"] = 0.0
    if temper_particles:
        t0 = time.time()
        zf, lqz = flow_draws_of(guides["tmpd"], temper_seed, jax.random.PRNGKey(seed + 11))
        pilot = population_densities(theta, [float(v) for v in pop_pilot.split(",")][:1],
                                     [float(v) for v in pop_pilot.split(",")][1:])[0][2]
        r = it.tempered_terms(ev, zf, lqz, box, densities, pilot, rng, n=temper_particles)
        name = f"temper{temper_particles}"
        out[f"{name}/terms"], out[f"{name}/se"], out[f"{name}/ess_population"] = r.terms, r.se, r.ess_population
        rows[name] = {"seconds": time.time() - t0, "cells": 0, "time": False, "cap": False, "representation": "draws",
                      "evaluations": r.n_evaluations, "ess": float(temper_particles), "k_hat": float("nan"),
                      "log_z": r.log_z, "se_max": float(np.max(r.se)), "head_seconds": 0.0, "stages": r.stages,
                      "acceptance": r.acceptance, "seed_draws": temper_seed}
        print(f"{name}: log Z {r.log_z:.2f}, {r.stages} stages, {r.n_evaluations} likelihoods, acceptance "
              f"{r.acceptance:.2f}, {rows[name]['seconds']:.0f} s", flush=True)
    for sigma in (v.strip() for v in head_widths.split(",") if v.strip()):
        t0 = time.time()
        z_w = head_draws_of(path.parent / f"model_{float(sigma):g}.eqx")
        seconds = time.time() - t0
        r = it.estimate(ev, it.head_proposal(z_w, box), box, width_draws, densities, rng)
        record(f"w{float(sigma):g}", r, time.time() - t0)
        rows[f"w{float(sigma):g}"]["head_seconds"] = seconds
    for c in (int(v) for v in hybrid_cells.split(",") if v.strip()):
        t0 = time.time()
        g = ag.refine(ev, x_range, U_RANGE, seeds=it.head_seeds(z_head), seed_resolution=1 / baseline,
                      **{**budget, "max_cells": c})
        r = it.estimate(ev, it.hybrid_proposal(g, z_head, box), box, hybrid_draws, densities, rng)
        record(f"hybrid{c}", r, time.time() - t0 + head_seconds, cells=g.n_cells, capped=bool(g.hit_time))


@task("grid-refine")
def grid_refine(ctx, stars: str = "", n_stars: int = 64, snr_lo: float = 0.05, snr_hi: float = 30.0,
                n_draw: int = 3000, n_q: int = 9, n_s: int = 7, refits: int = 1, max_cells: int = 20_000,
                grid_minutes: float = 0.0, no_reference: bool = False, reference_cells: int = 200_000,
                reference_minutes: float = 90.0,
                offsets_x: str = "-0.3,-0.2,-0.1,-0.05,0,0.05,0.1,0.2,0.3", offsets_d: str = "-0.04,0,0.04",
                chunk: int = 16384, arms: str = "grid", strata: str = "", per_stratum: int = 12, seed: int = 55,
                epoch_strata: str = "",
                lsp_branch: bool = False, inject_lsp: str = "", lsp_points: int = 256, head: str = "",
                head_draws: int = 512, head_steps: int = 32, is_draws: str = "", hybrid_cells: str = "",
                hybrid_draws: int = 4096, head_widths: str = "", width_draws: int = 4096, pop_draws: str = "",
                pop_pilot: str = "0,0", lsp_bands: int = 1, lsp_tie: float = 5.0, lsp_merge: float = 1.0,
                x_range: str = "", guided_draws: str = "", guided_form: str = "noised", flow_draws: str = "",
                flow_forms: str = FLOW_FORMS, temper_particles: int = 0, temper_seed: int = FLOW_BATCH,
                stratum_counts: str = "", prior: str = ""):
    """Refine star i (``stars``: the star numbers by index, comma-separated; default: the index) with the grid's
    arms (``arms``, comma-separated names of ``ARMS``: the defaults, a 5000-cell cap, the settled rule; each with
    ``max_cells`` and ``grid_minutes``) and the reference (module docstring). With ``strata`` (S/N edges,
    comma-separated), star i is the S/N-stratified selection's (``select_stratified``, ``per_stratum`` a stratum, draws
    of ``seed``; ``stratum_counts``, one count per stratum comma-separated, overrides ``per_stratum``: the gold sample's
    bright-weighted strata). ``chunk``: the evaluator's batch. ``inject_lsp`` ("ratio,period,quality"): an LSP added to the star's
    light curve, an SHO draw of rms ratio × the star's amplitude; several conditions separated by "/" ("none" for no
    LSP) run each of ``stars`` under each, index i = condition × len(stars) + slot. ``lsp_branch``: the star's model with its LSP,
    T1.13's one model since 2026-11-24, run as ``lsp`` after the arms (``lsp_marginal``: the LSP's parameters integrated
    at a reference cell, the first arm's best or, without arms, a coarse pass's, with ``lsp_points`` points, the
    separability checked at the next cells, the grid refined with the LSP at its posterior mean; its terms carry log K;
    the LSP's posterior points stored for the population's reweighting; with an arm, the LSP's evidence over none as a
    diagnostic; ``lsp_bands`` > 1: the reference chosen among the best cells of that many bands of x, the one the LSP
    explains best, and those within ``lsp_tie`` nats of it kept as a mixture, ``star_stage.lsp_grid``, T1.13 (f), except
    one whose LSP is within ``lsp_merge`` nats of a kept one's, both ways; 0: none merged).
    ``x_range``: "lo,hi" of x, "stage" for the per-star stage's (the version's ``stage_x``), "" for the studies' own (the version's core of ν_c, ``SeismicPrior.core_x``). ``prior``: the seismic prior's version, required (the stars' training prior, the grid's interim priors). With ``head`` (a template head's
    portable file, ``train-posterior --template``'s ``model_00.eqx``; stratified stars only), T1.15 (c)'s random arms
    (``amortized.importance_terms``): ``head_draws`` draws from the head (Heun, ``head_steps``), then for each K of
    ``is_draws`` an arm ``is<K>`` (importance sampling with the head's kernels as proposal), and for each C of
    ``hybrid_cells`` an arm ``hybrid<C>`` (a grid of at most C cells seeded by the head, its cells the proposal,
    ``hybrid_draws`` draws); each with its terms, their standard errors, ESS and k̂. ``head_widths``: the averaging
    width swept (σ_rel values; the heads ``model_<σ_rel>.eqx`` beside ``head``, ``export-head --sigma-rels``), an arm
    ``w<σ_rel>`` each, importance sampling with that head's own draws and ``width_draws`` draws. ``pop_draws``: for each
    K an arm ``pop<K>``, importance sampling with the head's kernels tilted by the pilot population density at offsets
    ``pop_pilot`` ("o_x,o_d", dex, from the truth; ``importance_terms.population_proposal``). ``guided_draws``: for
    each K an arm ``guided<K>`` (guided NPE-IS, A52): the head's draws made again with the pilot population in its
    sampler (``population_guidance``, ``guided_form``: "noised", the ratio convolved with the perturbation kernel;
    "matched", a control only: one Gaussian of the unguided draws' moments, wrong for multimodal posteriors), kernels
    on them as the proposal (``importance_terms.guided_proposal``). Every compiled shape is warmed up before any arm is
    timed. ``flow_draws``: for each K and each guidance of ``flow_forms`` (``guided_flow.GUIDANCES``) an arm, the guided
    probability-flow ODE's K draws with their exact densities from the steps' Jacobians as the proposal (A53, "The
    guided sampler we build first"): ``flow<K>`` unguided, ``tmpd<K>`` Tweedie moment projection, ``noised<K>`` the
    ratio convolved with the perturbation kernel, ``dps<K>``, ``matched<K>`` (a control). ``temper_particles``: an arm
    ``temper<N>``, T, the corrector (A53): ``temper_seed`` Tweedie-guided draws with their exact densities seed a
    reference, from which N particles are tempered to the pilot population's posterior and reweighted to every density
    (``importance_terms.tempered_terms``); run on every star, so that routing (S1 where its k̂ is low, T elsewhere) can
    be scored afterwards. Each round is printed, and
    ``star_<i>.npz`` is written after each run, so that a job stopped by its time limit still shows what it did."""
    import jax

    from ..star_inference import adaptive_grid as ag
    from ..star_inference.grid_evaluator import CellEvaluator, GridPriors
    numbers = [int(s) for s in stars.split(",") if s.strip()]
    specs = [c.strip() for c in inject_lsp.split("/")]
    if len(specs) > 1 and not numbers:
        raise ValueError("several --inject-lsp conditions need --stars")
    condition, slot = divmod(ctx.index, len(numbers)) if len(specs) > 1 else (0, ctx.index)
    if condition >= len(specs):
        raise ValueError(f"index {ctx.index}: only {len(specs)} conditions of {len(numbers)} stars")
    spec = "" if specs[condition].lower() in ("", "none") else specs[condition]
    number = numbers[slot] if numbers else ctx.index
    stratum = None
    if strata.strip():
        counts = tuple(int(v) for v in stratum_counts.split(",")) if stratum_counts.strip() else per_stratum
        epochs = [float(v) for v in epoch_strata.split(",")] if epoch_strata.strip() else None
        snr, theta, star, stratum, token = select_stratified(number, [float(v) for v in strata.split(",")],
                                                             counts, n_draw, seed, epochs, prior=prior)
    else:
        snr, theta, star = select_star(number, n_stars, snr_lo, snr_hi, n_draw, prior=prior)
        token = None
    injected = None
    if spec:
        star, injected = _inject_lsp(star, theta, [float(v) for v in spec.split(",")], seed + 1000 + number)
    sp = seismic_prior(prior)
    xr = sp.stage_x if x_range == "stage" else tuple(float(v) for v in x_range.split(",")) if x_range else sp.core_x
    seeds = ag.periodogram_seeds(star.t, star.y, xr, n_seeds=5)
    baseline = float(np.ptp(star.t))
    priors = GridPriors.from_seismic(sp, n_q=n_q, n_s=n_s, refits=refits)
    dens = population_densities(theta, [float(v) for v in offsets_x.split(",")],
                                [float(v) for v in offsets_d.split(",")])
    out, rows = {}, {}
    budget = {"max_cells": max_cells, "max_seconds": 60 * grid_minutes if grid_minutes > 0 else None}
    unknown = [a for a in arms.split(",") if a.strip() and a.strip() not in ARMS]
    if unknown:
        raise ValueError(f"unknown arms {unknown}; known: {sorted(ARMS)}")
    runs = [(a.strip(), {**budget, **ARMS[a.strip()]}) for a in arms.split(",") if a.strip()]
    if not no_reference:
        runs.append(("reference", {"flat_tol": 0.0, "keep": 25.0, "tol": 0.25, "mass_tol": 1e-4, "resolution": None,
                                   "max_cells": reference_cells, "max_seconds": 60 * reference_minutes}))
    print(f"star {number}: S/N {snr:.2f}, {len(star.y)} rows, device {jax.devices()[0]}", flush=True)
    grids = {}

    def save():
        meta = {"index": ctx.index, "star": number, "snr": snr, "theta": theta.tolist(), "rows": int(len(star.y)),
                "baseline": baseline, "seeds": seeds.tolist(), "x_range": xr, "u_range": U_RANGE,
                "offsets": [[ox, od] for ox, od, _ in dens], "device": str(jax.devices()[0]), "stratum": stratum,
                "condition": condition, "injected_lsp": injected, **rows}
        _save(ctx, {**out, "meta": np.array(json.dumps(meta))})

    def one(name, ev, kw):
        t0 = time.time()
        g = ag.refine(ev, xr, U_RANGE, seeds=seeds, seed_resolution=1 / baseline,
                      progress=lambda h, name=name: print(_progress_line(name, h), flush=True), **kw)
        rows[name] = _grid_row(g, time.time() - t0)
        out.update(_grid_arrays(name, g, full=(name == "grid")))
        out[f"{name}/terms"] = np.array([ag.integrate(g, lp) for _, _, lp in dens])
        print(f"{name}: done, {g.n_cells} cells, {rows[name]['seconds']:.0f} s, cap {g.hit_cap}, time {g.hit_time}",
              flush=True)
        grids[name] = g
        save()
        return g

    arm_runs = [(n, kw) for n, kw in runs if n != "reference"]
    for name, kw in arm_runs:
        one(name, CellEvaluator(star, priors, chunk=chunk), kw)
    if lsp_branch:
        first = arm_runs[0] if arm_runs else (None, {**budget})
        _lsp_branch(star, priors, chunk, grids.get(first[0]), first[1], lsp_points, dens, out, rows, one, seeds,
                    baseline, lsp_bands, xr, lsp_tie, lsp_merge)
        save()
    if head.strip():
        _random_arms(ctx, star, token, priors, chunk, head, head_draws, head_steps, is_draws, hybrid_cells,
                     hybrid_draws, baseline, budget, seed + number, dens, out, rows, head_widths, width_draws,
                     pop_draws, pop_pilot, theta, xr, guided_draws, guided_form, flow_draws, flow_forms,
                     temper_particles, temper_seed)
        save()
    for name, kw in runs:
        if name == "reference":
            one(name, CellEvaluator(star, priors, chunk=chunk), kw)
    return {"star": number, "snr": snr, **{f"{k}_{q}": v[q] for k, v in rows.items()
                                           for q in ("cells", "seconds", "cap", "representation")}}


@task("grid-summary")
def grid_summary(ctx, from_stage: str = "grid", from_count: int = 0, terms_only: bool = False):
    """Every ``star_<i>.npz`` of ``from_stage`` into ``grids.npz`` and ``summary.json`` (module docstring);
    ``terms_only``: only each run's terms (log I on the population densities) and coarse map, not its cells."""
    if from_count < 1:
        raise ValueError("grid-summary needs --from-count")
    files = [ctx.stage_dir(from_stage) / f"star_{i:03d}.npz" for i in range(from_count)]
    missing = [i for i, f in enumerate(files) if not f.exists()]
    if missing:
        raise RuntimeError(f"stage {from_stage}: stars {missing} are missing")
    arrays, rows = {}, []
    for i, f in enumerate(files):
        with np.load(f) as z:
            meta = json.loads(str(z["meta"]))
            rows.append(meta)
            for k in z.files:
                if k == "meta":
                    continue
                v = z[k]
                if terms_only and k.split("/")[-1] not in ("terms", "coarse", *LSP_KEEP):
                    continue
                if k.startswith("reference/") and k.split("/")[1] not in ("x_lo", "x_hi", "u_lo", "u_hi", "log_mass",
                                                                         "terms", "coarse", "x_edges", "u_edges"):
                    continue
                arrays[f"{i}/{k}"] = v.astype(np.float32) if v.dtype == np.float64 and v.size > 64 else v
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ctx.output_dir / "grids.npz", **arrays)
    (ctx.output_dir / "summary.json").write_text(json.dumps(rows, indent=1))
    return {"stars": len(rows)}
