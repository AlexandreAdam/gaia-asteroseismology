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

import json
import time

import numpy as np

from ..star_inference.star_stage import COARSE_CELLS, U_RANGE
from .registry import task

X_RANGE = (-3.0, float(np.log10(0.5)))       # studies 45, 55, 56, 59's range of x (the per-star stage's is wider)

WIDTH_X, WIDTH_D = 0.05, 0.02
A40_STARS = 8


def _library():
    from ..simulation.epoch_library import build_epoch_library
    return build_epoch_library(300, np.random.default_rng(5), split_seed=2026)


def select_star(i: int, n_stars: int, snr_lo: float = 0.05, snr_hi: float = 30.0, n_draw: int = 3000):
    """Star i of the selection: the first eight are lab notebook A40's (400 validation draws of seed 5, in T1's
    domain, nearest to S/N 0.3 … 30 log-spaced); the others are ``n_stars`` − 8 more (``n_draw`` draws of seed 6, in
    T1's domain, nearest to S/N ``snr_lo`` … ``snr_hi`` log-spaced, each star once). G band only, the outlier
    mixture of the reference likelihood. Returns (S/N, θ (7,), StarData)."""
    from ..amortized.domain import T1, in_domain, observables
    from ..amortized.exact import OUTLIER_DOF
    from ..amortized.stream import challenge_config, draw_stars, stream_rng
    from ..simulation.template_prior import TemplatePrior
    from ..star_inference.evidence_pipeline import star_data
    from ..star_inference.instrument_model import InstrumentModel
    a40 = i < A40_STARS
    n, seed = (400, 5) if a40 else (n_draw, 6)
    tokens, lcf, _ = draw_stars(n, stream_rng(seed, "validation", 0), library=_library(), split="validation",
                                prior=TemplatePrior())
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
    inst = InstrumentModel(outlier_rate=challenge_config(1).outlier_rate, outlier_floor=0.1, outlier_dof=OUTLIER_DOF)
    star = star_data(lcf.lightcurves[k], lcf.sources[k], instrument=inst, bands=("G",))
    return float(snr[k]), np.asarray(tokens[k].theta, float), star


ARMS = {"grid": {}, "cap5k": {"max_cells": 5000}, "settled": {"settle_tol": 0.01, "settle_rounds": 2}}
# the LSP branch's keys kept by the terms-only summary besides the terms
LSP_KEEP = ("z", "log_weights", "phi_bar", "se")


def select_stratified(i: int, edges, per_stratum: int, n_draw: int = 6000, seed: int = 55):
    """Star i of an S/N-stratified selection (T1.15 (b)): stratum k = i // per_stratum of the S/N ``edges``, its
    (i mod per_stratum)-th star among ``n_draw`` validation draws of ``seed`` kept in T1's domain, in draw order (so a
    stratum's stars are T1's own mix of ν_max, Q and sampling). G band only, the outlier mixture of the reference
    likelihood. Returns (S/N, θ (7,), StarData, stratum, the star's tokens for a network head)."""
    from ..amortized.domain import T1, in_domain, observables
    from ..amortized.exact import OUTLIER_DOF
    from ..amortized.stream import challenge_config, draw_stars, stream_rng
    from ..simulation.template_prior import TemplatePrior
    from ..star_inference.evidence_pipeline import star_data
    from ..star_inference.instrument_model import InstrumentModel
    tokens, lcf, _ = draw_stars(n_draw, stream_rng(seed, "validation", 0), library=_library(), split="validation",
                                prior=TemplatePrior())
    snr = np.array([t.theta[0] / np.median(t.values[:, 1]) for t in tokens])
    ok = in_domain(observables(tokens), T1)
    k, j = divmod(i, per_stratum)
    if k >= len(edges) - 1:
        raise ValueError(f"star {i}: only {len(edges) - 1} strata of {per_stratum}")
    pool = np.flatnonzero(ok & (snr >= edges[k]) & (snr < edges[k + 1]))
    if j >= pool.size:
        raise ValueError(f"stratum {k} has {pool.size} stars in {n_draw} draws, fewer than {j + 1}")
    q = pool[j]
    inst = InstrumentModel(outlier_rate=challenge_config(1).outlier_rate, outlier_floor=0.1, outlier_dof=OUTLIER_DOF)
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


def _lsp_branch(star, priors, chunk, g_a, kw, n_points, dens, out, rows, one, seeds, baseline, bands=1, x_range=X_RANGE,
                tie=5.0):
    """The star's model with its LSP (T1.13; ``grid_refine``'s docstring): ``star_stage.lsp_grid`` (the references among
    ``bands`` bands of x, those within ``tie`` nats kept, one grid each), its reference pass ``g_a`` (a template-only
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
    res = lsp_grid(star, priors, g_a, refine_kw, x_range, U_RANGE, bands, tie, n_points, chunk)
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
                 pop_pilot="0,0", theta=None, x_range=X_RANGE):
    """T1.15 (c)'s importance-sampling and hybrid arms (``grid_refine``'s docstring)."""
    from pathlib import Path

    import jax

    from ..amortized import importance_terms as it
    from ..amortized.checkpoints import load_portable
    from ..amortized.stream import pack
    from ..star_inference import adaptive_grid as ag
    from ..star_inference.grid_evaluator import CellEvaluator
    if token is None:
        raise ValueError("the random arms need a stratified star (--strata): the head reads its tokens")
    path = Path(head) if Path(head).is_absolute() else Path(ctx.output_root).parent / head

    def head_draws_of(file):
        model, _ = load_portable(file)
        if "dnu_factor" not in model.space.names or "shape" not in model.space.names:
            raise ValueError(f"{file} is not a template head (it infers {model.space.names}): train with --template")
        draws = model.sample(pack([token]), jax.random.PRNGKey(seed), head_draws, steps=head_steps, method="heun")
        zh = it.z_of_theta(*(np.asarray(draws[n])[0] for n in ("frequency", "linewidth", "shape", "dnu_factor")))
        return zh[np.all(np.isfinite(zh), axis=1)]

    t0 = time.time()
    z_head = head_draws_of(path)
    head_seconds = time.time() - t0
    box = it.Box.of(x_range, U_RANGE, priors.q_range)
    densities = [lp for _, _, lp in dens]
    rng = np.random.default_rng(seed)
    out["head/z"] = z_head
    print(f"head: {len(z_head)} draws in {head_seconds:.0f} s", flush=True)

    def record(name, r, seconds, cells=0, capped=False):
        out[f"{name}/terms"], out[f"{name}/se"] = r.terms, r.se
        rows[name] = {"seconds": seconds, "cells": cells, "time": capped, "cap": False, "representation": "draws",
                      "evaluations": r.n_evaluations, "ess": r.ess, "k_hat": r.k_hat, "log_z": r.log_z,
                      "se_max": float(np.max(r.se)), "head_seconds": head_seconds}
        print(f"{name}: log Z {r.log_z:.2f}, ESS {r.ess:.0f}, k̂ {r.k_hat:.2f}, se ≤ {np.max(r.se):.3f} nat, "
              f"{seconds:.0f} s", flush=True)

    ev = CellEvaluator(star, priors, chunk=chunk)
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
                lsp_branch: bool = False, inject_lsp: str = "", lsp_points: int = 256, head: str = "",
                head_draws: int = 512, head_steps: int = 32, is_draws: str = "", hybrid_cells: str = "",
                hybrid_draws: int = 4096, head_widths: str = "", width_draws: int = 4096, pop_draws: str = "",
                pop_pilot: str = "0,0", lsp_bands: int = 1, lsp_tie: float = 5.0, x_range: str = ""):
    """Refine star i (``stars``: the star numbers by index, comma-separated; default: the index) with the grid's
    arms (``arms``, comma-separated names of ``ARMS``: the defaults, a 5000-cell cap, the settled rule; each with
    ``max_cells`` and ``grid_minutes``) and the reference (module docstring). With ``strata`` (S/N edges,
    comma-separated), star i is the S/N-stratified selection's (``select_stratified``, ``per_stratum`` a stratum, draws
    of ``seed``). ``chunk``: the evaluator's batch. ``inject_lsp`` ("ratio,period,quality"): an LSP added to the star's
    light curve, an SHO draw of rms ratio × the star's amplitude; several conditions separated by "/" ("none" for no
    LSP) run each of ``stars`` under each, index i = condition × len(stars) + slot. ``lsp_branch``: the star's model with its LSP,
    T1.13's one model since 2026-11-24, run as ``lsp`` after the arms (``lsp_marginal``: the LSP's parameters integrated
    at a reference cell, the first arm's best or, without arms, a coarse pass's, with ``lsp_points`` points, the
    separability checked at the next cells, the grid refined with the LSP at its posterior mean; its terms carry log K;
    the LSP's posterior points stored for the population's reweighting; with an arm, the LSP's evidence over none as a
    diagnostic; ``lsp_bands`` > 1: the reference chosen among the best cells of that many bands of x, the one the LSP
    explains best, and those within ``lsp_tie`` nats of it kept as a mixture, ``star_stage.lsp_grid``, T1.13 (f)).
    ``x_range``: "lo,hi" of x, "stage" for the per-star stage's (``star_stage.X_RANGE``), "" for the studies' own. With ``head`` (a template head's
    portable file, ``train-posterior --template``'s ``model_00.eqx``; stratified stars only), T1.15 (c)'s random arms
    (``amortized.importance_terms``): ``head_draws`` draws from the head (Heun, ``head_steps``), then for each K of
    ``is_draws`` an arm ``is<K>`` (importance sampling with the head's kernels as proposal), and for each C of
    ``hybrid_cells`` an arm ``hybrid<C>`` (a grid of at most C cells seeded by the head, its cells the proposal,
    ``hybrid_draws`` draws); each with its terms, their standard errors, ESS and k̂. ``head_widths``: the averaging
    width swept (σ_rel values; the heads ``model_<σ_rel>.eqx`` beside ``head``, ``export-head --sigma-rels``), an arm
    ``w<σ_rel>`` each, importance sampling with that head's own draws and ``width_draws`` draws. ``pop_draws``: for each
    K an arm ``pop<K>``, importance sampling with the head's kernels tilted by the pilot population density at offsets
    ``pop_pilot`` ("o_x,o_d", dex, from the truth; ``importance_terms.population_proposal``). Each round is printed, and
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
        snr, theta, star, stratum, token = select_stratified(number, [float(v) for v in strata.split(",")],
                                                             per_stratum, n_draw, seed)
    else:
        snr, theta, star = select_star(number, n_stars, snr_lo, snr_hi, n_draw)
        token = None
    injected = None
    if spec:
        star, injected = _inject_lsp(star, theta, [float(v) for v in spec.split(",")], seed + 1000 + number)
    from ..star_inference import star_stage as ss
    xr = ss.X_RANGE if x_range == "stage" else tuple(float(v) for v in x_range.split(",")) if x_range else X_RANGE
    seeds = ag.periodogram_seeds(star.t, star.y, xr, n_seeds=5)
    baseline = float(np.ptp(star.t))
    priors = GridPriors(n_q=n_q, n_s=n_s, refits=refits)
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
                    baseline, lsp_bands, xr, lsp_tie)
        save()
    if head.strip():
        _random_arms(ctx, star, token, priors, chunk, head, head_draws, head_steps, is_draws, hybrid_cells,
                     hybrid_draws, baseline, budget, seed + number, dens, out, rows, head_widths, width_draws,
                     pop_draws, pop_pilot, theta, xr)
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
