"""The adaptive grid of one star's likelihood over (log ν_max, log Δν) (T1.12; lab notebook A36).

The population fit needs, per star, the likelihood integrated over cells of y = (log₁₀ ν_c, log₁₀ Δν), the nuisances
(amplitude, linewidth, shape) already integrated inside each cell by the evaluator. This module only decides *where*
to evaluate: it is pure numpy and calls a batched evaluator ``f(x, u)`` once per refinement round, so that every round is
one large batch on a GPU.

**Coordinates.** x = log₁₀ ν_c and u = log₁₀ n, n = ν_c/Δν the orders between modes; then log₁₀ Δν = x − u, a shear of
unit Jacobian, so a cell's area is the same in (x, u) and in (log ν_c, log Δν), and the domain n ∈ [n_lo, n_hi] (the side
modes at positive frequencies) is a rectangle.

**The steps** (A36, Section "The adaptive grid"):

1. *Coarse pass*: cells of ``coarse_step`` in x by ``n_u`` in u, evaluated at their centres.
2. *Representation*: if the log likelihood varies along u by less than ``flat_tol`` in every column where it matters
   (within ``keep`` nats of the maximum), the star is 1-D: u is unconstrained, each column becomes one cell spanning all
   of u, and only x is refined. Exact for the population fit, since the population density over Δν then integrates to one.
3. *Seeds*: a cell containing a seed (a periodogram peak, ``periodogram_seeds``) is split down to the floor whatever its
   value, so that a peak narrower than a coarse cell, invisible at the coarse nodes, is found.
4. *Refinement*, round by round: each cell that matters (log mass within ``keep`` nats of the largest) and is not yet
   converged is split, in two along x (1-D) or in four (2-D), and a parent is converged when its children agree with it.
   For a *concentrated* star (its ``TOP_CELLS`` largest cells hold at least ``CONCENTRATED`` of the evidence Z), and
   for any cell holding at least ``share`` of Z, the rule is strict,

       max_k |ℓ_k − ℓ_parent| < tol     and     |log Σ_k m_k − log m_parent| < mass_tol,

   with ℓ the log likelihood at a cell's centre and m = e^ℓ × area its mass by the midpoint rule. In a *diffuse* star
   (a weak signal: the evidence spread over many cells, noise bumps on the scale of the frequency resolution), a cell
   holding less than ``share`` of Z is converged under an absolute budget, |Σ_k m_k − m_parent| < budget · Z / √N (N
   cells), or once it is no wider than ``resolution`` (the population density's scale, A13's step): what the population
   fit needs there is the likelihood integrated against a density at least 0.05 dex wide, not every noise bump, and
   the midpoint over an unresolved bump of random phase errs at random, from star to star, not systematically. Seeded
   cells go on to the floor; the refinement stops at the floor or at the cap (``max_cells``).
5. *Masses*: each final cell's log mass ℓ + log area; the star's log evidence log Σ m.

The evaluator may return, besides ``log_like``, any per-cell arrays (the amplitude's estimate and error, the likelihood at
each node of the shape s): they are carried with the cells and stored.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``x``               x           log₁₀ ν_c (ν_c in d⁻¹)
``u``               u           log₁₀ n, n = ν_c/Δν
``coarse_step``     —           the coarse pass's step in x [dex]
``n_u``             —           the coarse pass's cells in u
``flat_tol``        —           the variation along u below which a star is 1-D [nat]
``tol``             —           the largest change of ℓ across a converged cell [nat]
``mass_tol``        —           the largest relative change of a converged cell's mass
``keep``            —           cells whose log mass is within this of the largest are refined [nat]
``floor``           —           the smallest cell width [dex]
``max_cells``       —           the cap on cells per star
``share``           —           a cell's share of the evidence above which the strict rule holds
``budget``          —           a diffuse star's total error budget, relative to Z
``resolution``      —           a diffuse star's cell widths below which refinement stops [dex]
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A36, "The grid pipeline at DR4's scale: the design".
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

COARSE_STEP = 0.02
N_U = 10
FLAT_TOL = 0.5
TOL = 0.5
MASS_TOL = 1e-3
KEEP = 25.0
FLOOR = 1e-4
MAX_CELLS = 20_000
SHARE = 1e-3
CONCENTRATED = 0.5
TOP_CELLS = 16
BUDGET = 1e-2
RESOLUTION = (0.004, 0.03)


@dataclass
class StarGrid:
    """One star's final cells: bounds in (x, u), the log likelihood at the centre, the log mass, the evaluator's
    other outputs; the representation ("1d" or "2d"), the log evidence and what the refinement did."""

    representation: str
    x_lo: np.ndarray
    x_hi: np.ndarray
    u_lo: np.ndarray
    u_hi: np.ndarray
    log_like: np.ndarray
    log_mass: np.ndarray
    extra: dict = field(default_factory=dict)
    n_evaluations: int = 0
    n_rounds: int = 0
    hit_cap: bool = False
    hit_floor: bool = False

    @property
    def log_evidence(self) -> float:
        return float(np.logaddexp.reduce(self.log_mass))

    @property
    def n_cells(self) -> int:
        return int(self.log_mass.size)


def _evaluate(f, x, u):
    """``f`` at centres: (log_like, extra dict)."""
    out = f(np.asarray(x, float), np.asarray(u, float))
    if isinstance(out, dict):
        ll = np.asarray(out["log_like"], float)
        extra = {k: np.asarray(v) for k, v in out.items() if k != "log_like"}
    else:
        ll, extra = np.asarray(out, float), {}
    return ll, extra


def _concat(a: dict, b: dict) -> dict:
    return {k: np.concatenate([a[k], b[k]]) for k in a} if a else b


def _take(d: dict, idx) -> dict:
    return {k: v[idx] for k, v in d.items()}


def refine(f: Callable, x_range, u_range, seeds=(), coarse_step: float = COARSE_STEP, n_u: int = N_U,
           flat_tol: float = FLAT_TOL, tol: float = TOL, mass_tol: float = MASS_TOL, keep: float = KEEP,
           floor: float = FLOOR, max_cells: int = MAX_CELLS, share: float = SHARE, budget: float = BUDGET,
           resolution=RESOLUTION, max_rounds: int = 40) -> StarGrid:
    """One star's adaptive grid (module docstring). ``f(x, u)`` takes arrays of cell centres and returns the log
    likelihood (or a dict with ``log_like`` and other per-cell arrays); ``seeds`` are values of x to resolve."""
    x0, x1 = map(float, x_range)
    u0, u1 = map(float, u_range)
    nx = max(1, int(np.ceil((x1 - x0) / coarse_step - 1e-9)))
    xe = np.linspace(x0, x1, nx + 1)
    ue = np.linspace(u0, u1, n_u + 1)
    XL, UL = np.meshgrid(xe[:-1], ue[:-1], indexing="ij")
    XH, UH = np.meshgrid(xe[1:], ue[1:], indexing="ij")
    xl, xh, ul, uh = XL.ravel(), XH.ravel(), UL.ravel(), UH.ravel()
    ll, extra = _evaluate(f, (xl + xh) / 2, (ul + uh) / 2)
    n_eval = ll.size

    # the representation: flat along u where it matters
    grid_ll = ll.reshape(nx, n_u)
    top = grid_ll.max()
    matters = grid_ll.max(axis=1) > top - keep
    flat = bool(np.all(np.ptp(grid_ll[matters], axis=1) < flat_tol)) if matters.any() else True
    if flat:
        representation = "1d"
        col = np.argmax(grid_ll, axis=1)                         # one evaluation per column stands for it
        idx = np.arange(nx) * n_u + col
        xl, xh = xe[:-1].copy(), xe[1:].copy()
        ul, uh = np.full(nx, u0), np.full(nx, u1)
        ll, extra = ll[idx], _take(extra, idx)
    else:
        representation = "2d"

    seeds = np.asarray(list(seeds), float)
    converged = np.zeros(ll.size, bool)
    hit_cap = hit_floor = False
    rounds = 0
    while rounds < max_rounds:
        log_mass = ll + np.log((xh - xl) * (uh - ul))
        best = log_mass.max()
        log_z = float(np.logaddexp.reduce(log_mass))
        top_share = np.exp(np.logaddexp.reduce(np.sort(log_mass)[-TOP_CELLS:]) - log_z)
        diffuse_star = top_share < CONCENTRATED
        wx, wu = xh - xl, uh - ul
        has_seed = (np.any((seeds[None, :] >= xl[:, None]) & (seeds[None, :] < xh[:, None]), axis=1)
                    if seeds.size else np.zeros(ll.size, bool))
        can_x = wx > 2 * floor
        can_u = (wu > 2 * floor) & (representation == "2d")
        want = (~converged & (log_mass > best - keep)) | (has_seed & can_x)
        split = want & (can_x | can_u)
        hit_floor |= bool(np.any(want & ~(can_x | can_u) & ~converged))
        if not split.any():
            break
        if ll.size + split.sum() * (2 if representation == "1d" else 3) > max_cells:
            hit_cap = True
            break
        rounds += 1
        # a cell split only for its seed (it matters too little, or has converged) splits along x alone
        seed_only = split & has_seed & ~(~converged & (log_mass > best - keep))
        along_x = split & ((representation == "1d") | seed_only | ~can_u)
        groups = [(np.flatnonzero(along_x), 2), (np.flatnonzero(split & ~along_x), 4)]
        parts = []
        for p, n_children in groups:
            if p.size == 0:
                continue
            xm, um = (xl[p] + xh[p]) / 2, (ul[p] + uh[p]) / 2
            if n_children == 2:
                cxl, cxh = np.concatenate([xl[p], xm]), np.concatenate([xm, xh[p]])
                cul, cuh = np.concatenate([ul[p], ul[p]]), np.concatenate([uh[p], uh[p]])
            else:
                cxl, cxh = np.concatenate([xl[p], xm, xl[p], xm]), np.concatenate([xm, xh[p], xm, xh[p]])
                cul, cuh = np.concatenate([ul[p], ul[p], um, um]), np.concatenate([um, um, uh[p], uh[p]])
            parts.append((p, n_children, cxl, cxh, cul, cuh))
        cx_all, cxh_all, cu_all, cuh_all = (np.concatenate([q[i] for q in parts]) for i in (2, 3, 4, 5))
        cll_all, cextra_all = _evaluate(f, (cx_all + cxh_all) / 2, (cu_all + cuh_all) / 2)   # one batch a round
        n_eval += cll_all.size
        conv_parts, start_c = [], 0
        for p, n_children, cxl, cxh, cul, cuh in parts:
            k = p.size
            c = cll_all[start_c:start_c + n_children * k].reshape(n_children, k)
            start_c += n_children * k
            parent_mass = ll[p] + np.log((xh[p] - xl[p]) * (uh[p] - ul[p]))
            area = ((cxh - cxl) * (cuh - cul)).reshape(n_children, k)
            child_mass = np.logaddexp.reduce(c + np.log(area), axis=0)
            smooth = np.max(np.abs(c - ll[p][None, :]), axis=0) < tol
            strict = smooth & (np.abs(child_mass - parent_mass) < mass_tol)
            # a cell holding a small share of the evidence: an absolute error budget, and no finer than the resolution
            change = np.abs(np.exp(np.minimum(child_mass - log_z, 700.0))       # a peak found this round can
                            - np.exp(np.minimum(parent_mass - log_z, 700.0)))  # dwarf the evidence measured before it
            fine = ((xh[p] - xl[p] <= resolution[0])
                    & ((uh[p] - ul[p] <= resolution[1]) | (representation == "1d")))
            diffuse = fine | (smooth & (change < budget / np.sqrt(ll.size)))
            significant = (parent_mass >= log_z + np.log(share)) | (not diffuse_star)
            agree = np.where(significant, strict, diffuse)
            agree &= ~has_seed[p]                                # a seed's cell goes on down to the floor
            conv_parts.append(np.tile(agree, n_children))
        keep_idx = np.flatnonzero(~split)
        xl, xh, ul, uh = (np.concatenate([old[keep_idx], new]) for old, new in
                          ((xl, cx_all), (xh, cxh_all), (ul, cu_all), (uh, cuh_all)))
        ll = np.concatenate([ll[keep_idx], cll_all])
        extra = _concat(_take(extra, keep_idx), cextra_all)
        converged = np.concatenate([converged[keep_idx], *conv_parts])
    log_mass = ll + np.log((xh - xl) * (uh - ul))
    return StarGrid(representation, xl, xh, ul, uh, ll, log_mass, extra, n_eval, rounds, hit_cap, hit_floor)


def periodogram_seeds(t, y, x_range, n_seeds: int = 5, oversample: int = 10, weights=None) -> np.ndarray:
    """log₁₀ of the frequencies [d⁻¹] of the ``n_seeds`` strongest local maxima of the periodogram within ``x_range``."""
    from .periodograms import dirty_periodogram
    fmax = 10 ** float(x_range[1])
    f, p = dirty_periodogram(t, y, fmax, oversample=oversample, weights=weights)
    inside = (f >= 10 ** float(x_range[0])) & (f <= fmax)
    peak = np.zeros(f.size, bool)
    peak[1:-1] = (p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:])
    idx = np.flatnonzero(peak & inside)
    if idx.size == 0:
        return np.zeros(0)
    best = idx[np.argsort(p[idx])[::-1][:n_seeds]]
    return np.log10(f[best])
