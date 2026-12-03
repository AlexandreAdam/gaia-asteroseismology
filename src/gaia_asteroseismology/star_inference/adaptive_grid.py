"""The adaptive grid of one star's likelihood over (log ν_max, log Δν) (T1.12; lab notebook A36, A40, A41).

The population fit needs, per star, the likelihood integrated over cells of y = (log₁₀ ν_c, log₁₀ Δν), the nuisances
(amplitude, linewidth, shape) already integrated inside each cell by the evaluator. This module only decides *where*
to evaluate: it is pure numpy and calls a batched evaluator ``f(x, u)`` once per refinement round, so that every round is
one large batch on a GPU.

**Coordinates.** x = log₁₀ ν_c and u = log₁₀ n, n = ν_c/Δν the orders between modes; then log₁₀ Δν = x − u, a shear of
unit Jacobian, so a cell's area is the same in (x, u) and in (log ν_c, log Δν), and the domain n ∈ [n_lo, n_hi] (the side
modes at positive frequencies) is a rectangle.

**The steps** (A41):

1. *Coarse pass*: cells of ``coarse_step`` in x by ``n_u`` in u, evaluated at their centres.
2. *Columns, one by one*: a column of the coarse pass whose log likelihood varies along u by less than ``flat_tol``, or
   that lies more than ``keep`` nats below the best cell, becomes one cell spanning all of u (a *column cell*); the
   others keep their ``n_u`` cells and are refined in x and u. A column cell's log likelihood is the mean over u of the
   coarse values,

       ℓ_col = log (1/n_u) Σ_j e^{ℓ_j},

   its children are evaluated at one u (the coarse centre u* whose value is closest to that mean) and shifted by the
   column's offset ℓ_col − ℓ(u*), and it carries the column's profile g_j = ℓ_j − ℓ_col (``u_profile``; NaN for the
   cells refined in u), so that a population fit can weigh it by the population density along u, to the coarse
   resolution, instead of assuming the likelihood flat. A column cell collapsed only because it lay beyond the reach,
   once it comes to matter (balance or a peak found nearby), is looked at again: evaluated at the ``n_u`` centres of u
   at its own x, then kept with that profile (flat) or opened into cells refined in u (one more evaluator call in that
   round). The star is ``"1d"`` when every column is a column cell.
3. *Balance*: a cell beside one that matters and is more than twice as fine across their shared edge is split across
   it too (each round), so that
   resolution falls off gradually around what matters, and mass just across a cell's edge, unseen at its centre (a
   peak 1.6 σ inside a coarse column, its neighbour's centre 14 σ away), is found.
4. *Seeds*: a cell containing a seed (a periodogram peak, ``periodogram_seeds``) is split along x whatever its value,
   until it is a quarter of the light curve's frequency resolution 1/T wide (``seed_resolution``; no likelihood peak is
   narrower) or at the floor, so that a peak narrower than a coarse cell, invisible at the coarse nodes, is found.
5. *Refinement*, round by round: each cell that matters (log mass within ``keep`` nats of the largest) and is not yet
   converged is split, in two along x (a column cell, or a cell at its u floor), in two along u (at its x floor), or in
   four. Each cell carries the likelihood's variation across it along each axis, measured from its children when it
   was made (their differences along that axis, plus their curvature, so that a peak's flat top is not taken for
   flat; an axis not split keeps its parent's estimate): where one axis varies by less than ``ANISOTROPY`` times the
   other, the cell is split along the other only (a peak usually needs far finer cells in ν_c than in n). A parent is converged when its children agree with it, judged cell by cell (A40, "Which errors matter"):

       smooth, max_k |ℓ_k − ℓ_parent| < tol, and either
                    |log Σ_k m_k − log m_parent| < mass_tol              (its own mass to a part in 1/mass_tol), or
                    |Σ_k m_k − m_parent| < mass_tol · Z / N               (a negligible share of the star's Z, N cells);
       or           no wider than ``resolution``, holding < ``share`` of Z (resolved to the population's scale),

   with ℓ the log likelihood at a cell's centre and m = e^ℓ × area its mass by the midpoint rule. The first keeps a
   peak's mass exact; the second lets the tails go without letting their errors, even all of one sign, add up to more
   than mass_tol of Z; the third stops a cell holding a small share of Z once it is as fine as the population
   density can see, smooth or not, where the midpoint's error over bumps of random phase is random from star to star, not systematic
   (a peak holding more is held to the first: narrower than the resolution, its midpoint error would be systematic). Seeded cells go on to the
   floor. If a round would pass the cap (``max_cells``), the cells of largest mass are split first, as many as fit, and
   the refinement stops.
6. *Masses*: each final cell's log mass ℓ + log area; the star's log evidence log Σ m.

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
``flat_tol``        —           the variation along u below which a column is one cell [nat]
``u_profile``       g_j         a column cell's coarse log likelihood along u, less its mean [nat]
``tol``             —           the largest change of ℓ across a converged cell [nat]
``mass_tol``        —           the largest relative change of a converged cell's mass; also the tails' budget
``keep``            —           cells whose log mass is within this of the largest are refined [nat]
``floor``           —           the smallest cell width [dex]
``max_cells``       —           the cap on cells per star
``seed_resolution`` 1/T         the light curve's frequency resolution, where seeds stop [d⁻¹]
``resolution``      —           the cell widths in (x, u) below which a smooth cell stops [dex]
``share``           —           the share of Z below which a cell may stop at ``resolution``
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B11, "The adaptive grid"; the lab notebook
(notes/lab_notebook), Chapter A41, "The grid's refinement" (and A36, the design).
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

COARSE_STEP = 0.02
N_U = 10
FLAT_TOL = 0.5
TOL = 0.5
MASS_TOL = 1e-3
KEEP = 16.0
FLOOR = 1e-4
MAX_CELLS = 20_000
RESOLUTION = (0.004, 0.03)
SHARE = 1e-3
ANISOTROPY = 0.25


@dataclass
class StarGrid:
    """One star's final cells: bounds in (x, u), the log likelihood at the centre, the log mass, the evaluator's
    other outputs and ``u_profile``; the representation ("1d" or "2d"), the log evidence and what the refinement
    did."""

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
    columns_2d: int = 0
    hit_time: bool = False
    coarse: np.ndarray | None = None             # the coarse pass's log likelihood, (columns, n_u)
    x_edges: np.ndarray | None = None
    u_edges: np.ndarray | None = None
    history: list = field(default_factory=list)  # per round: cells, cells split, evaluations, log Z, seconds
    settled: bool = False                        # stopped by the settled rule (settle_tol)

    @property
    def log_evidence(self) -> float:
        return float(np.logaddexp.reduce(self.log_mass))

    @property
    def n_cells(self) -> int:
        return int(self.log_mass.size)

    @property
    def spans_u(self) -> np.ndarray:
        """Column cells: one cell for all of u."""
        return np.all(np.isfinite(self.extra["u_profile"]), axis=1)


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


def _children(kind, xl, xh, ul, uh):
    """Children's bounds of parents split along x ("x"), along u ("u") or both ("xu"): (n_children, arrays)."""
    xm, um = (xl + xh) / 2, (ul + uh) / 2
    c = np.concatenate
    if kind == "x":
        return 2, (c([xl, xm]), c([xm, xh]), c([ul, ul]), c([uh, uh]))
    if kind == "u":
        return 2, (c([xl, xl]), c([xh, xh]), c([ul, um]), c([um, uh]))
    return 4, (c([xl, xm, xl, xm]), c([xm, xh, xm, xh]), c([ul, ul, um, um]), c([um, um, uh, uh]))


def _neighbours(xl, xh, ul, uh):
    """Pairs (i, j) of cells sharing an edge, by axis: [(i, j) with i's right edge j's left one, their u ranges
    overlapping; (i, j) with i's top j's bottom, their x ranges overlapping]. Edges matched to 1e-12 (cells made by
    halving)."""
    pairs = []
    for hi, lo, a_lo, a_hi in ((xh, xl, ul, uh), (uh, ul, xl, xh)):
        key_hi, key_lo = np.round(hi, 12), np.round(lo, 12)
        order = np.argsort(key_lo, kind="stable")
        first = np.searchsorted(key_lo[order], key_hi, "left")
        last = np.searchsorted(key_lo[order], key_hi, "right")
        count = last - first
        i = np.repeat(np.arange(hi.size), count)
        j = order[np.concatenate([np.arange(f, l) for f, l in zip(first, last, strict=True)])] if i.size else i
        overlap = (a_lo[i] < a_hi[j]) & (a_lo[j] < a_hi[i])
        pairs.append((i[overlap], j[overlap]))
    return pairs


def refine(f: Callable, x_range, u_range, seeds=(), coarse_step: float = COARSE_STEP, n_u: int = N_U,
           flat_tol: float = FLAT_TOL, tol: float = TOL, mass_tol: float = MASS_TOL, keep: float = KEEP,
           floor: float = FLOOR, max_cells: int = MAX_CELLS, resolution=RESOLUTION, share: float = SHARE,
           seed_resolution: float | None = None, max_rounds: int = 40, max_seconds: float | None = None,
           progress: Callable | None = None, settle_tol: float | None = None, settle_rounds: int = 2) -> StarGrid:
    """One star's adaptive grid (module docstring). ``f(x, u)`` takes arrays of cell centres and returns the log
    likelihood (or a dict with ``log_like`` and other per-cell arrays); ``seeds`` are values of x to resolve.
    ``resolution=None`` never stops a cell for its width (a reference run). ``seed_resolution``: the light curve's
    frequency resolution 1/T [d⁻¹]; a seed's cell is split until a quarter of it (None: to the floor).
    ``max_seconds``: a budget, kept by prediction (``hit_time``): each batch's cost is predicted from the last batch's
    seconds per evaluation (the coarse pass's for the first, compilation included); a re-examination that would not
    fit stops the refinement, and a round that would not fit splits only the heaviest cells that do, then stops.
    ``progress``: called with each round's history entry (after the coarse pass, then after every round).
    ``settle_tol``: stop once log Z has changed by less than this [nat] over ``settle_rounds`` consecutive rounds (the
    "settled" rule of T1.15's arms; None: refine until the cells converge, the cap or the budget). Never while a seed's
    cell is still being split (audit A2: a narrow seeded peak with a modest share of the mass moves log Z little per
    round and was cut off, 0.5 nat short at a 37 % share): once log Z has settled, only the seeds' cells are split, and
    if one of them moves log Z by ``settle_tol`` or more, every cell is refined again."""
    t_start = time.monotonic()
    x0, x1 = map(float, x_range)
    u0, u1 = map(float, u_range)
    nx = max(1, int(np.ceil((x1 - x0) / coarse_step - 1e-9)))
    xe = np.linspace(x0, x1, nx + 1)
    ue = np.linspace(u0, u1, n_u + 1)
    XL, UL = np.meshgrid(xe[:-1], ue[:-1], indexing="ij")
    XH, UH = np.meshgrid(xe[1:], ue[1:], indexing="ij")
    ll, extra = _evaluate(f, ((XL + XH) / 2).ravel(), ((UL + UH) / 2).ravel())
    n_eval = ll.size
    coarse = ll.reshape(nx, n_u).copy()

    # columns, one by one: flat along u (or far below the best) → one cell carrying its profile
    grid = ll.reshape(nx, n_u)
    top = grid.max()
    col_mean = np.logaddexp.reduce(grid, axis=1) - np.log(n_u)
    resolved = (np.ptp(grid, axis=1) >= flat_tol) & (grid.max(axis=1) > top - keep)
    star = np.flatnonzero(~resolved)
    pick = np.argmin(np.abs(grid[star] - col_mean[star, None]), axis=1)          # u* per column cell
    idx_col = star * n_u + pick
    idx_2d = (np.flatnonzero(resolved)[:, None] * n_u + np.arange(n_u)[None, :]).ravel()
    keep_idx = np.concatenate([idx_col, idx_2d])
    xl, xh = XL.ravel()[keep_idx], XH.ravel()[keep_idx]
    ul = np.concatenate([np.full(star.size, u0), UL.ravel()[idx_2d]])
    uh = np.concatenate([np.full(star.size, u1), UH.ravel()[idx_2d]])
    u_eval = np.concatenate([((ue[:-1] + ue[1:]) / 2)[pick], np.full(idx_2d.size, np.nan)])
    offset = np.concatenate([col_mean[star] - grid[star, pick], np.zeros(idx_2d.size)])
    profile = np.full((keep_idx.size, n_u), np.nan)
    profile[:star.size] = grid[star] - col_mean[star, None]
    ll = ll[keep_idx] + offset
    extra = {**_take(extra, keep_idx), "u_profile": profile}
    is_col = np.isfinite(u_eval)
    checked = np.concatenate([grid[star].max(axis=1) > top - keep, np.ones(idx_2d.size, bool)])   # profile where it matters
    var_x = np.full(ll.size, np.inf)                             # the likelihood's variation across a cell, by axis
    var_u = np.full(ll.size, np.inf)
    representation = "2d" if resolved.any() else "1d"

    seeds = np.asarray(list(seeds), float)
    converged = np.zeros(ll.size, bool)
    hit_cap = hit_floor = hit_time = settled = False
    seeds_only = False                                  # log Z settled, seeds still unresolved: split only theirs (A2)
    rounds = 0
    history = [{"cells": int(ll.size), "split": 0, "evaluations": int(n_eval),
                "log_z": float(np.logaddexp.reduce(ll + np.log((xh - xl) * (uh - ul)))),
                "seconds": time.monotonic() - t_start}]
    history[0]["rate"] = history[0]["seconds"] / max(n_eval, 1)
    if progress is not None:
        progress(history[0])

    def room():                                                  # evaluations that fit in the budget left
        if max_seconds is None:
            return np.inf
        return (max_seconds - (time.monotonic() - t_start)) / history[-1]["rate"]

    while rounds < max_rounds and not hit_cap and not hit_time:
        if room() <= 0:
            hit_time = True
            break
        area = (xh - xl) * (uh - ul)
        log_mass = ll + np.log(area)
        best = log_mass.max()
        log_z = float(np.logaddexp.reduce(log_mass))
        # a column cell collapsed because it did not matter, now mattering: its profile looked again at its own x,
        # then kept (flat) or opened into cells refined in u
        look = np.flatnonzero(is_col & ~checked & (log_mass > best - keep))
        if look.size and look.size * n_u > room():
            hit_time = True
            break
        if look.size:
            uc = (ue[:-1] + ue[1:]) / 2
            lx = np.repeat((xl[look] + xh[look]) / 2, n_u)
            lv, lextra = _evaluate(f, lx, np.tile(uc, look.size))
            n_eval += lv.size
            lv = lv.reshape(look.size, n_u)
            flat = np.ptp(lv, axis=1) < flat_tol
            mean = np.logaddexp.reduce(lv, axis=1) - np.log(n_u)
            j = np.argmin(np.abs(lv - mean[:, None]), axis=1)
            f_idx = look[flat]
            u_eval[f_idx], offset[f_idx] = uc[j[flat]], mean[flat] - lv[flat, j[flat]]
            ll[f_idx] = mean[flat]
            extra["u_profile"][f_idx] = lv[flat] - mean[flat, None]
            checked[look] = True
            o_idx = look[~flat]
            if o_idx.size:                                       # open: n_u cells per column cell
                rows = np.flatnonzero(~flat)
                pick_rows = (rows[:, None] * n_u + np.arange(n_u)[None, :]).ravel()
                new = {"xl": np.repeat(xl[o_idx], n_u), "xh": np.repeat(xh[o_idx], n_u),
                       "ul": np.tile(ue[:-1], o_idx.size), "uh": np.tile(ue[1:], o_idx.size)}
                oextra = _take(lextra, pick_rows)
                oextra["u_profile"] = np.full((pick_rows.size, n_u), np.nan)
                stay = np.setdiff1d(np.arange(ll.size), o_idx)
                xl, xh = np.concatenate([xl[stay], new["xl"]]), np.concatenate([xh[stay], new["xh"]])
                ul, uh = np.concatenate([ul[stay], new["ul"]]), np.concatenate([uh[stay], new["uh"]])
                ll = np.concatenate([ll[stay], lv[~flat].ravel()])
                extra = _concat(_take(extra, stay), oextra)
                u_eval = np.concatenate([u_eval[stay], np.full(pick_rows.size, np.nan)])
                offset = np.concatenate([offset[stay], np.zeros(pick_rows.size)])
                is_col = np.concatenate([is_col[stay], np.zeros(pick_rows.size, bool)])
                checked = np.concatenate([checked[stay], np.ones(pick_rows.size, bool)])
                converged = np.concatenate([converged[stay], np.zeros(pick_rows.size, bool)])
                var_x = np.concatenate([var_x[stay], np.full(pick_rows.size, np.inf)])
                var_u = np.concatenate([var_u[stay], np.full(pick_rows.size, np.inf)])
                representation = "2d"
            area = (xh - xl) * (uh - ul)
            log_mass = ll + np.log(area)
            best = log_mass.max()
            log_z = float(np.logaddexp.reduce(log_mass))
        has_seed = (np.any((seeds[None, :] >= xl[:, None]) & (seeds[None, :] < xh[:, None]), axis=1)
                    if seeds.size else np.zeros(ll.size, bool))
        # a seed's cell is split until it is a quarter of the frequency resolution 1/T wide (no likelihood peak is
        # narrower), or down to the floor if T is not given
        seed_width = (0.0 if seed_resolution is None else
                      seed_resolution / (4 * np.log(10) * 10 ** ((xl + xh) / 2)))      # in x, at the cell
        can_x = (xh - xl) > 2 * floor
        can_u = ((uh - ul) > 2 * floor) & ~is_col
        matters = ~converged & (log_mass > best - keep)
        # balance: a cell beside one that matters and is more than twice as fine across their shared edge is split
        # across it too, so that mass just across an edge, unseen at the coarse centre, is found
        unbalanced = []
        for (i, j), width in zip(_neighbours(xl, xh, ul, uh), (xh - xl, uh - ul), strict=True):
            i, j = np.concatenate([i, j]), np.concatenate([j, i])
            flag = np.zeros(ll.size, bool)
            flag[i[(log_mass[j] > best - keep) & (width[i] > 2 * width[j])]] = True
            unbalanced.append(flag)
        bal_x, bal_u = unbalanced[0] & can_x, unbalanced[1] & can_u
        seeded = has_seed & can_x & ((xh - xl) > seed_width)
        want = seeded if seeds_only else matters | seeded | bal_x | bal_u
        split = want & (can_x | can_u)
        hit_floor |= bool(np.any(want & ~(can_x | can_u) & ~converged))
        if not split.any():
            break
        seed_only = split & ~matters & ~bal_u
        only_x = ((var_u < ANISOTROPY * var_x) & ~bal_u) | (bal_x & ~bal_u & ~matters)
        only_u = ((var_x < ANISOTROPY * var_u) & ~bal_x) | (bal_u & ~bal_x & ~matters)
        along_x = split & (is_col | seed_only | ~can_u | (only_x & can_x))
        along_u = split & ~along_x & (~can_x | only_u)
        both = split & ~along_x & ~along_u
        n_new = 2 * along_x.sum() + 2 * along_u.sum() + 4 * both.sum() - split.sum()
        n_children = 2 * along_x.sum() + 2 * along_u.sum() + 4 * both.sum()
        over_cap, over_time = bool(ll.size + n_new > max_cells), bool(n_children > room())
        if over_cap or over_time:                                # the heaviest cells first, as many as fit
            hit_cap, hit_time = over_cap, over_time
            two = along_x | along_u
            order = np.argsort(np.where(has_seed, np.inf, log_mass))[::-1]
            order = order[split[order]]
            fits = ((np.cumsum(np.where(two, 1, 3)[order]) <= max_cells - ll.size)
                    & (np.cumsum(np.where(two, 2, 4)[order]) <= room()))
            chosen = np.zeros(ll.size, bool)
            chosen[order[fits]] = True
            split, along_x, along_u, both = split & chosen, along_x & chosen, along_u & chosen, both & chosen
            if not split.any():
                break
        rounds += 1
        parts = []
        for kind, sel in (("x", along_x), ("u", along_u), ("xu", both)):
            p = np.flatnonzero(sel)
            if p.size:
                n_children, bounds = _children(kind, xl[p], xh[p], ul[p], uh[p])
                parts.append((p, n_children, bounds))
        cxl, cxh, cul, cuh = (np.concatenate([q[2][i] for q in parts]) for i in range(4))
        parent = np.concatenate([np.tile(q[0], q[1]) for q in parts])
        c_eval = np.where(is_col[parent], u_eval[parent], (cul + cuh) / 2)
        cll, cextra = _evaluate(f, (cxl + cxh) / 2, c_eval)                    # one batch a round
        cll = cll + offset[parent]
        n_eval += cll.size
        conv_parts, vx_parts, vu_parts, start = [], [], [], 0
        kind_of = np.where(along_x, "x", np.where(along_u, "u", "xu"))
        for p, n_children, _ in parts:
            k = p.size
            c = cll[start:start + n_children * k].reshape(n_children, k)
            c_area = ((cxh - cxl) * (cuh - cul))[start:start + n_children * k].reshape(n_children, k)
            start += n_children * k
            parent_mass = ll[p] + np.log(area[p])
            child_mass = np.logaddexp.reduce(c + np.log(c_area), axis=0)
            smooth = np.max(np.abs(c - ll[p][None, :]), axis=0) < tol
            own = np.abs(child_mass - parent_mass) < mass_tol
            change = np.abs(np.exp(np.minimum(child_mass - log_z, 700.0))       # a peak found this round can
                            - np.exp(np.minimum(parent_mass - log_z, 700.0)))  # dwarf the evidence measured before it
            tail = change < mass_tol / ll.size
            fine = (np.zeros(k, bool) if resolution is None else
                    (xh[p] - xl[p] <= resolution[0]) & (is_col[p] | (uh[p] - ul[p] <= resolution[1])))
            fine &= parent_mass < log_z + np.log(share)                       # a peak's mass is never left there
            agree = ((smooth & (own | tail)) | fine) & ~seeded[p]              # a seed's cell goes on down
            conv_parts.append(np.tile(agree, n_children))
            # the children's variation along each axis (first differences, plus the curvature, children's mean less
            # the parent's, so that a peak's flat top is not taken for flat); an axis not split keeps its estimate
            curv = np.abs(c.mean(axis=0) - ll[p])
            vx, vu = var_x[p].copy(), var_u[p].copy()
            if n_children == 4:
                vx = np.maximum(np.abs(c[1] - c[0]), np.abs(c[3] - c[2])) + curv
                vu = np.maximum(np.abs(c[2] - c[0]), np.abs(c[3] - c[1])) + curv
            elif kind_of[p[0]] == "x":
                vx = np.abs(c[1] - c[0]) + 2 * curv
            else:
                vu = np.abs(c[1] - c[0]) + 2 * curv
            vx_parts.append(np.tile(vx, n_children))
            vu_parts.append(np.tile(vu, n_children))
        stay = np.flatnonzero(~split)
        xl, xh, ul, uh = (np.concatenate([old[stay], new]) for old, new in
                          ((xl, cxl), (xh, cxh), (ul, cul), (uh, cuh)))
        ll = np.concatenate([ll[stay], cll])
        cextra["u_profile"] = extra["u_profile"][parent]
        extra = _concat(_take(extra, stay), cextra)
        u_eval = np.concatenate([u_eval[stay], u_eval[parent]])
        offset = np.concatenate([offset[stay], offset[parent]])
        is_col = np.concatenate([is_col[stay], is_col[parent]])
        checked = np.concatenate([checked[stay], checked[parent]])
        converged = np.concatenate([converged[stay], *conv_parts])
        history.append({"cells": int(ll.size), "split": int(split.sum()), "evaluations": int(n_eval),
                        "log_z": float(np.logaddexp.reduce(ll + np.log((xh - xl) * (uh - ul)))),
                        "seconds": time.monotonic() - t_start})
        history[-1]["rate"] = ((history[-1]["seconds"] - history[-2]["seconds"])        # seconds per evaluation
                               / max(history[-1]["evaluations"] - history[-2]["evaluations"], 1))
        if progress is not None:
            progress(history[-1])
        if seeds_only and abs(history[-1]["log_z"] - history[-2]["log_z"]) >= settle_tol:
            seeds_only = False                          # a seed found mass: refine everything again
        if settle_tol is not None and len(history) > settle_rounds:
            recent = [h["log_z"] for h in history[-(settle_rounds + 1):]]
            if max(recent) - min(recent) < settle_tol and seeded.any():
                seeds_only = True                       # settled but for the seeds: they go on down alone (A2)
            elif max(recent) - min(recent) < settle_tol:
                var_x = np.concatenate([var_x[stay], *vx_parts])
                var_u = np.concatenate([var_u[stay], *vu_parts])
                settled = True
                break
        var_x = np.concatenate([var_x[stay], *vx_parts])
        var_u = np.concatenate([var_u[stay], *vu_parts])
    log_mass = ll + np.log((xh - xl) * (uh - ul))
    return StarGrid(representation, xl, xh, ul, uh, ll, log_mass, extra, n_eval, rounds, hit_cap, hit_floor,
                    int(resolved.sum()), hit_time, coarse, xe, ue, history, settled)


def integrate(grid: StarGrid, log_density: Callable, nodes: int = 4) -> float:
    """log Σ_cells ∫_cell L p dy: the star's term in the population fit for a density p(x, u) (``log_density`` takes
    arrays of x and u, log₁₀ ν_c and log₁₀ n, and returns log p per unit area in (x, u)), integrated over each cell by
    ``nodes`` × ``nodes`` Gauss–Legendre points (not at the centre: the population density may curve within a cell,
    A13's rule); a column cell weighs each coarse bin j of u by its profile, L(x, u) = L_cell e^{g_j}. The likelihood
    is taken constant over each cell (its centre value, the midpoint rule)."""
    t, w = np.polynomial.legendre.leggauss(nodes)
    t, lw = t / 2, np.log(w / 2)
    col = grid.spans_u
    out = []
    xc, wx = (grid.x_lo + grid.x_hi) / 2, grid.x_hi - grid.x_lo
    # cells refined in u: their own bounds
    if (~col).any():
        c = ~col
        uc, wu = (grid.u_lo[c] + grid.u_hi[c]) / 2, grid.u_hi[c] - grid.u_lo[c]
        acc = np.full(c.sum(), -np.inf)
        for a, la in zip(t, lw, strict=True):
            for b, lb in zip(t, lw, strict=True):
                acc = np.logaddexp(acc, la + lb + log_density(xc[c] + a * wx[c], uc + b * wu))
        out.append(grid.log_mass[c] + acc)
    # column cells: each coarse bin of u, weighted by the profile (log mean over bins of e^g is 0)
    if col.any():
        prof = grid.extra["u_profile"][col]
        n_u = prof.shape[1]
        acc = np.full(col.sum(), -np.inf)
        for j in range(n_u):
            ul, uh = grid.u_edges[j], grid.u_edges[j + 1]
            for a, la in zip(t, lw, strict=True):
                for b, lb in zip(t, lw, strict=True):
                    acc = np.logaddexp(acc, prof[:, j] - np.log(n_u) + la + lb
                                       + log_density(xc[col] + a * wx[col], np.full(col.sum(), (ul + uh) / 2 + b * (uh - ul))))
        out.append(grid.log_mass[col] + acc)
    return float(np.logaddexp.reduce(np.concatenate(out)))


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
