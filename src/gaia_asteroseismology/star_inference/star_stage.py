"""The per-star stage of T1's pipeline: one star's light curve in, its stored likelihood out, as T1.8's population fit
reads it (T1.14b; design M10, PLAN T1.14).

**One star** (``analyse``). The star's G rows (``evidence_pipeline.star_data``), with its own instrument (the fitted
jitter, outlier rate and drift: ``instrument_fit.InstrumentFit.instrument_for``; the likelihood's outlier component a
Cauchy with a width floor of 0.1, A37), are integrated over the nested template by a method; the method is a plug-in
(``METHODS``), chosen by T1.15. Today's, ``"grid"``:

1. the adaptive grid over (x, u) = (log₁₀ ν_c, log₁₀ n), n = ν_c/Δν, the amplitude by Laplace and Q, s on nodes
   (``grid_evaluator.CellEvaluator``), seeded by the periodogram, stopped by the settled rule (study 55's best;
   ``GRID_DEFAULTS``) or the star's time budget;
2. with ``lsp`` (T1.13's one model: an LSP in every star), the LSP's parameters integrated once per star at a reference
   cell (``lsp_marginal``: log K and the LSP's posterior points), the grid then refined with the LSP at its posterior
   mean. **The references** (``lsp_references``, ``lsp_grid``; T1.13 (f)): a strong LSP bends a template-only fit
   toward a low ν_max, where an LSP then explains nothing more (study 56: 6 of 12 strong LSPs missed at that pass's
   best cell). So the coarse template-only pass's best cell in each of ``lsp_bands`` bands of x is a candidate, each
   screened with a small LSP integral, ∫ L(ĉ, φ) p(φ) dφ; the best becomes a reference, and so does every other within
   ``lsp_tie`` nats of it (at most ``MAX_REFERENCES``): a star whose slow oscillation and LSP the data cannot tell apart
   (the two explanations equally likely, study 56's star 37) keeps both. But a near-tied band whose LSP is the best's
   own adds nothing: where no LSP is detected, every band's LSP is negligible and the eight scores lie within a nat or two,
   so three identical grids would be run (study 65: 37 of 45 fits, 35 A100-minutes a star). So a candidate is
   **merged** into a kept reference when their LSPs are indistinguishable: each's screened posterior mean φ̄ evaluated at
   the other's cell, both ways, |log L(c_k, φ̄_j) − log L(c_k, φ̄_k)| and |log L(c_j, φ̄_k) − log L(c_j, φ̄_j)| both under
   ``lsp_merge`` nats (``LSP_MERGE``). Each reference takes the full LSP integral and
   its own grid, refined with its φ̄; each cell is then given to the nearest reference in x and carries that
   reference's log K, so that the star's cells are a piecewise separable approximation, each piece valid near its own
   reference. ``lsp_bands`` = 1 is the earlier single reference.

The star's term in the population fit for a density p_Λ over (x, u) is then

    log I(Λ) = log Σ_cells ∫_cell L p_Λ      (``adaptive_grid.integrate`` on ``star_grid``: each cell's mass holding its
                                              reference's log K),

**What is stored** (``StarResult``; one shard file, ``write``/``append``): per star a row (source_id, status, log Z,
log K, the grid's cells' count, rounds and seconds, whether it settled or hit its time, the LSP check's error and ESS,
the jitter and ε applied, the ν_max and Δν quantiles, and reserved posterior-predictive columns for T1.15 (f), NaN until
built); the cells (x and u bounds, log mass with log K, and for a column cell, one spanning all of u, its profile over
the grid's u bins, ``u_edges`` in the header) and the LSP's points (z, log weights) as ragged tables, ``start`` and
``count`` per star. Stars are appended one by one, so a resubmitted shard skips the stars already done (``done``).

**The cells' format** (``cells_format`` in the header; DR4's scale, PLAN T1.19, audit B1): 2 holds the bounds and log
masses in float32, compressed, and a column cell's profile in a table of its own (``profiles``, with ``profile_index`` per
cell, −1 for a cell refined in u), about ten times smaller than 1, which held every cell's profile in float64 (NaN for
most). A shard keeps the format it was begun in (a resubmitted task appends in its file's format), new shards are 2,
``merge`` writes 2 from any mix, and ``star_cells`` gives the same cells from either.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``x``, ``u``        x, u        log₁₀ ν_c [d⁻¹] and log₁₀ n, n = ν_c/Δν
``log_mass``        log m_c     a cell's log of ∫_cell L (Q, s, the amplitude and the LSP integrated inside)
``log_k``           log K       the LSP's per-star factor [nat]
``log_z``           log Z       the star's evidence under the interim priors, log K included
``status``          —           "ok", "time" (its budget ran out), "short" (too few rows), "failed"
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Appendix BC, "The per-star stage"; PLAN T1.14b.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

X_RANGE = (-3.6, 0.3)          # ν_c from 2.5 × 10⁻⁴ to 2 d⁻¹: the training prior's core (10⁻³–0.5) and its shoulders
#                                (study 56's star 25 lay at 0.7 d⁻¹, beyond the former edge)
U_RANGE = (float(np.log10(1.2)), float(np.log10(15.0)))         # n from 1.2 to 15 orders
GRID_DEFAULTS = {"settle_tol": 0.01, "settle_rounds": 2}        # study 55's settled rule
COARSE_CELLS = 2000                                             # the LSP's reference pass
MAX_REFERENCES = 3
LSP_MERGE = 1.0                                                 # nats: references with indistinguishable LSPs merged
N_U_PROFILE = 10                                                # adaptive_grid.N_U
OUTLIER_FLOOR, OUTLIER_DOF = 0.1, 1.0                           # the likelihood's outlier component (A37)
MIN_ROWS = 20
METHODS = ("grid",)
QUANTILES = (0.16, 0.5, 0.84)
PPC = ("ppc_chi2", "ppc_p")                                     # reserved for T1.15 (f)
ROW_FLOATS = ("log_z", "log_k", "seconds", "separability", "ess", "jitter", "eps", "G", "bp_rp",
              "numax_16", "numax_50", "numax_84", "dnu_16", "dnu_50", "dnu_84") + PPC
ROW_INTS = ("cells", "rounds", "references")
ROW_BOOLS = ("settled", "hit_time")
CELL_COLUMNS = ("x_lo", "x_hi", "u_lo", "u_hi", "log_mass", "u_profile")
CELLS_FORMAT = 2                                                # the shard's cells' format (module docstring)
BOUNDS = ("x_lo", "x_hi", "u_lo", "u_hi", "log_mass")


def base_instrument(outlier_rate: float = 0.0):
    """The likelihood's instrument before a star's own terms: the outlier component a Cauchy, width floor 0.1."""
    from .instrument_model import InstrumentModel
    return InstrumentModel(outlier_rate=outlier_rate, outlier_floor=OUTLIER_FLOOR, outlier_dof=OUTLIER_DOF)


@dataclass
class StarResult:
    """One star's stored likelihood and diagnostics (module docstring)."""

    source_id: int
    status: str
    row: dict = field(default_factory=dict)
    cells: dict = field(default_factory=dict)
    lsp_z: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    lsp_log_weights: np.ndarray = field(default_factory=lambda: np.zeros(0))


def _quantiles(values, log_w, qs=QUANTILES) -> list:
    o = np.argsort(values)
    w = np.exp(log_w[o] - np.max(log_w))
    c = np.cumsum(w) / w.sum()
    return [float(np.interp(q, c, values[o])) for q in qs]


def summaries(cells: dict) -> dict:
    """ν_max and Δν quantiles (log₁₀ d⁻¹) from the cells' masses at their centres."""
    x = (cells["x_lo"] + cells["x_hi"]) / 2
    u = (cells["u_lo"] + cells["u_hi"]) / 2
    nx = _quantiles(x, cells["log_mass"])
    nd = _quantiles(x - u, cells["log_mass"])
    return {"numax_16": nx[0], "numax_50": nx[1], "numax_84": nx[2], "dnu_16": nd[0], "dnu_50": nd[1], "dnu_84": nd[2]}


def lsp_references(star, priors, g0, x_range=X_RANGE, bands: int = 8, tie: float = 5.0, screen_points: int = 96,
                   n_points: int = 256, chunk: int = 16384, merge: float = LSP_MERGE):
    """The LSP integrals at the references (module docstring, step 2): the best cell of the template-only pass ``g0`` in
    each of ``bands`` bands of x, screened with ``screen_points`` points; the best and those within ``tie`` nats of it
    take ``n_points``, except a candidate whose LSP is indistinguishable from a kept reference's (within ``merge`` nats
    both ways; ``merge`` = 0 keeps every candidate in the tie). Returns the marginals (best first), their evaluator and
    the screened candidates (x, log ∫ L p, kept)."""
    from . import lsp_marginal as lm
    from .grid_evaluator import CellEvaluator
    ev_l = CellEvaluator(star, priors, chunk=chunk, lsp_model=True)
    xc, uc = (g0.x_lo + g0.x_hi) / 2, (g0.u_lo + g0.u_hi) / 2
    order = np.argsort(g0.log_mass)[::-1]
    if bands <= 1:
        picks, screens = [int(order[0])], [None]
        scores = [0.0]
    else:
        edges = np.linspace(x_range[0], x_range[1], bands + 1)
        picks = [int(order[(xc[order] >= lo) & (xc[order] < hi)][0]) for lo, hi in zip(edges[:-1], edges[1:], strict=True)
                 if np.any((xc[order] >= lo) & (xc[order] < hi))]
        screens = [lm.marginal(ev_l, (xc[i], uc[i]), n_prior=screen_points // 2, n_mode=screen_points // 2) for i in picks]
        scores = [m.log_z_ref for m in screens]
    best = float(np.max(scores))
    tied = [j for j in np.argsort(scores)[::-1] if scores[j] >= best - tie]
    kept = [tied[0]]
    for j in tied[1:]:
        if len(kept) == MAX_REFERENCES:
            break
        if merge <= 0 or all(_distinguishable(ev_l, (xc[picks[j]], uc[picks[j]]), screens[j].phi_bar,
                                               (xc[picks[k]], uc[picks[k]]), screens[k].phi_bar, merge) for k in kept):
            kept.append(j)
    refs = [lm.marginal(ev_l, (xc[picks[j]], uc[picks[j]]), n_prior=n_points // 2, n_mode=n_points // 2) for j in kept]
    return refs, ev_l, [(float(xc[i]), float(z), j in kept) for j, (i, z) in enumerate(zip(picks, scores, strict=True))]


def _distinguishable(ev_l, cell_j, phi_j, cell_k, phi_k, merge: float) -> bool:
    """Whether two references' LSPs differ (module docstring): each LSP at the other's cell, both ways."""
    both = np.vstack([phi_j, phi_k])
    at_k = ev_l.at_lsp(cell_k[0], cell_k[1], both)
    at_j = ev_l.at_lsp(cell_j[0], cell_j[1], both)
    return bool(abs(at_k[0] - at_k[1]) >= merge or abs(at_j[0] - at_j[1]) >= merge)


def _cells_of(g, idx, log_k: float) -> dict:
    prof = np.asarray(g.extra.get("u_profile", np.full((g.n_cells, N_U_PROFILE), np.nan)), float)
    return {"x_lo": g.x_lo[idx], "x_hi": g.x_hi[idx], "u_lo": g.u_lo[idx], "u_hi": g.u_hi[idx],
            "log_mass": g.log_mass[idx] + log_k, "u_profile": prof[idx]}


def lsp_grid(star, priors, g0, refine_kw: dict, x_range=X_RANGE, u_range=None, bands: int = 8, tie: float = 5.0,
             n_points: int = 256, chunk: int = 16384, merge: float = LSP_MERGE) -> dict:
    """The star's grid with its LSP (module docstring, step 2): one grid per reference, each cell kept by the nearest
    reference in x with that reference's log K. Returns the cells, the references' marginals and grids, the
    candidates, and the LSP's points and weights (each reference's posterior, weighted by its share of the evidence)."""
    from . import adaptive_grid as ag
    from .grid_evaluator import CellEvaluator
    u_range = U_RANGE if u_range is None else u_range
    refs, ev_l, candidates = lsp_references(star, priors, g0, x_range, bands, tie, n_points=n_points, chunk=chunk,
                                            merge=merge)
    grids = [ag.refine(CellEvaluator(star, priors, chunk=chunk, lsp=m.phi_bar), x_range, u_range, **refine_kw)
             for m in refs]
    centres = np.array([m.cell[0] for m in refs])
    parts, shares = [], []
    for r, (m, g) in enumerate(zip(refs, grids, strict=True)):
        xc = (g.x_lo + g.x_hi) / 2
        mine = np.argmin(np.abs(xc[:, None] - centres[None, :]), axis=1) == r
        parts.append(_cells_of(g, np.flatnonzero(mine), m.log_k))
        shares.append(np.logaddexp.reduce(parts[-1]["log_mass"]) if mine.any() else -np.inf)
    cells = {k: np.concatenate([p[k] for p in parts]) for k in CELL_COLUMNS}
    log_share = np.array(shares) - np.logaddexp.reduce(shares)
    z = np.concatenate([m.z for m in refs])
    lw = np.concatenate([m.log_weights + ls for m, ls in zip(refs, log_share, strict=True)])
    return {"cells": cells, "refs": refs, "grids": grids, "candidates": candidates, "z": z, "log_weights": lw,
            "evaluator": ev_l, "u_edges": grids[0].u_edges}


def star_grid(cells: dict, u_edges):
    """Stored cells as an ``adaptive_grid.StarGrid`` that ``adaptive_grid.integrate`` reads (column cells with their
    profiles)."""
    from .adaptive_grid import StarGrid
    return StarGrid("2d", cells["x_lo"], cells["x_hi"], cells["u_lo"], cells["u_hi"], cells["log_mass"],
                    cells["log_mass"], {"u_profile": np.asarray(cells["u_profile"], float)},
                    u_edges=np.asarray(u_edges, float))


def analyse(star, source_id: int, *, method: str = "grid", priors=None, lsp: bool = True, lsp_points: int = 256,
            lsp_bands: int = 8, lsp_tie: float = 5.0, lsp_merge: float = LSP_MERGE,
            max_cells: int = 20_000, max_seconds: float | None = None, chunk: int = 16384, log=None) -> StarResult:
    """One star's stored likelihood (module docstring). ``star``: a ``StarData`` with its instrument applied."""
    from . import adaptive_grid as ag
    from . import lsp_marginal as lm
    from .grid_evaluator import CellEvaluator, GridPriors
    if method not in METHODS:
        raise ValueError(f"method {method!r}: one of {METHODS}")
    if len(star.y) < MIN_ROWS:
        return StarResult(int(source_id), "short", {"seconds": 0.0})
    t0 = time.time()
    priors = priors or GridPriors()
    seeds = ag.periodogram_seeds(star.t, star.y, X_RANGE, n_seeds=5)
    common = {"seeds": seeds, "seed_resolution": 1 / float(np.ptp(star.t))}
    kw = {**GRID_DEFAULTS, "max_cells": max_cells, "max_seconds": max_seconds, **common}
    row = {"log_k": 0.0, "separability": np.nan, "ess": np.nan}
    z, lw = np.zeros((0, 3)), np.zeros(0)
    if lsp:
        g0 = ag.refine(CellEvaluator(star, priors, chunk=chunk), X_RANGE, U_RANGE, max_cells=COARSE_CELLS,
                       max_seconds=max_seconds, **common)
        res = lsp_grid(star, priors, g0, kw, bands=lsp_bands, tie=lsp_tie, n_points=lsp_points, chunk=chunk,
                       merge=lsp_merge)
        m, ev_l, g = res["refs"][0], res["evaluator"], res["grids"][0]
        dist = np.hypot((g0.x_lo + g0.x_hi) / 2 - m.cell[0], (g0.u_lo + g0.u_hi) / 2 - m.cell[1])
        top = [((g0.x_lo[i] + g0.x_hi[i]) / 2, (g0.u_lo[i] + g0.u_hi[i]) / 2) for i in np.argsort(dist)[1:6]]
        shifts, below = lm.separability(ev_l, m, top) if top else (np.zeros(0), np.zeros(0))
        row.update({"log_k": float(m.log_k), "separability": float(lm.separability_error(shifts, below)),
                    "ess": float(m.ess), "references": len(res["refs"])})
        z, lw, cells = res["z"], res["log_weights"], res["cells"]
        u_edges = res["u_edges"]
        hit_time = any(gr.hit_time for gr in res["grids"])
        settled = all(gr.settled for gr in res["grids"])
        n_rounds = max(gr.n_rounds for gr in res["grids"])
    else:
        g = ag.refine(CellEvaluator(star, priors, chunk=chunk), X_RANGE, U_RANGE, **kw)
        cells, u_edges = _cells_of(g, np.arange(g.n_cells), 0.0), g.u_edges
        hit_time, settled, n_rounds = g.hit_time, g.settled, g.n_rounds
    inst = star.instrument
    row.update({"log_z": float(np.logaddexp.reduce(cells["log_mass"])), "cells": int(cells["log_mass"].size),
                "rounds": n_rounds, "settled": bool(settled), "hit_time": bool(hit_time), "seconds": time.time() - t0,
                "jitter": float(inst.jitter), "eps": float(inst.outlier_rate), **summaries(cells),
                **{k: np.nan for k in PPC}})
    row["u_edges"] = np.asarray(u_edges, float)
    if log:
        log(f"star {source_id}: {row['cells']} cells, {row.get('references', 0)} LSP reference(s), "
            f"log Z {row['log_z']:.2f}, {row['seconds']:.0f} s" + (", hit its time" if hit_time else ""))
    return StarResult(int(source_id), "time" if hit_time else "ok", row, cells, z, lw)


# ------------------------------------------------------------------------------------------------- the shard file
def _append(group, name, values, compress: bool = False):
    values = np.asarray(values)
    if name not in group:
        maxshape = (None,) + values.shape[1:]
        group.create_dataset(name, data=values, maxshape=maxshape, chunks=True,
                             **({"compression": "gzip", "shuffle": True} if compress else {}))
        return
    ds = group[name]
    n = ds.shape[0]
    ds.resize(n + values.shape[0], axis=0)
    ds[n:] = values


def append(path, result: StarResult, extra: dict | None = None, attrs: dict | None = None) -> None:
    """Add one star to a shard file (module docstring): its cells and LSP points first, its row last, so that a star
    is done only once its row is written (an interrupted append leaves unreferenced cells, which are ignored)."""
    import h5py
    with h5py.File(path, "a") as h5:
        for k, v in (attrs or {}).items():
            h5.attrs[k] = v
        cells, lsp, stars = (h5.require_group(g) for g in ("cells", "lsp", "stars"))
        c0 = cells["log_mass"].shape[0] if "log_mass" in cells else 0
        n_cells = len(result.cells.get("log_mass", []))
        fmt = int(h5.attrs.get("cells_format", 1)) if c0 or "stars" in h5 and "source_id" in stars else CELLS_FORMAT
        h5.attrs["cells_format"] = fmt
        _write_cells(cells, result.cells, fmt)
        if "u_edges" in result.row:
            h5.attrs["u_edges"] = np.asarray(result.row["u_edges"], float)
        l0 = lsp["log_weights"].shape[0] if "log_weights" in lsp else 0
        _append(lsp, "z", np.asarray(result.lsp_z, float).reshape(-1, 3))
        _append(lsp, "log_weights", result.lsp_log_weights)
        row = {**{k: np.nan for k in ROW_FLOATS}, **{k: 0 for k in ROW_INTS}, **{k: False for k in ROW_BOOLS},
               **result.row, **(extra or {})}
        _append(stars, "source_id", np.array([result.source_id], np.int64))
        _append(stars, "status", np.array([result.status.encode()], "S8"))
        for k in ROW_FLOATS:
            _append(stars, k, np.array([row[k]], float))
        for k in ROW_INTS:
            _append(stars, k, np.array([row[k]], np.int64))
        for k in ROW_BOOLS:
            _append(stars, k, np.array([row[k]], bool))
        for k, s, n in (("cells_start", c0, n_cells), ("lsp_start", l0, len(result.lsp_log_weights))):
            _append(stars, k, np.array([s], np.int64))
            _append(stars, k.replace("start", "count"), np.array([n], np.int64))


def _write_cells(group, cells: dict, fmt: int) -> None:
    """Append one star's (or a file's) cells, in canonical form (``CELL_COLUMNS``), to a shard's cells group in format
    ``fmt`` (module docstring)."""
    n = len(cells.get("log_mass", []))
    prof = np.asarray(cells.get("u_profile", np.zeros((0, N_U_PROFILE))), float).reshape(n, N_U_PROFILE)
    if fmt == 1:
        for k in BOUNDS:
            _append(group, k, np.asarray(cells.get(k, np.zeros(0)), float))
        _append(group, "u_profile", prof)
        return
    col = np.all(np.isfinite(prof), axis=1)
    p0 = group["profiles"].shape[0] if "profiles" in group else 0
    index = np.full(n, -1, np.int32)
    index[col] = p0 + np.arange(int(col.sum()), dtype=np.int32)
    for k in BOUNDS:
        _append(group, k, np.asarray(cells.get(k, np.zeros(0)), np.float32), compress=True)
    _append(group, "profile_index", index, compress=True)
    _append(group, "profiles", prof[col].astype(np.float32), compress=True)


def _canonical(cells: dict, s: int = 0, n: int | None = None) -> dict:
    """Cells s … s + n of a cells group read into memory (either format) in canonical form, float64."""
    n = len(cells["log_mass"]) - s if n is None else n
    out = {k: np.asarray(cells[k][s:s + n], float) for k in BOUNDS}
    if "u_profile" in cells:                                   # format 1
        out["u_profile"] = np.asarray(cells["u_profile"][s:s + n], float)
        return out
    index = np.asarray(cells["profile_index"][s:s + n], np.int64)
    prof = np.full((n, N_U_PROFILE), np.nan)
    prof[index >= 0] = np.asarray(cells["profiles"], float)[index[index >= 0]]
    out["u_profile"] = prof
    return out


def done(path) -> set:
    """The source_ids a shard file already holds."""
    from pathlib import Path

    import h5py
    if not Path(path).exists():
        return set()
    with h5py.File(path, "r") as h5:
        return set(int(s) for s in h5["stars/source_id"][()]) if "stars" in h5 and "source_id" in h5["stars"] else set()


def read(path) -> dict:
    """A shard (or merged) file: {"stars": columns, "cells": columns, "lsp": columns, "attrs": header}."""
    import h5py
    with h5py.File(path, "r") as h5:
        return {g: {k: v[()] for k, v in h5[g].items()} for g in ("stars", "cells", "lsp") if g in h5} | \
            {"attrs": dict(h5.attrs)}


def star_cells(stage: dict, i: int) -> dict:
    """Star i's cells (row i of ``stage["stars"]``)."""
    s, n = int(stage["stars"]["cells_start"][i]), int(stage["stars"]["cells_count"][i])
    return _canonical(stage["cells"], s, n)


def term(stage: dict, i: int, log_density) -> float:
    """Star i's term in the population fit for a density p(x, u): log Σ_cells ∫_cell L p (module docstring)."""
    from .adaptive_grid import integrate
    return integrate(star_grid(star_cells(stage, i), stage["attrs"]["u_edges"]), log_density)


def merge(paths, out) -> int:
    """Shard files into one, the ragged tables' starts rebased; duplicated stars (a shard rerun elsewhere) kept once.
    Returns the number of stars."""
    import h5py
    seen = set()
    with h5py.File(out, "w") as h5:
        cells, lsp, stars = (h5.create_group(g) for g in ("cells", "lsp", "stars"))
        for p in paths:
            part = read(p)
            if not part.get("stars"):
                continue
            for k, v in part["attrs"].items():
                h5.attrs[k] = v
            c0 = cells["log_mass"].shape[0] if "log_mass" in cells else 0
            l0 = lsp["log_weights"].shape[0] if "log_weights" in lsp else 0
            _write_cells(cells, _canonical(part["cells"]) if part.get("cells") else {}, CELLS_FORMAT)
            _append(lsp, "z", part["lsp"]["z"])
            _append(lsp, "log_weights", part["lsp"]["log_weights"])
            st = part["stars"]
            keep = np.array([int(s) not in seen for s in st["source_id"]])
            seen.update(int(s) for s in st["source_id"])
            for k, v in st.items():
                v = v + (c0 if k == "cells_start" else l0 if k == "lsp_start" else 0) if k.endswith("_start") else v
                _append(stars, k, v[keep])
        h5.attrs["cells_format"] = CELLS_FORMAT
    return len(seen)
