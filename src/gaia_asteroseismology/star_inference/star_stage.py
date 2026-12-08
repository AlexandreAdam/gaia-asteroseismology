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

**NPE-IS** (the method ``npe-is``, run by ``tasks.star_stage``: the head lives in a later layer) stores no cells but
the star's K weighted draws, z = (x, u, log₁₀ Q, s, log₁₀ σ_L, log₁₀ ν_L, log₁₀ Q_L) with log L, log q and log π each
(``StarResult.draws``, ``DRAW_COLUMNS``), so that its term for any density is

    log I(Λ) = log (1/K) Σ_k exp(log L_k + log π_k − log q_k + log p_Λ(x_k, u_k))      (``draw_log_weights``),

and the row's ν_max and Δν quantiles come from the weighted draws (``draw_summaries``), with k̂, the weights' ESS and
the head's share of the seconds; status ``flagged`` where k̂ exceeds the task's threshold.

**The fallback ladder** (audit F5 part 2). A star the first pass flags or fails is retried by a later rung, a run of the
stage on the stars a merged file leaves (``fallback_work``), its shards laid over that file (``overlay``: the rung's
row replaces the star's unless the rung failed it). Each row records where its light curve was read
(``lightcurve_file``, ``lightcurve_row``), so a rung reads only its own stars, and the rung it came from (``rung``).
Every rung weights against the exact likelihood and stores the same forms, so the population fit reads any mix.

**What is stored** (``StarResult``; one shard file, ``write``/``append``): per star a row (source_id, status, log Z,
log K, the grid's cells' count, rounds and seconds, whether it settled or hit its time, the LSP check's error and ESS,
the jitter and ε applied, the ν_max and Δν quantiles, and reserved posterior-predictive columns for T1.15 (f), NaN until
built); the cells (x and u bounds, log mass with log K, and for a column cell, one spanning all of u, its profile over
the grid's u bins, ``u_edges`` in the header), the LSP's points (z, log weights) and NPE-IS's draws (float32,
compressed: 40 bytes a draw) as ragged tables, ``start`` and ``count`` per star. Stars are appended one by one, the
source_id last, so a resubmitted shard skips the stars already done (``done``) and an interrupted append's partial row
is dropped; a shard begun before a column existed gets it filled with its default for its earlier stars.

**Blends** (audit F6). Each star's blend prior is its own (``blend_mixture``: ``simulation.blend_prior``'s scale mixture
from its L, T_eff, G and galactic latitude), the row holding its weights and scales (``blend_w*``, ``blend_tau*``) and
Gaia's image diagnostic (``ipd_harmonic``); every cell and draw holds each node's log L less the mixture's, δ_m
(``blend_delta``, NaN for an absent node and for a shard begun before the column), so that under other weights w'_m

    log L' = log L + log Σ_m w'_m e^{δ_m}      (``blend_reweighted``).

**The amplitude and the shape, kept** (audit A1; A36, A30: the population fit replaces their interim priors). Every
cell holds the amplitude's Laplace estimate and error at its best node (``a_hat``, ``a_sd``; ``grid_evaluator``) and its
**s profile**, the log likelihood at each node of s less the cell's, s_j − log Σ_j w_j L_j (``s_profile``, NaN-padded to
``N_S_MAX`` nodes; the nodes and their log weights in the header, ``s_nodes``, ``s_log_weights``), so that another prior
p(s) on [0, 1] reweights a cell's mass by Σ_j w_j e^{s_profile_j} p(s_j). Every NPE-IS draw holds its Â and σ_Â (its s
is a coordinate of z). A shard begun before these columns reads them back as NaN.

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
``lsp_capture``     —           P(|log₁₀ ν_c − log₁₀ ν_L| < 0.6 dex): the LSP-capture flag's probability (A61, G4;
                                the merged file's, ``add_capture``); ``lsp_flag`` where it is ≥ ½
``status``          —           "ok", "time" (its budget ran out), "short" (too few rows), "failed", "flagged" (k̂)
``z``               z           NPE-IS's draw: (x, u, log₁₀ Q, s, the LSP's three)
``log_l``, ``log_q``, ``log_pi``  log L, log q, log π  a draw's likelihood, proposal density and interim prior
``rung``            —           the fallback ladder's rung the row came from (0: the first pass)
``blend_delta``     δ_m         a cell's or draw's log L at blend node m less the mixture's
``blend_w*``, ``blend_tau*``  w_m, τ_m  the star's blend mixture
``a_hat``, ``a_sd`` Â, σ_Â      a cell's (at its best node) or a draw's amplitude estimate and error (A1)
``s_profile``       —           a cell's log L at each node of s less its own (A1)
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B11, "The per-star stage"; PLAN T1.14b.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..stars.seismic_prior import T1_V1  # T1's prior in one place: these ranges are its t1-v1's

X_RANGE = T1_V1.stage_x        # ν_c from 2.5 × 10⁻⁴ to 2 d⁻¹: the training prior's core (10⁻³–0.5) and its shoulders
#                                (study 56's star 25 lay at 0.7 d⁻¹, beyond the former edge)
U_RANGE = T1_V1.stage_u        # n from 1.2 to 15 orders
GRID_DEFAULTS = {"settle_tol": 0.01, "settle_rounds": 2}        # study 55's settled rule
COARSE_CELLS = 2000                                             # the LSP's reference pass
MIN_REFERENCE_SECONDS = 60.0                                    # a reference's grid never gets less (``star_seconds``)
MAX_REFERENCES = 3
LSP_MERGE = 1.0                                                 # nats: references with indistinguishable LSPs merged
N_U_PROFILE = 10                                                # adaptive_grid.N_U
MIN_ROWS = 20
METHODS = ("grid",)
QUANTILES = (0.16, 0.5, 0.84)
PPC = ("ppc_chi2", "ppc_p")                                     # reserved for T1.15 (f)
N_BLEND = 4                                                     # the blend mixture's nodes (``blend_prior.N_NODES``)
BLEND_ROW = tuple(f"blend_w{m}" for m in range(N_BLEND)) + tuple(f"blend_tau{m}" for m in range(N_BLEND))
POPULATION_ROW = ("pop_m_x", "pop_m_d", "pop_s_x", "pop_s_d")  # a conditioned head's population: centre [log₁₀ d⁻¹],
                                                                # widths [dex] (NaN for an unconditioned head)
ROW_FLOATS = ("log_z", "log_k", "seconds", "separability", "ess", "jitter", "eps", "G", "bp_rp",
              "numax_16", "numax_50", "numax_84", "dnu_16", "dnu_50", "dnu_84") + PPC + ("k_hat", "is_ess",
                                                                                         "k_hat_star", "is_ess_star",
                                                                                         "head_seconds",
                                                                                         "ipd_harmonic") + BLEND_ROW \
    + POPULATION_ROW
ROW_INTS = ("cells", "rounds", "references", "lightcurve_row", "rung")
INT_DEFAULTS = {"lightcurve_row": -1}                           # a shard begun before the column: the row unknown
ROW_BOOLS = ("settled", "hit_time")
ROW_STRINGS = ("lightcurve_file",)                              # S64: the star's light-curve file's name
CAPTURE_DEX = 0.6                                               # the LSP-capture flag's width (A61, G4)
FALLBACK_STATUSES = ("flagged", "failed")                       # what the next rung of the ladder retries
DRAW_COLUMNS = ("z", "log_l", "log_q", "log_pi")                # NPE-IS's draws (``StarResult.draws``)
BLEND_DELTA = "blend_delta"                                     # each blend node's log L less the mixture's (N_BLEND,)
T1_MEDIAN_STAR = (3.0, 4100.0, 13.0)                            # log L, T_eff, G where a star lacks them (blend prior)
N_Z = 7                                                         # z = (x, u, log₁₀ Q, s, log₁₀ σ_L, log₁₀ ν_L, log₁₀ Q_L)
RAGGED = (("cells", "log_mass"), ("lsp", "log_weights"), ("draws", "log_l"))   # each table and its length column
CELL_COLUMNS = ("x_lo", "x_hi", "u_lo", "u_hi", "log_mass", "u_profile")
CELLS_FORMAT = 2                                                # the shard's cells' format (module docstring)
BOUNDS = ("x_lo", "x_hi", "u_lo", "u_hi", "log_mass")
AMPLITUDE = ("a_hat", "a_sd")                                   # each cell's and draw's Â and σ_Â (audit A1)
S_PROFILE = "s_profile"                                         # each cell's log L per node of s less its own (A1)
N_S_MAX = 9                                                     # the s profile's stored width (NaN-padded)


def blend_mixture(log_l, teff, g_mag, ra, dec, prior=None) -> tuple[np.ndarray, np.ndarray]:
    """The star's blend prior as the likelihood's scale mixture, (weights, τ) per node (``simulation.blend_prior``,
    audit F6): from its luminosity, temperature, G and galactic latitude, the giant's mass drawn from its prior; a
    missing L, T_eff or G is T1's median star's (``T1_MEDIAN_STAR``)."""
    from ..simulation.blend_prior import BlendPrior, galactic_latitude
    prior = BlendPrior() if prior is None else prior
    vals = [float(v) if np.isfinite(v) else d for v, d in zip((log_l, teff, g_mag), T1_MEDIAN_STAR, strict=True)]
    return prior.scale_mixture(vals[0], vals[1], None, vals[2], float(galactic_latitude(ra, dec)))


def blend_row(weights, tau) -> dict:
    """The row's ``blend_w*`` and ``blend_tau*`` (NaN beyond the mixture's nodes)."""
    w, t = np.full(N_BLEND, np.nan), np.full(N_BLEND, np.nan)
    w[:len(weights)], t[:len(tau)] = weights, tau
    return {**{f"blend_w{m}": float(w[m]) for m in range(N_BLEND)}, **{f"blend_tau{m}": float(t[m]) for m in range(N_BLEND)}}


def blend_reweighted(log_l, delta, weights) -> np.ndarray:
    """A cell's log mass or a draw's log L under other blend weights w'_m on the same nodes: log L + log Σ_m w'_m e^{δ_m}
    (module docstring); the stored mixture's own weights give log L back."""
    delta = np.atleast_2d(np.asarray(delta, float))
    w = np.asarray(weights, float)
    with np.errstate(divide="ignore"):
        lw = np.log(np.where(np.isfinite(w), w, 0.0))
    d = np.where(np.isfinite(delta[:, :len(w)]), delta[:, :len(w)], -np.inf)
    return np.asarray(log_l, float) + np.logaddexp.reduce(lw[None, :] + d, axis=1)


@dataclass
class StarResult:
    """One star's stored likelihood and diagnostics (module docstring)."""

    source_id: int
    status: str
    row: dict = field(default_factory=dict)
    cells: dict = field(default_factory=dict)
    lsp_z: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    lsp_log_weights: np.ndarray = field(default_factory=lambda: np.zeros(0))
    draws: dict = field(default_factory=dict)      # NPE-IS: z (K, 7), log_l, log_q, log_pi (K,) (module docstring)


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


def draw_log_weights(draws: dict) -> np.ndarray:
    """log w = log L + log π − log q per stored draw (−∞ where a draw carries no weight)."""
    lw = np.asarray(draws["log_l"], float) + np.asarray(draws["log_pi"], float) - np.asarray(draws["log_q"], float)
    return np.where(np.isfinite(lw), lw, -np.inf)


def draw_summaries(draws: dict) -> dict:
    """ν_max and Δν quantiles (log₁₀ d⁻¹) from NPE-IS's weighted draws: x and x − u under the weights."""
    z, lw = np.asarray(draws["z"], float), draw_log_weights(draws)
    ok = np.isfinite(lw)
    if not ok.any():
        return {k: np.nan for k in ("numax_16", "numax_50", "numax_84", "dnu_16", "dnu_50", "dnu_84")}
    nx = _quantiles(z[ok, 0], lw[ok])
    nd = _quantiles(z[ok, 0] - z[ok, 1], lw[ok])
    return {"numax_16": nx[0], "numax_50": nx[1], "numax_84": nx[2], "dnu_16": nd[0], "dnu_50": nd[1], "dnu_84": nd[2]}


def lsp_references(star, priors, g0, x_range=X_RANGE, bands: int = 8, tie: float = 5.0, screen_points: int = 96,
                   n_points: int = 256, chunk: int = 16384, merge: float = LSP_MERGE, lsp_prior=None):
    """The LSP integrals at the references (module docstring, step 2): the best cell of the template-only pass ``g0`` in
    each of ``bands`` bands of x, screened with ``screen_points`` points; the best and those within ``tie`` nats of it
    take ``n_points``, except a candidate whose LSP is indistinguishable from a kept reference's (within ``merge`` nats
    both ways; ``merge`` = 0 keeps every candidate in the tie). Returns the marginals (best first), their evaluator and
    the screened candidates (x, log ∫ L p, kept)."""
    from . import lsp_marginal as lm
    from .grid_evaluator import CellEvaluator
    ev_l = CellEvaluator(star, priors, chunk=chunk, lsp_model=True)
    lsp_prior = lsp_prior or lm.LSPPrior()
    xc, uc = (g0.x_lo + g0.x_hi) / 2, (g0.u_lo + g0.u_hi) / 2
    order = np.argsort(g0.log_mass)[::-1]
    if bands <= 1:
        picks, screens = [int(order[0])], [None]
        scores = [0.0]
    else:
        edges = np.linspace(x_range[0], x_range[1], bands + 1)
        picks = [int(order[(xc[order] >= lo) & (xc[order] < hi)][0]) for lo, hi in zip(edges[:-1], edges[1:], strict=True)
                 if np.any((xc[order] >= lo) & (xc[order] < hi))]
        screens = [lm.marginal(ev_l, (xc[i], uc[i]), lsp_prior, n_prior=screen_points // 2, n_mode=screen_points // 2)
                   for i in picks]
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
    refs = [lm.marginal(ev_l, (xc[picks[j]], uc[picks[j]]), lsp_prior, n_prior=n_points // 2, n_mode=n_points // 2)
            for j in kept]
    return refs, ev_l, [(float(xc[i]), float(z), j in kept) for j, (i, z) in enumerate(zip(picks, scores, strict=True))]


def _distinguishable(ev_l, cell_j, phi_j, cell_k, phi_k, merge: float) -> bool:
    """Whether two references' LSPs differ (module docstring): each LSP at the other's cell, both ways."""
    both = np.vstack([phi_j, phi_k])
    at_k = ev_l.at_lsp(cell_k[0], cell_k[1], both)
    at_j = ev_l.at_lsp(cell_j[0], cell_j[1], both)
    return bool(abs(at_k[0] - at_k[1]) >= merge or abs(at_j[0] - at_j[1]) >= merge)


def _cells_of(g, idx, log_k, log_ws=None) -> dict:
    """The kept cells of grid ``g`` with the LSP's factor ``log_k`` (a scalar, or one per cell with an edge tied to
    ν_c), their profiles and blocks."""
    prof = np.asarray(g.extra.get("u_profile", np.full((g.n_cells, N_U_PROFILE), np.nan)), float)
    out = {"x_lo": g.x_lo[idx], "x_hi": g.x_hi[idx], "u_lo": g.u_lo[idx], "u_hi": g.u_hi[idx],
           "log_mass": g.log_mass[idx] + log_k, "u_profile": prof[idx]}
    for k, src in zip(AMPLITUDE, ("A_hat", "A_sd"), strict=True):              # A1: the amplitude kept
        if src in g.extra:
            out[k] = np.asarray(g.extra[src], float)[idx]
    if "log_like_s" in g.extra and log_ws is not None:                           # A1: the shape kept, as a profile
        per_s = np.asarray(g.extra["log_like_s"], float)[idx].reshape(len(idx), -1)
        with np.errstate(invalid="ignore"):
            norm = np.logaddexp.reduce(per_s + np.asarray(log_ws, float)[None, :], axis=1)
            out[S_PROFILE] = _s_block(per_s - norm[:, None])
    if BLEND_DELTA in g.extra:
        out[BLEND_DELTA] = _blend_block(np.asarray(g.extra[BLEND_DELTA], float)[idx])
    return out


def _s_block(profile, n: int | None = None) -> np.ndarray:
    """An s profile as (n, N_S_MAX), NaN-padded (or all NaN where absent)."""
    if profile is None:
        return np.full((int(n), N_S_MAX), np.nan)
    profile = np.asarray(profile, float)
    profile = profile.reshape(len(profile), -1) if profile.size else np.zeros((len(profile), 0))
    if profile.shape[1] > N_S_MAX:
        raise ValueError(f"{profile.shape[1]} nodes of s: the stage stores at most {N_S_MAX}")
    out = np.full((len(profile), N_S_MAX), np.nan)
    out[:, :profile.shape[1]] = profile
    return out


def _blend_block(delta, n: int | None = None) -> np.ndarray:
    """δ as (n, N_BLEND), NaN-padded (or all NaN where absent)."""
    if delta is None:
        return np.full((int(n), N_BLEND), np.nan)
    delta = np.asarray(delta, float)
    delta = delta.reshape(len(delta), -1) if delta.size else np.zeros((len(delta), 0))
    out = np.full((len(delta), N_BLEND), np.nan)
    out[:, :delta.shape[1]] = delta
    return out


def lsp_grid(star, priors, g0, refine_kw: dict, x_range=X_RANGE, u_range=None, bands: int = 8, tie: float = 5.0,
             n_points: int = 256, chunk: int = 16384, merge: float = LSP_MERGE, lsp_prior=None,
             deadline: float | None = None) -> dict:
    """The star's grid with its LSP (module docstring, step 2): one grid per reference, each cell kept by the nearest
    reference in x with that reference's log K. Returns the cells, the references' marginals and grids, the
    candidates, and the LSP's points and weights (each reference's posterior, weighted by its share of the evidence)."""
    from . import adaptive_grid as ag
    from .grid_evaluator import CellEvaluator, gauss_lobatto
    u_range = U_RANGE if u_range is None else u_range
    log_ws = gauss_lobatto(priors.n_s, 0.0, 1.0)[1]
    refs, ev_l, candidates = lsp_references(star, priors, g0, x_range, bands, tie, n_points=n_points, chunk=chunk,
                                            merge=merge, lsp_prior=lsp_prior)
    grids = []
    for r, m in enumerate(refs):                     # a star's budget (``deadline``) shared by the references left
        kw = dict(refine_kw)
        if deadline is not None:
            share = max((deadline - time.time()) / (len(refs) - r), MIN_REFERENCE_SECONDS)
            kw["max_seconds"] = min(kw.get("max_seconds") or np.inf, share)
        grids.append(ag.refine(CellEvaluator(star, priors, chunk=chunk, lsp=m.phi_bar), x_range, u_range, **kw))
    centres = np.array([m.cell[0] for m in refs])
    parts, shares = [], []
    for r, (m, g) in enumerate(zip(refs, grids, strict=True)):
        xc = (g.x_lo + g.x_hi) / 2
        mine = np.argmin(np.abs(xc[:, None] - centres[None, :]), axis=1) == r
        idx = np.flatnonzero(mine)
        parts.append(_cells_of(g, idx, m.log_k_at(xc[idx]), log_ws))       # log K at each cell's x (an edge's)
        shares.append(np.logaddexp.reduce(parts[-1]["log_mass"]) if mine.any() else -np.inf)
    cells = {k: np.concatenate([p[k] for p in parts]) for k in CELL_COLUMNS}
    for k in (BLEND_DELTA, *AMPLITUDE, S_PROFILE):
        if all(k in p for p in parts):
            cells[k] = np.concatenate([p[k] for p in parts])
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
            max_cells: int = 20_000, max_seconds: float | None = None, chunk: int = 16384, log=None,
            prior=None, star_seconds: float | None = None) -> StarResult:
    """One star's stored likelihood (module docstring). ``star``: a ``StarData`` with its instrument applied. ``prior``:
    the ``stars.seismic_prior`` version of the interim prior (its x and u supports, its LSP prior; ``t1-v1`` if
    None). ``max_seconds`` bounds each grid (the coarse pass, each LSP reference's); ``star_seconds`` bounds the star:
    the references' grids share what the coarse pass and the LSP's integrals leave of it (DR4's bright pilot, v0: a
    per-grid budget let stars with three references run 54 min)."""
    from . import adaptive_grid as ag
    from . import lsp_marginal as lm
    from .grid_evaluator import CellEvaluator, GridPriors, gauss_lobatto
    if method not in METHODS:
        raise ValueError(f"method {method!r}: one of {METHODS}")
    if len(star.y) < MIN_ROWS:
        return StarResult(int(source_id), "short", {"seconds": 0.0})
    t0 = time.time()
    prior = prior or T1_V1
    priors = priors or GridPriors.from_seismic(prior)
    if tuple(priors.q_range) != tuple(prior.q_core):
        raise ValueError(f"the grid's Q range {priors.q_range} is not prior {prior.name}'s {prior.q_core}")
    x_range, u_range, lsp_prior = prior.stage_x, prior.stage_u, lm.LSPPrior.from_seismic(prior)
    seeds = ag.periodogram_seeds(star.t, star.y, x_range, n_seeds=5)
    common = {"seeds": seeds, "seed_resolution": 1 / float(np.ptp(star.t))}
    deadline = t0 + star_seconds if star_seconds else None
    kw = {**GRID_DEFAULTS, "max_cells": max_cells, "max_seconds": max_seconds, **common}
    row = {"log_k": 0.0, "separability": np.nan, "ess": np.nan}
    z, lw = np.zeros((0, 3)), np.zeros(0)
    if lsp:
        g0 = ag.refine(CellEvaluator(star, priors, chunk=chunk), x_range, u_range, max_cells=COARSE_CELLS,
                       max_seconds=max_seconds, **common)
        res = lsp_grid(star, priors, g0, kw, x_range=x_range, u_range=u_range, bands=lsp_bands, tie=lsp_tie,
                       n_points=lsp_points, chunk=chunk, merge=lsp_merge, lsp_prior=lsp_prior, deadline=deadline)
        m, ev_l, g = res["refs"][0], res["evaluator"], res["grids"][0]
        dist = np.hypot((g0.x_lo + g0.x_hi) / 2 - m.cell[0], (g0.u_lo + g0.u_hi) / 2 - m.cell[1])
        top = [((g0.x_lo[i] + g0.x_hi[i]) / 2, (g0.u_lo[i] + g0.u_hi[i]) / 2) for i in np.argsort(dist)[1:6]]
        shifts, below = lm.separability(ev_l, m, top, lsp_prior) if top else (np.zeros(0), np.zeros(0))
        row.update({"log_k": float(m.log_k), "separability": float(lm.separability_error(shifts, below)),
                    "ess": float(m.ess), "references": len(res["refs"])})
        z, lw, cells = res["z"], res["log_weights"], res["cells"]
        u_edges = res["u_edges"]
        hit_time = any(gr.hit_time for gr in res["grids"])
        settled = all(gr.settled for gr in res["grids"])
        n_rounds = max(gr.n_rounds for gr in res["grids"])
    else:
        if deadline is not None:
            kw["max_seconds"] = min(kw.get("max_seconds") or np.inf, max(deadline - time.time(), MIN_REFERENCE_SECONDS))
        g = ag.refine(CellEvaluator(star, priors, chunk=chunk), x_range, u_range, **kw)
        cells, u_edges = _cells_of(g, np.arange(g.n_cells), 0.0, gauss_lobatto(priors.n_s, 0.0, 1.0)[1]), g.u_edges
        hit_time, settled, n_rounds = g.hit_time, g.settled, g.n_rounds
    inst = star.instrument
    if star.blend is not None:
        row.update(blend_row(np.exp(star.blend.log_weights), np.sqrt(star.blend.variance)))
    row.update({"log_z": float(np.logaddexp.reduce(cells["log_mass"])), "cells": int(cells["log_mass"].size),
                "rounds": n_rounds, "settled": bool(settled), "hit_time": bool(hit_time), "seconds": time.time() - t0,
                "jitter": float(inst.jitter), "eps": float(inst.outlier_rate), **summaries(cells),
                **{k: np.nan for k in PPC}})
    row["u_edges"] = np.asarray(u_edges, float)
    row["s_nodes"], row["s_log_weights"] = gauss_lobatto(priors.n_s, 0.0, 1.0)          # the s profile's nodes (A1)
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


def _row_column(stars, name: str, value, default) -> None:
    """Append one star's value to a row column; a column the shard lacks (begun before the column existed) is first
    filled with ``default`` for the stars already there."""
    value = np.asarray([value], getattr(value, "dtype", None))
    if name not in stars and "source_id" in stars and stars["source_id"].shape[0]:
        _append(stars, name, np.full(stars["source_id"].shape[0], default, value.dtype))
    _append(stars, name, value)


def _append_blend(group, length: str, delta, n: int) -> None:
    """Append n rows of δ (``BLEND_DELTA``, NaN where absent), float32, compressed; a group begun before the column
    gets NaN for its earlier rows first (``length``: a column whose size counts them)."""
    before = group[length].shape[0] if length in group else 0
    if BLEND_DELTA not in group and before:
        _append(group, BLEND_DELTA, np.full((before, N_BLEND), np.nan, np.float32), compress=True)
    _append(group, BLEND_DELTA, _blend_block(delta, n).astype(np.float32), compress=True)


def _append_padded(group, length: str, name: str, values) -> None:
    """Append rows of a column (float32, compressed); a group begun before the column gets NaN for its earlier rows
    first (``length``: a column whose size counts them)."""
    values = np.asarray(values, np.float32)
    before = group[length].shape[0] if length in group else 0
    if name not in group and before:
        _append(group, name, np.full((before,) + values.shape[1:], np.nan, np.float32), compress=True)
    _append(group, name, values, compress=True)


def _append_amplitude(group, length: str, table: dict, n: int) -> None:
    """Append n rows of Â and σ_Â (``AMPLITUDE``, NaN where the table has none: audit A1)."""
    for k in AMPLITUDE:
        v = table.get(k)
        _append_padded(group, length, k, np.full(n, np.nan) if v is None else np.asarray(v, float).reshape(n))


def _write_draws(group, draws: dict) -> None:
    """Append draws (``DRAW_COLUMNS``, ``BLEND_DELTA`` and ``AMPLITUDE``) to a draws group, float32, compressed."""
    k = len(draws.get("log_l", []))
    _append_blend(group, "log_l", draws.get(BLEND_DELTA), k)
    _append_amplitude(group, "log_l", draws, k)
    _append(group, "z", np.asarray(draws.get("z", np.zeros((0, N_Z))), np.float32).reshape(k, N_Z), compress=True)
    for c in DRAW_COLUMNS[1:]:
        _append(group, c, np.asarray(draws.get(c, np.zeros(0)), np.float32), compress=True)


def append(path, result: StarResult, extra: dict | None = None, attrs: dict | None = None) -> None:
    """Add one star to a shard file (module docstring): its cells, LSP points and draws first, its row last, so that a
    star is done only once its row is written (an interrupted append leaves unreferenced rows, which are ignored)."""
    import h5py
    with h5py.File(path, "a") as h5:
        for k, v in (attrs or {}).items():
            h5.attrs[k] = v
        cells, lsp, draws, stars = (h5.require_group(g) for g in ("cells", "lsp", "draws", "stars"))
        done_rows = stars["source_id"].shape[0] if "source_id" in stars else 0
        for k in stars:                                # an interrupted append's partial row: dropped
            if stars[k].shape[0] > done_rows:
                stars[k].resize(done_rows, axis=0)
        c0 = cells["log_mass"].shape[0] if "log_mass" in cells else 0
        n_cells = len(result.cells.get("log_mass", []))
        fmt = int(h5.attrs.get("cells_format", 1)) if c0 or "stars" in h5 and "source_id" in stars else CELLS_FORMAT
        h5.attrs["cells_format"] = fmt
        _write_cells(cells, result.cells, fmt)
        for k in ("u_edges", "s_nodes", "s_log_weights"):
            if k in result.row:
                h5.attrs[k] = np.asarray(result.row[k], float)
        l0 = lsp["log_weights"].shape[0] if "log_weights" in lsp else 0
        _append(lsp, "z", np.asarray(result.lsp_z, float).reshape(-1, 3))
        _append(lsp, "log_weights", result.lsp_log_weights)
        d0 = draws["log_l"].shape[0] if "log_l" in draws else 0
        n_draws = len(result.draws.get("log_l", []))
        _write_draws(draws, result.draws)
        row = {**{k: np.nan for k in ROW_FLOATS}, **{k: INT_DEFAULTS.get(k, 0) for k in ROW_INTS},
               **{k: False for k in ROW_BOOLS}, **{k: "" for k in ROW_STRINGS}, **result.row, **(extra or {})}
        for k in ROW_FLOATS:
            _row_column(stars, k, float(row[k]), np.nan)
        for k in ROW_INTS:
            _row_column(stars, k, np.int64(row[k]), INT_DEFAULTS.get(k, 0))
        for k in ROW_BOOLS:
            _row_column(stars, k, bool(row[k]), False)
        for k in ROW_STRINGS:
            _row_column(stars, k, np.array(str(row[k]).encode()[:64], "S64"), b"")
        for k, s, n in (("cells_start", c0, n_cells), ("lsp_start", l0, len(result.lsp_log_weights)),
                        ("draws_start", d0, n_draws)):
            _row_column(stars, k, np.int64(s), 0)
            _row_column(stars, k.replace("start", "count"), np.int64(n), 0)
        _append(stars, "status", np.array([result.status.encode()], "S8"))
        _append(stars, "source_id", np.array([result.source_id], np.int64))   # last: the star is done


def _write_cells(group, cells: dict, fmt: int) -> None:
    """Append one star's (or a file's) cells, in canonical form (``CELL_COLUMNS``), to a shard's cells group in format
    ``fmt`` (module docstring)."""
    n = len(cells.get("log_mass", []))
    prof = np.asarray(cells.get("u_profile", np.zeros((0, N_U_PROFILE))), float).reshape(n, N_U_PROFILE)
    _append_blend(group, "log_mass", cells.get(BLEND_DELTA), n)
    _append_amplitude(group, "log_mass", cells, n)
    _append_padded(group, "log_mass", S_PROFILE, _s_block(cells.get(S_PROFILE), n))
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
    out[BLEND_DELTA] = (np.asarray(cells[BLEND_DELTA][s:s + n], float) if BLEND_DELTA in cells
                        else np.full((n, N_BLEND), np.nan))
    for k in AMPLITUDE:                                        # A1; NaN for a shard begun before the columns
        out[k] = np.asarray(cells[k][s:s + n], float) if k in cells else np.full(n, np.nan)
    out[S_PROFILE] = (np.asarray(cells[S_PROFILE][s:s + n], float) if S_PROFILE in cells
                      else np.full((n, N_S_MAX), np.nan))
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


def _open(path, mode: str, locking: bool | None = None):
    """``h5py.File``, with HDF5's file locking off when ``locking`` is False (an h5py without the option: as usual)."""
    import h5py
    if locking is None:
        return h5py.File(path, mode)
    try:
        return h5py.File(path, mode, locking=locking)
    except TypeError:
        return h5py.File(path, mode)


def read(path, locking: bool | None = None) -> dict:
    """A shard (or merged) file: {"stars": columns, "cells": columns, "lsp": columns, "draws": columns, "attrs":
    header}; only the rows of stars whose row was completed (``source_id`` written last, ``append``). ``locking``
    False: HDF5's file lock off (``add_capture``, re-reading the file this process has just written)."""
    with _open(path, "r", locking) as h5:
        out = {g: {k: v[()] for k, v in h5[g].items()} for g in ("stars", "cells", "lsp", "draws") if g in h5}
        out["attrs"] = dict(h5.attrs)
    st = out.get("stars")
    if st and "source_id" in st:
        n = len(st["source_id"])
        out["stars"] = {k: v[:n] for k, v in st.items()}
    return out


def star_cells(stage: dict, i: int) -> dict:
    """Star i's cells (row i of ``stage["stars"]``)."""
    s, n = int(stage["stars"]["cells_start"][i]), int(stage["stars"]["cells_count"][i])
    return _canonical(stage["cells"], s, n)


def star_draws(stage: dict, i: int) -> dict:
    """Star i's NPE-IS draws (row i of ``stage["stars"]``), float64; empty for a star of another method."""
    st = stage["stars"]
    n = int(st["draws_count"][i]) if "draws_count" in st else 0
    if not n:
        return {"z": np.zeros((0, N_Z)), **{c: np.zeros(0) for c in DRAW_COLUMNS[1:]},
                BLEND_DELTA: np.zeros((0, N_BLEND)), **{k: np.zeros(0) for k in AMPLITUDE}}
    s = int(st["draws_start"][i])
    out = {c: np.asarray(stage["draws"][c][s:s + n], float) for c in DRAW_COLUMNS}
    out[BLEND_DELTA] = (np.asarray(stage["draws"][BLEND_DELTA][s:s + n], float) if BLEND_DELTA in stage["draws"]
                        else np.full((n, N_BLEND), np.nan))
    for k in AMPLITUDE:                                        # A1; NaN for a shard begun before the columns
        out[k] = np.asarray(stage["draws"][k][s:s + n], float) if k in stage["draws"] else np.full(n, np.nan)
    return out


def term(stage: dict, i: int, log_density) -> float:
    """Star i's term in the population fit for a density p(x, u): log Σ_cells ∫_cell L p (module docstring)."""
    from .adaptive_grid import integrate
    return integrate(star_grid(star_cells(stage, i), stage["attrs"]["u_edges"]), log_density)


ONE_PER_STAGE = {"prior": "priors", "common_windows": "light curves' common windows",
                 "instrument_windows": "instruments' common windows"}     # attrs every shard of a stage file shares


def merge(paths, out, accept=None) -> int:
    """Shard files into one, the ragged tables' starts rebased; duplicated stars (a shard rerun elsewhere) kept once,
    the first file's row winning. ``accept(i, stars)``, if given, is a mask of file i's rows that may enter (the others
    leave the star to a later file). Raises if two files were run under different prior versions (``attrs["prior"]``),
    or on light curves or an instrument of different common windows (``common_windows``, ``instrument_windows``;
    T1.28 R5); files from before an attribute are not checked for it. Returns the number of stars."""
    import h5py
    seen = set()
    recorded: dict[str, dict[str, str]] = {k: {} for k in ONE_PER_STAGE}
    with h5py.File(out, "w") as h5:
        cells, lsp, draws, stars = (h5.create_group(g) for g in ("cells", "lsp", "draws", "stars"))
        for i, p in enumerate(paths):
            part = read(p)
            if not part.get("stars"):
                continue
            for key, seen_values in recorded.items():
                if key in part["attrs"]:
                    v = part["attrs"][key]
                    seen_values.setdefault(v.decode() if isinstance(v, bytes) else str(v), str(p))
                    if len(seen_values) > 1:
                        raise ValueError(f"the files were run under different {ONE_PER_STAGE[key]}: {seen_values} "
                                         f"(one stage file, one {key})")
            for k, v in part["attrs"].items():
                h5.attrs[k] = v
            c0 = cells["log_mass"].shape[0] if "log_mass" in cells else 0
            l0 = lsp["log_weights"].shape[0] if "log_weights" in lsp else 0
            d0 = draws["log_l"].shape[0] if "log_l" in draws else 0
            _write_cells(cells, _canonical(part["cells"]) if part.get("cells") else {}, CELLS_FORMAT)
            _append(lsp, "z", part["lsp"]["z"])
            _append(lsp, "log_weights", part["lsp"]["log_weights"])
            _write_draws(draws, part.get("draws") or {})
            st = part["stars"]
            n = len(st["source_id"])
            defaults = {**{k: np.full(n, np.nan) for k in ROW_FLOATS},
                        **{k: np.full(n, INT_DEFAULTS.get(k, 0), np.int64) for k in ROW_INTS},
                        **{k: np.zeros(n, bool) for k in ROW_BOOLS}, **{k: np.zeros(n, "S64") for k in ROW_STRINGS},
                        **{f"{t}_{c}": np.zeros(n, np.int64) for t, _ in RAGGED for c in ("start", "count")}}
            st = {**defaults, **st}                    # a shard begun before a column existed: its defaults
            keep = np.array([int(s) not in seen for s in st["source_id"]], bool)
            if accept is not None:
                keep &= np.asarray(accept(i, st), bool)
            seen.update(int(s) for s, k in zip(st["source_id"], keep, strict=True) if k)
            base = {"cells_start": c0, "lsp_start": l0, "draws_start": d0}
            for k, v in st.items():
                if k in ("lsp_capture", "lsp_flag"):     # recomputed for the merged file (``add_capture``)
                    continue
                _append(stars, k, (v + base[k] if k in base else v)[keep])
        h5.attrs["cells_format"] = CELLS_FORMAT
    add_capture(out)
    return len(seen)


def lsp_capture(stage: dict, i: int, width: float = CAPTURE_DEX) -> float:
    """Star i's LSP-capture flag's probability (lab notebook A61, G4): the posterior probability that its ν_c lies
    within ``width`` dex of its LSP's frequency, P(|log₁₀ ν_c − log₁₀ ν_L| < w). From what the stage stored, nothing
    recomputed: NPE-IS's weighted draws (z₀ = log₁₀ ν_c, z₅ = log₁₀ ν_L), or the grid's cells (each at its centre in
    x, weighted by its mass) against the LSP's points at the reference (z₁ = log₁₀ ν_L, their weights). NaN for a star
    with neither."""
    st = stage["stars"]
    d = star_draws(stage, i)
    if d["log_l"].size:
        lw = d["log_l"] + d["log_pi"] - d["log_q"]
        ok = np.isfinite(lw)
        if not ok.any():
            return float("nan")
        w = np.exp(lw[ok] - np.max(lw[ok]))
        near = np.abs(d["z"][ok, 0] - d["z"][ok, 5]) < width
        return float(np.sum(w * near) / np.sum(w))
    n_l = int(st["lsp_count"][i]) if "lsp_count" in st else 0
    n_c = int(st["cells_count"][i]) if "cells_count" in st else 0
    if not n_l or not n_c:
        return float("nan")
    s = int(st["lsp_start"][i])
    nu_l = np.asarray(stage["lsp"]["z"][s:s + n_l], float).reshape(-1, 3)[:, 1]
    wl = np.asarray(stage["lsp"]["log_weights"][s:s + n_l], float)
    wl = np.exp(wl - np.max(wl))
    c = star_cells(stage, i)
    x = 0.5 * (np.asarray(c["x_lo"], float) + np.asarray(c["x_hi"], float))
    wc = np.asarray(c["log_mass"], float)
    wc = np.exp(wc - np.max(wc))
    near = np.abs(x[:, None] - nu_l[None, :]) < width
    return float(wc @ near @ wl / (wc.sum() * wl.sum()))


def add_capture(path) -> None:
    """The merged file's per-star ``lsp_capture`` (``lsp_capture``) and ``lsp_flag`` (it at least ½) columns,
    rewritten. The file is opened with HDF5's lock off: this process has just written and closed it, and on ceph the
    write's lock can outlive the close (rehearsal-v1-pilot's merge, 2026-11-30: "unable to lock file, errno 11")."""
    stage = read(path, locking=False)
    st = stage.get("stars") or {}
    if "source_id" not in st:
        return
    p = np.array([lsp_capture(stage, i) for i in range(len(st["source_id"]))], float)
    with _open(path, "a", locking=False) as h5:
        for name, v in (("lsp_capture", p), ("lsp_flag", np.nan_to_num(p) >= 0.5)):
            if name in h5["stars"]:
                del h5["stars"][name]
            h5["stars"].create_dataset(name, data=v)


def overlay(rung_paths, base, out) -> int:
    """A rung of the fallback ladder laid over the stage it retried (module docstring): ``base``'s merged file with each
    star the rung's shards hold replaced by the rung's row, unless the rung failed it (the base's row is then kept).
    Returns the number of stars."""
    rung_paths = list(rung_paths)

    def accept(i, st):
        if i == len(rung_paths):                       # the base: every row not taken already
            return np.ones(len(st["source_id"]), bool)
        return np.char.decode(np.asarray(st["status"], "S8")) != "failed"
    return merge([*rung_paths, base], out, accept)


def fallback_work(stage: dict, k_hat_max: float | None = None) -> dict:
    """The stars the next rung retries, from a merged stage file read by ``read``: status ``flagged`` or ``failed``,
    and, with ``k_hat_max``, any star with draws whose stored k̂ exceeds it (the threshold re-applied: 0.7 is a
    placeholder until gold-v3). Sorted by source_id: {"source_id", "lightcurve_file", "lightcurve_row", "rung"}, the
    rung the star's row came from. Raises for a selected star whose light curve was not recorded (a shard begun before
    the columns)."""
    st = stage["stars"]
    n = len(st["source_id"])
    status = np.char.decode(np.asarray(st["status"], "S8"))
    pick = np.isin(status, FALLBACK_STATUSES)
    if k_hat_max is not None and "k_hat" in st:
        has_draws = np.asarray(st.get("draws_count", np.zeros(n)), int) > 0
        pick |= has_draws & ~(np.asarray(st["k_hat"], float) <= k_hat_max) & (status != "short")
    row = np.asarray(st.get("lightcurve_row", np.full(n, -1)), np.int64)
    files = np.asarray(st.get("lightcurve_file", np.zeros(n, "S64")), "S64")
    unknown = pick & ((row < 0) | (files == b""))
    if unknown.any():
        raise ValueError(f"{int(unknown.sum())} of the stars to retry have no recorded light curve (a shard begun "
                         f"before lightcurve_file and lightcurve_row): rerun them from their light-curve file")
    order = np.argsort(np.asarray(st["source_id"], np.int64)[pick], kind="stable")
    return {"source_id": np.asarray(st["source_id"], np.int64)[pick][order],
            "lightcurve_file": np.char.decode(files[pick][order]), "lightcurve_row": row[pick][order],
            "rung": np.asarray(st.get("rung", np.zeros(n)), np.int64)[pick][order]}
