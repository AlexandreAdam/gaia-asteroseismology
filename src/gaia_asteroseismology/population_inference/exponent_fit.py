"""The population fit with the scaling relations' exponents free, on each star's stored likelihood (T1.8's first form,
T1.14e; the full rehearsal, study 66).

**The relations** in T1.8's variables (lab notebook A31), in log₁₀ relative to the Sun, x = (m, l, τ):

    log νmax = c_ν + a_g log g + b_ν τ + γ_ν φ,      log g = m − l + 4 τ,
    log Δν   = c_Δ + a_ρ log ρ̄ + b_Δ τ + γ_Δ φ,      log ρ̄ = m − 1.5 l + 6 τ,

φ = [Fe/H], so that y = A x + c with x = (m, l, τ, φ), A = [[a_g, −a_g, 4a_g + b_ν, γ_ν], [a_ρ, −1.5a_ρ, 6a_ρ + b_Δ, γ_Δ]]
and c = b₀ + f (b₀ the solar values, ``scaling_relations``). The textbook law is a_g = 1, b_ν = −½, a_ρ = ½, b_Δ = 0, f = 0: A is then
``scaling_relations.A``. Each relation has an intrinsic scatter s.

**The latents' population** (A35: a population density for the latents, fitted with everything else): the mass
m = μ_M + k (φ − E φ) + N(0, σ_M²), its dependence on the metallicity at fixed L and T_eff (A31: the isochrones' 0.36 dex
per dex; ignored, it fakes a metallicity term or bends the exponents wherever [Fe/H] correlates with L); the luminosity
l ~ N(μ_l, σ_l²); the temperature along the giant branch, τ = τ₀ + β (l − 3) + N(0, σ_τ²); the metallicity
φ = μ_φ + ρ (l − 3) + N(0, σ_φ²). Without it (flat priors on l and τ, the hierarchical model's), Gaia's 0.08 dex luminosities dilute the
slopes: a_g came out at 0.86 for a true 1, the bias growing with the stars' number (2026-11-24). **The measurements**,
the hierarchical model's: l̂ = l + N(0, σ_L²), a share η of outliers with σ_L² + σ_out²; τ̂ = τ + N(0, σ_T²); a few anchors
m̂ = m + N(0, σ_A²); the catalogue's φ̂ = φ + N(0, σ_φ̂²), each star's error (A47's error model; its shared offset cannot be
fitted here, absorbed by f and μ_M, and is the spectroscopic validation's to bound). With each star's measurement
covariance R_n of (l̂, τ̂, φ̂) (``Survey.R_obs``: the thermometer's, ``stars.thermometer.fit_star_metallicity``, through
``measurements_from_thermometer``; audit B2), R_n replaces σ_L², σ_T² and σ_φ̂² with their correlations, and the
outliers add σ_out² to l̂'s variance; a star without a measured φ̂ keeps R_n's (l̂, τ̂) block only. Parallax errors grow
with distance, so σ_l̂ grows along the branch: a single σ_L corrects the errors in variables wrongly, by l. Everything is Gaussian given the outlier state z: the measurements o give x | o ~ N(μ_x|o, Σ_x|o)
and their own evidence N(o; H μ_x, H Σ_x Hᵀ + R_z), and then

    y | o ~ N(A μ_x|o + c,  A Σ_x|o Aᵀ + diag s²),

and the star's marginal is

    log Z_n(θ) = log Σ_z w_z N(o; H μ_x, H Σ_x Hᵀ + R_z) ∫ L_n(y) N(y; A μ_x|o,z + c, A Σ_x|o,z Aᵀ + diag s²) dy,

in one of three forms, by what the star's likelihood L_n is (a survey may mix them, star by star: ``Survey.from_stars``):

* **its grid cells** (``star_inference.star_stage``; A41's contract: the population density integrated over each stored
  cell, ``adaptive_grid.integrate``): the stored likelihood is constant over each cell, L = e^{m}/(w_x w_u) for a cell
  of mass m and widths (w_x, w_u) in (x, u) = (log₁₀ ν_c, log₁₀ n); a column cell is one piece per bin of u, of mass
  m + g_j − log n_u (``pieces_from_cells``). In y = (x, x − u) the density is a Gaussian N(μ, C); at fixed x its integral
  over the piece's u-range is a difference of normal CDFs of y₂ given x (mean μ₂ + C₁₂/C₁₁ (x − μ₁), variance
  C₂₂ − C₁₂²/C₁₁), exact; over x, ``X_NODES`` = 2 Gauss–Legendre nodes (cells are narrow in x: 2 nodes agree with 8 to
  10⁻⁶ nat):

      ∫_piece L p dy = (e^{m}/w_u) Σ_a w_a N(x_a; μ₁, C₁₁) [Φ(z_a⁺) − Φ(z_a⁻)],

  every stored cell, with no truncation (audit B1: a cap on the components, and a cut 20 nats below the star's peak,
  both biased Λ);
* **a Gaussian mixture** L(y) = Σ_p e^{λ_p} N(y; μ_p, S_p) (``components_from_truth``: a star whose y is measured with a
  Gaussian error, the fit's own checks), closed form:
  Σ_p e^{λ_p} N(μ_p; A μ_x|o,z + c, A Σ_x|o,z Aᵀ + diag s² + S_p);
* **weighted draws** (NPE-IS, the per-star stage's ``npe-is``; audit F5, design T1 §2b): K draws z_k of the proposal q,
  each with w_k = L(z_k) π(z_k) / q(z_k), π the interim prior of the nuisances (uniform in q, s and the LSP's box; none
  in x, u), so that (1/K) Σ_k w_k p(y_k) → ∫ L p dy for any density p in y_k = (x_k, x_k − u_k), the same integral as
  the cells' with their per-star constant aside:

      ∫ L N(y; m, C) dy ≈ log Σ_k w̃_k N(y_k; m, C),    w̃_k = w_k / K,

  over at most ``MAX_DRAWS`` draws a star (``draws_from_stage``: beyond them, resampled in proportion to w, each then
  carrying Ŵ = Σ w_k / K / M): unbiased for every θ, its error that of importance sampling under the density p, whose
  effective draws (ESS_Λ) shrink where p sits away from the star's interim posterior (Essick & Farr 2022).

**The selection** (audit B3; A35: T1's cut is on measured values, T1.1). A cut on the measured (l̂, τ̂), a box
l_lo ≤ l̂ ≤ l_hi, τ_lo ≤ τ̂ ≤ τ_hi(l̂) (``Survey.box``, per star or for all; the hot edge may slope,
τ_hi(l̂) = τ_hi + s (l̂ − l_lo), T1's band following the giant branch, 2026-12-02), lets the errors carry stars in across its
edges; each star's term is then the density of its measurements given that it was kept, log Z_n − log P_n(S | θ), with

    P_n(S | θ) = Σ_z w_z P((l̂, τ̂) ∈ box),   (l̂, τ̂) ~ N(μ_x's (l, τ), (Σ_x + R_z)'s (l, τ) block),

the population's marginal convolved with the star's own errors (``selection_log_prob``: exact up to a 32-node
quadrature, 10⁻⁸ nat against scipy's bivariate normal). Without it a T1-like survey (σ_l̂ 0.03 → 0.18 dex along the
branch, the luminosities falling 14× across 2.5–3.7) gave a_g 1.054 ± 0.021 and a_ρ 0.528 ± 0.009 for 1 and ½; with it,
1.006 ± 0.019 and 0.501 ± 0.008. The population p(x | Λ) is then the kept stars' parent population, wider than the box
(μ_l may fall outside it). Cuts that need no term: on G (measured to mmag: a cut on the true value, which shapes the
parent population, fitted, and is independent of y at given x) and on the number of rows (the scanning law's). A cut
that depends on y (T1's ŝ_G ≤ 0.1, through the amplitude) is not modelled here (audit B3b).

**The population models** (``law_models``; ``model=`` in ``log_likelihood``, ``log_prior`` and ``fit``): a model
holds parameters fixed, changes each star's term in y (the contamination component: the inner integral becomes
(1 − ε) ∫ L N(y; m, C) dy + ε ∫ L N(y; m, C + W² I) dy, for cells and mixtures alike) and adds priors (the mass
spread's), each with its assumptions stated; its extra parameters (logit ε) follow ``NAMES`` in θ. None is the baseline.

θ = (a_g, b_ν, a_ρ, b_Δ, f_ν, f_Δ, log s_ν, log s_Δ, μ_M, log σ_M, logit η, μ_l, log σ_l, τ₀, β, log σ_τ, γ_ν, γ_Δ, k,
μ_φ, log σ_φ, ρ) is fitted (a survey without metallicities holds the last six fixed: ``NO_METALLICITY``) by maximising Σ_n log Z_n plus weak
priors (``PRIOR_WIDTHS``), with L-BFGS on JAX's exact gradient; its errors from the Hessian.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``a_g``, ``b_nu``   a_g, b_ν    νmax's exponents of g and of T_eff (beyond g's)
``a_rho``, ``b_dnu``  a_ρ, b_Δ  Δν's exponents of ρ̄ and of T_eff
``f``               f           the relations' offsets from the solar values [dex]
``s``               s           their intrinsic scatter [dex]
``lw``, ``mu``, ``S``  λ_p, μ_p, S_p  a star's mixture components (log weight, mean, covariance)
``pieces``          —           a star's grid cells as pieces (x_lo, x_hi, u_lo, u_hi, log mass)
``draws``           y_k, w̃_k    a star's weighted draws (y₁, y₂, log w̃), NPE-IS's
``kind``            —           each star's form in a mixed survey (``KINDS``)
``theta``           θ           the fitted parameters (module docstring)
``box``             —           the selection's edges on (l̂, τ̂) (l_lo, l_hi, τ_lo, τ_hi, s): s the hot edge's slope
``P``               P_n(S | θ)  the chance that star n's measurements pass the cut
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B5, "The population"; the lab notebook (notes/lab_notebook),
Chapter A31, "The relations to measure", and Chapter A35, "The population fit"; PLAN T1.8, T1.14e.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hierarchical_model import SIG_A, SIG_L, SIG_OUT, SIG_T
from .scaling_relations import B0

NAMES = ("a_g", "b_nu", "a_rho", "b_dnu", "f_nu", "f_dnu", "log_s_nu", "log_s_dnu", "mu_M", "log_sig_M", "logit_eta",
         "mu_l", "log_sig_l", "tau0", "beta", "log_sig_tau", "gamma_nu", "gamma_dnu", "k_feh", "mu_feh", "log_sig_feh",
         "rho_feh")
NO_METALLICITY = {"gamma_nu": 0.0, "gamma_dnu": 0.0, "k_feh": 0.0, "mu_feh": 0.0, "log_sig_feh": float(np.log(0.3)),
                  "rho_feh": 0.0}
MISSING = 1e6              # an absent anchor's variance: it informs nothing
FLAT_LATENTS = {"log_sig_l": float(np.log(10.0)), "beta": 0.0, "log_sig_tau": float(np.log(10.0))}   # the M5 model's
TEXTBOOK = {"a_g": 1.0, "b_nu": -0.5, "a_rho": 0.5, "b_dnu": 0.0, "f_nu": 0.0, "f_dnu": 0.0,
            "log_s_nu": float(np.log(0.01)), "log_s_dnu": float(np.log(0.01)), "gamma_nu": 0.0, "gamma_dnu": 0.0,
            "k_feh": 0.0}
# weak priors about TEXTBOOK; the scatters' (a factor of e^1.5 ≈ 4 either way) keeps the optimum finite where the data
# hardly constrain a scatter (a few hundred stars), without steering it where they do
PRIOR_WIDTHS = {"a_g": 0.5, "b_nu": 2.0, "a_rho": 0.5, "b_dnu": 2.0, "f_nu": 0.3, "f_dnu": 0.3, "log_s_nu": 1.5,
                "log_s_dnu": 1.5, "gamma_nu": 1.0, "gamma_dnu": 1.0, "k_feh": 1.0}
X_NODES = 2                # Gauss–Legendre nodes in x per cell piece
SELECTION_NODES = 32       # Gauss–Legendre nodes of the selection's integral in Φ(l̂) (audit B3)
EDGE_FAR = 1e3             # an open edge of the selection's box, finite (dex): no ∞ under the gradient
STAR_CHUNK = 8             # stars per chunk of the cells' integral (memory, under the gradient)
MAX_DRAWS = 1024           # NPE-IS's draws kept a star in the fit (``draws_from_stage``)
KINDS = ("mixture", "cells", "draws")    # a star's form in a mixed survey (``Survey.kind``)


def exponent_matrix(a_g, b_nu, a_rho, b_dnu, gamma_nu=0.0, gamma_dnu=0.0):
    """A of the module docstring (numpy or JAX scalars), (2, 4)."""
    import jax.numpy as jnp
    return jnp.array([[a_g, -a_g, 4 * a_g + b_nu, gamma_nu], [a_rho, -1.5 * a_rho, 6 * a_rho + b_dnu, gamma_dnu]])


def pieces_from_cells(cells: dict, u_edges) -> np.ndarray:
    """A star's stored cells (``star_inference.star_stage``) as pieces (P, 5): (x_lo, x_hi, u_lo, u_hi, log mass), a cell
    refined in u one piece, a column cell one piece per bin of u (mass m + g_j − log n_u, its profile g); every cell,
    none dropped (module docstring)."""
    x_lo, x_hi, u_lo, u_hi = (np.asarray(cells[k], float) for k in ("x_lo", "x_hi", "u_lo", "u_hi"))
    lm = np.asarray(cells["log_mass"], float)
    prof = np.asarray(cells["u_profile"], float).reshape(len(lm), -1)
    edges = np.asarray(u_edges, float)
    col = np.all(np.isfinite(prof), axis=1) if prof.size else np.zeros(len(lm), bool)
    out = [np.stack([x_lo[~col], x_hi[~col], u_lo[~col], u_hi[~col], lm[~col]], -1)]
    if col.any():
        n_u = prof.shape[1]
        for j in range(n_u):
            n = int(col.sum())
            out.append(np.stack([x_lo[col], x_hi[col], np.full(n, edges[j]), np.full(n, edges[j + 1]),
                                 lm[col] + prof[col, j] - np.log(n_u)], -1))
    pieces = np.concatenate(out)
    return pieces[np.isfinite(pieces[:, 4])]


def _log_diff_ndtr(a, b):
    """log(Φ(b) − Φ(a)) for a ≤ b, stable in both tails: in the upper tail Φ(b) − Φ(a) = Φ(−a) − Φ(−b), so the bounds
    are flipped before the logs and one branch is evaluated. Selecting between two evaluated branches instead (jnp.where)
    would keep the value but not the gradient: the discarded branch's −∞ gives NaN under jax.grad (0 · NaN)."""
    import jax.numpy as jnp
    from jax.scipy.special import log_ndtr
    flip = a + b > 0
    la, lb = log_ndtr(jnp.where(flip, -b, a)), log_ndtr(jnp.where(flip, -a, b))
    return lb + jnp.log(-jnp.expm1(jnp.minimum(la - lb, -1e-300)))


def cells_log_term(pieces, my, cy):
    """log ∫ L(y) N(y; my, cy) dy for stars given as pieces (N, P, 5), means my (N, 2) and covariances cy (N, 2, 2)
    (module docstring); padding pieces carry log mass −inf. JAX."""
    import jax.numpy as jnp
    from jax.scipy.special import logsumexp
    t, w = np.polynomial.legendre.leggauss(X_NODES)
    t, lw = jnp.asarray(t / 2), jnp.asarray(np.log(w / 2))
    x_lo, x_hi, u_lo, u_hi, lm = (pieces[..., k] for k in range(5))
    pad = ~jnp.isfinite(lm)
    wx = jnp.where(pad, 1.0, x_hi - x_lo)
    wu = jnp.where(pad, 1.0, u_hi - u_lo)
    xa = ((x_lo + x_hi) / 2)[..., None] + t * wx[..., None]                       # (N, P, nodes)
    c11, c12, c22 = cy[:, 0, 0], cy[:, 0, 1], cy[:, 1, 1]
    m1, m2 = my[:, 0][:, None, None], my[:, 1][:, None, None]
    log_px = -0.5 * ((xa - m1) ** 2 / c11[:, None, None] + jnp.log(2 * jnp.pi * c11)[:, None, None])
    mean2 = m2 + (c12 / c11)[:, None, None] * (xa - m1)
    sd2 = jnp.sqrt(c22 - c12**2 / c11)[:, None, None]
    z_lo = (xa - jnp.where(pad, 1.0, u_hi)[..., None] - mean2) / sd2            # y₂ = x − u over [x − u_hi, x − u_lo]
    z_hi = (xa - jnp.where(pad, 0.0, u_lo)[..., None] - mean2) / sd2
    terms = (jnp.where(pad, -jnp.inf, lm - jnp.log(wu))[..., None] + lw + log_px + _log_diff_ndtr(z_lo, z_hi))
    return logsumexp(terms, axis=(1, 2))


def draws_from_stage(draws: dict, max_draws: int = MAX_DRAWS, rng=None) -> np.ndarray:
    """A star's NPE-IS draws (``star_stage.star_draws``: z, log L, log q, log π) as (M, 3): y = (x, x − u) and log w̃
    (module docstring); draws without weight dropped; beyond ``max_draws`` (0: all), resampled systematically in
    proportion to w, each carrying the mean weight."""
    z = np.asarray(draws["z"], float)
    lw = np.asarray(draws["log_l"], float) + np.asarray(draws["log_pi"], float) - np.asarray(draws["log_q"], float)
    ok = np.isfinite(lw) & np.all(np.isfinite(z[:, :2]), axis=1)
    if not ok.any():
        raise ValueError("a star's draws carry no weight")
    k = len(lw)
    y = np.stack([z[ok, 0], z[ok, 0] - z[ok, 1]], -1)
    lw = lw[ok] - np.log(k)
    if max_draws and len(lw) > max_draws:
        top = np.max(lw)
        w = np.exp(lw - top)
        rng = np.random.default_rng(0) if rng is None else rng
        c = np.cumsum(w) / w.sum()
        pick = np.minimum(np.searchsorted(c, (rng.uniform() + np.arange(max_draws)) / max_draws), len(lw) - 1)
        y = y[pick]
        lw = np.full(max_draws, top + np.log(w.sum()) - np.log(max_draws))
    return np.concatenate([y, lw[:, None]], -1)


def draws_log_term(draws, my, cy):
    """log Σ_k w̃_k N(y_k; my, cy) for each star (module docstring), JAX; ``draws`` (N, M, 3), padded with log w̃ −∞."""
    import jax.numpy as jnp
    from jax.scipy.special import logsumexp
    d = draws[..., :2] - my[:, None]
    det = cy[:, 0, 0] * cy[:, 1, 1] - cy[:, 0, 1] * cy[:, 1, 0]
    quad = (cy[:, None, 1, 1] * d[..., 0] ** 2 - 2 * cy[:, None, 0, 1] * d[..., 0] * d[..., 1]
            + cy[:, None, 0, 0] * d[..., 1] ** 2) / det[:, None]
    return logsumexp(draws[..., 2] - 0.5 * quad, axis=1) - 0.5 * jnp.log((2 * jnp.pi) ** 2 * det)


def components_from_truth(logy, width: float = 1e-3):
    """A star whose light curve fixed y exactly (to ``width`` dex): one narrow component, the population fit's own
    check, the per-star method left out."""
    return np.zeros(1), np.asarray(logy, float)[None, :], np.eye(2)[None] * width**2


@dataclass
class Survey:
    """The stars' likelihoods, as Gaussian mixtures padded to (N, K) or, with ``pieces``, as grid cells padded to (N, P, 5)
    (module docstring), and their measurements (log₁₀ relative to the Sun; NaN: no anchor, no metallicity): Gaia's L and
    T_eff, the anchors' masses, the catalogue's [Fe/H] and its error."""

    lw: np.ndarray
    mu: np.ndarray
    S: np.ndarray
    L_obs: np.ndarray
    T_obs: np.ndarray
    M_obs: np.ndarray
    F_obs: np.ndarray | None = None
    F_err: np.ndarray | None = None
    pieces: np.ndarray | None = None
    R_obs: np.ndarray | None = None          # (N, 3, 3): each star's covariance of (l̂, τ̂, φ̂); None: the global σ's
    box: np.ndarray | None = None            # (N, 5): (l_lo, l_hi, τ_lo, τ_hi at l_lo, slope s); None: no selection
    draws: np.ndarray | None = None          # (N_d, M, 3): the draws' stars' (y₁, y₂, log w̃), padded with −∞
    kind: np.ndarray | None = None           # (N,): each star's form (``KINDS``); None: all cells if pieces, else mixture

    def __post_init__(self):
        n = len(self.L_obs)
        if self.F_obs is None:
            self.F_obs = np.full(n, np.nan)
        if self.F_err is None:
            self.F_err = np.full(n, 0.1)

    @property
    def has_metallicity(self) -> bool:
        return bool(np.any(np.isfinite(np.asarray(self.F_obs))))

    @classmethod
    def build(cls, comps, L_obs, T_obs, M_obs, F_obs=None, F_err=None, R_obs=None, box=None) -> Survey:
        k = max(len(c[0]) for c in comps)
        n = len(comps)
        lw = np.full((n, k), -np.inf)
        mu = np.zeros((n, k, 2))
        S = np.tile(np.eye(2), (n, k, 1, 1))
        for i, (a, b, c) in enumerate(comps):
            lw[i, : len(a)], mu[i, : len(a)], S[i, : len(a)] = a - np.max(a), b, c
        return cls(lw, mu, S, np.asarray(L_obs, float), np.asarray(T_obs, float), np.asarray(M_obs, float),
                   None if F_obs is None else np.asarray(F_obs, float),
                   None if F_err is None else np.broadcast_to(np.asarray(F_err, float), (n,)).copy(),
                   R_obs=_checked_covariances(R_obs, n), box=_checked_box(box, L_obs, T_obs))

    @classmethod
    def from_cells(cls, pieces, L_obs, T_obs, M_obs, F_obs=None, F_err=None, R_obs=None, box=None) -> Survey:
        """Stars given by their grid cells (``pieces_from_cells`` each), padded with pieces of log mass −inf."""
        n, p = len(pieces), max(len(q) for q in pieces)
        out = np.tile(np.array([0.0, 1.0, 0.0, 1.0, -np.inf]), (n, p, 1))
        for i, q in enumerate(pieces):
            q = np.asarray(q, float)
            out[i, : len(q)] = q
            out[i, : len(q), 4] -= np.max(q[:, 4])                 # each star's own scale: a constant in θ
        empty = np.zeros((n, 0))
        return cls(empty, np.zeros((n, 0, 2)), np.zeros((n, 0, 2, 2)), np.asarray(L_obs, float),
                   np.asarray(T_obs, float), np.asarray(M_obs, float),
                   None if F_obs is None else np.asarray(F_obs, float),
                   None if F_err is None else np.broadcast_to(np.asarray(F_err, float), (n,)).copy(), out,
                   R_obs=_checked_covariances(R_obs, n), box=_checked_box(box, L_obs, T_obs))


    @classmethod
    def from_stars(cls, likelihoods, L_obs, T_obs, M_obs, F_obs=None, F_err=None, R_obs=None, box=None) -> Survey:
        """Stars each in its own form (a mixed survey: the grid's fallback stars and NPE-IS's in one fit), each item
        ("cells", ``pieces_from_cells``'s pieces), ("draws", ``draws_from_stage``'s array) or ("mixture", (λ, μ, S));
        each form's arrays hold its own stars, in order."""
        kind = np.array([KINDS.index(k) for k, _ in likelihoods], np.int8)
        n = len(likelihoods)
        comps = [v for k, v in likelihoods if k == "mixture"]
        mix = cls.build(comps, *(np.zeros(len(comps)),) * 3) if comps else None
        cells = [v for k, v in likelihoods if k == "cells"]
        pieces = cls.from_cells(cells, *(np.zeros(len(cells)),) * 3).pieces if cells else None
        sets = [np.asarray(v, float) for k, v in likelihoods if k == "draws"]
        draws = None
        if sets:
            m = max(len(d) for d in sets)
            draws = np.tile(np.array([0.0, 0.0, -np.inf]), (len(sets), m, 1))
            for i, d in enumerate(sets):
                draws[i, : len(d)] = d
                draws[i, : len(d), 2] -= np.max(d[:, 2])               # each star's own scale: a constant in θ
        return cls(np.zeros((0, 1)) if mix is None else mix.lw, np.zeros((0, 1, 2)) if mix is None else mix.mu,
                   np.tile(np.eye(2), (0, 1, 1, 1)) if mix is None else mix.S, np.asarray(L_obs, float),
                   np.asarray(T_obs, float), np.asarray(M_obs, float),
                   None if F_obs is None else np.asarray(F_obs, float),
                   None if F_err is None else np.broadcast_to(np.asarray(F_err, float), (n,)).copy(), pieces,
                   R_obs=_checked_covariances(R_obs, n), box=_checked_box(box, L_obs, T_obs), draws=draws, kind=kind)


def _checked_covariances(R_obs, n: int):
    """Each star's (l̂, τ̂, φ̂) covariance as (n, 3, 3) floats, finite and positive on the (l̂, τ̂) block."""
    if R_obs is None:
        return None
    R = np.asarray(R_obs, float)
    if R.shape != (n, 3, 3):
        raise ValueError(f"R_obs has shape {R.shape}, not ({n}, 3, 3)")
    lt = R[:, :2, :2]
    if not np.all(np.isfinite(lt)) or np.any(lt[:, 0, 0] <= 0) or np.any(lt[:, 1, 1] <= 0) or \
            np.any(lt[:, 0, 0] * lt[:, 1, 1] - lt[:, 0, 1] ** 2 <= 0):
        raise ValueError("R_obs: each star's (l, τ) block must be finite and positive definite")
    return R


def _checked_box(box, L_obs, T_obs):
    """The selection's edges as (n, 5) floats (l_lo, l_hi, τ_lo, τ_hi, s), one row for all stars or one per star, the
    hot edge τ_hi + s (l − l_lo) (s = 0 where four edges are given: a box); open edges ±∞ become ±``EDGE_FAR``. Every
    star must lie inside its own selection: a star the cut would have removed cannot be in the sample it defines."""
    if box is None:
        return None
    L, T = np.asarray(L_obs, float), np.asarray(T_obs, float)
    raw = np.atleast_2d(np.asarray(box, float))
    if raw.shape[-1] == 4:
        raw = np.concatenate([raw, np.zeros(raw.shape[:-1] + (1,))], axis=-1)
    b = np.broadcast_to(raw, (L.size, 5)).copy()
    b[:, :4] = np.clip(b[:, :4], -EDGE_FAR, EDGE_FAR)
    hot = b[:, 3] + b[:, 4] * (b[:, 1] - b[:, 0])                      # the hot edge at l_hi
    if np.any(np.isnan(b)) or np.any(b[:, 0] >= b[:, 1]) or np.any(b[:, 2] >= b[:, 3]) or np.any(b[:, 2] >= hot):
        raise ValueError("box: each star's edges must be ordered (l_lo < l_hi, τ_lo < τ_hi over the whole range)")
    outside = ~((L >= b[:, 0]) & (L <= b[:, 1]) & (T >= b[:, 2]) & (T <= b[:, 3] + b[:, 4] * (L - b[:, 0])))
    if outside.any():
        raise ValueError(f"box: {int(outside.sum())} stars lie outside their own selection (the cut is applied first)")
    return b


def selection_log_prob(m, V, box):
    """log P((l̂, τ̂) ∈ box) for (l̂, τ̂) ~ N(m, V), per star (m (N, 2), V (N, 2, 2), box (N, 5) or (N, 4); module
    docstring):

        P = ∫_{l_lo}^{l_hi} N(l; m₁, V₁₁) [Φ((τ_hi(l) − c(l))/s) − Φ((τ_lo − c(l))/s)] dl,   τ_hi(l) = τ_hi + k (l − l_lo),
        c(l) = m₂ + V₁₂/V₁₁ (l − m₁),   s² = V₂₂ − V₁₂²/V₁₁,

    in u = Φ((l − m₁)/√V₁₁), where N(l) dl = du: P = (u_hi − u_lo) Σ_k w_k g(l(u_k)), ``SELECTION_NODES`` Gauss–Legendre
    nodes over [u_lo, u_hi]. A box above the mean is reflected first (z → −z), so that u stays in Φ's lower half where
    it is accurate, and z is held above −37 (Φ underflows below): such a box holds nothing, its P ≈ 0 either way."""
    import jax.numpy as jnp
    from jax.scipy.special import logsumexp, ndtr, ndtri
    sd = jnp.sqrt(V[:, 0, 0])
    a, b = (box[:, 0] - m[:, 0]) / sd, (box[:, 1] - m[:, 0]) / sd
    flip = a + b > 0
    sign = jnp.where(flip, -1.0, 1.0)
    lo, hi = jnp.maximum(jnp.where(flip, -b, a), -37.0), jnp.maximum(jnp.where(flip, -a, b), -36.0)
    t, w = np.polynomial.legendre.leggauss(SELECTION_NODES)
    t, w = 0.5 * (t + 1.0), 0.5 * w
    u_lo, u_hi = ndtr(lo), ndtr(hi)
    z = sign[:, None] * ndtri(u_lo[:, None] + (u_hi - u_lo)[:, None] * t[None])               # (N, K)
    c = m[:, 1:2] + (V[:, 0, 1] / sd)[:, None] * z
    s = jnp.sqrt(V[:, 1, 1] - V[:, 0, 1] ** 2 / V[:, 0, 0])[:, None]
    hot = box[:, 3:4]
    if box.shape[1] > 4:                                                       # the hot edge's slope k
        hot = hot + box[:, 4:5] * (m[:, 0:1] + sd[:, None] * z - box[:, 0:1])
    log_g = _log_diff_ndtr((box[:, 2:3] - c) / s, (hot - c) / s)
    return _log_diff_ndtr(lo, hi) + logsumexp(log_g + jnp.log(w)[None], axis=1)


def measurements_from_thermometer(ell, tau, cov, feh_measured) -> dict:
    """The thermometer's per-star results as the fit's measurements: ``ell`` = log₁₀ L/L☉ (as the fit's l), ``tau`` the
    absolute log₁₀ T_eff (the fit's τ is relative to the Sun: τ − log₁₀ T☉, ``scaling_relations.LOG_TEFF_SUN``),
    ``cov`` (N, 3, 3) of (ℓ, τ, φ) (``fit_star_metallicity``), ``feh_measured`` (N,) φ where a catalogue measured it,
    NaN where not (that star's φ row then carries nothing). Returns L_obs, T_obs, F_obs, F_err, R_obs for ``Survey``."""
    from .scaling_relations import LOG_TEFF_SUN
    cov = np.array(cov, float)
    F = np.asarray(feh_measured, float)
    missing = ~np.isfinite(F)
    cov[missing, 2, :] = cov[missing, :, 2] = 0.0
    cov[missing, 2, 2] = MISSING
    return {"L_obs": np.asarray(ell, float), "T_obs": np.asarray(tau, float) - LOG_TEFF_SUN, "F_obs": F,
            "F_err": np.where(missing, 0.1, np.sqrt(cov[:, 2, 2])), "R_obs": cov}


def _unpack(th):
    import jax.numpy as jnp
    p = dict(zip(NAMES, [th[i] for i in range(len(NAMES))], strict=True))
    A = exponent_matrix(p["a_g"], p["b_nu"], p["a_rho"], p["b_dnu"], p["gamma_nu"], p["gamma_dnu"])
    c = jnp.asarray(B0) + jnp.array([p["f_nu"], p["f_dnu"]])
    s2 = jnp.exp(2 * jnp.array([p["log_s_nu"], p["log_s_dnu"]]))
    eta = 1 / (1 + jnp.exp(-p["logit_eta"]))
    return p, A, c, s2, eta


def _in_chunks(term, table, pad_row, my, cy, chunk: int = STAR_CHUNK):
    """``term`` (``cells_log_term``, ``draws_log_term``) over the stars in chunks of ``chunk`` (``lax.map``, each chunk
    rematerialized under the gradient, so that memory holds one chunk's pieces or draws at a time)."""
    import jax
    import jax.numpy as jnp
    n = table.shape[0]
    extra = (-n) % chunk
    if extra:
        pad = jnp.broadcast_to(jnp.asarray(pad_row), (extra,) + table.shape[1:])
        table = jnp.concatenate([table, pad])
        my = jnp.concatenate([my, jnp.zeros((extra, 2))])
        cy = jnp.concatenate([cy, jnp.broadcast_to(jnp.eye(2), (extra, 2, 2))])
    m = table.shape[0] // chunk
    f = jax.checkpoint(lambda a: term(*a))
    out = jax.lax.map(f, (table.reshape((m, chunk) + table.shape[1:]), my.reshape(m, chunk, 2),
                          cy.reshape(m, chunk, 2, 2)))
    return out.reshape(-1)[:n]


def _cells_in_chunks(pieces, my, cy, chunk: int = STAR_CHUNK):
    """``cells_log_term`` over the stars in chunks (``_in_chunks``)."""
    return _in_chunks(cells_log_term, pieces, [0.0, 1.0, 0.0, 1.0, -np.inf], my, cy, chunk)


def _mixture_log_term(lw, mu, S, my, cy):
    """log Σ_p e^{λ_p} N(μ_p; my, cy + S_p) for each star (module docstring)."""
    import jax.numpy as jnp
    from jax.scipy.special import logsumexp
    C = cy[:, None] + S                                                                        # (N, K, 2, 2)
    d = mu - my[:, None]
    det = C[..., 0, 0] * C[..., 1, 1] - C[..., 0, 1] * C[..., 1, 0]
    quad = (C[..., 1, 1] * d[..., 0] ** 2 - 2 * C[..., 0, 1] * d[..., 0] * d[..., 1]
            + C[..., 0, 0] * d[..., 1] ** 2) / det
    return logsumexp(lw - 0.5 * (jnp.log((2 * jnp.pi) ** 2 * det) + quad), axis=1)


def log_likelihood(th, data: Survey, model=None):
    """Σ_n log Z_n(θ) (module docstring), JAX. ``model``: a population model (``law_models.LawModel``; None: the
    baseline), its contamination component mixing each star's term in y with the law widened by W dex; θ then holds
    the model's extra parameters after ``NAMES``."""
    import jax.numpy as jnp
    shares = None if model is None else model.log_shares(th)
    widen = None if shares is None else jnp.eye(2) * model.contamination.width ** 2

    def y_term(my, cy):
        """log ∫ L_n(y) N(y; my, cy) dy for every star: its cells, its weighted draws or its Gaussian mixture."""
        if data.kind is None:
            if data.pieces is not None:
                return _cells_in_chunks(data.pieces, my, cy)
            return _mixture_log_term(data.lw, data.mu, data.S, my, cy)
        out = jnp.zeros(my.shape[0])
        for k, form in enumerate(KINDS):
            idx = np.flatnonzero(np.asarray(data.kind) == k)            # static: the survey's own split
            if not idx.size:
                continue
            m, c = my[idx], cy[idx]
            if form == "mixture":
                t = _mixture_log_term(data.lw, data.mu, data.S, m, c)
            elif form == "cells":
                t = _cells_in_chunks(data.pieces, m, c)
            else:
                t = _in_chunks(draws_log_term, data.draws, [0.0, 0.0, 0.0], m, c)
            out = out.at[idx].set(t)
        return out
    p, A, c, s2, eta = _unpack(th)
    var_M, var_l, var_t, var_f = (jnp.exp(2 * p[k]) for k in ("log_sig_M", "log_sig_l", "log_sig_tau", "log_sig_feh"))
    beta, k, rho = p["beta"], p["k_feh"], p["rho_feh"]
    # x = (m, l, τ, φ) = μ_x + B z, z independent with variances D (module docstring)
    mu_x = jnp.array([p["mu_M"], p["mu_l"], p["tau0"] + beta * (p["mu_l"] - 3.0), p["mu_feh"] + rho * (p["mu_l"] - 3.0)])
    B = jnp.array([[1.0, k * rho, 0.0, k], [0.0, 1.0, 0.0, 0.0], [0.0, beta, 1.0, 0.0], [0.0, rho, 0.0, 1.0]])
    cov_x = B @ jnp.diag(jnp.array([var_M, var_l, var_t, var_f])) @ B.T
    anchored, measured = jnp.isfinite(data.M_obs), jnp.isfinite(data.F_obs)
    o = jnp.stack([jnp.where(anchored, data.M_obs, 0.0), data.L_obs, data.T_obs,
                   jnp.where(measured, data.F_obs, 0.0)], -1)                                     # (N, 4); H = I
    var_anchor = jnp.where(anchored, SIG_A**2, MISSING)
    var_feh = jnp.where(measured, data.F_err**2, MISSING)
    absent = 0.5 * jnp.log(2 * jnp.pi * MISSING) * ((~anchored).astype(float) + (~measured).astype(float))
    n = o.shape[0]
    if data.R_obs is None:                                    # the global σ's, uncorrelated
        R3 = jnp.einsum("nk,kj->nkj", jnp.stack([jnp.full_like(var_anchor, SIG_L**2),
                                                  jnp.full_like(var_anchor, SIG_T**2), var_feh], -1), jnp.eye(3))
    else:                                                     # each star's own (audit B2); unmeasured φ: no information
        keep = jnp.where(measured, 1.0, 0.0)
        mask = jnp.stack([jnp.ones(n), jnp.ones(n), keep], -1)
        R3 = data.R_obs * mask[:, :, None] * mask[:, None, :]
        R3 = R3.at[:, 2, 2].set(jnp.where(measured, data.R_obs[:, 2, 2], MISSING))
    R_base = jnp.zeros((n, 4, 4)).at[:, 0, 0].set(var_anchor).at[:, 1:, 1:].set(R3)
    e_l = jnp.zeros((4, 4)).at[1, 1].set(1.0)
    out, sel = [], []
    for log_w, var_out in ((jnp.log1p(-eta), 0.0), (jnp.log(eta), SIG_OUT**2)):
        Sig_o = cov_x[None] + R_base + var_out * e_l[None]                                         # (N, 4, 4)
        if data.box is not None:                                   # the cut on (l̂, τ̂): its probability (audit B3)
            sel.append(log_w + selection_log_prob(jnp.broadcast_to(mu_x[1:3], (n, 2)), Sig_o[:, 1:3, 1:3], data.box))
        Sig_o_inv = jnp.linalg.inv(Sig_o)
        r = o - mu_x
        _, logdet_o = jnp.linalg.slogdet(Sig_o)
        log_po = -0.5 * (4 * jnp.log(2 * jnp.pi) + logdet_o + jnp.einsum("ni,nij,nj->n", r, Sig_o_inv, r)) + absent
        gain = jnp.einsum("ij,njk->nik", cov_x, Sig_o_inv)                                         # (N, 4, 4)
        mean_post = mu_x + jnp.einsum("nij,nj->ni", gain, r)
        cov_post = cov_x[None] - jnp.einsum("nij,jk->nik", gain, cov_x)
        my = mean_post @ A.T + c                                                                   # (N, 2)
        cy = jnp.einsum("ij,njk,lk->nil", A, cov_post, A) + jnp.diag(s2)                          # (N, 2, 2)
        if shares is None:
            term = y_term(my, cy)
        else:                                       # the contamination component (law_models): in y alone
            term = jnp.logaddexp(shares[0] + y_term(my, cy), shares[1] + y_term(my, cy + widen))
        out.append(log_w + log_po + term)
    total = jnp.sum(jnp.logaddexp(out[0], out[1]))
    return total - jnp.sum(jnp.logaddexp(sel[0], sel[1])) if sel else total


def log_prior(th, model=None):
    """The weak priors about the textbook law (``PRIOR_WIDTHS``), plus a population model's own (``law_models``)."""
    import jax.numpy as jnp
    lp = 0.0
    for i, n in enumerate(NAMES):
        if n in PRIOR_WIDTHS:
            lp = lp - 0.5 * ((th[i] - TEXTBOOK[n]) / PRIOR_WIDTHS[n]) ** 2
    return lp + jnp.asarray(0.0) + (0.0 if model is None else model.log_prior(th))


def start(data: Survey) -> np.ndarray:
    """θ at the textbook law, the mass population from a typical giant, small scatters."""
    good = np.isfinite(data.L_obs) & np.isfinite(data.T_obs)
    l, t = data.L_obs[good], data.T_obs[good]
    beta = float(np.polyfit(l - 3.0, t, 1)[0])
    feh = []
    if data.has_metallicity:
        ok = good & np.isfinite(data.F_obs)
        rho = float(np.polyfit(data.L_obs[ok] - 3.0, data.F_obs[ok], 1)[0])
        resid = data.F_obs[ok] - rho * (data.L_obs[ok] - 3.0)
        feh = [0.0, 0.0, 0.0, float(np.median(resid)), np.log(max(np.std(resid), 0.05)), rho]
    else:
        feh = [NO_METALLICITY[k] for k in ("gamma_nu", "gamma_dnu", "k_feh", "mu_feh", "log_sig_feh", "rho_feh")]
    return np.array([1.0, -0.5, 0.5, 0.0, 0.0, 0.0, np.log(0.02), np.log(0.01), np.log10(1.2), np.log(0.1),
                     np.log(0.05 / 0.95), float(np.median(l)), np.log(max(np.std(l), 0.05)),
                     float(np.median(t - beta * (l - 3.0))), beta, np.log(0.01), *feh])


def fit(data: Survey, theta0=None, maxiter: int = 5000, fixed: dict | None = None, model=None,
        progress: int = 0) -> dict:
    """The maximum a posteriori θ and its covariance (module docstring); ``fixed``: parameters held at given values
    (e.g. the exponents at the textbook's, or a latent population broad and flat: ``FLAT_LATENTS``). ``model``: a
    population model (``law_models.LawModel``; None: the baseline): its fixed parameters, its extra parameters (after
    ``NAMES``, started at the model's own start unless ``theta0`` holds them), its term and priors; the result names
    the model. ``progress``: print the objective every that many iterations (0: silent)."""
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize
    jax.config.update("jax_enable_x64", True)
    arrays = Survey(*(jnp.asarray(v) for v in (data.lw, data.mu, data.S, data.L_obs, data.T_obs, data.M_obs,
                                               data.F_obs, data.F_err)),
                    pieces=None if data.pieces is None else jnp.asarray(data.pieces),
                    R_obs=None if data.R_obs is None else jnp.asarray(data.R_obs),
                    box=None if data.box is None else jnp.asarray(data.box),
                    draws=None if data.draws is None else jnp.asarray(data.draws), kind=data.kind)
    names = NAMES + (() if model is None else model.extra_names)
    th0 = start(data) if theta0 is None else np.asarray(theta0, float)
    if len(th0) == len(NAMES) and len(names) > len(NAMES):
        th0 = np.concatenate([th0, model.extra_start()])
    fixed = {**({} if data.has_metallicity else NO_METALLICITY), **({} if model is None else model.fixed),
             **(fixed or {})}
    for k, v in fixed.items():
        th0[names.index(k)] = v
    free = np.array([n not in fixed for n in names])
    base = jnp.asarray(th0)
    idx = np.flatnonzero(free)                                          # static, for jit
    full = lambda t: base.at[idx].set(t)                                # noqa: E731
    f = jax.jit(lambda t: -(log_likelihood(full(t), arrays, model) + log_prior(full(t), model)))
    g = jax.jit(jax.grad(f))
    import time
    t_start, count = time.time(), [0]

    def report(t):
        count[0] += 1
        if progress and count[0] % progress == 0:
            print(f"iteration {count[0]}: −log post {float(f(jnp.asarray(t))):.4f}, {time.time() - t_start:.0f} s",
                  flush=True)
    res = minimize(lambda t: float(f(jnp.asarray(t))), th0[free], jac=lambda t: np.asarray(g(jnp.asarray(t))),
                   callback=report, method="L-BFGS-B", options={"maxiter": maxiter, "maxfun": 4 * maxiter, "ftol": 1e-12, "gtol": 1e-7})
    H = np.asarray(jax.hessian(f)(jnp.asarray(res.x)))
    try:
        cov_free = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov_free = np.full(H.shape, np.nan)
    x = np.asarray(full(jnp.asarray(res.x)))
    cov = np.zeros((len(names), len(names)))
    cov[np.ix_(free, free)] = cov_free
    err = np.sqrt(np.clip(np.diag(cov), 0, None))
    return {"theta": dict(zip(names, x.tolist(), strict=True)), "error": dict(zip(names, err.tolist(), strict=True)),
            "model": "baseline" if model is None else model.name,
            "covariance": cov.tolist(), "neg_log_post": float(res.fun), "converged": bool(res.success),
            "message": str(res.message), "iterations": int(res.nit)}


def truth_theta(hyper, textbook: dict | None = None, population=None) -> dict:
    """θ of a population model's ``Hyperparameters`` (and the exponents, textbook by default); with ``population`` (a
    ``PopulationModel``), its latents' distribution too (l uniform over its range: the Gaussian's moments)."""
    t = {**TEXTBOOK, **(textbook or {})}
    return {**t, "f_nu": float(hyper.f[0]), "f_dnu": float(hyper.f[1]), "log_s_nu": float(np.log(hyper.s[0])),
            "log_s_dnu": float(np.log(hyper.s[1])), "mu_M": float(hyper.mu_M), "log_sig_M": float(np.log(hyper.sig_M)),
            "logit_eta": float(np.log(hyper.eta / (1 - hyper.eta))),
            **({} if population is None else {
                "mu_l": float(np.mean(population.log_l_range)),
                "log_sig_l": float(np.log((population.log_l_range[1] - population.log_l_range[0]) / np.sqrt(12))),
                "tau0": float(population.tau3), "beta": float(population.beta),
                "log_sig_tau": float(np.log(population.sig_tau)),
                **({"gamma_nu": float(population.feh_terms[0]), "gamma_dnu": float(population.feh_terms[1]),
                    "k_feh": float(population.mass_feh_slope), "mu_feh": float(population.feh_mean + population.feh_offset),
                    "log_sig_feh": float(np.log(population.feh_sd)), "rho_feh": float(population.feh_l_slope)}
                   if population.metallicity else NO_METALLICITY)})}
