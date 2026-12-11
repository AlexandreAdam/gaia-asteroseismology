"""One star's likelihood along ν_max: is a low reading the likelihood's or the fit's? (PLAN T1.35 (4); study 132).

The grid reads stars with Kepler's or TESS's ν_max above 3 µHz too low (``kepler-tess-calibration-v1``: −0.42 dex at
3–6 µHz, −0.79 at 10–20), but none of its stars settled within the budget. The profile takes the budget out: the
grid's own cell likelihood (``grid_evaluator``: the amplitude by Laplace, Q and the shape s on their nodes, the outlier
EM, an LSP held at φ̄ if given) on a fixed lattice of x = log₁₀ ν_c and u = log₁₀ n (n = ν_c / Δν), integrated over u
uniformly on its support,

    log L(x) = log (1/n_u) Σ_k L(x, u_k),          Δ(x) = log L(x) − log L₀,

with L₀ the star's likelihood without the oscillation (the noise and the nuisance columns alone, ``constant_grids``).
Δ at the catalogue's ν_max against Δ's maximum and against Δ at lower ν: the likelihood itself prefers low values,
or the fit missed its peak.

**The twin**: the star's own epochs and errors, drawn from the likelihood's own Gaussian at the catalogue's ν_max,

    y ~ N(0, C_v5 + K_s(ν_c = ν_cat, Γ = ν_cat / Q̄, s̄, c = 1; Â)),

C_v5 the one noise model's covariance at the star's θ (``instrument_kernel.dense_parts``, λ = 1), K_s the nested
template's kernel at the amplitude the real star favours there (Â at the lattice point nearest ν_cat, the best u),
Q̄ the geometric centre of the Q prior, s̄ = ½: the star as it would be if the catalogue were right, no outliers, no
drift. Its profile shows what Gaia's sampling alone does to the peak.

**Duplicated transits** (``one_row_per_transit``): 9 % of the cleaned giants carry one or two transits twice (the same
time, two transit ids, values within their errors: one transit read twice); v5's kernel refuses them. Until the
cleaning decides, the profile keeps the row with the smaller error.

Symbols
-------
==============  ==========  ===============================================================
symbol          code        meaning
==============  ==========  ===============================================================
x, u            ``x``, ``u``  log₁₀ ν_c [d⁻¹] and log₁₀ (ν_c / Δν): the grid's axes
L(x, u)         ``log_like``  the cell likelihood, nuisances integrated [nat]
L(x)            ``profile``   L(x, u) averaged over u [nat]
L₀              ``log_l0``    the likelihood without oscillation [nat]
Δ(x)            —           log L(x) − log L₀ [nat]
Â               ``a_hat``     the amplitude's Laplace estimate [relative flux]
ν_cat           ``truth``     the catalogue's ν_max, read as ν_c [d⁻¹]
C_v5            —           the one noise model's covariance (λ = 1) [relative flux²]
K_s             —           the nested template's kernel [relative flux²]
==============  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B11, "The adaptive grid"; the DR4 book (notes/dr4_book),
"Along the branch"; PLAN T1.35 (4).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .batched_evidence import constant_grids
from .grid_evaluator import MODEL, CellEvaluator, GridPriors
from .instrument_kernel import dense_parts
from .signal_models import kernel_values
from .star_likelihood import StarData

S_TWIN = 0.5                    # the twin's shape s̄


def one_row_per_transit(lc):
    """``lc`` with one row per (band, time): of rows sharing both, the smaller error kept (module docstring). Returns
    (the light curve, the number of rows dropped)."""
    order = np.lexsort((lc.error, lc.t, lc.band))
    first = np.r_[True, (np.diff(lc.t[order]) != 0) | (np.diff(lc.band[order].astype(np.int64)) != 0)]
    keep = np.zeros(lc.n, bool)
    keep[order[first]] = True
    return (lc, 0) if keep.all() else (lc._rows(keep), int((~keep).sum()))


def lattice(nu_lo: float, nu_hi: float, n_x: int, u_range, n_u: int) -> tuple[np.ndarray, np.ndarray]:
    """x = log₁₀ ν_c on ``n_x`` points evenly in log from ``nu_lo`` to ``nu_hi`` [d⁻¹], u on ``n_u`` points over
    ``u_range``."""
    if not (0 < nu_lo < nu_hi) or n_x < 2 or n_u < 1:
        raise ValueError(f"lattice: ν from {nu_lo} to {nu_hi} on {n_x} points, {n_u} in u")
    return np.linspace(np.log10(nu_lo), np.log10(nu_hi), n_x), np.linspace(*u_range, n_u)


def profile(star: StarData, priors: GridPriors, x, u, lsp=None) -> dict:
    """The star's cell likelihood on the lattice x × u and its profile along x (module docstring). ``lsp``: φ̄ =
    (σ_L, ν_L, Q_L) held fixed, or None for the template alone."""
    x, u = np.asarray(x, float), np.asarray(u, float)
    X, U = np.meshgrid(x, u, indexing="ij")
    ev = CellEvaluator(star, priors, lsp=lsp)
    out = ev(X.ravel(), U.ravel())
    ll = out["log_like"].reshape(X.shape)
    log_l0 = float(constant_grids([star])[0].log_likelihood[0])
    return {"x": x, "u": u, "log_like": ll, "a_hat": out["A_hat"].reshape(X.shape),
            "profile": np.logaddexp.reduce(ll, axis=1) - np.log(u.size), "log_l0": log_l0}


def twin_amplitude(prof: dict, truth: float) -> float:
    """Â at the lattice's x nearest log₁₀ ν_cat, at its best u."""
    i = int(np.argmin(np.abs(prof["x"] - np.log10(truth))))
    return float(prof["a_hat"][i, int(np.argmax(prof["log_like"][i]))])


def twin(star: StarData, fov, truth: float, amplitude: float, q_range, rng) -> StarData:
    """``star`` with its rows replaced by a draw at the catalogue's ν_max (module docstring), its instrument's drift
    removed (the twin has none). Needs the one noise model (``noise_theta``)."""
    inst = star.instrument
    if inst.noise_theta is None or star.epochs is None:
        raise ValueError("the twin is drawn from the one noise model: the star needs noise_theta and its epochs")
    C, _, _ = dense_parts(inst.noise_theta, star.epochs, star.sigma, np.asarray(fov), inst.noise_terms)
    q = float(np.sqrt(q_range[0] * q_range[1]))
    kernel = MODEL.kernel((truth, truth / q, S_TWIN, 1.0), amplitude)
    t = np.asarray(star.t, float)
    K = np.asarray(kernel_values(kernel, np.abs(t[:, None] - t[None, :]).ravel())).reshape(t.size, t.size)
    y = rng.multivariate_normal(np.zeros(t.size), C + K, method="cholesky")
    return replace(star, y=y, instrument=replace(inst, drift=None))
