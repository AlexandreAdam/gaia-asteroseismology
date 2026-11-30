"""The long secondary period's parameters integrated out, once per star: the LSP's factor in each star's term, the
LSP's posterior mean for the star's grid, and the LSP's posterior kept for the population's LSP science (T1.13; lab
notebook A45).

**One model, the template plus an LSP** (decided 2026-11-24, replacing a two-branch mixture): an SHO term of parameters
φ = (σ_L, ν_L, Q_L) is in every star's model, its interim prior reaching amplitudes far below the noise, so that a
star without an LSP is the corner σ_L → 0 of the same model (its likelihood flat over the undetectable amplitudes).
The star's likelihood in a cell is L(cell) = ∫ L(cell, φ) p(φ) dφ. The LSP lives a decade or more below ν_max, and
its parameters are nearly orthogonal to the oscillation's (the Fisher check of 2026-11-23: holding φ fixed changes
σ(ν_max) by under 0.6 %), so the integrand nearly separates,

    L(cell, φ) ≈ L(cell, φ̄) · L(ĉ, φ) / L(ĉ, φ̄),      L(cell) ≈ L(cell, φ̄) · K,      K = ∫ L(ĉ, φ) p(φ) dφ / L(ĉ, φ̄),

with ĉ a reference cell (near the oscillation's peak) and φ̄ the LSP's posterior mean there. The star's grid is then
refined with the LSP held at φ̄ (``CellEvaluator(lsp=φ̄)``, no extra cost a cell), and its terms carry log K, the
honest Occam factor of the LSP's parameters (no Laplace approximation: their likelihood is often far from Gaussian,
piled at zero amplitude, flat in period over one to five cycles).

**The population's LSPs** (``population_factor``): with the separation, a star's term under a population model of the
LSPs p_pop(φ | Λ_L) (their fraction, amplitudes and periods against L and T_eff, a component at negligible σ_L for the
stars without one) is the stored term times

    K_pop / K = Σ_j w_j p_pop(z_j) / p(z_j),

the stored posterior points reweighted from the interim prior to the population's: the LSP fraction is a shape of
p_pop, fitted with everything else, and no star needs a second grid.

**The integral** over φ at ĉ, in z = (log₁₀ σ_L, log₁₀ ν_L, log₁₀ Q_L), with the prior uniform in z over a box
(``LSPPrior``): a defensive mixture (the design of M5c's evidences, D12),

    q(z) = α p(z) + (1 − α) N(z; ẑ, κ² H⁻¹),

its points deterministic (scrambled Sobol): ``n_prior`` from the prior (the weak and absent LSPs) and ``n_mode`` from a
Gaussian at the mode ẑ with the curvature H of a quadratic fitted around it (the strong LSPs, whose peak a prior-wide grid
would miss); weights w_j = p(z_j) L(ĉ, z_j) / q(z_j). Then L(ĉ) = mean(w), the posterior's points and normalised
weights (stored: the LSP science reads them by reweighting from p to a population prior), φ̄ the posterior mean of z,
and the effective sample size. The mode: the best prior point, then a quadratic fitted to a 3³ stencil around it,
shrunk twice.

**Separability**, checked per star (``separability``, ``separability_error``): the same points at a few other cells; the
largest change of log K over the cells within ``keep`` nats of the peak says whether the approximation holds where the
likelihood has its weight (else the star falls back to the LSP refitted cell by cell).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``z``               z           (log₁₀ σ_L, log₁₀ ν_L [d⁻¹], log₁₀ Q_L)
``phi``             φ           (σ_L [relative flux], ν_L [d⁻¹], Q_L)
``log_k``           log K       the LSP's per-star factor (above) [nat]
``log_z_ref``       log L(ĉ)    the likelihood at the reference cell, φ integrated [nat]
``ess``             —           the importance weights' effective sample size
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B11, "The adaptive grid, the check"; the lab notebook
(notes/lab_notebook), Chapter A45, "How we model it"; PLAN T1.13.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LSPPrior:
    """Uniform in log₁₀ of each parameter over these ranges (T1.13's interim prior, until DR3's long-period variables
    inform it)."""

    sigma: tuple = (1e-4, 0.5)            # relative flux: far below the noise to several times the oscillation
    period: tuple = (300.0, 2000.0)       # d
    quality: tuple = (1.0, 30.0)

    def box(self) -> np.ndarray:
        """Bounds of z, (3, 2)."""
        return np.array([np.log10(self.sigma), np.log10([1 / self.period[1], 1 / self.period[0]]),
                         np.log10(self.quality)])

    def log_density(self, z) -> np.ndarray:
        b = self.box()
        z = np.atleast_2d(z)
        inside = np.all((z >= b[:, 0]) & (z <= b[:, 1]), axis=1)
        return np.where(inside, -np.sum(np.log(b[:, 1] - b[:, 0])), -np.inf)


def phi_of(z) -> np.ndarray:
    return 10.0 ** np.atleast_2d(z)


@dataclass
class LSPMarginal:
    """One star's LSP integral (module docstring)."""

    log_z_ref: float
    log_like_bar: float                    # log L(ĉ, φ̄)
    phi_bar: np.ndarray
    z: np.ndarray                          # the points, (N, 3)
    log_weights: np.ndarray                # normalised posterior weights (log), (N,)
    ess: float
    mode: np.ndarray
    cell: tuple

    @property
    def log_k(self) -> float:
        return float(self.log_z_ref - self.log_like_bar)


def _sobol(n: int, d: int, seed: int) -> np.ndarray:
    from scipy.stats import qmc
    return qmc.Sobol(d, scramble=True, seed=seed).random(n)


def _quadratic_mode(f, z0, h, box):
    """Fit log L to a 3³ stencil around z0 (step h): the mode and the curvature H (positive definite or None)."""
    g = np.array(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij")).reshape(3, -1).T
    zs = np.clip(z0 + g * h, box[:, 0], box[:, 1])
    y = f(zs)
    d = zs - z0
    cols = [np.ones(len(d)), *d.T, *(d[:, i] * d[:, j] for i in range(3) for j in range(i, 3))]
    A = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    b = coef[1:4]
    H = np.zeros((3, 3))
    k = 4
    for i in range(3):
        for j in range(i, 3):
            H[i, j] = H[j, i] = -coef[k] * (2 if i == j else 1)
            k += 1
    try:
        np.linalg.cholesky(H)
    except np.linalg.LinAlgError:
        return zs[np.argmax(y)], None
    mode = np.clip(z0 + np.linalg.solve(H, b), box[:, 0], box[:, 1])
    return mode, H


def _inside(evaluator, cell: tuple, z, prior: LSPPrior) -> np.ndarray:
    """log L(cell, φ(z)) at the points of ``z`` inside the prior's box, −∞ outside (zero prior: never evaluated). The
    Gaussian of the mode proposal reaches far outside the box when the curvature is weak (Q_L of 10⁻²⁹ to 10⁴⁷ on the
    rehearsal's stars, where the likelihood is NaN)."""
    z = np.atleast_2d(z)
    ll = np.full(len(z), -np.inf)
    inside = np.isfinite(prior.log_density(z))
    if inside.any():
        ll[inside] = evaluator.at_lsp(cell[0], cell[1], phi_of(z[inside]))
    return ll


def marginal(evaluator, cell: tuple, prior: LSPPrior = LSPPrior(), n_prior: int = 128, n_mode: int = 128,
             kappa: float = 1.5, seed: int = 13) -> LSPMarginal:
    """The LSP integral at ``cell`` = (x, u) with an LSP-enabled ``evaluator`` (``CellEvaluator(lsp_model=True)``)."""
    box = prior.box()
    width = box[:, 1] - box[:, 0]

    def f(z):
        return _inside(evaluator, cell, z, prior)

    z_prior = box[:, 0] + width * _sobol(n_prior, 3, seed)
    ll_prior = f(z_prior)
    z0, h, H = z_prior[np.argmax(ll_prior)], width / 8, None
    for _ in range(3):
        z0, H = _quadratic_mode(f, z0, h, box)
        h = h / 2
    from scipy.stats import norm
    if H is not None and n_mode > 0:
        cov = kappa**2 * np.linalg.inv(H)
        L = np.linalg.cholesky(cov)
        u = np.clip(_sobol(n_mode, 3, seed + 1), 1e-9, 1 - 1e-9)
        z_mode = z0 + norm.ppf(u) @ L.T
        ll_mode = f(z_mode)
        z = np.vstack([z_prior, z_mode])
        ll = np.concatenate([ll_prior, ll_mode])
        alpha = n_prior / (n_prior + n_mode)
        diff = z - z0
        log_gauss = (-0.5 * np.einsum("ij,ij->i", diff @ np.linalg.inv(cov), diff)
                     - 0.5 * np.log(np.linalg.det(2 * np.pi * cov)))
        log_p = prior.log_density(z)
        log_q = np.logaddexp(np.log(alpha) + log_p, np.log(1 - alpha) + log_gauss)
    else:
        z, ll = z_prior, ll_prior
        log_p = prior.log_density(z)
        log_q = log_p
    log_w = np.where(np.isfinite(log_p), log_p + ll - log_q, -np.inf)
    log_z_ref = float(np.logaddexp.reduce(log_w) - np.log(len(log_w)))
    norm_w = log_w - np.logaddexp.reduce(log_w)
    w = np.exp(norm_w)
    z_bar = np.sum(w[:, None] * z, axis=0)
    ess = float(1.0 / np.sum(w**2))
    phi_bar = phi_of(z_bar)[0]
    log_like_bar = float(f(z_bar[None, :])[0])
    return LSPMarginal(log_z_ref, log_like_bar, phi_bar, z, norm_w, ess, z0, tuple(cell))


def separability(evaluator, m: LSPMarginal, cells, prior: LSPPrior = LSPPrior()) -> tuple[np.ndarray, np.ndarray]:
    """At each of ``cells``: log K's change from the reference cell's [nat], with ``m``'s points and weights reused, and
    how far the cell's likelihood (at φ̄) lies below the reference cell's [nat]. Only cells near the peak carry
    weight: the error that matters is the change where the second is small (on a test star, ≤ 0.01 nat within 2 nats of
    the peak, 0.03 at 8, 1 nat only 49 nats below)."""
    use = np.isfinite(m.log_weights)                                  # the points of zero weight are not evaluated
    ll_ref = evaluator.at_lsp(m.cell[0], m.cell[1], phi_of(m.z[use]))
    shifts, below = [], []
    for x, u in cells:
        ll = evaluator.at_lsp(x, u, phi_of(m.z[use]))
        log_z = np.logaddexp.reduce(m.log_weights[use] + ll - ll_ref)  # ∫ L(cell, φ) p dφ relative to ∫ L(ĉ, φ) p dφ
        bar = float(evaluator.at_lsp(x, u, m.phi_bar[None, :])[0])
        shifts.append(float(m.log_z_ref + log_z - bar) - m.log_k)
        below.append(m.log_like_bar - bar)
    return np.array(shifts), np.array(below)


def separability_error(shifts, below, keep: float = 10.0) -> float:
    """The largest |change of log K| over the cells within ``keep`` nats of the peak (the error that matters)."""
    near = np.asarray(below) <= keep
    return float(np.max(np.abs(np.asarray(shifts)[near]))) if near.any() else 0.0


def population_factor(m: LSPMarginal, log_p_pop, prior: LSPPrior = LSPPrior()) -> float:
    """log (K_pop / K): the star's LSP factor under a population density ``log_p_pop`` (a callable of z, (N, 3), giving
    log p_pop per unit volume in z) relative to the interim prior's, from the stored points and weights (module
    docstring)."""
    log_ratio = np.asarray(log_p_pop(m.z), float) - prior.log_density(m.z)
    return float(np.logaddexp.reduce(m.log_weights + log_ratio))
