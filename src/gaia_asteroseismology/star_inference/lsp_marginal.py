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

**The edge tied to ν_c** (``LSPPrior.cycles`` = K > 0; ``stars.seismic_prior``'s ``t1-dr4``). The LSP's shortest
period then follows the cell's ν_c, log₁₀ ν_L ≤ t(x), and its prior p(z | x) is uniform over the allowed part,
normalized at each x. The points are drawn over the whole box, with weights w_j^box under the box's uniform prior, so the
factor at any cell's x is the same points reweighted:

    K(x) = (V_box / V(x)) · mean_j(w_j^box · 1[log₁₀ ν_L,j ≤ t(x)]) / L(ĉ, φ̄)      (``LSPMarginal.log_k_at``),

and the grid adds log K(x) cell by cell instead of one log K a star.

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

Reference: the model and the code (notes/model), Chapter B11, "The adaptive grid"; the lab notebook
(notes/lab_notebook), Chapter A45, "How we model it"; PLAN T1.13.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..stars.seismic_prior import T1_V1


@dataclass(frozen=True)
class LSPPrior:
    """Uniform in log₁₀ of each parameter over these ranges (T1.13's interim prior), from ``stars.seismic_prior``
    (``from_seismic``; ``LSPPrior()`` is its ``t1-v1``). With ``cycles`` = K > 0 the period's edge follows the cell's
    ν_c (module docstring, "The edge tied to ν_c"): the density then needs the cell's x."""

    sigma: tuple = T1_V1.lsp_sigma_core           # relative flux: far below the noise to several times the oscillation
    period: tuple = T1_V1.lsp_period_core         # d
    quality: tuple = T1_V1.lsp_q_core
    cycles: float = T1_V1.lsp_cycles              # P_L ≥ clip(K/ν_c, period_clip) (0: none)
    period_clip: tuple = T1_V1.lsp_period_clip

    @classmethod
    def from_seismic(cls, prior) -> LSPPrior:
        """The stage's LSP prior of a ``stars.seismic_prior.SeismicPrior`` version."""
        return cls(tuple(prior.lsp_sigma_core), tuple(prior.lsp_period_core), tuple(prior.lsp_q_core),
                   prior.lsp_cycles, tuple(prior.lsp_period_clip))

    def box(self) -> np.ndarray:
        """Bounds of z, (3, 2): the support at every x together."""
        return np.array([np.log10(self.sigma), np.log10([1 / self.period[1], 1 / self.period[0]]),
                         np.log10(self.quality)])

    def top(self, x) -> np.ndarray:
        """t(x): the largest log₁₀ ν_L allowed at x = log₁₀ ν_c."""
        from ..stars.seismic_prior import lsp_log_frequency_top
        return lsp_log_frequency_top(x, self.cycles, self.period_clip, self.period)

    def log_volume_ratio(self, x) -> np.ndarray:
        """log (V_box / V(x)): the box's log₁₀ ν_L width over the allowed one at x (0 without an edge)."""
        b = self.box()
        return np.log(b[1, 1] - b[1, 0]) - np.log(self.top(x) - b[1, 0])

    def log_density(self, z, x=None) -> np.ndarray:
        """log p(z | x) per unit volume in z: uniform over the box, or with an edge over the part allowed at ``x``
        (a scalar, or one per point), normalized there."""
        b = self.box()
        z = np.atleast_2d(z)
        inside = np.all((z >= b[:, 0]) & (z <= b[:, 1]), axis=1)
        flat = -np.sum(np.log(b[:, 1] - b[:, 0]))
        if not self.cycles:
            return np.where(inside, flat, -np.inf)
        if x is None:
            raise ValueError("this LSP prior's edge follows ν_c: give the cell's x")
        x = np.broadcast_to(np.asarray(x, float), (len(z),))
        return np.where(inside & (z[:, 1] <= self.top(x)), flat + self.log_volume_ratio(x), -np.inf)

    def in_box(self, z) -> np.ndarray:
        b = self.box()
        return np.all((np.atleast_2d(z) >= b[:, 0]) & (np.atleast_2d(z) <= b[:, 1]), axis=1)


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
    log_w_box: np.ndarray | None = None    # each point's weight under the box's uniform prior (an edge's reweighting)
    prior: LSPPrior | None = None

    @property
    def log_k(self) -> float:
        return float(self.log_z_ref - self.log_like_bar)

    def log_k_at(self, x) -> np.ndarray:
        """log K at each x (module docstring, "The edge tied to ν_c"): the same points, those allowed at x, the prior
        normalized there; log K itself everywhere without an edge."""
        x = np.atleast_1d(np.asarray(x, float))
        if self.prior is None or not self.prior.cycles:
            return np.full(x.shape, self.log_k)
        out = np.empty(x.shape)
        nu, n = self.z[:, 1], len(self.log_w_box)
        ux, inv = np.unique(x, return_inverse=True)
        for i, xi in enumerate(ux):
            allowed = nu <= self.prior.top(xi)
            lw = np.logaddexp.reduce(self.log_w_box[allowed]) if allowed.any() else -np.inf
            out[inv == i] = lw - np.log(n) + float(self.prior.log_volume_ratio(xi)) - self.log_like_bar
        return out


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
    inside = prior.in_box(z)
    if inside.any():
        ll[inside] = evaluator.at_lsp(cell[0], cell[1], phi_of(z[inside]))
    return ll


def marginal(evaluator, cell: tuple, prior: LSPPrior = LSPPrior(), n_prior: int = 128, n_mode: int = 128,
             kappa: float = 1.5, seed: int = 13) -> LSPMarginal:
    """The LSP integral at ``cell`` = (x, u) with an LSP-enabled ``evaluator`` (``CellEvaluator(lsp_model=True)``). The
    points cover the prior's whole box, so that with an edge tied to ν_c ``log_k_at`` gives the factor at any x."""
    box = prior.box()
    width = box[:, 1] - box[:, 0]
    box_prior = LSPPrior(prior.sigma, prior.period, prior.quality)       # uniform over the box: the points' measure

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
        log_p = box_prior.log_density(z)
        log_q = np.logaddexp(np.log(alpha) + log_p, np.log(1 - alpha) + log_gauss)
    else:
        z, ll = z_prior, ll_prior
        log_p = box_prior.log_density(z)
        log_q = log_p
    log_w_box = np.where(np.isfinite(log_p), log_p + ll - log_q, -np.inf)
    log_w = log_w_box                                                 # the reference cell's prior: the box, or …
    if prior.cycles:                                                  # … the part allowed at its x, normalized there
        log_w = np.where(z[:, 1] <= prior.top(cell[0]), log_w_box + float(prior.log_volume_ratio(cell[0])), -np.inf)
    log_z_ref = float(np.logaddexp.reduce(log_w) - np.log(len(log_w)))
    norm_w = log_w - np.logaddexp.reduce(log_w)
    w = np.exp(norm_w)
    z_bar = np.sum(w[:, None] * z, axis=0)
    ess = float(1.0 / np.sum(w**2))
    phi_bar = phi_of(z_bar)[0]
    log_like_bar = float(f(z_bar[None, :])[0])
    return LSPMarginal(log_z_ref, log_like_bar, phi_bar, z, norm_w, ess, z0, tuple(cell), log_w_box, prior)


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
    log_ratio = np.asarray(log_p_pop(m.z), float) - prior.log_density(m.z, m.cell[0])
    return float(np.logaddexp.reduce(m.log_weights + log_ratio))
