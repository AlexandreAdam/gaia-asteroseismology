"""Per-star evidences of the classes: the amplitude by Laplace, the cells by summation (M5.4e).

For class k and a grid cell θ_c, with u = ln σ the amplitude and a Gaussian prior on u,

    g(u) = log p(y | θ_c, e^u) + log N(u; μ_u, s_u²),
    log L_c ≈ g(û) + ½ log(2π / H),      H = −g''(û) (clamped from below),

where p(y | θ, σ) is the full likelihood (multiband signal, object nuisance columns, instrument noise,
outlier mixture: ``noise_models.fit_noise``). û comes from a fixed number of Newton steps from the
prior's centre, with g' and g'' by forward-mode derivatives (``jax.jvp``, which goes through the EM's
``while_loop``). With outliers, the EM runs once per cell at the prior's amplitude and its γ is held
fixed through the Newton steps (design D5). The class's evidence is log Z_k = log Σ_c w_c L_c
(``likelihood_grid``); the constant class is a single evaluation.

The one-mode class's masses are, by default, the simulator's generator (``class_priors.one_mode_log_mass``,
the same for every star). The alternative, for sensitivity runs and calibration sets, is the star's
Jeffreys prior on (ν, Γ) (the model and the code, Chapter B5):

    w_c ∝ √det F(θ_c) × area_c,     F_ij = ½ tr(C⁻¹ ∂_i C C⁻¹ ∂_j C),

with C = R K_θ Rᵀ + D + XΛXᵀ built densely for the star, ∂C by ``jax.jacfwd``, at a reference
amplitude (the prior's centre). Either way the grid stores each cell's likelihood apart from its mass, so
the population fit replaces this prior by reweighting (``likelihood_grid``). Cells are mapped in batches (``jax.lax.map``), so the same code runs a
grid on CPU or GPU.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``u``               u           ln σ, the amplitude
``mu_u``, ``s_u``   μ_u, s_u    centre and width of its prior (ln units)
``newton_steps``    —           number of Newton steps
``H``               H           −g''(û), clamped to ≥ ¼ / s_u²
``F``               F           Fisher information of (ν, Γ) for this star
``batch``           —           cells per batch of ``lax.map``
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B5, "The integrals, on grids" and "The alternative: Jeffreys' prior".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular

from .class_priors import (
    LN10,
    AmplitudePrior,
    Cells,
    OneModePrior,
    SolarLikePrior,
    one_mode_log_mass,
)
from .instrument_model import InstrumentModel
from .likelihood_grid import LikelihoodGrid
from .marginal_likelihood import DiagonalSolver
from .multiband import transit_index
from .noise_models import StarNoise, fit_noise
from .signal_models import MODELS, solver_factory

LOG_2PI = float(np.log(2 * np.pi))


@dataclass(frozen=True)
class StarData:
    """One star's rows and the per-star constants of its likelihood (all numpy)."""

    t: np.ndarray
    band: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    X: np.ndarray | None = None
    prior_var: np.ndarray | None = None
    ratio: tuple = (1.0, 1.4, 0.8)
    noise: StarNoise = field(default_factory=StarNoise)
    instrument: InstrumentModel = field(default_factory=InstrumentModel)

    @property
    def T(self) -> float:
        return float(np.max(self.t) - np.min(self.t))

    @property
    def has_outliers(self) -> bool:
        return bool(np.any(self.instrument.outlier_rates(self.sigma.size, self.t)))

    def loglike(self, model, theta, sigma, gamma=None):
        """log p(y | θ, σ) of a class (JAX)."""
        make = solver_factory(model, theta, sigma, self.t, self.band, self.ratio)
        return fit_noise(make, self.y, self.sigma, self.band, self.noise, self.instrument,
                         t=self.t, X=self.X, prior_var=self.prior_var, gamma=gamma).log_likelihood

    def constant_loglike(self) -> float:
        return float(fit_noise(DiagonalSolver, self.y, self.sigma, self.band, self.noise,
                               self.instrument, t=self.t, X=self.X,
                               prior_var=self.prior_var).log_likelihood)


def _laplace(star: StarData, model, theta, amplitude: AmplitudePrior, mean_at, newton_steps: int):
    """(log L_c, û, 1/√H) for one cell (module docstring)."""
    mu_u = amplitude.mean_log10(mean_at(theta)) * LN10
    s_u = amplitude.scatter * LN10
    gamma = None
    if star.has_outliers:
        gamma = jax.lax.stop_gradient(
            fit_noise(solver_factory(model, theta, jnp.exp(mu_u), star.t, star.band, star.ratio),
                      star.y, star.sigma, star.band, star.noise, star.instrument, t=star.t,
                      X=star.X, prior_var=star.prior_var).gamma)

    def g(u):
        return (star.loglike(model, theta, jnp.exp(u), gamma)
                - 0.5 * ((u - mu_u) / s_u) ** 2 - jnp.log(s_u) - 0.5 * LOG_2PI)

    def d1(u):
        return jax.jvp(g, (u,), (jnp.ones_like(u),))[1]

    def d1d2(u):
        return jax.jvp(d1, (u,), (jnp.ones_like(u),))

    h_min = 0.25 / s_u**2

    def newton(_, u):
        grad, curv = d1d2(u)
        return u + jnp.clip(grad / jnp.maximum(-curv, h_min), -1.0, 1.0)

    u = jax.lax.fori_loop(0, newton_steps, newton, jnp.asarray(mu_u, float))
    H = jnp.maximum(-d1d2(u)[1], h_min)
    return g(u) + 0.5 * (LOG_2PI - jnp.log(H)), jnp.exp(u), 1.0 / jnp.sqrt(H)


def class_grid(star: StarData, class_name: str, cells: Cells, amplitude: AmplitudePrior,
               newton_steps: int = 6, batch: int = 64) -> LikelihoodGrid:
    """A class's ``LikelihoodGrid`` for one star: Laplace in σ on every cell (``cells.log_mass`` set)."""
    model = MODELS[class_name]
    mean_at = (lambda th: th[0]) if class_name == "solar_like" else (lambda th: None)

    def one(theta):
        return _laplace(star, model, tuple(theta[i] for i in range(theta.shape[0])), amplitude,
                        mean_at, newton_steps)

    ll, s_hat, s_sd = jax.lax.map(jax.jit(one), jnp.asarray(cells.values, float), batch_size=batch)
    return LikelihoodGrid(class_name, cells.parameters, cells.values, cells.log_mass,
                          np.asarray(ll), np.asarray(s_hat), np.asarray(s_sd))


def constant_grid(star: StarData) -> LikelihoodGrid:
    """The constant class: one cell, no parameters."""
    return LikelihoodGrid("constant", (), np.zeros((1, 0)), np.zeros(1),
                          np.array([star.constant_loglike()]))


def jeffreys_log_mass(star: StarData, cells: Cells, sigma: float, batch: int = 64) -> np.ndarray:
    """Normalised log Jeffreys mass of the one-mode cells: √det F at ``cells.fisher_point`` × area."""
    times, transit = transit_index(star.t)
    r = jnp.asarray(star.ratio, float)[jnp.asarray(star.band)]
    rr = r[:, None] * r[None, :]
    var = jnp.asarray(star.instrument.noise_variance(star.sigma, star.band), float)
    N = jnp.diag(var)
    if star.X is not None and np.size(star.X):
        N = N + (jnp.asarray(star.X) * jnp.asarray(star.prior_var)) @ jnp.asarray(star.X).T
    tj = jnp.asarray(times, float)
    idx = jnp.asarray(transit)
    model = MODELS["mode"]

    def cov(theta):
        k = model.kernel((theta[0], theta[1]), sigma)
        return N + rr * k(tj, tj)[idx][:, idx]

    def log_sqrt_det_f(theta):
        C = cov(theta)
        dC = jax.jacfwd(cov)(theta)                     # (n, n, 2)
        L = jnp.linalg.cholesky(C)
        A = [solve_triangular(L, solve_triangular(L, dC[..., i], lower=True).T, lower=True)
             for i in range(2)]
        F = 0.5 * jnp.array([[jnp.sum(A[i] * A[j]) for j in range(2)] for i in range(2)])
        return 0.5 * jnp.log(jnp.maximum(jnp.linalg.det(F), 1e-300))

    lsd = jax.lax.map(jax.jit(log_sqrt_det_f), jnp.asarray(cells.fisher_point, float),
                      batch_size=batch)
    lm = np.asarray(lsd) + np.log(cells.area)
    return lm - np.logaddexp.reduce(lm)


def evidences(star: StarData, solar_prior: SolarLikePrior, solar_cells: Cells,
              mode_prior: OneModePrior, mode_cells: Cells, mode_mass: str = "generator",
              newton_steps: int = 6, batch: int = 64) -> dict:
    """The ``LikelihoodGrid`` of every class for one star: constant, one mode, solar-like.

    ``mode_mass``: "generator" (the default, the simulator's one-mode distribution) or "jeffreys"."""
    if mode_mass == "generator":
        mass = one_mode_log_mass(mode_cells, mode_prior)
    elif mode_mass == "jeffreys":
        mass = jeffreys_log_mass(star, mode_cells, 10 ** mode_prior.amplitude.mean_log10(), batch)
    else:
        raise ValueError("mode_mass must be 'generator' or 'jeffreys'")
    mode_cells = Cells(mode_cells.parameters, mode_cells.values, mass, mode_cells.area,
                       mode_cells.fisher_point, mode_cells.lower, mode_cells.upper)
    return {"constant": constant_grid(star),
            "mode": class_grid(star, "mode", mode_cells, mode_prior.amplitude, newton_steps, batch),
            "solar_like": class_grid(star, "solar_like", solar_cells, solar_prior.amplitude,
                                     newton_steps, batch)}
