"""The noise of one star: the instrument's noise as an input, a provisional per-star excess, and the
outlier mixture fitted by EM (design M5, D5; DP1, DP2).

The noise has two levels, like every nuisance term (``instrument_model``, ``object_nuisance``):

* the **instrument** (shared by all stars, an input here: ``InstrumentModel``): the jitter j(Ω, G) (a constant or a sky and magnitude map), the outlier rate ε (raised inside
  shared bad epochs) and the outlier width o_j;
* the **object** (this star, marginalised here: ``StarNoise``): an *excess* white noise beyond the
  instrument's, for what is specific to one star (a neighbour the blend columns miss, flicker that
  looks white at Gaia's cadence, a bad reference flux). **Provisional:** off by default; whether it
  is needed once the instrument terms are calibrated is the question of a miscalibration study
  (PLAN.md, DP15).

The variance of row j (band b_j) is

    v_j = σ_j² + j(Ω, G)² + x²           (additive excess x), or
    v_j = σ_j² + j(Ω, G)² + η² σ_j²      (relative excess η, a per-star error scale),

and a fraction ε_j of rows are outliers drawn from a broader distribution, a Student-t of ν degrees of freedom,

    e_j ~ (1 − ε_j) N(0, v_j) + ε_j t_ν(0, v_j + o_j²),

ν = ∞ (a broad Gaussian) by default and ν = 1 (a Cauchy) on T1's path (``InstrumentModel.outlier_dof``; lab notebook A29,
A37: a Gaussian's cost grows as the square of a row's distance, and a far outlier is then cheaper explained by bending the
signal).

The width o_j = max(k σ_j, o_min) has a floor because real outliers are not a few σ but up to tens
of percent of the flux (a wrong calibration, another source's flux).

**Excess.** x (or η) is marginalised on a small grid with a discrete prior (``JitterPrior``), a
half-normal of scale τ. In studies 09–11, with the instrument terms at their neutral defaults, the
relative excess stood in for a misestimated error scale (the same stopgap as a per-star drift basis); the
instrument has no error scale since A46's decision, the jitter absorbing it.

**Outliers by EM.** The mixture couples every row to the GP, so its likelihood has no closed form.
The latent indicator of row j is handled by EM with Gaussian steps. Given effective variances u
(start: u = v), the Gaussian model y ~ N(0, S(u)), S(u) = K + diag(u) + XΛXᵀ, predicts row j from
all the others (leave-one-out, LOO) with

    r_j = y_j − E[y_j | y₋ⱼ] = [S⁻¹y]_j / [S⁻¹]_jj,   Var = 1/[S⁻¹]_jj = w_j + u_j,

where w_j is the variance of the model's prediction of the signal at row j. The LOO residual is what
an outlier shows: a flexible GP would bend towards a spike, and the posterior-mean residual would hide
it. The responsibility of the outlier component and the new effective precision are

    γ_j = ε T_j / [(1 − ε) N(r_j; 0, w_j + v_j) + ε T_j],      T_j = t_ν(r_j; 0, w_j + v_j + o_j²),
    1/u_j = (1 − γ_j)/v_j + γ_j κ_j/(v_j + o_j²),

κ_j the Student-t's latent precision weight at r_j (κ = 1 for ν = ∞; model book B4, "Outliers: the mixture by EM"),

iterated to convergence; an outlier gets a large u_j and stops pulling the fit. The log likelihood
reported swaps each row's Gaussian LOO factor for its mixture LOO factor,

    log p(y) ≈ log N(y; 0, S(u)) + Σ_j [ log mix_j(r_j) − log N(r_j; 0, w_j + u_j) ],

exact when the rows are independent (no signal, no columns), an approximation otherwise (tested
against brute-force sums over the 2ⁿ indicator configurations). The diagonal of S⁻¹ costs n solves,
so where the likelihood is evaluated many times at nearby parameters (the Newton steps of the amplitude's Laplace
integral) the EM runs once and γ (and κ) is then held fixed; the correction uses the posterior-mean residual
ê_j = u_j [S⁻¹y]_j instead, which needs no diagonal:

    log p(y) ≈ log N(y; 0, S(u)) + Σ_j [ log mix_j(ê_j) − log N(ê_j; 0, u_j) ],

also exact for independent rows.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``jitter_map``      j(Ω, G)     the instrument's jitter, a constant or a map (instrument)
``jitter``          x, η        the star's excess noise (provisional), additive or relative
``outlier_rate``    ε_j         prior probability that row j is an outlier (instrument)
``relative_jitter`` —           excess as a fraction η of σ_j (a per-star error scale)
``variance``        v_j         σ_j² + j(Ω, G)² + excess
``effective``       u_j         EM effective variance of row j
``gamma``           γ_j         posterior probability that row j is an outlier
``loo``             r_j         leave-one-out residual of row j
``w``               w_j         variance of the LOO prediction of the signal
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B3, "The instrument level"; Chapter B4, "Outliers: the mixture by EM".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class JitterPrior:
    """A discrete prior on the jitter: grid values and their normalised log weights."""

    values: np.ndarray
    log_weights: np.ndarray

    def __post_init__(self):
        v = np.atleast_1d(np.asarray(self.values, float))
        lw = np.atleast_1d(np.asarray(self.log_weights, float))
        if v.shape != lw.shape or np.any(v < 0):
            raise ValueError("jitter values must be non-negative, one log weight each")
        object.__setattr__(self, "values", v)
        object.__setattr__(self, "log_weights", lw - float(np.logaddexp.reduce(lw)))

    @classmethod
    def none(cls) -> JitterPrior:
        """No jitter: j = 0."""
        return cls([0.0], [0.0])

    @classmethod
    def half_normal(cls, scale: float,
                    grid=(0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)) -> JitterPrior:
        """j on scale × grid with weights ∝ exp(−j²/2τ²), τ = scale."""
        if scale <= 0:
            raise ValueError("scale must be positive")
        g = np.asarray(grid, float)
        return cls(scale * g, -0.5 * g**2)


@dataclass(frozen=True)
class StarNoise:
    """The star's provisional excess noise beyond the instrument's (module docstring)."""

    jitter: JitterPrior = field(default_factory=JitterPrior.none)
    relative_jitter: bool = False

    def variance(self, base_variance, sigma, jitter=0.0):
        """v_j = base_j + x² (additive) or base_j + η² σ_j² (relative); base = σ_j² + j(Ω, G)²."""
        if self.relative_jitter:
            return base_variance + jitter**2 * jnp.asarray(sigma, float) ** 2
        return base_variance + jitter**2
