"""The priors of the evidence classes, and the grids their integrals are summed on (M5.4e).

Each class's evidence (the model and the code, Appendix BB) is a sum over grid cells c of the prior mass w_c times
the amplitude-marginalised likelihood. This module holds what is fixed before any data are touched:
the priors, as plain numbers (inputs: the population model builds them, design D6), and the cells.

**Solar-like** (θ = (νmax, c, Γ), amplitude σ):

    log₁₀ νmax ~ (1 − η) N(μ, s²) + η N(μ, s² + s_out²)       (scaling relations given Gaia L, Teff)
    log₁₀ c    ~ N(μ_c, s_c²)                                  (Δν = c Δν_SR(νmax))
    Γ / νmax   ~ logU(r_lo, r_hi)                              (Q = νmax/Γ ~ logU(1/r_hi, 1/r_lo))
    log₁₀ σ    ~ N(a₀ + b log₁₀(νmax/µHz) + t, s_σ²)           (the amplitude relation; t the Teff term)

Cells: ln νmax over μ ± k s in steps δ (the core), then out to μ ± k_t √(s² + s_out²) in coarser steps δ_t
(the outlier component's tail: a star that is not solar-like puts its solar-like fit there, DP13),
n_c values of log c evenly over ±2.5 s_c (five by default),
and Γ/νmax
at the log-midpoints of n_Γ equal bins; masses are the prior's integral over each cell, renormalised
over the valid cells (every mode at a positive frequency).

**One mode** (θ = (ν, Γ), amplitude σ): log₁₀ σ ~ N(m_σ, s_σ²), and (ν, Γ) on cells of the
quadrant 0 ≤ ν, Γ ≤ f_max: a coherent row Γ = 0, then rows log-spaced from Γ_lo to f_max in steps
δ ln Γ; in each row, ν from 0 in steps δν = max(Γ, 1/T) / (2 m) (m the oversampling). The (ν, Γ)
prior is the simulator's one-mode generator (design D6), the same for every star:

    coherent   (fraction f_coh)  Γ = 0,  P = 1/ν ~ logU(P_lo, P_hi)
    red noise  (fraction f_rn)   ν = 0,  1/(πΓ) ~ logU(P_lo, P_hi)
    resolved   (fraction f_res)  P ~ logU(P_lo, P_hi), Q ~ logU(Q_lo, Q_hi), Γ = ν / √(Q² − ¼)

Cell masses are the generator's probabilities, computed in its own coordinates, so no Jacobian enters:
the two edges exactly (ratios of logarithms of the cell bounds), the resolved part as a one-dimensional
integral in ln ν per cell (``one_mode_log_mass``). The star's Jeffreys prior
(``class_evidence.jeffreys_log_mass``) is the alternative, for sensitivity runs; for it this module
gives the cell areas and the points where the Fisher matrix is evaluated.

Symbols
-------
=====================  ==========  ===========================================================
code                   math        meaning
=====================  ==========  ===========================================================
``log10_numax``        μ, s        centre and width of the core of the log₁₀ νmax prior [d⁻¹]
``outlier_fraction``   η           weight of the broad component (luminosity outliers)
``outlier_sd``         s_out       its extra width [dex]
``log10_dnu_factor``   μ_c, s_c    the Δν factor's prior [dex]
``linewidth_ratio``    r_lo, r_hi  range of Γ/νmax
``width``, ``ln_step``  k, δ       the core of the ln νmax cells: half-width [core sd], step
``tail_width``         k_t         reach of the tail [sd of the outlier component]
``tail_step``          δ_t         step of ln νmax in the tail
``log_a0``             a₀          amplitude relation at 1 µHz (with the Teff term t folded in)
``slope``              b           its slope in log₁₀ νmax
``scatter``            s_σ         its scatter [dex]
``frequency_max``      f_max       the one-mode domain's edge [d⁻¹]
``period_range``       P_lo, P_hi  periods and knee timescales of the generator [d]
``q_range``            Q_lo, Q_hi  quality factors of resolved modes
``fractions``          f           coherent, red noise, resolved
``T``                  T           the star's baseline [d]
=====================  ==========  ===========================================================

Reference: the model and the code (notes/model), Appendix BB, "The priors" and "The integrals, on grids".
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from scipy.stats import norm

from ..conventions import PER_DAY_PER_MICROHERTZ
from ..stars.solar_like import large_separation

LN10 = float(np.log(10.0))


@dataclass(frozen=True)
class AmplitudePrior:
    """log₁₀ σ ~ N(a₀ + b log₁₀(νmax/µHz), s_σ²); b = 0 gives a fixed centre."""

    log_a0: float
    slope: float = 0.0
    scatter: float = 0.1

    def mean_log10(self, numax=None):
        """Centre of log₁₀ σ at νmax [d⁻¹] (JAX, so it can sit inside a traced likelihood)."""
        if self.slope == 0.0 or numax is None:
            return self.log_a0
        return self.log_a0 + self.slope * jnp.log10(numax / PER_DAY_PER_MICROHERTZ)


@dataclass(frozen=True)
class SolarLikePrior:
    """The solar-like class's prior (module docstring)."""

    log10_numax: tuple                       # (μ, s) [log₁₀ d⁻¹, dex]
    amplitude: AmplitudePrior
    outlier_fraction: float = 0.05
    outlier_sd: float = 0.4
    log10_dnu_factor: tuple = (-0.043, 0.026)
    linewidth_ratio: tuple = (0.01, 0.2)

    def log10_numax_density(self, x) -> np.ndarray:
        """Density of log₁₀ νmax (the two-component mixture)."""
        mu, s = self.log10_numax
        wide = np.hypot(s, self.outlier_sd)
        return ((1 - self.outlier_fraction) * norm.pdf(x, mu, s)
                + self.outlier_fraction * norm.pdf(x, mu, wide))


@dataclass(frozen=True)
class OneModePrior:
    """The one-mode class's prior: the amplitude, and the generator's (ν, Γ) (module docstring)."""

    amplitude: AmplitudePrior
    frequency_max: float = 0.2
    period_range: tuple = (5.0, 1000.0)
    q_range: tuple = (1.5, 100.0)
    fractions: tuple = (0.125, 0.75, 0.125)          # coherent, red noise, resolved


@dataclass(frozen=True)
class Cells:
    """Grid cells of one class: parameter values (n, p), and what the prior gives each."""

    parameters: tuple
    values: np.ndarray                 # (n, p), the point where the likelihood is evaluated
    log_mass: np.ndarray | None        # (n,) normalised log prior mass, or None (set later)
    area: np.ndarray | None = None     # (n,) cell area, for a density prior (one mode)
    fisher_point: np.ndarray | None = None   # (n, p) where the Jeffreys density is evaluated
    lower: np.ndarray | None = None          # (n, p) cell bounds, to draw within a cell
    upper: np.ndarray | None = None

    @property
    def n(self) -> int:
        return self.values.shape[0]


def numax_axis(prior: SolarLikePrior, width: float = 4.0, ln_step: float = 0.005,
               tail_width: float = 4.0, tail_step: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Nodes of ln νmax and their cell widths: the core at ``ln_step``, the outlier tail coarser."""
    mu, s = prior.log10_numax
    core = width * s * LN10
    reach = max(tail_width * np.hypot(s, prior.outlier_sd) * LN10, core)
    n_core = int(np.ceil(core / ln_step))
    n_tail = int(np.ceil((reach - n_core * ln_step) / tail_step))
    right = np.concatenate([np.arange(1, n_core + 1) * ln_step,
                            n_core * ln_step + np.arange(1, n_tail + 1) * tail_step])
    offsets = np.concatenate([-right[::-1], [0.0], right])
    edges = np.concatenate([[offsets[0] - tail_step / 2 if n_tail else offsets[0] - ln_step / 2],
                            0.5 * (offsets[1:] + offsets[:-1]),
                            [offsets[-1] + tail_step / 2 if n_tail else offsets[-1] + ln_step / 2]])
    return mu * LN10 + offsets, np.diff(edges)


def solar_like_cells(prior: SolarLikePrior, width: float = 4.0, ln_step: float = 0.005,
                     n_linewidth: int = 6, n_dnu_factor: int = 5, tail_width: float = 4.0,
                     tail_step: float = 0.01) -> Cells:
    """The solar-like class's cells and prior masses (module docstring)."""
    ln_nu, d_ln_nu = numax_axis(prior, width, ln_step, tail_width, tail_step)
    m_nu = prior.log10_numax_density(ln_nu / LN10) * d_ln_nu / LN10
    z = np.linspace(-2.5, 2.5, n_dnu_factor)
    mc, sc = prior.log10_dnu_factor
    m_c = norm.pdf(z)
    edges = np.linspace(np.log(prior.linewidth_ratio[0]), np.log(prior.linewidth_ratio[1]),
                        n_linewidth + 1)
    ratio = np.exp(0.5 * (edges[1:] + edges[:-1]))
    m_r = np.full(n_linewidth, 1.0 / n_linewidth)
    i, j, k = np.meshgrid(np.arange(ln_nu.size), np.arange(z.size), np.arange(n_linewidth),
                          indexing="ij")
    i, j, k = i.ravel(), j.ravel(), k.ravel()
    numax = np.exp(ln_nu[i])
    c = 10 ** (mc + sc * z[j])
    gamma = ratio[k] * numax
    mass = m_nu[i] * m_c[j] * m_r[k]
    ok = numax - c * large_separation(numax) > 0
    values = np.column_stack([numax, c, gamma])[ok]
    mass = mass[ok]
    return Cells(("numax", "dnu_factor", "linewidth"), values, np.log(mass / mass.sum()))


def one_mode_cells(T: float, frequency_max: float = 0.2, linewidth_min: float | None = None,
                   ln_step: float = 0.3, oversample: float = 1.0) -> Cells:
    """The one-mode class's cells on the quadrant (module docstring); masses come later."""
    g_lo = 0.1 / (np.pi * T) if linewidth_min is None else linewidth_min
    rows = np.exp(np.arange(np.log(g_lo), np.log(frequency_max) + ln_step / 2, ln_step))
    g_edges = np.concatenate([[0.0], rows * np.exp(-ln_step / 2), [frequency_max]])
    gammas = np.concatenate([[0.0], rows])                   # the coherent row first
    vals, area, fisher, lo, hi = [], [], [], [], []
    for r, g in enumerate(gammas):
        width_g = g_edges[r + 1] - g_edges[r]
        centre_g = 0.5 * (g_edges[r] + g_edges[r + 1])
        dnu = max(g, 1.0 / T) / (2.0 * oversample)
        nu = np.arange(0.0, frequency_max + dnu / 2, dnu)
        width_nu = np.full(nu.size, dnu)
        width_nu[0] = width_nu[-1] = dnu / 2                 # the ν = 0 cell is half a step
        centre_nu = np.where(nu == 0, dnu / 4, nu)
        vals.append(np.column_stack([nu, np.full(nu.size, g)]))
        area.append(width_nu * width_g)
        fisher.append(np.column_stack([centre_nu, np.full(nu.size, centre_g if g == 0 else g)]))
        lo.append(np.column_stack([np.maximum(nu - dnu / 2, 0.0), np.full(nu.size, g_edges[r])]))
        hi.append(np.column_stack([np.minimum(nu + dnu / 2, frequency_max),
                                   np.full(nu.size, g_edges[r + 1])]))
    values = np.concatenate(vals)
    keep = ~((values[:, 0] == 0) & (values[:, 1] == 0))   # ν = Γ = 0 is no signal
    return Cells(("frequency", "linewidth"), values[keep], None, np.concatenate(area)[keep],
                 np.concatenate(fisher)[keep], np.concatenate(lo)[keep], np.concatenate(hi)[keep])


def one_mode_log_mass(cells: Cells, prior: OneModePrior, nodes: int = 256) -> np.ndarray:
    """Normalised log mass of each one-mode cell under the generator (module docstring).

    The edges are exact. The resolved part, uniform in (ln P, ln Q), is a one-dimensional integral per
    cell: for each ν, the cell's linewidth range [Γ_lo, Γ_hi] is the interval
    Q ∈ [√((ν/Γ_hi)² + ¼), √((ν/Γ_lo)² + ¼)] clipped to [Q_lo, Q_hi], so

        w_c = f_res / (ln(P_hi/P_lo) ln(Q_hi/Q_lo)) ∫ (length of that interval in ln Q) d ln ν

    over the cell's ν range within [1/P_hi, 1/P_lo], by Gauss–Legendre in ln ν with ``nodes`` points."""
    p_lo, p_hi = prior.period_range
    q_lo, q_hi = prior.q_range
    span = np.log(p_hi / p_lo)
    f_coh, f_rn, f_res = prior.fractions
    nu_lo, nu_hi = cells.lower[:, 0], cells.upper[:, 0]
    g_lo, g_hi = cells.lower[:, 1], cells.upper[:, 1]
    mass = np.zeros(cells.n)

    def log_uniform_mass(lo, hi, a, b):
        """Mass of a log-uniform variable on [a, b] inside [lo, hi]."""
        lo, hi = np.maximum(lo, a), np.minimum(hi, b)
        ok = hi > lo
        out = np.zeros(lo.shape)
        out[ok] = np.log(hi[ok] / lo[ok]) / np.log(b / a)
        return out

    coherent = cells.values[:, 1] == 0
    mass[coherent] += f_coh * log_uniform_mass(nu_lo[coherent], nu_hi[coherent], 1 / p_hi, 1 / p_lo)
    red = cells.values[:, 0] == 0
    mass[red] += f_rn * log_uniform_mass(g_lo[red], g_hi[red], 1 / (np.pi * p_hi), 1 / (np.pi * p_lo))

    a = np.log(np.maximum(nu_lo, 1 / p_hi))
    b = np.log(np.minimum(nu_hi, 1 / p_lo))
    live = b > a
    x, wts = np.polynomial.legendre.leggauss(nodes)
    half, mid = 0.5 * (b - a)[live], 0.5 * (b + a)[live]
    nu = np.exp(mid[:, None] + half[:, None] * x[None, :])            # (cells, nodes)
    with np.errstate(divide="ignore"):
        q_low = np.sqrt((nu / g_hi[live, None]) ** 2 + 0.25)
        q_high = np.where(g_lo[live, None] > 0,
                          np.sqrt((nu / np.where(g_lo[live, None] > 0, g_lo[live, None], 1.0)) ** 2
                                  + 0.25), np.inf)
    length = np.clip(np.log(np.minimum(q_high, q_hi)) - np.log(np.maximum(q_low, q_lo)), 0.0, None)
    integral = half * (length * wts[None, :]).sum(axis=1)
    mass[live] += f_res * integral / (span * np.log(q_hi / q_lo))
    with np.errstate(divide="ignore"):
        lm = np.log(mass)
    return lm - np.logaddexp.reduce(lm[np.isfinite(lm)])
