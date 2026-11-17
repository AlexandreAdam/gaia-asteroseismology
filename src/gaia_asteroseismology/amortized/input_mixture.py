"""The encoder's rows as a Z score through a per-star outlier mixture (M10, T1.3b; lab notebook A29).

For each star and band b, a two-component mixture is fitted to the band's rows (their correlation in time ignored),

    y_k ~ (1 − ε) N(μ_b, s_b² + σ_k²) + ε N(μ_b, s_b² + σ_k² + o_k²),      o_k = max(10 σ_k, o_min),

s_b the star's own scale in that band, by ``ITERATIONS`` steps of EM from a robust start (μ_b the median,
s_b² = max(0, (1.4826 MAD)² − median σ²)): the responsibilities γ_k = P(outlier | y_k), then

    μ_b = Σ w_k y_k / Σ w_k,  w_k = (1 − γ_k)/(s_b² + σ_k²) + γ_k/(s_b² + σ_k² + o_k²),
    s_b² = max(0, Σ (1 − γ_k)((y_k − μ_b)² − σ_k²) / Σ (1 − γ_k)).

Each row then enters as its Z score through the mixture's CDF F_k and its responsibility,

    z_k = Φ⁻¹(F_k(y_k)),   F_k(y) = (1 − ε) Φ((y − μ_b)/√(s_b² + σ_k²)) + ε Φ((y − μ_b)/√(s_b² + σ_k² + o_k²)),

computed from the tail nearer to y in float64 (z = −Φ⁻¹(1 − F) above the centre), the tail probability floored at
``TAIL_FLOOR`` (|z| ≤ 7.9). A core row has z_k ≈ (y_k − μ_b)/√(s_b² + σ_k²); an outlier is brought to |z_k| of a few and
marked by γ_k ≈ 1. Given (μ_b, s_b) the map y_k ↦ z_k is strictly increasing, so with the scales in the star's context
nothing is lost. A band with fewer than two rows has μ_b = s_b = 0 and is flagged absent.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``y``, ``sigma``    y_k, σ_k    a row's relative flux and its error
``centre``          μ_b         the band's centre
``scale``           s_b         the star's own scale in the band (its variability)
``rate``            ε           the outlier probability of a row (``RATE``)
``floor``           o_min       the smallest outlier width (``FLOOR``) [relative flux]
``gamma``           γ_k         the row's outlier responsibility
``z``               z_k         the row's Z score through the mixture
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A29, "The design"; the model and the code (notes/model),
Chapter B8, "The star encoder".
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.special import log_ndtr, ndtri

RATE = 0.01             # twice the simulator's outlier rate
FLOOR = 0.1             # o_min, study 31's floor
ITERATIONS = 10
TAIL_FLOOR = 1e-15
BANDS = ("band_G", "band_BP", "band_RP")
F64 = jnp.float64


def _widths(sigma, scale, floor):
    core = scale**2 + sigma**2
    return core, core + jnp.maximum(10.0 * sigma, floor) ** 2


def _responsibility(y, sigma, centre, scale, rate, floor):
    v1, v2 = _widths(sigma, scale, floor)
    lp1 = jnp.log1p(-rate) - 0.5 * (jnp.log(v1) + (y - centre) ** 2 / v1)
    lp2 = jnp.log(rate) - 0.5 * (jnp.log(v2) + (y - centre) ** 2 / v2)
    return jax.nn.sigmoid(lp2 - lp1)


def fit_band(y, sigma, rows, rate: float = RATE, floor: float = FLOOR, iterations: int = ITERATIONS):
    """(μ_b, s_b, present) of one band: the mixture's centre and scale over the rows where ``rows`` is true (module
    docstring)."""
    y, sigma = jnp.asarray(y, F64), jnp.asarray(sigma, F64)
    n = jnp.sum(rows)
    present = n >= 2
    yy = jnp.where(rows, y, jnp.nan)
    centre = jnp.nan_to_num(jnp.nanmedian(yy))
    mad = jnp.nan_to_num(jnp.nanmedian(jnp.abs(yy - centre)))
    noise = jnp.nan_to_num(jnp.nanmedian(jnp.where(rows, sigma, jnp.nan)))
    scale = jnp.sqrt(jnp.maximum((1.4826 * mad) ** 2 - noise**2, 0.0))
    w_rows = rows.astype(F64)

    def step(_, state):
        centre, scale = state
        gamma = _responsibility(y, sigma, centre, scale, rate, floor)
        v1, v2 = _widths(sigma, scale, floor)
        w = w_rows * ((1 - gamma) / v1 + gamma / v2)
        centre = jnp.sum(w * y) / jnp.maximum(jnp.sum(w), 1e-300)
        core = w_rows * (1 - gamma)
        s2 = jnp.sum(core * ((y - centre) ** 2 - sigma**2)) / jnp.maximum(jnp.sum(core), 1e-300)
        return centre, jnp.sqrt(jnp.maximum(s2, 0.0))

    centre, scale = jax.lax.fori_loop(0, iterations, step, (centre, scale))
    return jnp.where(present, centre, 0.0), jnp.where(present, scale, 0.0), present


def z_score(y, sigma, centre, scale, rate: float = RATE, floor: float = FLOOR):
    """(z_k, γ_k) of rows through a band's mixture (module docstring)."""
    y, sigma = jnp.asarray(y, F64), jnp.asarray(sigma, F64)
    v1, v2 = _widths(sigma, scale, floor)
    a, b = (y - centre) / jnp.sqrt(v1), (y - centre) / jnp.sqrt(v2)
    sign = jnp.where(y >= centre, 1.0, -1.0)
    # the tail on y's side: P(Y ≥ y) above the centre, P(Y ≤ y) below
    log_tail = jnp.logaddexp(jnp.log1p(-rate) + log_ndtr(-sign * a), jnp.log(rate) + log_ndtr(-sign * b))
    tail = jnp.clip(jnp.exp(log_tail), TAIL_FLOOR, 0.5)
    z = -sign * ndtri(tail)
    return z, _responsibility(y, sigma, centre, scale, rate, floor)


def star_inputs(y, sigma, band_flags, mask, rate: float = RATE, floor: float = FLOOR):
    """One star's rows (n,) through its bands' mixtures: z (n,), γ (n,), and per band (3,) μ_b, s_b, present and the
    median error σ̃_b. ``band_flags`` (n, 3) in ``BANDS`` order; padded rows (``mask`` false) get z = γ = 0."""
    y, sigma = jnp.asarray(y, F64), jnp.asarray(sigma, F64)
    rows = (band_flags > 0.5) & mask[:, None]
    centre, scale, present = jax.vmap(lambda r: fit_band(y, sigma, r, rate, floor), in_axes=1)(rows)
    noise = jax.vmap(lambda r: jnp.nan_to_num(jnp.nanmedian(jnp.where(r, sigma, jnp.nan))), in_axes=1)(rows)
    band = jnp.argmax(band_flags, axis=1)
    z, gamma = z_score(y, sigma, centre[band], scale[band], rate, floor)
    z, gamma = jnp.where(mask, z, 0.0), jnp.where(mask, gamma, 0.0)
    return z, gamma, {"centre": centre, "scale": scale, "present": present, "noise": noise}
