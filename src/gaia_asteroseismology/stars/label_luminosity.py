"""A giant's luminosity from its K_s magnitude, its parallax and the RVS and XP spectra's labels, with the covariance of
(ℓ, τ, φ) propagated (thermometer v5; PLAN T1.24; study 123).

The spectra's labels (``spectral_labels``: Andy Casey's χ² fits of model spectra to each star's RVS and XP spectra)
give T_eff, log g, [M/H] and E(B − V). With all four measured, the luminosity needs no fit of the photometry: K_s and
the parallax give it through MARCS's bolometric correction and K_s extinction for the star's spectrum,

    ℓ = log₁₀ L/L☉ = −0.4 (K_s − A_K(T, g, φ, A₀) − μ(ϖ) + BC_K(T, g, φ) − M_bol,☉),     μ = 5 log₁₀(100 / ϖ),

ϖ in mas with its zero point subtracted, A₀ = R_V E(B − V) with R_V = 3.1 (``synthetic_photometry.RV``: the law of the
MARCS tables; register row H4), BC_K at A₀ = 0, M_bol,☉ = 4.75. K_s keeps ℓ nearly free of the extinction and the
temperature: A_K ≈ 0.12 A₀ and dBC_K/dT ≈ −7 × 10⁻⁴ mag K⁻¹ near 4 000 K, so the spectra's 30 K moves ℓ by ~0.009 dex
and an extinction error of 0.1 mag by ~0.005. G, BP and RP do not enter: the labels' fit used them (Gaia's colours for
all but 46 of T1's 929 504 stars), so they would be counted twice.

**MARCS's holes.** Below log g ≈ 1 the tables lack the hotter models (supergiants', not giants'), and near log g −0.5
most of them. Where (T, g, φ) has no model, BC_K and A_K are taken at the nearest tabulated log g that has one
(``LOGG_STEPS``, up to ``LOGG_REACH`` away): at fixed T they change by less than 0.05 mag over log g 0.5–2.5, so
``HOLE_SD`` = 0.03 mag is added to K_s's variance for such a star and its ``filled`` flag set. Thermometer v4's grid fit
instead moved T_eff to the nearest node with a model (stripes at 3 490 and 3 890 K, a wall at 3 300 K; 2026-12-04).

**The covariance.** The inputs (T, A₀, φ, K_s, ϖ) are taken as independent (the labels' T_eff and extinction errors
correlate by 0.08 against APOGEE, study 123), and the Jacobian is taken by central differences (``STEPS``):

    σ_ℓ² = (∂ℓ/∂T σ_T)² + (∂ℓ/∂A₀ σ_A)² + (∂ℓ/∂φ σ_φ)² + 0.16 (σ_K² + (v_K r)² + σ_hole²) + (2/ln 10 · σ_ϖ/ϖ)²,
    σ_τ = σ_T / (T ln 10),      Cov(ℓ, τ) = ∂ℓ/∂T σ_T² / (T ln 10),      Cov(ℓ, φ) = ∂ℓ/∂φ σ_φ²,      Cov(τ, φ) = 0,

with r the star's G variability and v_K its 2MASS single epoch's share (``thermometer.VARIABILITY``): v4 used it only
to weight the bands; a single epoch of a variable star is an error in ℓ itself.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``teff``            T           the spectra's T_eff [K]
``teff_sd``         σ_T         its error [K] (``spectral_labels.TEFF_SD``)
``a0``, ``a0_sd``   A₀, σ_A     extinction at 550 nm from the labels' E(B − V), and its error [mag]
``logg``            g           the spectra's log g [cgs]
``feh``, ``feh_sd`` φ, σ_φ      the spectra's [M/H] and its error [dex]
``ks``, ``ks_sd``   K_s, σ_K    2MASS K_s and its error [mag]
``parallax``        ϖ, σ_ϖ      parallax with its zero point subtracted, and its error [mas]
``rms_g``           r           the star's variability in G [mag]
``ell``, ``tau``    ℓ, τ        log₁₀ L/L☉, log₁₀ T_eff
``cov``             C₃          covariance of (ℓ, τ, φ)
``filled``          —           BC_K and A_K taken at another log g (MARCS's holes)
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B14, "From the spectra's labels"; the lab notebook, Chapter
A74, "The spectra's extinction and the luminosity from K_s".
"""
from __future__ import annotations

import numpy as np

from .synthetic_photometry import RV
from .thermometer import MBOL_SUN, VARIABILITY

LOGG_STEPS = 0.25                 # dex: the tables' log g spacing, the search's step
LOGG_REACH = 3.0                  # dex: the farthest log g searched for a model
HOLE_SD = 0.03                    # mag: BC_K and A_K taken at another log g (module docstring)
STEPS = {"teff": 10.0, "a0": 0.05, "feh": 0.1}     # central differences' half-steps [K, mag, dex]


def _filled(photometry, teff, logg, feh, ebv):
    """(BC_K at A₀ = 0, A_K, filled) per star: at its own log g, else the nearest one with a model (module docstring);
    NaN where none within ``LOGG_REACH``."""
    bc = photometry.bc("Ks", teff, logg, feh, 0.0)
    ak = photometry.extinction("Ks", teff, logg, feh, ebv, extrapolate=True)
    filled = np.zeros(bc.shape, bool)
    offsets = np.arange(LOGG_STEPS, LOGG_REACH + 1e-9, LOGG_STEPS)
    lo, hi = photometry.logg_axis[0], photometry.logg_axis[-1]
    for d in offsets:
        need = ~(np.isfinite(bc) & np.isfinite(ak))
        if not need.any():
            break
        for g in (logg - d, logg + d):
            need = ~(np.isfinite(bc) & np.isfinite(ak))
            if not need.any():
                break
            gg = np.clip(g[need], lo, hi)
            b = photometry.bc("Ks", teff[need], gg, feh[need], 0.0)
            a = photometry.extinction("Ks", teff[need], gg, feh[need], ebv[need], extrapolate=True)
            ok = np.isfinite(b) & np.isfinite(a)
            idx = np.flatnonzero(need)[ok]
            bc[idx], ak[idx], filled[idx] = b[ok], a[ok], True
    return bc, ak, filled


def ell_of(photometry, teff, a0, logg, feh, ks, parallax):
    """ℓ per star (module docstring's first equation) and whether MARCS's hole was filled; arrays of one length."""
    teff, a0, logg, feh, ks, parallax = (np.asarray(v, float) for v in (teff, a0, logg, feh, ks, parallax))
    bc, ak, filled = _filled(photometry, teff, logg, feh, a0 / RV)
    mu = 5.0 * np.log10(100.0 / parallax)
    return -0.4 * (ks - ak - mu + bc - MBOL_SUN), filled


def luminosity(photometry, *, teff, teff_sd, a0, a0_sd, logg, feh, feh_sd, ks, ks_sd, parallax, parallax_sd,
               rms_g=0.0) -> dict:
    """(ℓ, τ, φ), their 3 × 3 covariance and ``filled`` for each star (module docstring); every input an array of one
    length (``rms_g`` may be a scalar). NaN ℓ where no model lies within reach of the star's (T, g, φ)."""
    teff, teff_sd, a0, a0_sd, logg, feh, feh_sd, ks, ks_sd, parallax, parallax_sd = (
        np.asarray(v, float) for v in (teff, teff_sd, a0, a0_sd, logg, feh, feh_sd, ks, ks_sd, parallax, parallax_sd))
    rms = np.broadcast_to(np.asarray(rms_g, float), teff.shape)
    ell, filled = ell_of(photometry, teff, a0, logg, feh, ks, parallax)

    def derivative(name, step):
        args = {"teff": teff, "a0": a0, "feh": feh}
        up = ell_of(photometry, **{**args, name: args[name] + step}, logg=logg, ks=ks, parallax=parallax)[0]
        down = ell_of(photometry, **{**args, name: args[name] - step}, logg=logg, ks=ks, parallax=parallax)[0]
        return (up - down) / (2 * step)
    d_t, d_a, d_f = (derivative(k, STEPS[k]) for k in ("teff", "a0", "feh"))
    a0_floor = np.maximum(a0 - STEPS["a0"], 0.0)                 # A₀ ≥ 0: a one-sided difference at the bottom
    at_zero = a0 < STEPS["a0"]
    if at_zero.any():
        up = ell_of(photometry, teff, a0 + STEPS["a0"], logg, feh, ks, parallax)[0]
        d_a = np.where(at_zero, (up - ell_of(photometry, teff, a0_floor, logg, feh, ks, parallax)[0])
                       / (a0 + STEPS["a0"] - a0_floor), d_a)
    dtau_dt = 1.0 / (teff * np.log(10))
    var_k = ks_sd**2 + (VARIABILITY["Ks"] * rms) ** 2 + np.where(filled, HOLE_SD**2, 0.0)
    cov = np.zeros((teff.size, 3, 3))
    cov[:, 0, 0] = ((d_t * teff_sd) ** 2 + (d_a * a0_sd) ** 2 + (d_f * feh_sd) ** 2 + 0.16 * var_k
                    + (2 / np.log(10) * parallax_sd / parallax) ** 2)
    cov[:, 1, 1] = (teff_sd * dtau_dt) ** 2
    cov[:, 0, 1] = cov[:, 1, 0] = d_t * teff_sd**2 * dtau_dt
    cov[:, 0, 2] = cov[:, 2, 0] = d_f * feh_sd**2
    cov[:, 2, 2] = feh_sd**2
    return {"ell": ell, "tau": np.log10(teff), "feh": feh, "cov": cov, "filled": filled,
            "jacobian": np.stack([d_t, d_a, d_f], axis=-1)}
