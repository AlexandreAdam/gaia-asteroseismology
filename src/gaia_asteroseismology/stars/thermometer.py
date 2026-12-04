"""The thermometer: a giant's temperature and extinction fitted together from six bands, and its luminosity (T1.7; lab
notebook A34).

Per star, two parameters on a grid, T_eff and the extinction A₀ (at 550 nm; E(B − V) = A₀ / 3.1, the law of the MARCS
tables), fitted to G, BP, RP (Gaia) and J, H, K_s (2MASS). Each band's magnitude is

    m_x = c − BC_x(T_eff, log g, [Fe/H], E(B − V)) + δ_x(T_eff),

with c = M_bol + μ the star's bolometric magnitude and distance modulus (one offset for all bands, integrated out with a
flat prior, so that only the colours constrain T_eff and A₀), BC_x the MARCS bolometric correction reddened through the
star's spectrum (``synthetic_photometry``), and δ_x the empirical scale: for x = G, BP, RP,

    δ_x(T) = (x − K_s)₀^{MBM21}(T) − (x − K_s)₀^{MARCS}(T)

where Mucciarelli, Bellazzini & Massari's relation is calibrated (``colour_temperature``; above its red end, about
3950 K at solar metallicity), tapered linearly to zero over ``TAPER`` K below it (MARCS alone for the coolest giants,
with larger floors), and δ = 0 for J, H, K_s (MARCS agrees with the IRFM's J − K_s to 0.03 mag). Each band's variance is

    σ_x² = σ_phot,x² + f_x² + (v_x r)²,

its photometric error, a floor f_x for the calibrations' systematics (``floors``: ``FLOORS``, larger for G, BP and RP
in the coolest giants, where TiO dominates, ``FLOORS_COOL`` below 3 600 K, linear in T over ``FLOOR_RAMP``), and, for
the single-epoch 2MASS bands, the star's variability: r its rms in G and v_x the ratio of the band's amplitude to G's
(``VARIABILITY``; provisional). With weights w_x = 1/σ_x² and residuals ρ_x = m_x + BC_x − δ_x,

    −2 log L(T, A₀) = Σ_x w_x (ρ_x − ĉ)² + log Σ_x w_x + 2 Σ_x log σ_x + const,     ĉ = Σ w_x ρ_x / Σ w_x,

the six Gaussians with c integrated out. The term 2 Σ log σ_x is a constant only if the σ_x do not depend on the grid
point; the floors depend on T, so it is kept. (Until 2026-12-03 it was dropped while the floors jumped at 3 800 K:
every star was offered ~2 nats more below 3 800 K than it should have, and the stars within ~100 K of it piled below the
boundary, half as many per kelvin above as below on DR4; study 117, the DR4 book's "A step at 3 800 K". The ramp keeps
the posterior from jumping where the floors change.)

times the prior on A₀ (``ExtinctionPrior``: flat, or a 3D dust map's mean and error at the star's distance, a Gaussian
truncated at zero) and a flat prior on T_eff over the grid. log g enters weakly through BC: it is set from the star's
luminosity and a mass (``MASS``), log g = log g_⊙ + log M + 4 log(T/T_⊙) − ℓ, iterated twice from a first guess.

**The luminosity**, from K_s and the parallax ϖ (zero point already subtracted, in mas): at each grid point
M_bol = K_s − A_K(T, A₀) − μ(ϖ) + BC_K(T) with μ = 5 log₁₀(100/ϖ), and ℓ = log₁₀ L/L_⊙ = −0.4 (M_bol − M_bol,⊙),
M_bol,⊙ = 4.75 (Casagrande & VandenBerg's). The output is the posterior mean of (ℓ, τ = log₁₀ T_eff) over the grid and
their covariance, to which the parallax's and K_s's own errors are added (independent of the photometric fit to first
order: (2/ln 10 · σ_ϖ/ϖ)² and (0.4 σ_K)² in ℓ). An extinction error moves ℓ and τ together; the population fit takes
the 2 × 2 covariance (A34, decision 4).

**With the spectra's T_eff** (``teff_obs``, ``teff_obs_sd``; T1.23, thermometer v4, 2026-12-03). The RVS and XP
spectra's labels (``spectral_labels``) give T_eff to ~30 K, three times better than the colours; but their fit already
used Gaia's G, BP and RP, so multiplying their T_eff by this likelihood would count those colours twice. T_eff is
taken from the spectra alone and the photometry gives A₀ at each T_eff (a cut: no feedback from the colours to T),

    p(T, A₀) = N(T; T_obs, σ_T²) · L(T, A₀) p(A₀) / ∫ L(T, A₀′) p(A₀′) dA₀′      (``spectral_teff``),

on the same grid, rows without a model left out; ℓ follows from K_s, the parallax, A_K(T, A₀) and BC_K(T) as below, so
its error carries the T_eff error through BC_K and A_K, and the extinction's through A_K. The Jacobian of
``fit_star_metallicity`` then has ∂τ/∂φ = 0 (T is the spectra's), ∂ℓ/∂φ through BC_K and A₀.

**The metallicity** (T1.17 (c); A47), measured as φ_obs ± σ_φ (the error model's inflation and offset already applied):
[Fe/H] moves the colour relations and MARCS's corrections, so the fit's (ℓ, τ) depend on it: little at fixed A₀, but
through the (T_eff, A₀) degeneracy a few tens of K per dex under a dust map's prior and over a hundred under a flat one
(A48). J is computed under the star's own prior.
``fit_star_metallicity`` propagates it to first order: the fit at φ₀ (φ_obs rounded to ``FEH_STEP``, so that stars share
the cached tables) and at φ₀ ± ``FEH_STEP_JACOBIAN`` give J = ∂(ℓ, τ)/∂φ by central differences, and

    (ℓ, τ, φ) = (ℓ₀ + J (φ_obs − φ₀), τ₀ + …, φ_obs),      C₃ = [[C₂ + J σ_φ² Jᵀ, J σ_φ²], [σ_φ² Jᵀ, σ_φ²]],

the photometry hardly constraining φ itself at these precisions (the measurement is the posterior). The linearisation
holds within a measurement error (the moments of fits on Gauss–Hermite nodes agree to 10 %), not across large offsets.
The population fit takes the 3 × 3 covariance, φ latent with it (A47).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``mags``, ``errs``  m_x, σ_x    the star's magnitudes and errors in ``BANDS`` (NaN: missing)
``a0``              A₀          extinction at 550 nm [mag]
``delta``           δ_x         the empirical scale's correction to MARCS [mag]
``floors``          f_x         per-band systematic floors [mag]
``rms_g``           r           the star's variability rms in G [mag]
``ell``, ``tau``    ℓ, τ        log₁₀ L/L_⊙, log₁₀ T_eff
``parallax``        ϖ           parallax, zero point subtracted [mas] (``zero_point_applied`` says so)
``feh``, ``feh_err``  φ, σ_φ    the measured [Fe/H] and its error [dex]
``jacobian``        J           ∂(ℓ, τ)/∂φ [1/dex]
``teff_obs``        T_obs       the spectra's T_eff [K] (``spectral_labels``)
``teff_obs_sd``     σ_T         its error [K]
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B12, "Temperature and extinction, fitted together"; the lab
notebook (notes/lab_notebook), Chapter A34, "The fit: temperature and extinction together".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .colour_temperature import GIANTS
from .synthetic_photometry import BANDS, RV, SyntheticPhotometry

TEFF_GRID = np.arange(3000.0, 5600.0 + 1e-9, 10.0)
A0_GRID = np.arange(0.0, 6.0 + 1e-9, 0.01)
TAPER = 300.0                                    # K below the empirical relation's red end
SUPPORTED_SYSTEMS = ("Gaia DR3",)    # the passbands of MBM21's relations and MARCS's G3/BP3/RP3 columns
FLOOR_RAMP = (3600.0, 4000.0)                    # K: the floors go from FLOORS_COOL to FLOORS over this range
FLOORS = {"G": 0.02, "BP": 0.03, "RP": 0.02, "J": 0.03, "H": 0.03, "Ks": 0.03}
FLOORS_COOL = {"G": 0.05, "BP": 0.08, "RP": 0.03, "J": 0.03, "H": 0.03, "Ks": 0.03}
VARIABILITY = {"G": 0.0, "BP": 0.0, "RP": 0.0, "J": 0.5, "H": 0.45, "Ks": 0.4}     # provisional
MASS = 1.2                                       # M_⊙, for log g only
LOGG_SUN, TEFF_SUN, MBOL_SUN = 4.438, 5772.0, 4.75
EMPIRICAL = {"G": "G-Ks", "BP": "BP-Ks", "RP": "RP-Ks"}
TABLE_CACHE = 160                                 # (log g, [Fe/H]) tables kept: ~1.4 GB
FEH_STEP, FEH_STEP_JACOBIAN = 0.05, 0.1          # dex: the metallicity's nodes, and the central difference's step


@dataclass(frozen=True)
class ExtinctionPrior:
    """log p(A₀): flat when ``mean`` is None; else a Gaussian of ``mean``, ``sd`` truncated at zero (a dust map's
    value and error at the star's distance)."""

    mean: float | None = None
    sd: float = 1.0

    def log_density(self, a0):
        if self.mean is None:
            return np.zeros_like(a0)
        return -0.5 * ((a0 - self.mean) / self.sd) ** 2


@dataclass
class PhotometricModel:
    """BC_x(T, A₀) − δ_x(T) on the grid, for one (log g, [Fe/H]): cached tables (module docstring)."""

    photometry: SyntheticPhotometry
    teff: np.ndarray = field(default_factory=lambda: TEFF_GRID.copy())
    a0: np.ndarray = field(default_factory=lambda: A0_GRID.copy())
    _cache: dict = field(default_factory=dict)
    _meshes: tuple = ()

    def meshes(self) -> tuple:
        """(T, A₀, log₁₀ T) on the grid, built once (``fit_star`` used to build them on every iteration of every star)."""
        if not self._meshes:
            T, A = np.meshgrid(self.teff, self.a0, indexing="ij")
            self._meshes = (T, A, np.log10(T))
        return self._meshes

    def delta(self, band: str, logg: float, feh: float) -> np.ndarray:
        """δ_x(T) on the grid (module docstring)."""
        if band not in EMPIRICAL:
            return np.zeros_like(self.teff)
        rel = GIANTS[EMPIRICAL[band]]
        emp = rel.teff(rel.colour_range[1], feh, extrapolate=True)          # T at the relation's red end
        t_eval = np.maximum(self.teff, emp)
        d_emp = (self.empirical_colour(rel, t_eval, feh)
                 - self.photometry.colour(band, "Ks", t_eval, logg, feh, 0.0))
        weight = np.clip(1.0 - (emp - self.teff) / TAPER, 0.0, 1.0)            # 1 above, → 0 over TAPER below
        return np.nan_to_num(d_emp) * weight

    @staticmethod
    def empirical_colour(rel, teff, feh):
        from .colour_temperature import colour_of_teff
        return colour_of_teff(rel, teff, feh)

    def tables(self, logg: float, feh: float) -> dict:
        """{band: BC_x − δ_x on (T, A₀)}, and A_K and BC_K(A₀ = 0); cached by (log g, [Fe/H]), the least recently used
        dropped past ``TABLE_CACHE`` (each ~9 MB, ~0.4 s to build). Stars taken in order of [Fe/H] reuse them
        (``tasks.thermometer``); a cache cleared whole when full rebuilt nearly every table: 1.4 s a star, the
        campaign's 2 h limit missed (2026-12-02)."""
        key = (round(float(logg), 2), round(float(feh), 2))
        if key in self._cache:
            self._cache[key] = self._cache.pop(key)                       # most recently used last
        else:
            while len(self._cache) >= TABLE_CACHE:
                self._cache.pop(next(iter(self._cache)))
            T, A = np.meshgrid(self.teff, self.a0, indexing="ij")
            ebv = A / RV
            out = {}
            for b in BANDS:
                bc0 = self.photometry.bc(b, self.teff, logg, feh, 0.0)
                ext = self.photometry.extinction(b, T, logg, feh, ebv, extrapolate=True)
                out[b] = bc0[:, None] - ext - self.delta(b, logg, feh)[:, None]
            out["A_Ks"] = self.photometry.extinction("Ks", T, logg, feh, ebv, extrapolate=True)
            out["BC_Ks0"] = self.photometry.bc("Ks", self.teff, logg, feh, 0.0)
            self._cache[key] = out
        return self._cache[key]


class OffGrid(ValueError):
    """No (T_eff, A₀) node of the grid at the star's log g and [Fe/H] has a model: MARCS has few models below log g 0
    (none at [Fe/H] = −1), which only the most luminous giants reach, above T1's box (2026-12-02)."""


@dataclass
class Fit:
    """One star's result (module docstring): posterior means and covariance of (ℓ, τ), T_eff and A₀ summaries, the
    best χ², the bands used and flags."""

    ell: float
    tau: float
    cov: np.ndarray
    teff: float
    teff_sd: float
    a0: float
    a0_sd: float
    chi2: float
    n_bands: int
    logg: float
    flags: tuple = ()


def floors(teff) -> dict:
    """Each band's floor f_x at each T (module docstring): ``FLOORS_COOL`` below ``FLOOR_RAMP[0]``, ``FLOORS`` above
    ``FLOOR_RAMP[1]``, linear in T between (no jump: a jump makes every posterior jump there, study 117)."""
    x = np.clip((np.asarray(teff, float) - FLOOR_RAMP[0]) / (FLOOR_RAMP[1] - FLOOR_RAMP[0]), 0.0, 1.0)
    return {b: FLOORS_COOL[b] + x * (FLOORS[b] - FLOORS_COOL[b]) for b in BANDS}


def _posterior(model, tables, mags, errs, floors_by_t, var2, prior, normalise: bool = True):
    """log posterior on (T, A₀) and χ² (module docstring). ``normalise`` False drops −Σ_x log σ_x, as the code did
    before 2026-12-03 (study 117 reproduces the bug with it; never use it otherwise).

    σ_x depends on T only (the floors), so w_x, Σ_x w_x and Σ_x log σ_x are vectors over T; only r_x = m_x + t_x(T, A₀)
    is a grid, accumulated in place: about a third of the memory traffic of grids broadcast throughout, which bound the
    speed with 128 processes on one node (2026-12-03)."""
    use = [b for b in BANDS if np.isfinite(mags.get(b, np.nan)) and np.isfinite(errs.get(b, np.nan))]
    shape = tables[BANDS[0]].shape
    wsum = np.zeros(shape[0])
    log_sig = np.zeros(shape[0])
    wr = np.zeros(shape)
    wr2 = np.zeros(shape)
    for b in use:
        sig2 = errs[b] ** 2 + floors_by_t[b] ** 2 + var2[b]
        w = 1.0 / sig2
        wsum += w
        log_sig += 0.5 * np.log(sig2)
        r = tables[b] + mags[b]
        wrb = r * w[:, None]
        wr += wrb
        wrb *= r
        wr2 += wrb
    chi2 = wr2
    chi2 -= wr * wr / wsum[:, None]                    # Σ w r² − (Σ w r)² / Σ w
    vector = -0.5 * np.log(wsum)
    if normalise:                                      # −Σ_x log σ_x: the σ_x depend on T through the floors
        vector -= log_sig
    logp = chi2 * -0.5
    logp += vector[:, None]
    logp += prior.log_density(model.a0)[None, :]
    logp[~np.isfinite(logp)] = -np.inf
    return logp, chi2, use


def posterior_grid(model: PhotometricModel, mags: dict, errs: dict, logg: float,
                   prior: ExtinctionPrior = ExtinctionPrior(), feh: float = 0.0, rms_g: float = 0.0, *,
                   photometric_system: str) -> np.ndarray:
    """The normalised posterior on the (T_eff, A₀) grid at a given log g (module docstring), for figures and checks."""
    check_inputs(photometric_system)
    floors_by_t = floors(model.teff)
    var2 = {b: (VARIABILITY[b] * rms_g) ** 2 for b in BANDS}
    logp, _, _ = _posterior(model, model.tables(logg, feh), mags, errs, floors_by_t, var2, prior)
    p = np.exp(logp - logp.max())
    return p / p.sum()


def check_inputs(photometric_system: str, zero_point_applied: bool | None = True):
    """The thermometer's relations hold for Gaia DR3's passbands only (Mucciarelli et al.'s on EDR3 magnitudes, MARCS's
    EDR3 columns): any other system raises until its own are in (design/dr4_assumptions.md B6, B7). The parallax must
    be said to be zero-point corrected, never assumed (C2)."""
    if photometric_system not in SUPPORTED_SYSTEMS:
        raise ValueError(f"the thermometer's relations are for {SUPPORTED_SYSTEMS}, not {photometric_system!r}: "
                         f"DR4's passbands need their own (design/dr4_assumptions.md B6, B7)")
    if zero_point_applied is not True:
        raise ValueError("the parallax's zero point must be subtracted first, and said so (zero_point_applied=True; "
                         "design/dr4_assumptions.md C2)")


def fit_star(model: PhotometricModel, mags: dict, errs: dict, parallax: float, parallax_err: float,
             prior: ExtinctionPrior = ExtinctionPrior(), feh: float = 0.0, rms_g: float = 0.0, ell_guess: float = 3.0,
             iterations: int = 2, *, photometric_system: str, zero_point_applied: bool,
             teff_obs: float | None = None, teff_obs_sd: float | None = None) -> Fit:
    """T_eff, A₀ and (ℓ, τ) with their covariance for one star (module docstring). ``mags``/``errs``: {band: value}
    over ``BANDS`` (missing bands left out or NaN); ``parallax`` in mas, its zero point subtracted and said so
    (``zero_point_applied``); ``photometric_system`` the magnitudes' (``check_inputs``). ``teff_obs``, ``teff_obs_sd``:
    the spectra's T_eff and its error [K] (module docstring, "With the spectra's T_eff"): T_eff then comes from them
    alone, the photometry giving A₀ (and so L) at each T_eff."""
    if teff_obs is not None:
        if not (np.isfinite(teff_obs) and teff_obs_sd is not None and np.isfinite(teff_obs_sd) and teff_obs_sd > 0):
            raise ValueError("teff_obs needs a finite value and a positive error")
        if not model.teff[0] <= teff_obs <= model.teff[-1]:
            raise OffGrid(f"the spectra's T_eff {teff_obs:.0f} K is off the grid {model.teff[0]:.0f}–{model.teff[-1]:.0f} K")
    check_inputs(photometric_system, zero_point_applied)
    floors_by_t = floors(model.teff)
    var2 = {b: (VARIABILITY[b] * rms_g) ** 2 for b in BANDS}
    ell = ell_guess
    teff_guess = 4200.0
    T, A, tau_grid = model.meshes()
    logg_done = None
    for _ in range(iterations + 1):
        logg = float(np.clip(LOGG_SUN + np.log10(MASS) + 4 * np.log10(teff_guess / TEFF_SUN) - ell, -0.5, 3.0))
        logg = round(logg * 4) / 4                                            # reuse cached tables
        if logg == logg_done:          # the same tables as the last iteration: the same posterior, so every later one
            break
        logg_done = logg
        tables = model.tables(logg, feh)
        logp, chi2, use = _posterior(model, tables, mags, errs, floors_by_t, var2, prior)
        if not np.isfinite(logp.max()):
            raise OffGrid(f"no model at log g {logg:+.2f}, [Fe/H] {feh:+.2f} (MARCS's grid)")
        if teff_obs is not None:                       # T_eff from the spectra; the photometry's A₀ at each T_eff
            logp = spectral_teff(logp, model.teff, teff_obs, max(float(teff_obs_sd), TEFF_STEP_MIN))
            if not np.isfinite(logp.max()):
                raise OffGrid(f"no model near the spectra's T_eff {teff_obs:.0f} K at log g {logg:+.2f}")
        p = np.exp(logp - logp.max())
        p /= p.sum()
        mu = 5 * np.log10(100.0 / parallax)
        mbol = mags["Ks"] - tables["A_Ks"] - mu + tables["BC_Ks0"][:, None]
        ell_grid = np.where(p > 0, -0.4 * (mbol - MBOL_SUN), 0.0)        # MARCS's holes carry no weight
        ell = float(np.sum(p * ell_grid))
        teff_guess = float(np.sum(p * T))
    tau = float(np.sum(p * tau_grid))
    d_ell, d_tau = ell_grid - ell, tau_grid - tau
    cov = np.array([[np.sum(p * d_ell**2), np.sum(p * d_ell * d_tau)],
                    [np.sum(p * d_ell * d_tau), np.sum(p * d_tau**2)]])
    cov[0, 0] += (2 / np.log(10) * parallax_err / parallax) ** 2 + (0.4 * errs.get("Ks", 0.0)) ** 2
    a0_mean = float(np.sum(p * A))
    flags = []
    pt = p.sum(axis=1)
    if pt[:3].sum() > 0.01 or pt[-3:].sum() > 0.01:
        flags.append("teff_at_grid_edge")
    if np.sum(p[:, model.a0 > 3.1 * 0.72]) > 0.05:
        flags.append("extinction_extrapolated")
    if "Ks" not in use:
        flags.append("no_Ks")
    if teff_obs is not None:
        flags.append("teff_from_spectra")
    i = np.unravel_index(np.argmax(logp), logp.shape)
    return Fit(ell, tau, cov, float(np.sum(p * T)), float(np.sqrt(np.sum(p * (T - np.sum(p * T)) ** 2))), a0_mean,
               float(np.sqrt(np.sum(p * (A - a0_mean) ** 2))), float(chi2[i]), len(use), logg, tuple(flags))


TEFF_STEP_MIN = 10.0            # K: the T_eff grid's step, the narrowest error the grid resolves


def spectral_teff(logp, teff, teff_obs: float, teff_sd: float) -> np.ndarray:
    """log p(T, A₀) = log N(T; T_obs, σ_T²) + log p(A₀ | T, photometry) (module docstring, "With the spectra's T_eff"):
    each T row of the photometric posterior normalized over A₀ (rows with no model stay −∞), weighted by the spectra's
    Gaussian. The photometry's own pull on T is cut: the spectra's fit already used Gaia's colours."""
    finite = np.isfinite(logp)
    top = np.max(np.where(finite, logp, -np.inf), axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        row = top + np.log(np.sum(np.where(finite, np.exp(logp - top), 0.0), axis=1, keepdims=True))
    gauss = -0.5 * ((np.asarray(teff, float) - teff_obs) / teff_sd) ** 2
    with np.errstate(invalid="ignore"):
        out = np.where(np.isfinite(row), logp - row, -np.inf) + gauss[:, None]
    out[~np.isfinite(out)] = -np.inf
    return out


@dataclass
class MetallicityFit:
    """One star's (ℓ, τ, φ) and their 3 × 3 covariance (``fit_star_metallicity``), with the fit at the central node and
    the Jacobian ∂(ℓ, τ)/∂φ."""

    mean: np.ndarray
    cov: np.ndarray
    jacobian: np.ndarray
    fit: Fit


def fit_star_metallicity(model: PhotometricModel, mags: dict, errs: dict, parallax: float, parallax_err: float,
                         feh: float, feh_err: float, prior: ExtinctionPrior = ExtinctionPrior(), rms_g: float = 0.0,
                         *, photometric_system: str, zero_point_applied: bool, **kwargs) -> MetallicityFit:
    """(ℓ, τ, [Fe/H]) and their covariance with the measured metallicity propagated (module docstring). ``feh``,
    ``feh_err``: the measurement and its error [dex], both finite (a star without one takes the population's
    distribution's mean and width, A47)."""
    if not (np.isfinite(feh) and np.isfinite(feh_err) and feh_err > 0):
        raise ValueError("fit_star_metallicity needs a finite [Fe/H] and a positive error (A47: the population's "
                         "distribution where no catalogue has one)")
    common = dict(prior=prior, rms_g=rms_g, photometric_system=photometric_system,
                  zero_point_applied=zero_point_applied, **kwargs)
    node = round(feh / FEH_STEP) * FEH_STEP
    fits = [fit_star(model, mags, errs, parallax, parallax_err, feh=node + k * FEH_STEP_JACOBIAN, **common)
            for k in (-1, 0, 1)]
    jac = np.array([fits[2].ell - fits[0].ell, fits[2].tau - fits[0].tau]) / (2 * FEH_STEP_JACOBIAN)
    centre = fits[1]
    mean = np.array([centre.ell + jac[0] * (feh - node), centre.tau + jac[1] * (feh - node), feh])
    cov = np.zeros((3, 3))
    cov[:2, :2] = centre.cov + np.outer(jac, jac) * feh_err**2
    cov[:2, 2] = cov[2, :2] = jac * feh_err**2
    cov[2, 2] = feh_err**2
    return MetallicityFit(mean, cov, jac, centre)


def synthetic_star(model: PhotometricModel, teff: float, a0: float, ell: float, parallax: float, feh: float = 0.0,
                   errs: dict | None = None, rng=None) -> dict:
    """Magnitudes of a star from the same model (for injection–recovery): the grid point nearest (T_eff, A₀), its
    luminosity ℓ and distance; Gaussian errors ``errs`` drawn if ``rng`` is given."""
    logg = float(np.clip(LOGG_SUN + np.log10(MASS) + 4 * np.log10(teff / TEFF_SUN) - ell, -0.5, 3.0))
    logg = round(logg * 4) / 4
    tables = model.tables(logg, feh)
    i, j = int(np.argmin(np.abs(model.teff - teff))), int(np.argmin(np.abs(model.a0 - a0)))
    mu = 5 * np.log10(100.0 / parallax)
    mbol = MBOL_SUN - 2.5 * ell
    mags = {b: mbol + mu - tables[b][i, j] for b in BANDS}
    if rng is not None and errs:
        mags = {b: v + errs[b] * rng.standard_normal() for b, v in mags.items()}
    return mags
