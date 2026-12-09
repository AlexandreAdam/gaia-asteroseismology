"""Quiet stars observed by a planted instrument: the input of the instrument's fit, simulated with a known truth (T1.16's
rehearsal, study 63; lab notebook A46).

**The stars.** n dwarfs and subgiants with no variability of their own, at positions of an epoch library (their DR4
transits, each lost with the library's probability), G uniform over ``g_range``, BP − RP uniform over ``colour_range``.
Each gets a source_id built as Gaia's is, its level-12 HEALPix nested index (ICRS) times 2³⁵ plus a random part, so
that its sky pixel at any level comes from the source_id exactly as on DR4. Their G epochs, in relative flux,

    y_ki = 1 + d(t_ki) + e_ki,   e_ki ~ N(0, σ_k² + j_k² + x_k²),   a fraction ε replaced by σ_k · o · t₂,

with σ_k the reported error (``photometric_noise.per_transit_error`` at G, as relative flux), d the drift (a
``SharedDrift``'s G curve), and outliers of scale o = 10 σ_k drawn from a Student-t of 2 degrees of freedom (not the
fit's component, the likelihood's Cauchy of width max(10 σ, 0.1): an honest mismatch), and x_k a star's own variability: zero for a truly quiet star,
and for a share of them (the **contamination**: active, spotted or pulsating stars and unresolved binaries the
selection does not see) a white excess, log-uniform over ``excess_range``, more often among red stars and in the
Galactic plane,

    P(variable) = f_v (1 + β_red (c − 1)) (1 + β_plane e^{−(b/15°)²}),   clipped to [0, 1],

b the Galactic latitude.

**The planted jitter** (``PlantedInstrument``):

    j(û, G, c) = j_ref · 10^{γ (G − 10.5)} · (1 + κ (c − 1)) · (1 + ρ max(0, c − c_red)) · e^{η(û, G)},
    η(û, G) = a · b(û) · ((1 − w(G)) β₁ + w(G) β₂),   w(G) = clip((G − 7.5)/6, 0, 1),

a level and slope in G, a gentle slope in colour, an optional excess ρ for colours redder than c_red (the giants'
colours, which the quiet stars may not reach), and a smooth sky pattern (the eight-term basis b of
``systematics.SkyJitter``) whose shape may change from bright (β₁) to faint (β₂) stars: β₂ = β₁ is the fit's own model,
one factor per pixel shared across G; β₂ ≠ β₁ is what T1.16 (i) checks for on DR4.

**DR4's instrument** (``DR4Instrument``, the method ladder's survey v2): a fitted instrument's tables planted as the
truth, j(û, G, c) = j₀(G bin, c bin) e^{η(pixel)} (a missing bin takes its G row's median), d(t) the daily drift
(constant within each bin, 0 outside), the giants' floor j_g by (G, c) bin (the giants' jitter max(j, j_g)); each quiet
star's reported error σ_k = σ_G(G) f_k, ln f_k ~ N(ln 0.24, 0.24²) (DR4's giants' reported errors, 0.44–0.63 ppt), its
P(variable) DR4's fitted share in its (G, c) bin, ε 0.3 %.

**Scenarios** (``SCENARIOS``): ``nominal`` (the fit's model), ``sky_by_g`` (the sky pattern changes with G), ``red_excess``
(a jitter growing past BP − RP 1.6, where the quiet stars stop), ``contaminated`` (a tenth of the quiet stars with an
excess of their own, more among red stars and in the plane).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``j_ref``           j_ref       the jitter at G = 10.5, BP − RP = 1 [relative flux]
``g_slope``         γ           dex of jitter per magnitude
``colour_slope``    κ           relative change of jitter per magnitude of BP − RP
``red_excess``      ρ           extra jitter per magnitude of BP − RP past ``red_start``
``sky_amplitude``   a           the sky pattern's amplitude in log jitter
``sky_change``      —           how different the faint stars' sky pattern is (0: shared)
``eta``             η           log sky factor of the jitter
``outlier_rate``    ε           share of outlier epochs
``variable_fraction``  f_v      the share of quiet stars with an excess of their own (before the boosts)
``excess_range``    —           the range of that excess x_k [relative flux], log-uniform
``red_boost``, ``plane_boost``  β  how much more often red stars and stars in the plane are variable
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A46, "How we will fit it on DR4 (T1.16)"; the instrument rehearsal
(study 63).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data_gaps import T_DR4_END, T_EPSL_START
from .photometric_noise import per_transit_error
from .star_data import relative_error
from .systematics import SharedDrift, _sky_basis, calibration_step_epochs

OBLIQUITY = np.deg2rad(23.4392911)
GALACTIC_POLE = np.array([-0.0548755604, -0.8734370902, 0.4838350155])      # ICRS unit vector of the North Galactic Pole
NSIDE_12 = 4096
SOURCE_ID_PER_LEVEL12 = 2**35


def ecliptic_to_icrs_unit(lon_deg, lat_deg) -> np.ndarray:
    """ICRS unit vectors (n, 3) of ecliptic positions [deg] (vectorised; ``coordinates.ecliptic_to_radec``'s rotation)."""
    lam, beta = np.deg2rad(np.asarray(lon_deg, float)), np.deg2rad(np.asarray(lat_deg, float))
    xe, ye, ze = np.cos(beta) * np.cos(lam), np.cos(beta) * np.sin(lam), np.sin(beta)
    c, s = np.cos(OBLIQUITY), np.sin(OBLIQUITY)
    return np.stack([xe, c * ye - s * ze, s * ye + c * ze], axis=-1)


def level12_pixel(u) -> np.ndarray:
    """The HEALPix nested index at level 12 (N_side 4096) of ICRS unit vectors (astropy-healpix, or healpy)."""
    u = np.atleast_2d(np.asarray(u, float))
    lon = np.rad2deg(np.arctan2(u[:, 1], u[:, 0])) % 360.0
    lat = np.rad2deg(np.arcsin(np.clip(u[:, 2], -1, 1)))
    try:
        import astropy.units as un
        from astropy_healpix import HEALPix
        return np.asarray(HEALPix(nside=NSIDE_12, order="nested").lonlat_to_healpix(lon * un.deg, lat * un.deg),
                          np.int64)
    except ImportError:
        import healpy
        return np.asarray(healpy.ang2pix(NSIDE_12, lon, lat, nest=True, lonlat=True), np.int64)


@dataclass(frozen=True)
class PlantedInstrument:
    """The planted jitter, drift and outliers (module docstring)."""

    j_ref: float = 1.2e-3
    g_slope: float = -0.05
    colour_slope: float = 0.15
    red_excess: float = 0.0
    red_start: float = 1.6
    sky_amplitude: float = 0.3
    sky_change: float = 0.0
    outlier_rate: float = 0.01
    outlier_scale: float = 10.0
    drift_rms: float = 5e-4
    drift_timescale: float = 200.0
    drift_step_rms: float = 5e-4
    variable_fraction: float = 0.0
    excess_range: tuple = (2e-4, 3e-3)
    red_boost: float = 1.0
    plane_boost: float = 1.0
    seed: int = 0
    beta1: np.ndarray = field(init=False, repr=False)
    beta2: np.ndarray = field(init=False, repr=False)
    drift: SharedDrift = field(init=False, repr=False)

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        b1 = rng.standard_normal(8)
        b1 /= np.linalg.norm(b1)
        other = rng.standard_normal(8)
        other /= np.linalg.norm(other)
        b2 = (1 - self.sky_change) * b1 + self.sky_change * other
        object.__setattr__(self, "beta1", b1)
        object.__setattr__(self, "beta2", b2 / np.linalg.norm(b2))
        drift = SharedDrift.draw(rng, rms=self.drift_rms, timescale=self.drift_timescale,
                                 step_rms=self.drift_step_rms, step_epochs=calibration_step_epochs())
        object.__setattr__(self, "drift", drift)

    def eta(self, u, G) -> np.ndarray:
        w = np.clip((np.asarray(G, float) - 7.5) / 6.0, 0.0, 1.0)
        b = _sky_basis(np.atleast_2d(u))
        return self.sky_amplitude * ((1 - w) * (b @ self.beta1) + w * (b @ self.beta2))

    def jitter(self, u, G, colour) -> np.ndarray:
        """j(û, G, c) (module docstring)."""
        G, c = np.asarray(G, float), np.asarray(colour, float)
        level = self.j_ref * 10 ** (self.g_slope * (G - 10.5)) * (1 + self.colour_slope * (c - 1.0))
        return level * (1 + self.red_excess * np.maximum(0.0, c - self.red_start)) * np.exp(self.eta(u, G))

    def variable_probability(self, u, colour) -> np.ndarray:
        """P(variable) of a quiet star at û with colour c (module docstring)."""
        b = np.rad2deg(np.arcsin(np.clip(np.atleast_2d(u) @ GALACTIC_POLE, -1, 1)))
        p = (self.variable_fraction * (1 + self.red_boost * (np.asarray(colour, float) - 1.0))
             * (1 + self.plane_boost * np.exp(-((b / 15.0) ** 2))))
        return np.clip(p, 0.0, 1.0)

    def drift_at(self, t) -> np.ndarray:
        """d(t) in G."""
        return np.interp(np.asarray(t, float), self.drift.t_grid, self.drift.values[0])


def _bin(edges, x) -> np.ndarray:
    """Each x's bin among ``edges`` (n + 1 edges, n bins), clipped to the first and last."""
    e = np.asarray(edges, float)
    return np.clip(np.searchsorted(e, np.asarray(x, float), side="right") - 1, 0, len(e) - 2)


@dataclass(frozen=True)
class DR4Instrument:
    """The instrument as DR4's quiet stars measured it (module docstring, "DR4's instrument"): a fitted instrument's
    tables (``star_inference.instrument_fit.InstrumentFit``'s file, read as plain arrays) planted as truth, with DR4's
    reported errors (a log-normal factor on σ_G(G)) and a share of variable quiet stars."""

    g_edges: np.ndarray
    colour_edges: np.ndarray
    j0: np.ndarray                       # (nG, nC) [relative flux]; NaN: the row's other bins
    eta: np.ndarray                      # (12 · 4^level,) log sky factor, HEALPix nested
    drift_edges: np.ndarray              # (nD + 1,) [d]
    drift: np.ndarray                    # (nD,) [relative flux]
    variable: np.ndarray                 # (nG, nC) share of quiet stars with an excess of their own
    giant_g_edges: np.ndarray | None = None
    giant_colour_edges: np.ndarray | None = None
    giant_j0: np.ndarray | None = None   # (nG', nC') the giants' floor [relative flux]; 0 or NaN: none
    error_factor: tuple = (0.24, 0.24)   # (median, σ_ln) of the reported errors over σ_G(G)
    outlier_rate: float = 0.003
    outlier_scale: float = 10.0
    excess_range: tuple = (2e-4, 3e-3)
    drift_rms: float = field(init=False)
    j_ref: float = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "drift_rms", float(np.std(self.drift)))
        object.__setattr__(self, "j_ref", float(np.nanmedian(self.j0)))

    @classmethod
    def from_npz(cls, path, **kw) -> DR4Instrument:
        """From an ``instrument-fit`` file (its j₀, η, daily drift, variable share and giants' floor)."""
        with np.load(path) as f:
            a = {k: np.asarray(f[k], float) for k in ("g_edges", "colour_edges", "j0", "eta", "drift_edges", "drift",
                                                      "variable")}
            if "giant_j0" in f.files:
                a.update({k: np.asarray(f[k], float) for k in ("giant_g_edges", "giant_colour_edges", "giant_j0")})
        return cls(**a, **kw)

    def pixel(self, u) -> np.ndarray:
        level = int(round(np.log(len(self.eta) / 12) / np.log(4)))
        return level12_pixel(u) // 4 ** (12 - level)

    def base(self, G, colour) -> np.ndarray:
        """j₀ of each star's (G, colour) bin; a missing bin takes its G row's median."""
        j0 = np.where(np.isfinite(self.j0), self.j0, np.nanmedian(self.j0, axis=1, keepdims=True))
        return j0[_bin(self.g_edges, G), _bin(self.colour_edges, colour)]

    def jitter(self, u, G, colour) -> np.ndarray:
        """j₀(G, colour) e^{η(pixel)}."""
        return self.base(G, colour) * np.exp(self.eta[self.pixel(u)])

    def giant_floor(self, G, colour) -> np.ndarray:
        """The giants' floor j_g of each star's bin (0 where none)."""
        if self.giant_j0 is None:
            return np.zeros(np.shape(G))
        j = np.nan_to_num(self.giant_j0)
        return j[_bin(self.giant_g_edges, G), _bin(self.giant_colour_edges, colour)]

    def variable_probability(self, u, colour, G=None) -> np.ndarray:
        """DR4's variable share in each star's (G, colour) bin (G 10.5 if not given)."""
        G = np.full(np.shape(colour), 10.5) if G is None else G
        return np.nan_to_num(self.variable, nan=float(np.nanmedian(self.variable)))[
            _bin(self.g_edges, G), _bin(self.colour_edges, colour)]

    def error_factors(self, n: int, rng) -> np.ndarray:
        """n reported-error factors (log-normal, the same draw as ``ChallengeConfig.error_factor_lognormal``'s core)."""
        m, s = self.error_factor
        return m * np.exp(s * rng.standard_normal(n))

    def drift_at(self, t) -> np.ndarray:
        """d(t): the daily drift, constant within each bin, 0 outside."""
        t = np.asarray(t, float)
        k = np.searchsorted(self.drift_edges, t, side="right") - 1
        ok = (k >= 0) & (k < len(self.drift))
        return np.where(ok, self.drift[np.clip(k, 0, len(self.drift) - 1)], 0.0)


SCENARIOS = {"nominal": PlantedInstrument(),
             "sky_by_g": PlantedInstrument(sky_change=0.8),
             "red_excess": PlantedInstrument(red_excess=0.5),
             "contaminated": PlantedInstrument(variable_fraction=0.1)}


def draw_quiet_stars(n: int, library, instrument: PlantedInstrument, rng, *, split: str | None = None,
                     g_range=(7.5, 13.5), colour_range=(0.5, 1.6)) -> tuple[dict, dict]:
    """n quiet stars' G epochs (module docstring): the ``instrument-fit`` task's arrays (source_id, G, bp_rp, y, sigma,
    mask, t) and the truth (each star's jitter, unit vector). ``split``: the library's positions of one split, or (None)
    all of them: the quiet stars cover the whole sky, as DR4's do."""
    where = library.sample(n, split, rng) if split else rng.integers(0, len(library), n)
    u = ecliptic_to_icrs_unit(library.lon[where], library.lat[where])
    sid = level12_pixel(u) * SOURCE_ID_PER_LEVEL12 + rng.integers(1, SOURCE_ID_PER_LEVEL12, n)
    G = rng.uniform(*g_range, n)
    colour = rng.uniform(*colour_range, n)
    count = library.count[where]
    n_max = int(count.max())
    k = np.arange(n_max)
    real = k[None, :] < count[:, None]
    idx = np.where(real, library.start[where][:, None] + k[None, :], 0)
    t = np.where(real, library.t[idx], 0.0)
    mask = real & (rng.random(real.shape) >= library.transit_loss)
    sigma = np.broadcast_to(relative_error(per_transit_error(G))[:, None], t.shape).copy()
    if isinstance(instrument, DR4Instrument):              # DR4's reported errors and variable share by (G, colour)
        sigma = sigma * instrument.error_factors(n, rng)[:, None]
        p_variable = instrument.variable_probability(u, colour, G)
    else:
        p_variable = instrument.variable_probability(u, colour)
    j = instrument.jitter(u, G, colour)
    variable = rng.random(n) < p_variable
    lo, hi = instrument.excess_range
    x = np.where(variable, np.exp(rng.uniform(np.log(lo), np.log(hi), n)), 0.0)
    e = rng.standard_normal(t.shape) * np.sqrt(sigma**2 + j[:, None] ** 2 + x[:, None] ** 2)
    bad = rng.random(t.shape) < instrument.outlier_rate
    e = np.where(bad, instrument.outlier_scale * sigma * rng.standard_t(2.0, t.shape), e)
    y = np.where(mask, 1.0 + instrument.drift_at(t) + e, 0.0)
    keep = mask.sum(axis=1) >= 30
    out = {"source_id": sid[keep], "G": G[keep], "bp_rp": colour[keep], "y": y[keep], "sigma": sigma[keep],
           "mask": mask[keep], "t": np.where(mask, t, 0.0)[keep]}
    return out, {"jitter": j[keep], "u": u[keep], "excess": x[keep], "time_range": (T_EPSL_START, T_DR4_END)}
