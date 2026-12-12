"""The joint draw of the generative model, and self-challenge files (design M4, D1, D5).

One draw of the whole graph p(ψ, θ, D):

1. **population half** (``population_inference.population_model``): physics, Gaia L and Teff,
   class z and amplitude of every star, and its signal;
2. **instrument, population level** (drawn once): the shared calibration drift d_b(t) (S3) and the
   bad epochs shared by all stars;
3. **star half** (``simulation.star_data``), per star: Gaia DR4 epochs with scan angles at a
   uniform position on the sky, FoV offsets (S1), a scan-angle signal for blends (S2), the error
   model (S4, Gaussian or Student-t), row outliers;
4. **files**: relative flux y becomes Gaia flux F = F_ref,b (1 + y), with F_ref,b from the star's
   mean magnitude in band b; the rows are optionally spoiled with a few unusable rows (for the
   clean-up), shuffled, and written as an exchange file; the truth file gets every star's
   parameters, the outlier rows (in the shuffled order) and the population-level systematics.

Every component has a switch in :class:`ChallengeConfig` (an rms or rate of 0, or False, turns it
off), so the same code makes a clean set that matches the inference and the richer sets of the
misspecification study (M4.6). The files go through validation, clean-up and reading exactly like
the colleague's.

Symbols
-------
=====================  ==========  ===============================================================
code                   math        meaning
=====================  ==========  ===============================================================
``population``         p(θ | ψ)    the population half
``G``                  G           mean G magnitude of a star, uniform in ``g_range`` (the population's own if it has one)
``band_offset``        —           mean BP − G and RP − G [mag]
``F_ref``              F_ref,b     reference flux per band [e⁻ s⁻¹]
``blend_fraction``     —           fraction of stars with a scan-angle signal (S2)
``blend_separation``   ρ           range of the companion's separation [arcsec]
``blend_flux_ratio``   q           range of the companion's flux ratio
``fov_offset_rms``     —           rms of S1 offsets [relative flux]
``drift_rms``          —           rms of the shared drift S3 [relative flux]
``outlier_rate``       ε           row-outlier probability
``n_bad_epochs``       —           bad epochs shared by all stars
``n_unusable``         —           NaN, zero-error and flagged rows added for the clean-up
``sky_jitter``         j(û)        jitter as a function of the sky position (or a constant)
``mode_prior``         —           one-mode stars: "broad" (``ModePopulation``, also the inference's
                                   default prior) or "jeffreys" (each star's own Jeffreys prior on
                                   (ν, Γ), the inference's alternative, for sensitivity runs)
``drift_residual``     σ_res       if set, the drift as calibration leaves it: the shared drift replaced by
                                   a residual of rms σ_res (steps scaled alike), what remains after the
                                   instrument's drift is subtracted (lab notebook A27)
``drop_bad_epoch_rows``  —         remove the rows inside the shared bad epochs (known, so cut)
``colour``             —           "fixed" (every star G_BP − G_RP from ``band_offset``) or "teff" (each star's colour
                                   from its T_eff, ``stars.colours``, its bands' mean magnitudes following it)
``band_ratio_scatter``   s_r       if set, each star's band ratios drawn about the law in T_eff with this
                                   log-normal scatter (``stars.band_ratios``), not the class constant
``epoch_library``      —           if set, positions and DR4 epochs come from this library
                                   (``simulation.epoch_library``), from its split ``library_split``,
                                   instead of uniform positions and the scanning law
``jitter_range``       j           if set, each star's true jitter drawn log-uniform on this range (replaces
                                   ``error_jitter``; the v2 stream, PLAN T1.19 (b))
``jitter_fit_scatter`` —           the log-normal scatter of the fitted jitter about the true one: what the
                                   instrument fit would give (``jitter_fit`` in the truth; the tokens fold it)
``error_row_scatter``  s_σ         log-normal scatter of each row's error about the star's (A46)
``error_factor_range`` —           if set, each star's σ_G(G) scaled by a factor log-uniform on this range (DR4's
                                   error curve unknown: register row F3)
``outlier_rate_range`` —           if set, each star's ε drawn log-uniform on this range (replaces ``outlier_rate``)
``jitter_lognormal``   (m, s_ln)   if set, each star's true jitter log-normal, median m, log-scatter s_ln, truncated to
                                   ``noise_bounds`` (replaces ``jitter_range``; the v4 stream, PLAN T1.30 (e))
``error_factor_lognormal`` (m, s_ln)  if set, each star's σ_G(G) scaled by a log-normal factor, the scaled error
                                   truncated to ``noise_bounds`` (replaces ``error_factor_range``; v4)
``noise_bounds``       —           the truncation of the two log-normal draws [relative flux]
``bad_epoch_windows``  —           if set, the bad epochs at these (start, end) windows [d] instead of ``n_bad_epochs``
                                   random ones: every day inside a window is a cluster hitting a share
                                   ``bad_epoch_hit`` of the rows by ``bad_epoch_shift`` (DR4's common dimming)
``blend_prior``        p(q, ρ)     if set, each star's blend drawn from its physical prior (``simulation.blend_prior``:
                                   bound companions by the giant's L, chance alignments by G and latitude), replacing
                                   ``blend_fraction``, ``blend_separation`` and ``blend_flux_ratio``
``scan_floor``         τ           if set, every star's instrumental scan-angle harmonics, τ from its scale mixture
                                   (``simulation.blend_prior.ScanFloor``; the v3 stream)
``noise_table``        θ(G)        if set, the one noise model planted (a ``star_inference.noise_table.NoiseTable``;
                                   G only): each star's noise drawn from its G bin's θ at its rows' errors and fields
                                   (``instrument_kernel.draw_noise``, λ from its prior), in place of the error model,
                                   the jitter, the field offsets and the drift (all inside θ); the v5 stream
``signal_prior``       —           if set, every star's signal is drawn from it instead of the
                                   population's classes (e.g. ``simulation.template_prior.TemplatePrior``,
                                   the training sets of M10); the star's context, epochs, noise and
                                   systematics are drawn as before
=====================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B0, "When the data are richer than the model"; Chapter B2, "What the simulator draws".
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..conventions import per_day_to_microhertz
from ..observations import file_schema
from ..observations.hdf5_files import sha256, write_tables, write_truth
from ..observations.photometric_systems import GAIA_DR3
from ..observations.source import Source
from ..observations.unit_conversions import Unit, to_flux
from ..population_inference.evidence_priors import class_priors
from ..population_inference.population_model import PopulationModel, default_population
from ..simulation.data_gaps import T_DR4_END, T_EPSL_START
from ..simulation.gaia_dr4 import GaiaDR4Sampler
from ..simulation.outliers import EpochClusters, RowOutliers
from ..simulation.photometric_noise import per_transit_error
from ..simulation.star_data import DEFAULT_BAND_ERROR, draw_star_data, relative_error
from ..simulation.systematics import (
    ErrorModel,
    FieldOfViewOffset,
    ScanAngleSignal,
    SharedDrift,
    calibration_step_epochs,
)
from ..simulation.waveforms import ModeSignal
from ..star_inference.class_evidence import jeffreys_log_mass
from ..star_inference.class_priors import one_mode_cells
from ..star_inference.object_nuisance import standard_nuisance
from ..star_inference.star_likelihood import StarData
from ..stars.band_ratios import draw_ratio
from ..stars.colours import band_offsets, draw_colour

PRODUCER = "gaia_asteroseismology self-challenge"


@dataclass(frozen=True)
class ChallengeConfig:
    """Switches and sizes of every component of the joint draw (module docstring)."""

    n_stars: int = 200
    population: PopulationModel = field(default_factory=default_population)
    g_range: tuple = (8.0, 13.0)
    band_offset: tuple = (0.0, 0.6, -0.7)
    bands: tuple = (0, 1, 2)
    fov_offset_rms: float = 5e-4
    blend_fraction: float = 0.05
    blend_separation: tuple = (0.1, 0.5)
    blend_flux_ratio: tuple = (0.05, 0.5)
    blend_harmonics: int = 3
    drift_rms: float = 5e-4
    drift_timescale: float = 200.0
    drift_step_rms: float = 5e-4
    error_scale: float = 1.0
    error_jitter: float = 0.0
    noise_dof: float = np.inf
    sky_jitter: object = None             # a simulation.systematics.SkyJitter, or None
    outlier_rate: float = 0.005
    n_bad_epochs: int = 3
    n_unusable: int = 6
    shuffle: bool = True
    mode_prior: str = "broad"             # or "jeffreys" (the inference's alternative prior)
    signal_prior: object = None           # an object with draw(rng) -> Signal, replacing the class draw
    epoch_library: object = None          # a simulation.epoch_library.EpochLibrary: positions and epochs from it
    library_split: str = "train"          # which of its splits the positions come from
    drift_residual: float | None = None   # the drift after calibration: a residual of this rms (A27)
    drop_bad_epoch_rows: bool = False     # cut the rows inside the shared bad epochs
    band_ratio_scatter: float | None = None   # each star's band ratios about the law in T_eff (A27)
    colour: str = "fixed"                 # "fixed" (band_offset) or "teff" (stars.colours; A30)
    jitter_range: tuple | None = None     # each star's true jitter, log-uniform (v2; replaces error_jitter)
    jitter_fit_scatter: float = 0.0       # log-normal scatter of the fitted jitter about the true one
    error_row_scatter: float = 0.0        # log-normal scatter of each row's error (A46)
    error_factor_range: tuple | None = None   # each star's σ_G(G) scaled, log-uniform
    outlier_rate_range: tuple | None = None   # each star's ε, log-uniform (v2; replaces outlier_rate)
    blend_prior: object = None            # a simulation.blend_prior.BlendPrior: each star's own blend (v2)
    scan_floor: object = None             # a simulation.blend_prior.ScanFloor: the instrument's ψ harmonics (v3)
    jitter_lognormal: tuple | None = None     # (median, σ_ln): each star's true jitter (v4; replaces jitter_range)
    error_factor_lognormal: tuple | None = None   # (median, σ_ln): each star's σ_G(G) factor (v4)
    noise_bounds: tuple = (1e-4, 3e-2)    # the log-normal draws truncated to 0.1–30 ppt
    bad_epoch_windows: tuple | None = None    # ((start, end), ...) [d]: the bad epochs at DR4's windows
    bad_epoch_hit: float = 0.05           # the share of rows inside a window that are hit
    bad_epoch_shift: float = -0.01        # their shift [relative flux]: a dimming of 10 ppt
    noise_table: object = None            # a star_inference.noise_table.NoiseTable: the one noise model planted

    def __post_init__(self):
        if self.mode_prior not in ("broad", "jeffreys"):
            raise ValueError("mode_prior must be 'broad' or 'jeffreys'")
        if self.noise_table is not None and tuple(self.bands) != (0,):
            raise ValueError("the one noise model is G's: noise_table needs bands=(0,)")

    @classmethod
    def matching_inference(cls, **kw) -> ChallengeConfig:
        """Only what today's inference models: Gaussian noise, FoV offsets, no blends, drift,
        outliers or unusable rows."""
        base = dict(blend_fraction=0.0, drift_rms=0.0, drift_step_rms=0.0, outlier_rate=0.0,
                    n_bad_epochs=0, n_unusable=0)
        return cls(**{**base, **kw})

    @classmethod
    def calibrated(cls, **kw) -> ChallengeConfig:
        """The amortized side's preset (lab notebook A27): the default systematics, with the instrument applied to the
        input as on real data: the drift subtracted, a residual of 10⁻⁴ left (a fifth of the drift's rms); the rows of
        the known bad epochs removed; each star's band ratios about the law with a 15 % scatter. Blends, outliers and
        unusable rows stay."""
        base = dict(drift_residual=1e-4, drop_bad_epoch_rows=True, band_ratio_scatter=0.15, colour="teff")
        return cls(**{**base, **kw})

    @classmethod
    def calibrated_v2(cls, **kw) -> ChallengeConfig:
        """The v2 stream (PLAN T1.19 (b), audit F1, F3): ``calibrated`` with the inputs DR4 will give. Each star's
        jitter drawn log-uniform on 10⁻⁴–3 × 10⁻³ (study 63's range) and fitted to 20 % (the tokens fold the fitted
        one into σ, as the stage will); each row's error scattered by 25 % (A46) and each star's error curve scaled by
        0.5–2 (DR4's is unknown); ε drawn per star on 10⁻³–3 × 10⁻²; the bad epochs' rows kept (nothing finds them on
        DR4); each star's blend from its physical prior (``BlendPrior``, T1.19 (f)) instead of 5 % of stars with a
        5–50 % companion. ψ as ``calibrated``."""
        from ..simulation.blend_prior import BlendPrior
        base = dict(drift_residual=1e-4, drop_bad_epoch_rows=False, band_ratio_scatter=0.15, colour="teff",
                    jitter_range=(1e-4, 3e-3), jitter_fit_scatter=0.2, error_row_scatter=0.25,
                    error_factor_range=(0.5, 2.0), outlier_rate_range=(1e-3, 3e-2), blend_prior=BlendPrior())
        return cls(**{**base, **kw})

    @classmethod
    def calibrated_v3(cls, **kw) -> ChallengeConfig:
        """The v3 stream (PLAN T1.22, 2026-12-03; the model book's "The network's configuration"): ``calibrated_v2``
        with DR4's noise and DR4's scan-angle signal. Each star's error curve scaled by 0.15–1.2 instead of 0.5–2: the
        reported errors 0.28–2.2 ppt at G ≤ 13 (DR4's quiet stars: 0.43–0.64 ppt; the simulator's curve, from DR3, 1.84
        ppt), the jitter still 0.1–3 ppt (DR4's j₀ ~1 ppt, 1.5 in crowded sky), so the noise reaches DR4's brightest
        giants; and every star's instrumental ψ harmonics from the quiet stars' scale mixture (``ScanFloor``, study
        109), beside its physical blend."""
        from ..simulation.blend_prior import ScanFloor
        return cls.calibrated_v2(**{"error_factor_range": (0.15, 1.2), "scan_floor": ScanFloor(), **kw})

    @classmethod
    def calibrated_v4(cls, **kw) -> ChallengeConfig:
        """The v4 stream (PLAN T1.30 (e), 2026-12-07; Alexandre, 2026-12-06: the noise range widened for the bulge's
        redder, noisier giants, and drawn log-normal "not uniform over the noise range"): ``calibrated_v3`` with each
        star's jitter log-normal, median 0.8 ppt, σ_ln 0.9 (twice the giants' 0.47), and its error curve times a
        log-normal factor, median 0.30, σ_ln 0.35, both truncated to 0.1–30 ppt. The giants' white noise (short-lag
        pairs, 711 276 stars) is log-normal in its core (median 0.90 ppt) with heavier tails (99.9th percentile 6.8 ppt,
        11.6 for BP − RP > 3.2); these draws give 0.39–6.5 ppt from the 1st to the 99th percentile (99.9th: 12.9)."""
        return cls.calibrated_v3(**{"jitter_range": None, "error_factor_range": None,
                                    "jitter_lognormal": (8e-4, 0.9), "error_factor_lognormal": (0.30, 0.35), **kw})

    @classmethod
    def calibrated_v5(cls, **kw) -> ChallengeConfig:
        """The v5 stream (PLAN T1.35 (2) (f), 2026-12-11; "One noise model everywhere"): ``calibrated_v4``'s reported
        errors, outliers, blends and ψ floor, G only, with the one noise model planted (``noise_table``, required: the
        per-star fit's θ by G bin) in place of the jitter, the field offsets and the drift's residual."""
        if kw.get("noise_table") is None:
            raise ValueError("calibrated_v5 plants the one noise model: give noise_table")
        return cls.calibrated_v4(**{"bands": (0,), "jitter_lognormal": None, "drift_residual": None,
                                    "drift_rms": 0.0, "drift_step_rms": 0.0, "fov_offset_rms": 0.0, **kw})


def truncated_lognormal(rng, median: float, sigma_ln: float, lo: float, hi: float) -> float:
    """One draw of a log-normal (median, σ_ln) truncated to [lo, hi], by the inverse CDF: ln x = ln m + σ_ln Φ⁻¹(u),
    u uniform on [Φ(a), Φ(b)], a, b the bounds' standard scores. A single uniform per draw, so the stream's random
    sequence does not depend on how often a rejection would have fired."""
    from scipy.special import ndtr, ndtri
    a, b = (np.log(lo) - np.log(median)) / sigma_ln, (np.log(hi) - np.log(median)) / sigma_ln
    u = rng.uniform(ndtr(a), ndtr(b))
    return float(median * np.exp(sigma_ln * ndtri(u)))


@dataclass(frozen=True)
class Challenge:
    """In-memory result of the joint draw, before writing."""

    sources: dict          # /sources columns
    rows: dict             # /lightcurves columns, in file order
    truth: dict            # /truth columns
    outlier_rows: dict     # /truth_rows columns (indices in file order)
    systematics: dict      # population-level tables: drift, bad epochs
    attrs: dict            # hyperparameters for the truth header
    signals: tuple = ()    # each star's signal object, in source order (its kernel: the simulated covariance)
    noise_table: object = None    # the one noise model planted (``ChallengeConfig.noise_table``), or None


def _table(records: list[dict]) -> dict:
    """Records with different keys → columns, NaN (or "") where a record lacks a key."""
    keys = list(dict.fromkeys(k for r in records for k in r))
    out = {}
    for k in keys:
        values = [r.get(k, np.nan) for r in records]
        if any(isinstance(v, str) for v in values):
            out[k] = np.array([v if isinstance(v, str) else "" for v in values], object)
        elif all(isinstance(v, (bool, np.bool_)) for v in values):
            out[k] = np.array(values, bool)
        elif all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))
                 for v in values):
            out[k] = np.array(values, np.int64)
        else:
            out[k] = np.array(values, float)
    return out


def draw_challenge(config: ChallengeConfig, rng) -> Challenge:
    """One joint draw of the generative model (module docstring, steps 1–3)."""
    pop = config.population
    stars = pop.sample(config.n_stars, rng)
    sampler = GaiaDR4Sampler() if config.epoch_library is None else None
    drift_rms, step_rms = config.drift_rms, config.drift_step_rms
    if config.drift_residual is not None and (drift_rms or step_rms):     # what calibration leaves of the drift
        scale = config.drift_residual / drift_rms if drift_rms else 0.0
        drift_rms, step_rms = config.drift_residual, step_rms * scale
    drift = SharedDrift.draw(rng, rms=drift_rms, timescale=config.drift_timescale, step_rms=step_rms,
                             step_epochs=calibration_step_epochs()) if drift_rms or step_rms else None
    if config.bad_epoch_windows is not None:            # DR4's common dimming: one cluster per day of each window
        centres = np.concatenate([np.arange(lo + 0.5, hi, 1.0) for lo, hi in config.bad_epoch_windows])
        clusters = EpochClusters(centres, 0.5, np.full((centres.size, 3), config.bad_epoch_shift),
                                 config.bad_epoch_hit)
    else:
        clusters = EpochClusters.draw(rng, config.n_bad_epochs, T_EPSL_START, T_DR4_END) \
            if config.n_bad_epochs else None
    row_outliers = [RowOutliers(config.outlier_rate)] if config.outlier_rate else []
    if clusters is not None:
        row_outliers.append(clusters)

    ids = 3_000_000 + np.arange(config.n_stars)
    g_mag = np.asarray(stars["G"], float) if "G" in stars else rng.uniform(*config.g_range, config.n_stars)
    library = config.epoch_library
    if library is not None:
        where = library.sample(config.n_stars, config.library_split, rng)
        lon, lat = library.lon[where], library.lat[where]
    else:
        lon = rng.uniform(0.0, 360.0, config.n_stars)
        lat = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, config.n_stars)))
    sources, all_rows, truths, outliers, signals = [], [], [], [], []
    for j in range(config.n_stars):
        star = {k: v[j] for k, v in stars.items()}
        offsets = config.band_offset
        if config.colour == "teff":                     # the colour follows the true temperature (A30)
            bp_rp, _ = draw_colour(10 ** star["tau"] * 5777.0, rng, reddening=star.get("reddening"))
            offsets = band_offsets(bp_rp)
        src = Source.from_ecliptic(int(ids[j]), lon[j], lat[j], G=g_mag[j],
                                   bp_rp=offsets[1] - offsets[2],
                                   L=10 ** star["L_obs"], Teff=10 ** (star["T_obs"]) * 5777.0)
        epochs = library.epochs(int(where[j]), rng) if library is not None else sampler.epochs(src, rng, scan_angle=True)
        components = []
        if config.fov_offset_rms and config.noise_table is None:     # with the one noise model, τ_o is θ's
            components.append(FieldOfViewOffset.draw(rng, config.fov_offset_rms))
        if config.blend_prior is not None:                  # v2: the star's own blend, from its physical prior
            from ..simulation.blend_prior import galactic_latitude
            pair = config.blend_prior.draw(star["l"], 10 ** star["tau"] * 5777.0, 10 ** star["m"], g_mag[j],
                                           float(galactic_latitude(src.ra, src.dec)), rng)
            if pair is not None:
                components.append(ScanAngleSignal.from_pair(
                    pair[1], pair[0], rng.uniform(0.0, np.pi), n_harmonics=config.blend_harmonics,
                    fov_multiplier=(1.0, rng.uniform(0.7, 1.3))))
        elif rng.random() < config.blend_fraction:
            components.append(ScanAngleSignal.from_pair(
                rng.uniform(*config.blend_separation), rng.uniform(*config.blend_flux_ratio),
                rng.uniform(0.0, np.pi),
                n_harmonics=config.blend_harmonics, fov_multiplier=(1.0, rng.uniform(0.7, 1.3))))
        if config.scan_floor is not None:                   # v3: the instrument's ψ harmonics, every star
            floor = config.scan_floor.draw(rng)
            if floor is not None:
                components.append(floor)
        if drift is not None and config.noise_table is None:         # with the one noise model, the drift is θ's
            components.append(drift)
        jitter = config.sky_jitter(src.u) if config.sky_jitter is not None else config.error_jitter
        extra = {}
        if config.jitter_lognormal is not None or config.jitter_range is not None:   # v2: each star's own jitter,
            if config.jitter_lognormal is not None:                                      # and what a fit gives of it
                jitter = truncated_lognormal(rng, *config.jitter_lognormal, *config.noise_bounds)
            else:
                jitter = float(np.exp(rng.uniform(*np.log(config.jitter_range))))
            extra["jitter_fit"] = float(jitter * np.exp(config.jitter_fit_scatter * rng.standard_normal()))
        error_model = ErrorModel(config.error_scale, jitter, config.noise_dof)
        sigma_g = float(relative_error(per_transit_error(g_mag[j])))
        if config.error_factor_lognormal is not None:       # v4: the scaled error itself truncated to the bounds
            m, s_ln = config.error_factor_lognormal
            lo, hi = config.noise_bounds
            extra["error_factor"] = truncated_lognormal(rng, m, s_ln, lo / sigma_g, hi / sigma_g)
            sigma_g *= extra["error_factor"]
        elif config.error_factor_range is not None:
            extra["error_factor"] = float(np.exp(rng.uniform(*np.log(config.error_factor_range))))
            sigma_g *= extra["error_factor"]
        star_outliers = row_outliers
        if config.outlier_rate_range is not None:
            extra["outlier_rate"] = float(np.exp(rng.uniform(*np.log(config.outlier_rate_range))))
            star_outliers = [RowOutliers(extra["outlier_rate"])] + ([clusters] if clusters is not None else [])
        signal = config.signal_prior.draw(rng) if config.signal_prior is not None else pop.signal(star, rng)
        if config.mode_prior == "jeffreys" and signal.variability_class == "mode":
            signal = jeffreys_mode(signal, src, epochs, sigma_g, pop, config.bands, rng)
        if config.band_ratio_scatter is not None and hasattr(signal, "band_ratio"):
            signal = dataclasses.replace(signal, band_ratio=draw_ratio(src.Teff, rng, config.band_ratio_scatter))
        if config.noise_table is not None:
            error_model = SILENT
        data = draw_star_data(src.source_id, epochs, signal, sigma_g=sigma_g,
                              rng=rng, bands=config.bands, systematics=components,
                              error_model=error_model, outliers=star_outliers,
                              error_row_scatter=config.error_row_scatter)
        rows = dict(data.rows)
        if config.noise_table is not None:                  # the one noise model, at the rows' errors and fields
            extra.update(plant_one_noise_model(rows, config.noise_table, g_mag[j], rng, colour=src.bp_rp))
        band = rows["band"].astype(np.int64)
        f_ref = 10 ** (-0.4 * (g_mag[j] + np.asarray(offsets)[band]
                               - GAIA_DR3.zero_point(band)))
        rows["value"], rows["error"] = to_flux(rows["value"], rows["error"], Unit.relative_flux,
                                               band, f_ref=f_ref)
        sources.append(src)
        signals.append(signal)
        all_rows.append(rows)
        truths.append({**data.truth, **extra, "G": g_mag[j], "log_mass": star["m"],
                       "log_luminosity": star["l"], "log_teff": star["tau"],
                       "luminosity_outlier": bool(star["outlier"]),
                       "mass_anchor": float(10 ** star["M_obs"]) if star["anchor"] else np.nan,
                       **({"feh": float(star["feh"]), "feh_obs": float(star["feh_obs"])}
                          if "feh" in star and np.isfinite(star["feh_obs"]) else {}),
                       **({"R_ll": float(star["R_obs"][0, 0]), "R_tt": float(star["R_obs"][1, 1]),
                           "R_lt": float(star["R_obs"][0, 1]), "R_ff": float(star["R_obs"][2, 2]),
                           "parallax_snr": float(star["parallax_snr"])} if "R_obs" in star else {}),
                       **({"large_amplitude": bool(star["large_amplitude"])} if "large_amplitude" in star else {})})
        offset = sum(r["time"].size for r in all_rows[:-1])
        outliers.append((data.outliers.rows + offset, data.outliers.types))

    rows = {k: np.concatenate([r[k] for r in all_rows]) for k in all_rows[0]}
    n = rows["time"].size
    out_rows = np.concatenate([o[0] for o in outliers]).astype(np.int64)
    out_types = np.concatenate([o[1] for o in outliers]).astype(object)
    if config.drop_bad_epoch_rows and clusters is not None:
        rows, out_rows, out_types = _drop_bad_epochs(rows, out_rows, out_types, clusters)
    rows, out_rows = _spoil_and_shuffle(rows, out_rows, config, rng)
    order = np.argsort(out_rows)
    src_cols = {k: np.array([s.to_record()[k] for s in sources])
                for k in ("source_id", "ra", "dec", "G", "bp_rp", "L", "Teff")}
    systematics = {}
    if drift is not None:
        systematics["truth_drift"] = {"time": drift.t_grid, **{
            f"drift_{b}": drift.values[i] for i, b in enumerate(("G", "BP", "RP"))}}
    if clusters is not None:
        systematics["truth_bad_epochs"] = {"center": clusters.centers,
                                           "half_width": np.full(clusters.centers.size,
                                                                 clusters.half_width),
                                           **{f"shift_{b}": clusters.shifts[:, i]
                                              for i, b in enumerate(("G", "BP", "RP"))}}
    h = pop.hyper
    attrs = dict(psi_mu_M=h.mu_M, psi_sig_M=h.sig_M, psi_f_numax=h.f[0], psi_f_dnu=h.f[1],
                 psi_s_numax=h.s[0], psi_s_dnu=h.s[1], psi_eta=h.eta,
                 amplitude_log_a0=pop.amplitude.log_a0, amplitude_slope=pop.amplitude.slope,
                 amplitude_teff_exponent=pop.amplitude.teff_exponent,
                 amplitude_scatter=pop.amplitude.scatter, n_rows_drawn=n)
    truth = _table(truths)
    for k in [k for k in truth if _in_frequency_units(k)]:
        truth[k] = per_day_to_microhertz(truth[k])          # human-facing files use µHz (M3 D5)
    return Challenge(src_cols, rows, truth,
                     dict(row=out_rows[order], outlier_type=out_types[order]), systematics, attrs, tuple(signals),
                     config.noise_table)


class _Silent:
    """An error model that draws no noise (the one noise model is drawn afterwards, ``plant_one_noise_model``)."""

    def draw_noise(self, sigma_reported, rng) -> np.ndarray:
        return np.zeros(np.shape(sigma_reported))

    def truth(self) -> dict:
        return {}


SILENT = _Silent()


def plant_one_noise_model(rows: dict, table, G: float, rng, colour: float | None = None) -> dict:
    """Add one star's noise from the one noise model to its rows (relative flux, G only; in place): θ of its G bin
    and BP − RP ``colour`` (``table.for_star``) at the rows' times, errors and fields (``instrument_kernel.draw_noise``). Returns the truth's
    columns: λ and the bin."""
    from ..star_inference.instrument_kernel import draw_noise
    if np.any(np.asarray(rows["band"]) != 0):
        raise ValueError("the one noise model is G's: rows of another band")
    b, _ = table.bin_of(float(G))
    noise, lam = draw_noise(table.for_star(G, colour), rows["time"], rows["error"], rows["fov"], rng)
    rows["value"] = np.asarray(rows["value"], float) + noise
    return {"noise_lambda": lam, "noise_bin": b}


def _in_frequency_units(key: str) -> bool:
    """Truth columns in d⁻¹ internally and µHz in files: frequencies and linewidths."""
    return key.endswith(("frequency", "linewidth"))


def jeffreys_mode(signal: ModeSignal, src: Source, epochs, sigma_g: float, pop: PopulationModel,
                  bands, rng) -> ModeSignal:
    """The one-mode signal with (ν, Γ) redrawn from this star's Jeffreys prior, exactly as the
    inference computes it (its rows and reported errors, the standard nuisance columns, the prior's
    reference amplitude): a cell in proportion to its mass, then a point uniform in the cell."""
    n = epochs.t.size
    t = np.repeat(epochs.t, len(bands))
    band = np.tile(np.asarray(bands, np.int64), n)
    fov = np.repeat(epochs.fov, len(bands)).astype(np.int64)
    psi = np.repeat(epochs.psi, len(bands))
    sigma = sigma_g * np.asarray(DEFAULT_BAND_ERROR, float)[band]
    cols = standard_nuisance(t, band, fov, psi)
    data = StarData(t, band, np.zeros(t.size), sigma, cols.X, cols.prior_var)
    cells = one_mode_cells(data.T)
    reference = 10 ** float(class_priors(pop, src.L, src.Teff)[1].amplitude.mean_log10())
    p = np.exp(jeffreys_log_mass(data, cells, reference))
    c = int(rng.choice(cells.n, p=p / p.sum()))
    nu, gamma = rng.uniform(cells.lower[c], cells.upper[c])
    return ModeSignal(signal.sigma, float(nu), float(gamma), signal.band_ratio)


def _drop_bad_epochs(rows, out_rows, out_types, clusters):
    """Remove the rows inside the shared bad epochs (known to the instrument, so cut before reading); the outlier
    indices follow."""
    t = np.asarray(rows["time"], float)
    inside = np.zeros(t.size, bool)
    for c in clusters.centers:
        inside |= np.abs(t - c) <= clusters.half_width
    keep = ~inside
    new_index = np.cumsum(keep) - 1
    kept = keep[out_rows]
    return {k: v[keep] for k, v in rows.items()}, new_index[out_rows[kept]], out_types[kept]


def _spoil_and_shuffle(rows, out_rows, config, rng):
    """Add unusable rows (NaN value, zero error, flagged unusable) and shuffle the row order."""
    n = rows["time"].size
    if config.n_unusable:
        candidates = np.setdiff1d(np.arange(n), out_rows)
        bad = rng.choice(candidates, config.n_unusable, replace=False)
        for i, row in enumerate(bad):
            kind = i % 3
            if kind == 0:
                rows["value"][row] = np.nan
            elif kind == 1:
                rows["error"][row] = 0.0
            else:
                rows["flag"][row] |= file_schema.FLAG_UNUSABLE
    if config.shuffle:
        perm = rng.permutation(n)
        rows = {k: v[perm] for k, v in rows.items()}
        new_position = np.empty(n, np.int64)
        new_position[perm] = np.arange(n)
        out_rows = new_position[out_rows]
    return rows, out_rows


def exchange_attrs() -> dict:
    """The header of a self-challenge exchange light-curve file."""
    return dict(file_kind="lightcurves", schema_version=file_schema.SCHEMA_VERSION,
                unit="gaia_flux", photometric_system=GAIA_DR3.name, time_scale="TCB",
                time_reference_jd=file_schema.TIME_REFERENCE_JD, producer=PRODUCER)


def write_challenge_lightcurves(challenge: Challenge, path) -> Path:
    """Write the exchange light-curve file alone (validated on writing)."""
    return write_tables(path, exchange_attrs(), {"sources": challenge.sources, "lightcurves": challenge.rows})


def write_challenge(challenge: Challenge, directory) -> tuple[Path, Path]:
    """Write the exchange light-curve file and its truth file; both are validated on writing."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    lc = write_challenge_lightcurves(challenge, directory / "lightcurves.h5")
    truth = write_truth(directory / "truth.h5", challenge.truth, lightcurve_sha256=sha256(lc),
                        lightcurve_file=lc.name, producer=PRODUCER,
                        outlier_rows=challenge.outlier_rows, extra_tables=challenge.systematics,
                        extra_attrs=challenge.attrs,
                        units={f"truth/{k}": file_schema.MICROHERTZ for k in challenge.truth
                               if _in_frequency_units(k)})
    return lc, truth


def make_self_challenge(directory, config: ChallengeConfig | None = None, seed: int = 0):
    """Draw and write a self-challenge set (default config); returns the two paths."""
    config = ChallengeConfig() if config is None else config
    return write_challenge(draw_challenge(config, np.random.default_rng(seed)), directory)
