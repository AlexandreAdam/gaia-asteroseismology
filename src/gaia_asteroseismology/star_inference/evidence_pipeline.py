"""The per-star step of the pipeline: from one star's light curves to its class evidences (M5.5a).

For star i with light curve y_i (three bands, in relative flux), Gaia Source s_i and the class priors
p(θ | k, s_i) given by ``priors(s_i)``, the step computes for each class k the grid of the evidence

    Z_ik = Σ_c w_ikc L_ik(θ_c),       L_ik(θ_c) = ∫ p(y_i | θ_c, σ, k) p(σ | θ_c, k) dσ ,

(``class_evidence.evidences``: Laplace in the amplitude σ, cells from ``class_priors``) and returns one
``LikelihoodGrid`` per class. The likelihood p(y | θ, σ, k) is the full one of the model and the code, Chapter B4:

    y ~ N(0, R K_θ Rᵀ + D + X Λ Xᵀ),

with D the instrument's noise (an input, ``InstrumentModel``) and X the star's object-level columns
(``object_nuisance.standard_nuisance``: band offsets, FoV offsets, blend harmonics when the scan angle
is known; and, where a DR4 star's epochs carry the AF window field and it has both classes, the fainter window's
offset, ``object_nuisance.window_offsets``). Before the columns, each band is centred on its reference flux (the error-weighted median),
which the band-offset columns then marginalise. With the one noise model (the per-star fit v3, 2026-12-11), the rows
of error ratio r > 3 are dropped and each row's saturation shape f is a column of its own (``saturation_rows``,
``saturation_offsets``; prior 10 ppt), as the quiet stars' fit has them.

The priors are an input (design D6): ``priors`` maps a ``Source`` to (``SolarLikePrior``,
``OneModePrior``); ``population_inference.evidence_priors.PopulationPriors`` builds them from the
population model. A star without Gaia L or Teff has no class prior, and is returned with its constant
class only and status ``no_luminosity``.

``analyse_set`` runs the step on a set of stars: ``prepare`` builds each star's likelihood constants and
priors in the calling process (plain, picklable data: ``StarJob``), and ``run`` computes the evidences,
in worker processes if asked (the per-star constants make each star its own JAX compilation; batching
stars on a GPU is M8). Results come back in input order; a star that fails gets an error status and the
others go on.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``priors``          p(θ | k, s) the class priors of a star, from its ``Source``
``instrument``      D           the instrument's noise model (error scale, jitter, outliers)
``grid``            —           options for the cells of each class (``solar``, ``mode``)
``mode_mass``       w           the one-mode masses: the generator's or Jeffreys'
``status``          —           ``ok``, ``no_luminosity``, or the error that stopped the star
``workers``         —           worker processes for ``analyse_set``
``bands``           —           the bands kept (``("G",)``: single-band; None: all; decided 2026-11-20: G first)
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Appendix BC, "The per-star step".
"""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..observations.lightcurve import LightCurve
from ..observations.source import Source
from ..observations.unit_conversions import reference_flux
from .class_evidence import constant_grid, evidences
from .class_priors import one_mode_cells, solar_like_cells
from .instrument_model import InstrumentModel
from .likelihood_grid import LikelihoodGrid
from .noise_models import StarNoise
from .object_nuisance import (
    band_offsets,
    fov_offsets,
    saturation_offsets,
    saturation_rows,
    standard_nuisance,
    window_offsets,
)
from .star_likelihood import BlendMixture, StarData


@dataclass
class StarResult:
    """One star's evidences: a ``LikelihoodGrid`` per class, and how they were obtained."""

    source_id: int
    grids: dict = field(default_factory=dict)       # class name → LikelihoodGrid
    status: str = "ok"
    seconds: float = 0.0
    n_rows: int = 0
    baseline: float = 0.0

    @property
    def log_evidence(self) -> dict:
        return {k: g.log_evidence for k, g in self.grids.items()}


def centred_rows(lc: LightCurve) -> tuple[np.ndarray, ...]:
    """(t, band, y, σ, fov, ψ) of a light curve in relative flux, each band centred on its reference flux."""
    lc = lc.to("relative_flux")
    y = np.array(lc.value, float)
    band = np.asarray(lc.band, np.int64)
    for b in np.unique(band):
        sel = band == b
        y[sel] -= reference_flux(y[sel], lc.error[sel])
    return (np.asarray(lc.t, float), band, y, np.asarray(lc.error, float), lc.epochs.fov, lc.epochs.psi)


def star_data(lc: LightCurve, source: Source | None = None, instrument: InstrumentModel | None = None,
              noise: StarNoise | None = None, bands: tuple | None = None, blend=None) -> StarData:
    """The likelihood's per-star constants (module docstring): rows, nuisance columns, noise models; with ``bands``,
    only the rows of those bands (``("G",)``: the single-band likelihood, T1's first run). ``blend``: the star's blend
    prior as a scale mixture, (weights, τ) per node (``simulation.blend_prior.BlendPrior.scale_mixture``), on its
    scan-angle harmonics (``StarData.blend``) instead of their single scale; ignored without ψ (no such columns)."""
    if bands is not None:
        lc = lc.in_bands(bands)
    t, band, y, sigma, fov, psi = centred_rows(lc)
    window = lc.epochs.window
    mixture = None
    epochs, fov_scale, sat = None, 2e-3, None
    if instrument is not None and instrument.noise_theta is not None:     # the one noise model, v5 (G only)
        if np.any(band != 0):
            raise ValueError("the one noise model (v5) is G's: pass bands=('G',)")
        keep, sat = saturation_rows(y, sigma)          # v3: the rows of r > 3 out, saturation a column
        t, band, y, sigma = t[keep], band[keep], y[keep], sigma[keep]
        fov = None if fov is None else np.asarray(fov)[keep]
        psi = None if psi is None else np.asarray(psi)[keep]
        window = None if window is None else np.asarray(window)[keep]
        epochs, fov_scale = _v5_epochs(t, band, sigma, fov, instrument)
    if fov is not None and psi is not None:
        ipd = None if source is None else source.extra.get("ipd_gof_harmonic_amplitude")
        cols = standard_nuisance(t, band, np.asarray(fov), np.asarray(psi), ipd_amplitude=ipd, fov_scale=fov_scale)
        if blend is not None:
            mask = np.array([n.startswith(("cos", "sin")) and "psi" in n for n in cols.names], bool)
            if mask.any():
                w, tau = (np.asarray(v, float) for v in blend)
                with np.errstate(divide="ignore"):
                    mixture = BlendMixture(mask, np.log(w), tau**2)
    elif fov is not None:
        cols = band_offsets(band) + fov_offsets(band, np.asarray(fov), fov_scale)
    else:
        cols = band_offsets(band)
    if window is not None:                      # the fainter AF window's offset (G ≈ 13; ``object_nuisance``)
        cols = cols + window_offsets(band, window)
    if sat is not None:                         # saturation's offset (G ≈ 10.8–12; the one noise model only)
        cols = cols + saturation_offsets(band, sat)
    return StarData(t, band, y, sigma, cols.X, cols.prior_var,
                    noise=StarNoise() if noise is None else noise,
                    instrument=InstrumentModel() if instrument is None else instrument, blend=mixture, epochs=epochs)


def _v5_epochs(t, band, sigma, fov, instrument: InstrumentModel):
    """The one noise model's per-star inputs: its epochs (``instrument_kernel.epoch_inputs``) and the second field's
    offset prior, √2 τ_o (v5's 2τ_o² for a pair across fields; "fov" off: the usual 2 ppt). v5 was fitted on G: a star
    with other bands, or without its fields, is refused."""
    from .instrument_kernel import epoch_inputs
    if np.any(np.asarray(band) != 0):
        raise ValueError("the one noise model (v5) is G's: pass bands=('G',)")
    if fov is None:
        raise ValueError("the one noise model (v5) needs each epoch's field of view")
    theta = instrument.noise_theta
    scale = max(float(np.sqrt(2.0) * theta["tau_o"]), 1e-7) if "fov" in instrument.noise_terms else 2e-3
    return epoch_inputs(t, sigma, np.asarray(fov)), scale


@dataclass
class StarJob:
    """What one star's evidences need, as plain picklable data: built in the calling process, run anywhere."""

    source_id: int
    star: StarData
    priors: tuple | None            # (SolarLikePrior, OneModePrior), or None without L and Teff
    grid: dict
    mode_mass: str


def prepare(lc: LightCurve, source: Source, priors: Callable, instrument: InstrumentModel | None = None,
            grid: dict | None = None, mode_mass: str = "generator", bands: tuple | None = None) -> StarJob:
    """The star's likelihood constants and its class priors (cheap; done before any worker starts)."""
    has_gaia = bool(np.isfinite(source.L) and np.isfinite(source.Teff))
    return StarJob(source.source_id, star_data(lc, source, instrument, bands=bands), priors(source) if has_gaia else None,
                   grid or {}, mode_mass)


def run(job: StarJob) -> StarResult:
    """The class evidences of one prepared star (module docstring); errors become its status."""
    t0 = time.time()
    star = job.star
    out = StarResult(job.source_id, n_rows=int(star.t.size), baseline=star.T)
    try:
        if job.priors is None:
            out.grids = {"constant": constant_grid(star)}
            out.status = "no_luminosity"
        else:
            solar, one = job.priors
            out.grids = evidences(star, solar, solar_like_cells(solar, **job.grid.get("solar", {})), one,
                                  one_mode_cells(star.T, **job.grid.get("mode", {})), mode_mass=job.mode_mass)
    except Exception as err:                                   # one bad star must not stop a set
        out.grids, out.status = {}, f"error: {type(err).__name__}: {err}"
    out.seconds = time.time() - t0
    return out


def analyse_star(lc: LightCurve, source: Source, priors: Callable, instrument: InstrumentModel | None = None,
                 grid: dict | None = None, mode_mass: str = "generator") -> StarResult:
    """The class evidences of one star: ``run(prepare(...))``."""
    return run(prepare(lc, source, priors, instrument, grid, mode_mass))


def analyse_set(lightcurves: Sequence[LightCurve], sources: Sequence[Source], priors: Callable,
                instrument: InstrumentModel | None = None, grid: dict | None = None,
                mode_mass: str = "generator", workers: int = 1, batch: int = 0) -> list[StarResult]:
    """``analyse_star`` for every star, in input order; ``workers`` > 1 runs them in processes. A star
    whose priors cannot be built gets an error status, like one whose evidences fail. ``batch`` > 0
    evaluates the stars ``batch`` at a time in one compiled call (``batched_evidence``: the GPU path; generator
    masses only), sorted by size to limit padding; a batch that fails falls back to one star at a time."""
    if len(lightcurves) != len(sources):
        raise ValueError("need one Source per light curve")
    jobs = []
    for lc, src in zip(lightcurves, sources, strict=True):
        try:
            jobs.append(prepare(lc, src, priors, instrument, grid, mode_mass))
        except Exception as err:
            jobs.append(StarResult(src.source_id, status=f"error: {type(err).__name__}: {err}"))
    todo = [j for j in jobs if isinstance(j, StarJob)]
    if batch > 0:
        if mode_mass != "generator":
            raise ValueError("batched evidences use the generator's one-mode masses")
        done = run_batched(todo, batch)
    elif workers <= 1:
        done = [run(j) for j in todo]
    else:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            done = pool.map(run, todo, chunksize=1)
    it = iter(done)
    return [next(it) if isinstance(j, StarJob) else j for j in jobs]


def run_batched(jobs: Sequence[StarJob], batch: int) -> list[StarResult]:
    """The evidences of ``jobs`` (in their order), ``batch`` stars per compiled call (``analyse_set``)."""
    from .batched_evidence import evidences_batch
    out: dict[int, StarResult] = {}
    with_priors = [k for k, j in enumerate(jobs) if j.priors is not None]
    for k, j in enumerate(jobs):
        if j.priors is None:
            out[k] = run(j)
    order = sorted(with_priors, key=lambda k: jobs[k].star.t.size)
    for i in range(0, len(order), batch):
        group = order[i:i + batch]
        t0 = time.time()
        try:
            stars = [jobs[k].star for k in group]
            sol = [jobs[k].priors[0] for k in group]
            mod = [jobs[k].priors[1] for k in group]
            grids = evidences_batch(stars, sol, [solar_like_cells(p, **jobs[k].grid.get("solar", {}))
                                                 for p, k in zip(sol, group, strict=True)],
                                    mod, [one_mode_cells(jobs[k].star.T, **jobs[k].grid.get("mode", {}))
                                          for k in group])
        except Exception:                                      # isolate the failing star
            for k in group:
                out[k] = run(jobs[k])
            continue
        sec = (time.time() - t0) / len(group)
        for k, g in zip(group, grids, strict=True):
            star = jobs[k].star
            out[k] = StarResult(jobs[k].source_id, g, "ok", sec, int(star.t.size), star.T)
    return [out[k] for k in range(len(jobs))]


def evidence_table(results: Sequence[StarResult]) -> dict:
    """log Z per class, as columns over stars (NaN where a class was not computed)."""
    classes = ("constant", "mode", "solar_like")
    out = {"source_id": np.array([r.source_id for r in results], np.int64),
           "status": np.array([r.status for r in results])}
    for k in classes:
        out[f"log_z_{k}"] = np.array([r.grids[k].log_evidence if k in r.grids else np.nan for r in results])
    return out


__all__ = ["LikelihoodGrid", "StarJob", "StarResult", "analyse_set", "analyse_star", "centred_rows",
           "evidence_table", "prepare", "run", "star_data"]
