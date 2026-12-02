"""Real red giants' variability as Gaia would see it, for an out-of-distribution gold sample (study 104; design
``design/dr4_day_plan.md``, "The out-of-distribution gold sample").

The gold sample's stars are drawn from the template and the training prior, the data every method (the network
included) was built on. These signals replace the template with the variability of the 199 luminous *Kepler* giants
(Yu et al. 2018, 2020; study 72's selection, ν_max 0.25–9.4 µHz), in two kinds:

* **kepler**: the giant's own KEPSEISMIC light curve (80-day filter), read at each Gaia epoch from the nearest point of
  its 2-hour bins within ``MAX_GAP`` days, after the Gaia epochs are shifted to start at the light curve's first point
  (``T_GAIA_START``); an epoch beyond the light curve (Kepler's 4 years against DR4's 5.5) or in a gap is *missing*
  (NaN), and the pool drops its rows, so a star keeps only the epochs Kepler can give it;
* **N**: a draw of the giant's richer model N (study 72: five radial modes on a comb, two Harvey terms, a slow term,
  SHO terms fitted to its spectrum), at every epoch, with no gap.

Each signal's total rms is set to the amplitude A that the training prior draws for the star (``DonorPrior``): the
spectrum's shape, ν_max and Δν are the giant's, its size the gold pool's, so that the stars span the same S/N cells as
the gold sample (S/N = A / median σ). The truth is the giant's: for kepler, Yu et al.'s ν_max and Δν; for N, model N's
fitted centre ν_N and Yu's Δν. The template's other parameters have no truth on such stars; ``truth`` gives the
gold machinery nominal values (Q = ``NOMINAL_Q``, s = ``NOMINAL_SHAPE``) and the Δν factor c = Δν / Δν_SR(ν_max), so that
the references' population densities centre on the giant's (ν_max, Δν).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``amplitude``       A           the signal's total rms (relative flux)
``numax``           ν_max       the truth's frequency of maximum power [d⁻¹]
``dnu``             Δν          the truth's large separation [d⁻¹]
``kind``            —           "kepler" (the light curve) or "N" (model N's draws)
``donor``           —           the giant's index in the donors' file
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A66 ("model N"), Chapter A60; ``design/dr4_day_plan.md``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..stars.solar_like import large_separation
from .richer_truths import SpectrumSignal, map_terms
from .waveforms import PULSATION_BAND_RATIO, _common, _scale

KINDS = ("kepler", "N")
T_GAIA_START = 1666.0        # DR4's first day (2014-07-25) in days since 2010.0: the epochs' shift onto Kepler's start
MAX_GAP = 0.25               # days: an epoch farther than this from a 2-hour bin's centre has no Kepler point
NOMINAL_Q = 10.0             # the template's Q and s on stars with no template truth (the gold machinery's θ)
NOMINAL_SHAPE = 0.5


def _template_truth(numax: float, dnu: float, amplitude: float) -> dict:
    """The template's keys the gold machinery reads (``stream.theta_by_source``), on a star with no template truth."""
    return {"nested_template_total_rms": amplitude, "nested_template_shape": NOMINAL_SHAPE,
            "nested_template_dnu_factor": float(dnu / large_separation(numax)), "Q": NOMINAL_Q}


@dataclass(frozen=True, eq=False)
class KeplerSignal:
    """A Kepler giant's light curve at Gaia's epochs (module docstring), scaled to the total rms ``amplitude``."""

    time: np.ndarray                 # the light curve's bin centres [d, its own clock]
    flux: np.ndarray                 # relative flux, mean zero, rms ``amplitude``
    numax: float
    dnu: float
    amplitude: float
    donor: int
    band_ratio: tuple = PULSATION_BAND_RATIO
    kind: str = "kepler"
    variability_class: str = field(default="kepler", init=False)

    def draw(self, t, band, rng) -> np.ndarray:
        """The flux at each row's epoch (the nearest bin within ``MAX_GAP``), NaN where Kepler has none."""
        tk = np.asarray(t, float) - T_GAIA_START + float(self.time[0])
        j = np.clip(np.searchsorted(self.time, tk), 1, self.time.size - 1)
        nearest = np.where(np.abs(self.time[j - 1] - tk) < np.abs(self.time[j] - tk), j - 1, j)
        y = np.where(np.abs(self.time[nearest] - tk) <= MAX_GAP, self.flux[nearest], np.nan)
        return _scale(y, band, self.band_ratio)

    def truth(self) -> dict:
        return {**_common(self.variability_class, self.band_ratio, numax=self.numax, dnu=self.dnu,
                          amplitude=self.amplitude, frequency=self.numax),
                **_template_truth(self.numax, self.dnu, self.amplitude), "donor": self.donor,
                "donor_kind": KINDS.index(self.kind)}


@dataclass(frozen=True)
class ModelNSignal(SpectrumSignal):
    """A draw of a giant's model N at its own (ν, Δν) (module docstring), with the gold machinery's truth keys."""

    def truth(self) -> dict:
        return {**super().truth(), **_template_truth(self.numax, self.dnu, self.amplitude), "donor": self.donor,
                "donor_kind": KINDS.index("N")}


@dataclass(frozen=True)
class Donors:
    """The donors' file (study 104's ``--input``): per giant its 2-hour light curve (ragged), Yu et al.'s ν_max and Δν
    (µHz), and model N's terms (ragged, relative flux and d⁻¹) and centre ν_N (d⁻¹)."""

    kic: np.ndarray
    numax_yu: np.ndarray             # µHz
    dnu_yu: np.ndarray               # µHz
    time: np.ndarray
    flux: np.ndarray
    start: np.ndarray
    count: np.ndarray
    terms_n: np.ndarray
    start_n: np.ndarray
    count_n: np.ndarray
    nu_n: np.ndarray                 # d⁻¹
    has_n: np.ndarray

    @classmethod
    def from_npz(cls, path) -> Donors:
        with np.load(Path(path)) as z:
            return cls(**{k: np.asarray(z[k]) for k in cls.__dataclass_fields__})

    def usable(self, kind: str) -> np.ndarray:
        ok = np.isfinite(self.numax_yu) & np.isfinite(self.dnu_yu) & (self.count > 10)
        return np.flatnonzero(ok & self.has_n.astype(bool) & np.isfinite(self.nu_n)) if kind == "N" else np.flatnonzero(ok)

    def signal(self, kind: str, d: int, amplitude: float, band_ratio=PULSATION_BAND_RATIO):
        from ..conventions import microhertz_to_per_day
        dnu = float(microhertz_to_per_day(self.dnu_yu[d]))
        if kind == "kepler":
            a, n = int(self.start[d]), int(self.count[d])
            flux = np.asarray(self.flux[a:a + n], float)
            flux = (flux - flux.mean()) * amplitude / max(float(flux.std()), 1e-300)
            return KeplerSignal(np.asarray(self.time[a:a + n], float), flux,
                                float(microhertz_to_per_day(self.numax_yu[d])), dnu, float(amplitude), int(d),
                                tuple(band_ratio))
        a, n = int(self.start_n[d]), int(self.count_n[d])
        nu = float(self.nu_n[d])
        terms = map_terms(self.terms_n[a:a + n], nu, dnu, nu, dnu, amplitude)       # its own (ν, Δν), rms A
        return ModelNSignal(terms, nu, dnu, "N", int(d), band_ratio=tuple(band_ratio))


class DonorPrior:
    """A signal prior for the self-challenge (``ChallengeConfig.signal_prior``): the training prior draws the star's
    amplitude (and its band ratios), a donor giant of ``kind`` gives the rest (module docstring)."""

    def __init__(self, donors: Donors, kind: str, base=None):
        from .template_prior import TemplatePrior
        if kind not in KINDS:
            raise ValueError(f"donor kind {kind!r}: one of {KINDS}")
        self.donors, self.kind, self.base = donors, kind, base or TemplatePrior()
        self.pool = donors.usable(kind)

    def draw(self, rng):
        sig = self.base.draw(rng)
        d = int(rng.choice(self.pool))
        return self.donors.signal(self.kind, d, float(sig.amplitude), getattr(sig, "band_ratio", PULSATION_BAND_RATIO))
