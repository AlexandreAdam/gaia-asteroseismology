"""Light curves richer than the fitted model, for the rehearsal v1 (study 66 v1; design T1 §3; PLAN T1.21).

The rehearsal's v0 drew every star from the nested template itself, the model the per-star stage fits: a test of the
chain, not of the model. v1 draws most stars from spectra the template does not describe, measured on real giants, and
their long secondary periods from real ones:

**The spectra** (``TruthLibrary``, from study 77's input ``template-injection-v0/input/mocks.npz``): for each of 199
*Kepler* giants (Yu et al. 2018), the richer model N fitted to its power spectrum (radial and dipole modes, the
granulation and a slow background: SHO terms (σ_k, f_k, Q_k), relative flux and d⁻¹) and, for 60 of them, model P (the
ℓ = 0, 1, 2 comb). A rehearsal star of the law's own νmax = ν and Δν takes a donor's terms, mapped so that its envelope
sits at ν and its comb has the star's spacing:

    f'_k = ν + (f_k − ν_D) Δν / Δν_D        (modes, Q_k > 1: the comb stretched to the star's Δν, around its centre),
    f'_k = f_k ν / ν_D                      (the background, Q_k ≤ 1, and any mode the stretch would put below ν/20),

ν_D the donor's fitted centre and Δν_D its measured spacing, the qualities kept (each linewidth scales with its
frequency), and every σ_k scaled by one factor so that the total rms is the population's amplitude A. The truth's
(νmax, Δν) is the star's (ν, Δν): the law's, so the population fit's truth is unchanged.

**The long secondary periods** (``lsp``): a star the population gives an LSP keeps it with the share ``ogle_share``
from an OGLE-III LMC giant of similar ν (one of the five nearest in log ν, study 78's donors, ``lsp-injection-v1``'s
input): its LSP's rms over its oscillation's, its period over its oscillation period (sequence D's scaling) and its
quality, all three carried to the star,

    σ_L = A σ_L,D / σ_osc,D,      P_L = P_L,D ν_D / ν,      Q_L = Q_L,D;

the rest from the strong half of the model's own prior on σ_L / A (log-uniform from the prior's geometric middle to
its top), so that the captures the stage must flag are present. With a prior's support (``lsp_support``, a
``stars.seismic_prior.SeismicPrior``: the DR4-like survey's ``t1-dr4``) every LSP keeps its σ_L and Q_L but takes its
period log-uniform over the support at the star's ν,

    P_L ~ U_log(P_min(ν), P_max),   P_min(ν) = clip(K / ν, P_clip),

K the prior's ``lsp_cycles`` and P_max its period core's top: the donors' P_L,D ν_D / ν runs ~2× longer than DR4's
LSPs (median ~800 d against ~355 d, 42 % beyond 1000 d; the audit of 2026-12-08).

``RicherPopulation`` wraps the population model (``population_model.default_population``): everything is the base
model's but each star's signal, drawn as the base draws it (the template, its LSP or none) and then replaced, with the
shares ``shares`` = (template, N, P), by a donor's spectrum.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``terms``           (σ_k, f_k, Q_k)  a spectrum's SHO terms [relative flux, d⁻¹, —]
``nu_donor``        ν_D         the donor's fitted centre [d⁻¹]
``dnu_donor``       Δν_D        the donor's spacing (Yu et al.) [d⁻¹]
``shares``          —           the shares of template, N and P stars
``ogle_share``      —           the share of LSP stars whose LSP comes from an OGLE donor
``lsp_support``     P_min, P_max  if set, the prior whose support every LSP period is drawn over (log-uniform)
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A49, "The full rehearsal"; design
``T1_production_rehearsal_and_dr4_first_look.md`` §3.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..conventions import microhertz_to_per_day
from ..stars.star_model import SHOMode
from .waveforms import PULSATION_BAND_RATIO, _common, _draw_gp, _GaussianProcess, _scale

KINDS = ("template", "N", "P")
MODE_Q = 1.0                 # Q above which a term is a mode (stretched with the comb), at or below it background
NEAREST_DONORS = 5


@dataclass(frozen=True)
class SpectrumSignal(_GaussianProcess):
    """A donor's spectrum at the star's (ν, Δν) (module docstring), with or without an LSP."""

    terms: tuple                     # ((σ, f, Q), ...), already mapped and scaled
    numax: float
    dnu: float
    kind: str
    donor: int
    band_ratio: tuple = PULSATION_BAND_RATIO
    lsp_sigma: float = 0.0
    lsp_period: float = 1000.0
    lsp_quality: float = 5.0
    lsp_source: str = ""
    variability_class: str = field(default="spectrum", init=False)

    def kernel_terms(self):
        kept = tuple(SHOMode(s, 1.0 / f, q) for s, f, q in self.terms if s > 0)
        if self.lsp_sigma > 0:
            kept = kept + (SHOMode(self.lsp_sigma, self.lsp_period, self.lsp_quality),)
        return kept

    @property
    def amplitude(self) -> float:
        return float(np.sqrt(sum(s ** 2 for s, _, _ in self.terms)))

    def draw(self, t, band, rng) -> np.ndarray:
        return _scale(_draw_gp(self, t, rng), band, self.band_ratio)

    def truth(self) -> dict:
        return {**_common(self.variability_class, self.band_ratio, numax=self.numax, dnu=self.dnu,
                          amplitude=self.amplitude, frequency=self.numax),
                "nested_template_total_rms": self.amplitude, "spectrum_kind": KINDS.index(self.kind),
                "spectrum_donor": self.donor,
                **({"lsp_sigma": self.lsp_sigma, "lsp_period": self.lsp_period, "lsp_quality": self.lsp_quality,
                    "lsp_ogle": self.lsp_source == "ogle"} if self.lsp_sigma > 0 else {})}


def map_terms(terms: np.ndarray, nu: float, dnu: float, nu_donor: float, dnu_donor: float,
              amplitude: float) -> tuple:
    """A donor's terms at the star's (ν, Δν) and amplitude (module docstring)."""
    s, f, q = (np.asarray(terms, float)[:, k] for k in range(3))
    stretched = nu + (f - nu_donor) * dnu / dnu_donor
    f_new = np.where((q > MODE_Q) & (stretched > nu / 20), stretched, f * nu / nu_donor)
    s_new = s * amplitude / max(float(np.sqrt(np.sum(s ** 2))), 1e-300)
    return tuple((float(a), float(b), float(c)) for a, b, c in zip(s_new, f_new, q, strict=True))


@dataclass(frozen=True)
class TruthLibrary:
    """The donors (module docstring): the spectra of studies 77's input, the LSPs of study 78's."""

    terms: dict                      # kind → (stacked terms, start, count, ν_D, has)
    dnu_donor: np.ndarray            # d⁻¹
    ogle: dict                       # nu, osc_rms, lsp_sigma, lsp_period, lsp_q

    @classmethod
    def from_npz(cls, spectra, lsp_donors=None) -> TruthLibrary:
        with np.load(Path(spectra)) as z:
            terms = {k: (z[f"terms_{k}"], z[f"start_{k}"], z[f"count_{k}"], z[f"nu_{k}"], z[f"has_{k}"])
                     for k in ("N", "P")}
            dnu = microhertz_to_per_day(np.asarray(z["dnu_yu"], float))
        ogle = {}
        if lsp_donors:
            with np.load(Path(lsp_donors)) as z:
                ogle = {k: np.asarray(z[f"ogle_{k}"], float) for k in ("nu", "osc_rms", "lsp_sigma", "lsp_period",
                                                                       "lsp_q")}
        return cls(terms, dnu, ogle)

    def donors(self, kind: str) -> np.ndarray:
        return np.flatnonzero(self.terms[kind][4] & np.isfinite(self.terms[kind][3]) & np.isfinite(self.dnu_donor))

    def spectrum(self, kind: str, donor: int, nu: float, dnu: float, amplitude: float) -> tuple:
        stacked, start, count, nu_d, _ = self.terms[kind]
        a, n = int(start[donor]), int(count[donor])
        return map_terms(stacked[a:a + n], nu, dnu, float(nu_d[donor]), float(self.dnu_donor[donor]), amplitude)

    def ogle_lsp(self, nu: float, amplitude: float, rng) -> dict:
        """An LSP from one of the OGLE donors nearest in log ν (module docstring)."""
        o = self.ogle
        near = np.argsort(np.abs(np.log(o["nu"]) - np.log(nu)))[:NEAREST_DONORS]
        d = int(rng.choice(near))
        return {"lsp_sigma": amplitude * o["lsp_sigma"][d] / o["osc_rms"][d],
                "lsp_period": o["lsp_period"][d] * o["nu"][d] / nu, "lsp_quality": max(o["lsp_q"][d], 0.5),
                "lsp_source": "ogle"}


class RicherPopulation:
    """A population model whose stars' signals come from the donors (module docstring); everything else delegated."""

    def __init__(self, base, library: TruthLibrary, shares=(0.2, 0.6, 0.2), ogle_share: float = 0.75,
                 lsp_support=None):
        if len(shares) != 3 or abs(sum(shares) - 1) > 1e-9 or min(shares) < 0:
            raise ValueError(f"shares (template, N, P) must be ≥ 0 and sum to 1, got {shares}")
        if ogle_share > 0 and not library.ogle:
            raise ValueError("an OGLE share needs the LSP donors (lsp_donors)")
        self.base, self.library, self.shares, self.ogle_share = base, library, tuple(shares), float(ogle_share)
        self.lsp_support = lsp_support

    def __getattr__(self, name):
        if name in ("base", "library", "shares", "ogle_share", "lsp_support"):
            raise AttributeError(name)
        return getattr(self.base, name)

    def _lsp(self, nu: float, amp: float, rng) -> dict:
        lsp = self._lsp_draw(nu, amp, rng)
        if self.lsp_support is not None:                    # the period within the prior's support (module docstring)
            s = self.lsp_support
            lo = float(np.clip(s.lsp_cycles / nu, *s.lsp_period_clip)) if s.lsp_cycles else s.lsp_period_core[0]
            lsp["lsp_period"] = float(np.exp(rng.uniform(np.log(lo), np.log(s.lsp_period_core[1]))))
        return lsp

    def _lsp_draw(self, nu: float, amp: float, rng) -> dict:
        if self.ogle_share > 0 and rng.random() < self.ogle_share:
            return self.library.ogle_lsp(nu, amp, rng)
        lo, hi = self.base.lsp_ratio
        ratio = float(np.exp(rng.uniform(0.5 * (np.log(lo) + np.log(hi)), np.log(hi))))

        def log_uniform(a, b):
            return float(np.exp(rng.uniform(np.log(a), np.log(b))))
        return {"lsp_sigma": amp * ratio, "lsp_period": log_uniform(*self.base.lsp_period),
                "lsp_quality": log_uniform(*self.base.lsp_quality), "lsp_source": "prior-tail"}

    def signal(self, star: dict, rng):
        sig = self.base.signal(star, rng)                       # the template, its LSP or none (the base's draws)
        nu, dnu, amp = float(star["numax"]), float(star["dnu"]), float(star["amplitude"])
        lsp = self._lsp(nu, amp, rng) if getattr(sig, "lsp_sigma", 0.0) > 0 else {}
        kind = KINDS[int(rng.choice(3, p=self.shares))]
        if kind == "template":
            if lsp:
                lsp.pop("lsp_source")
                sig = dataclasses.replace(sig, **lsp)
            return sig
        donors = self.library.donors(kind)
        donor = int(rng.choice(donors))
        return SpectrumSignal(self.library.spectrum(kind, donor, nu, dnu, amp), nu, dnu, kind, donor,
                              band_ratio=sig.band_ratio, **lsp)
