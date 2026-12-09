"""The population half of the generative model: draw stars from the hierarchical model (M4, D5).

The hierarchical model (``hierarchical_model``) and the simulator are one joint distribution. This
module samples its population half p(θ_n | ψ); ``expectation_maximization`` evaluates the same
model. Per star n, in log10 units relative to the Sun:

    luminosity       l ~ U(l_lo, l_hi)                                  (broad in the inference)
    temperature      τ = τ₃ + β (l − 3) + N(0, σ_τ²)                    (the giant branch)
    mass             m ~ N(μ_M, σ_M²)
    seismology       y = (log νmax, log Δν) = A (m, l, τ) + b₀ + f + N(0, diag s²)
    Gaia             L_obs = l + N(0, σ_L²), plus N(0, σ_out²) for an outlier (probability η)
                     T_obs = τ + N(0, σ_T²);  anchors M_obs = m + N(0, σ_A²) (fraction a)
    class            z ~ Cat(π) over ``waveforms.SIMULATED_CLASSES`` (the model's classes, plus
                     the misspecified ones for tests)
    amplitude        log A = log A₀ + b log(νmax / 1 µHz) + c log(Teff / 5934 K) + N(0, σ_A,log²)

**T1's population** (``t1_list``, audit B3c: the rehearsal drawn as T1's, ``t1_list_table``, the December list's): ℓ
from the list's luminosity function per 0.1 dex bin k over 2.2–4.0 (``log_l_range`` then unused), wider than T1's box so
that errors carry stars across its edges; G and the parallax S/N ϖ/σ_ϖ of one of the bin's list stars (DR3's S/N
divided by ``DR4_PARALLAX_ERROR_FACTOR``), so that distance, brightness and error go together; and each star's own
errors, the thermometer's in kind,

    σ_ℓ² = (0.8686 σ_ϖ/ϖ)² + σ_floor²,   σ_τ = ``T_ERROR``,   corr(ℓ̂, τ̂) = ``LT_CORRELATION``,   σ_φ̂ = feh_error,

(ℓ̂, τ̂) drawn from them (an outlier adds σ_out² to ℓ̂), the 3 × 3 covariance returned as ``R_obs``. **T1's S/N mix**
(``large_amplitudes``): in bin k a share VARIABLE_k × LPV_SHARE of the stars are large-amplitude, their rms

    log A = LPV_LOG_RMS_MEDIAN + b_L log(νmax / ``NUMAX_REF``) + N(0, LPV_LOG_RMS_SD²)

(DR3's T1-like long-period variables; b_L = ``large_amplitude_slope``, how the amplitude follows νmax at fixed L, open:
the model relation's −0.71 by default, OGLE's OSARGs −1.3, lab notebook A65); the others keep the amplitude relation.
With ``t1_table = "dr4"`` (the method ladder's survey v2) the same draws come from DR4's candidates (``t1_dr4_table``):
ℓ over 1.8–3.6, τ from DR4's branch (its ridge and width per bin) instead of τ₃ + β(ℓ − 3), a donor's G, thermometer
errors (σ_ℓ̂, σ_τ̂, their correlation) and extinction A₀ (returned as the reddening E(BP − RP), which the colour then
carries), and DR4's large-amplitude share per bin (ŝ > 50 ppt), their rms a power law above 50 ppt (DR4's tail,
independent of νmax: b_L unused).

The amplitude relation is learned like the other hyperparameters (design M4, Q6). Its starting
point is the Kepler red-giant fit of Mosser et al. (2012, A&A 537, A30, Table 3, all giants):
bolometric radial-mode amplitude A_bol = 860 ppm · (νmax / µHz)^−0.71, converted to a band close to
Kepler's (and Gaia G's) with the factor c_K = (Teff / 5934 K)^0.8 of Ballot et al. (2011), so
c = −0.8, and a scatter of 0.1 dex (≈ 25 %, Huber et al. 2011). That fit covers νmax ≈ 3–200 µHz;
our luminous giants (νmax ≈ 0.05–3 µHz) are an extrapolation, where the scaling relations
themselves are known to drift (Yu et al. 2020). A calibration on OGLE small-amplitude red giants
is the planned alternative starting point.

**DR4's amplitudes** (``AMPLITUDES["dr4"]``, study 131's calibration, 2026-12-08): DR4's T1-range giants (60 000 of the
761 376 whose robust excess scale ŝ the pilot selection measured, under the giants' noise floor) are 5–6 times louder at
fixed νmax than the Kepler relation says: fitted forward (each star's amplitude drawn at its thermometer's νmax with the
simulation's scatter of true about expected νmax, its LSP and large-amplitude shares, its own noise through the same
ŝ estimator, and an excess white noise), A₀ = 5.0 ppt at 1 µHz and 5934 K, b = −0.69, σ = 0.09 dex, with an LSP share
of 0.1 (DR4's spread at fixed νmax leaves little room for more; 0.4 fits worse, A₀ 4.0 ppt). A simulated survey meant
to look like DR4 (study 131's ladder) takes it; the Kepler relation stays the default.

Each class's own parameters are drawn by :meth:`PopulationModel.signal`, which returns a
``simulation.waveforms`` signal; non-solar classes keep νmax and Δν only as physics, their truth
reports NaN. The one-mode class is drawn from a fixed broad distribution (``ModePopulation``,
the model and the code, Chapter B2), standing for non-solar variability whose real distribution is unknown: a regime
first (coherent, red noise, or a resolved mode, with fractions f), then

    coherent      Γ = 0,  ν = 1/P,  P ~ logU(P_lo, P_hi)
    red noise     ν = 0,  1/(πΓ) ~ logU(P_lo, P_hi)           (the knee's timescale)
    resolved      ν = 1/P, P ~ logU(P_lo, P_hi), Q ~ logU(Q_lo, Q_hi), Γ = ν / √(Q² − ¼)
    amplitude     log σ = log A(νmax, Teff) + N(0, s_σ²)       (the amplitude relation, widened)

Symbols
-------
=====================  ==========  ===============================================================
code                   math        meaning
=====================  ==========  ===============================================================
``hyper``              ψ           μ_M, σ_M, f, s, η (``Hyperparameters``)
``log_l_range``        l_lo, l_hi  range of log L/L☉
``tau3``, ``beta``     τ₃, β       giant-branch temperature at log L = 3, and its slope
``sig_tau``            σ_τ         scatter of τ about the branch [dex]
``anchor_fraction``    a           fraction of stars with an independent mass
``class_weights``      π           class probabilities
``log_a0``             log A₀      log10 amplitude at νmax = 1 µHz, Teff = 5934 K [relative flux]
``slope``              b           amplitude exponent of νmax
``teff_exponent``      c           amplitude exponent of Teff
``scatter``            σ_A,log     amplitude scatter [dex]
``mode``               f, P, Q     the one-mode class's generator (``ModePopulation``)
``amplitude_scatter``  s_σ         its amplitude scatter about the relation [dex]
``t1_list``            —           ℓ, G, ϖ/σ_ϖ and per-star errors from T1's list (``t1_list_table``)
``large_amplitudes``   —           T1's share of large-amplitude stars and their rms
``large_amplitude_slope``  b_L     their amplitude's exponent of νmax at fixed L
``t1_table``           —           T1's population from the December list (``t1_list_table``) or DR4 (``t1_dr4_table``)
``R_obs``              R_n         a star's covariance of (ℓ̂, τ̂, φ̂)
=====================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B5, "The population as the simulator draws it".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..conventions import per_day_to_microhertz
from ..simulation.waveforms import (
    SIMULATED_CLASSES,
    ConstantSignal,
    LongPeriodSignal,
    ModeSignal,
    SinusoidSignal,
    SolarLikeSignal,
)
from ..stars.seismic_prior import T1_V1
from ..stars.solar_like import SolarLikeStar, large_separation
from .hierarchical_model import SIG_A, SIG_L, SIG_OUT, SIG_T, Hyperparameters
from .scaling_relations import B0, LOG_TEFF_SUN, A

TEFF_KEPLER_BAND = 5934.0
"""Reference temperature of the bolometric-to-band amplitude factor (Ballot et al. 2011) [K]."""

DR4_PARALLAX_ERROR_FACTOR = float(np.sqrt(66.0 / 34.0))
"""DR3's parallax error over DR4's: the baseline 66 months against 34, errors as its square root (a rehearsal's
assumption, not a calibration)."""
L_ERROR_FLOOR = 0.03        # dex: the bolometric correction's and the extinction's share of ℓ̂'s error
T_ERROR = 0.006             # dex: τ̂'s error (≈ 55 K at 4000 K)
LT_CORRELATION = 0.6        # corr(ℓ̂, τ̂): extinction moves both the same way (audit B2's test)
NUMAX_REF = 0.5 / 11.574074074074074    # 0.5 µHz in d⁻¹: about T1's large-amplitude stars' median νmax

REALISTIC_CLASS_WEIGHTS = {"solar_like": 0.5, "mode": 0.4, "constant": 0.1}
"""A rough starting guess over the model's classes for bright luminous giants; π is learned from
data later (M4, Q2)."""

MISSPECIFIED_CLASS_WEIGHTS = {"solar_like": 0.5, "long_period": 0.3, "sinusoid": 0.05,
                              "mode": 0.05, "constant": 0.1}
"""The mix of the misspecification sets: several sinusoids and long secondary periods, which the
model does not contain (the earlier realistic guess, with the one-mode class for the old SHO)."""


@dataclass(frozen=True)
class ModePopulation:
    """The one-mode class's generator (module docstring): regime fractions, then (ν, Γ, σ)."""

    period_range: tuple = (5.0, 1000.0)
    q_range: tuple = (1.5, 100.0)
    fractions: tuple = (0.125, 0.75, 0.125)          # coherent, red noise, resolved
    amplitude_scatter: float = 0.3

    def __post_init__(self):
        f = np.asarray(self.fractions, float)
        if f.shape != (3,) or np.any(f < 0) or not np.isclose(f.sum(), 1.0):
            raise ValueError("fractions must be three non-negative numbers summing to 1")
        if not (0 < self.period_range[0] < self.period_range[1]
                and 0.5 < self.q_range[0] < self.q_range[1]):
            raise ValueError("need 0 < P_lo < P_hi and 1/2 < Q_lo < Q_hi")

    def draw(self, mean_log_amplitude: float, rng) -> ModeSignal:
        def log_uniform(lo, hi):
            return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

        sigma = float(10 ** (mean_log_amplitude + self.amplitude_scatter * rng.standard_normal()))
        regime = int(rng.choice(3, p=np.asarray(self.fractions, float)))
        if regime == 0:
            return ModeSignal(sigma, 1.0 / log_uniform(*self.period_range), 0.0)
        if regime == 1:
            return ModeSignal(sigma, 0.0, 1.0 / (np.pi * log_uniform(*self.period_range)))
        nu = 1.0 / log_uniform(*self.period_range)
        q = log_uniform(*self.q_range)
        return ModeSignal(sigma, nu, nu / np.sqrt(q**2 - 0.25))


@dataclass(frozen=True)
class AmplitudeRelation:
    """log A = log A₀ + b log(νmax/µHz) + c log(Teff/5934 K) + N(0, σ²), A in relative flux."""

    log_a0: float = float(np.log10(860e-6))
    slope: float = -0.71
    teff_exponent: float = -0.8
    scatter: float = 0.1

    def mean_log(self, numax, teff) -> np.ndarray:
        """Mean log10 amplitude at νmax [d⁻¹] and Teff [K]."""
        nu = per_day_to_microhertz(np.asarray(numax, float))
        return (self.log_a0 + self.slope * np.log10(nu)
                + self.teff_exponent * np.log10(np.asarray(teff, float) / TEFF_KEPLER_BAND))

    def sample(self, numax, teff, rng) -> np.ndarray:
        mean = self.mean_log(numax, teff)
        return 10 ** (mean + self.scatter * rng.standard_normal(np.shape(mean)))

    def log_prob(self, amplitude, numax, teff) -> np.ndarray:
        """log density of log10 A (Gaussian), the term the population likelihood will learn from."""
        r = (np.log10(amplitude) - self.mean_log(numax, teff)) / self.scatter
        return -0.5 * r**2 - np.log(self.scatter * np.sqrt(2 * np.pi))


AMPLITUDES = {"kepler": AmplitudeRelation(),                          # Mosser et al. (2012), the module docstring's
              "dr4": AmplitudeRelation(log_a0=float(np.log10(5.0e-3)), slope=-0.69, scatter=0.09)}   # study 131


@dataclass(frozen=True)
class PopulationModel:
    """Hyperparameters of the population half, and its sampler (module docstring)."""

    hyper: Hyperparameters
    log_l_range: tuple = (2.5, 4.3)
    tau3: float = float(np.log10(4000.0) - LOG_TEFF_SUN)
    beta: float = -0.058
    sig_tau: float = 0.006
    anchor_fraction: float = 0.02
    class_weights: dict = field(default_factory=lambda: dict(REALISTIC_CLASS_WEIGHTS))
    amplitude: AmplitudeRelation = field(default_factory=AmplitudeRelation)
    mode: ModePopulation = field(default_factory=ModePopulation)
    template: bool = False          # every star's signal the nested template at its own νmax and Δν (T1's model)
    metallicity: bool = False       # each star's [Fe/H], its mass's dependence on it, and its measurement (below)
    feh_mean: float = -0.2          # [Fe/H] at log L = 3
    feh_l_slope: float = -0.1       # its change per dex of L (Galactic structure and selection: luminous giants poorer)
    feh_sd: float = 0.3
    mass_feh_slope: float = 0.36    # d log M / d[Fe/H] at fixed L and T_eff (lab notebook A31, the forecast's isochrones)
    feh_error: float = 0.1          # the catalogue's error on [Fe/H] (A47's expectation for DR4)
    feh_offset: float = 0.0         # the catalogue's shared offset
    feh_terms: tuple = (0.0, 0.0)   # γ: the relations' terms in [Fe/H] (0: the textbook law)
    lsp_fraction: float = 0.0       # with ``template``, the share of stars with a long secondary period (T1.13)
    lsp_ratio: tuple = (0.5, 10.0)  # its rms over the oscillation's, log-uniform (A45: often larger than the pulsation)
    lsp_period: tuple = T1_V1.lsp_period_core   # d, log-uniform: the model's LSP prior (``stars.seismic_prior``)
    lsp_quality: tuple = T1_V1.lsp_q_core
    t1_list: bool = False           # ℓ, G, ϖ/σ_ϖ and each star's errors from T1's list (module docstring; audit B3c)
    large_amplitudes: bool = False  # T1's share of large-amplitude stars (module docstring)
    large_amplitude_slope: float = -0.71
    t1_table: str = "dr3"           # T1's population from the December list ("dr3") or DR4's candidates ("dr4")

    def __post_init__(self):
        unknown = set(self.class_weights) - set(SIMULATED_CLASSES)
        if unknown:
            raise ValueError(f"unknown classes {sorted(unknown)}; known: {SIMULATED_CLASSES}")
        w = np.array([self.class_weights.get(c, 0.0) for c in SIMULATED_CLASSES], float)
        if np.any(w < 0) or w.sum() <= 0:
            raise ValueError("class weights must be non-negative and not all zero")

    @property
    def class_probabilities(self) -> np.ndarray:
        w = np.array([self.class_weights.get(c, 0.0) for c in SIMULATED_CLASSES], float)
        return w / w.sum()

    def sample(self, n: int, rng) -> dict:
        """Physics, Gaia measurements, class and amplitude of n stars (arrays of length n)."""
        h = self.hyper
        if self.t1_table not in ("dr3", "dr4"):
            raise ValueError(f"t1_table {self.t1_table!r}: 'dr3' or 'dr4'")
        dr4 = self.t1_table == "dr4"
        if self.t1_list or self.large_amplitudes:
            from . import t1_list_table as table
            rms = table                 # the large-amplitude stars' rms law (DR3's LPVs)
            if dr4:
                from . import t1_dr4_table as table
            edges = np.asarray(table.LOG_L_EDGES, float)
        if self.t1_list:
            density = np.asarray(table.DENSITY, float)
            k = rng.choice(density.size, n, p=density / density.sum())
            l = rng.uniform(edges[k], edges[k + 1])
        else:
            l = rng.uniform(*self.log_l_range, n)
        if self.t1_list and dr4:        # DR4's branch: its ridge and width in the star's bin (module docstring)
            tau = (np.asarray(table.TAU_RIDGE, float)[k] - LOG_TEFF_SUN
                   + np.asarray(table.TAU_WIDTH, float)[k] * rng.standard_normal(n))
        else:
            tau = self.tau3 + self.beta * (l - 3.0) + rng.normal(0.0, self.sig_tau, n)
        m = rng.normal(h.mu_M, h.sig_M, n)
        feh = np.zeros(n)
        if self.metallicity:            # [Fe/H] along l; the mass shifted by it at fixed L and T_eff
            mean_feh = self.feh_mean + self.feh_l_slope * (l - 3.0)
            feh = mean_feh + rng.normal(0.0, self.feh_sd, n)
            m = m + self.mass_feh_slope * (feh - self.feh_mean)     # the star's [Fe/H] itself, at fixed L and T_eff
        x = np.stack([m, l, tau], 1)
        e = rng.normal(0.0, 1.0, (n, 2)) * np.asarray(h.s)
        y = x @ A.T + B0 + np.asarray(h.f) + e + np.outer(feh, self.feh_terms)
        outlier = rng.random(n) < h.eta
        extra = {}
        if self.t1_list and dr4:        # a DR4 donor's G, thermometer errors and extinction at the star's luminosity
            pick = np.asarray(table.DONORS, float)[k, rng.integers(0, len(table.DONORS[0]), n)]
            sl, st, rho = pick[:, 1], pick[:, 2], pick[:, 3]
            R = np.zeros((n, 3, 3))
            R[:, 0, 0], R[:, 1, 1], R[:, 2, 2] = sl**2, st**2, self.feh_error**2
            R[:, 0, 1] = R[:, 1, 0] = rho * sl * st
            z = rng.standard_normal((n, 2))
            L_obs = l + sl * z[:, 0] + outlier * rng.normal(0.0, SIG_OUT, n)
            T_obs = tau + st * (rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1])
            extra = {"G": pick[:, 0], "parallax_snr": 0.8686 / sl, "R_obs": R,
                     "reddening": table.REDDENING_PER_A0 * pick[:, 4]}
        elif self.t1_list:              # the list's G and parallax quality at the star's luminosity, its own errors
            pairs = np.asarray(table.PAIRS, float)
            pick = pairs[k, rng.integers(0, pairs.shape[1], n)]
            snr = pick[:, 1] * DR4_PARALLAX_ERROR_FACTOR
            sl = np.sqrt((0.8686 / snr) ** 2 + L_ERROR_FLOOR**2)
            R = np.zeros((n, 3, 3))
            R[:, 0, 0], R[:, 1, 1], R[:, 2, 2] = sl**2, T_ERROR**2, self.feh_error**2
            R[:, 0, 1] = R[:, 1, 0] = LT_CORRELATION * sl * T_ERROR
            z = rng.standard_normal((n, 2))
            e_l = sl * z[:, 0]
            e_t = T_ERROR * (LT_CORRELATION * z[:, 0] + np.sqrt(1 - LT_CORRELATION**2) * z[:, 1])
            L_obs = l + e_l + outlier * rng.normal(0.0, SIG_OUT, n)
            T_obs = tau + e_t
            extra = {"G": pick[:, 0], "parallax_snr": snr, "R_obs": R}
        else:
            L_obs = l + rng.normal(0.0, SIG_L, n) + outlier * rng.normal(0.0, SIG_OUT, n)
            T_obs = tau + rng.normal(0.0, SIG_T, n)
        anchor = rng.random(n) < self.anchor_fraction
        M_obs = np.where(anchor, m + rng.normal(0.0, SIG_A, n), np.nan)
        numax, dnu = 10 ** y[:, 0], 10 ** y[:, 1]
        teff = 10 ** (tau + LOG_TEFF_SUN)
        cls = np.array(SIMULATED_CLASSES, object)[rng.choice(len(SIMULATED_CLASSES), n,
                                                              p=self.class_probabilities)]
        feh_obs = (feh + self.feh_offset + rng.normal(0.0, self.feh_error, n)) if self.metallicity else \
            np.full(n, np.nan)
        amplitude = self.amplitude.sample(numax, teff, rng)
        if self.large_amplitudes:       # T1's S/N mix: a share of large-amplitude stars per luminosity bin
            b = np.clip(np.searchsorted(edges, l, side="right") - 1, 0, edges.size - 2)
            share = np.asarray(table.LARGE, float) if dr4 else np.asarray(table.VARIABLE, float) * table.LPV_SHARE
            big = rng.random(n) < share[b]
            if dr4:                     # DR4's power law above its smallest rms (``t1_dr4_table``)
                loud = table.LPV_RMS_MIN * (1.0 - rng.random(n)) ** (-1.0 / table.LPV_RMS_INDEX)
            else:
                loud = 10 ** (rms.LPV_LOG_RMS_MEDIAN + self.large_amplitude_slope * np.log10(numax / NUMAX_REF)
                              + rms.LPV_LOG_RMS_SD * rng.standard_normal(n))
            amplitude = np.where(big, loud, amplitude)
            extra["large_amplitude"] = big
        return dict(m=m, l=l, tau=tau, feh=feh, feh_obs=feh_obs, eps=e, numax=numax, dnu=dnu, teff=teff, outlier=outlier,
                    L_obs=L_obs, T_obs=T_obs, anchor=anchor, M_obs=M_obs, variability_class=cls,
                    amplitude=amplitude, logy=y, **extra)

    def signal(self, star: dict, rng):
        """The ``waveforms`` signal of one star (a row of :meth:`sample`), drawing its class
        parameters: with ``template``, every star the nested template at its own νmax and Δν, Q ~ logU(5, 100) and
        the shape s ~ U(0, 1) (T1's model), a share ``lsp_fraction`` with an LSP (its rms a log-uniform multiple of the
        oscillation's, its period and quality log-uniform over the model's prior); otherwise Q ~ logU(5, 100) for solar-like modes; the ``ModePopulation`` for ``mode``;
        for the misspecified classes, frequencies logU over periods 5–500 d for ``sinusoid``,
        periods logU(50, 1000) d and 3× the amplitude for ``long_period``, with a coherent
        component half of the time."""
        cls = star["variability_class"]
        amp = float(star["amplitude"])

        def log_uniform(lo, hi):
            return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

        if self.template:               # T1's one family: the nested template at the star's own νmax and Δν
            from ..simulation.waveforms import NestedTemplateSignal
            numax = float(star["numax"])
            lsp = {}
            if self.lsp_fraction > 0 and rng.random() < self.lsp_fraction:
                lsp = {"lsp_sigma": amp * log_uniform(*self.lsp_ratio), "lsp_period": log_uniform(*self.lsp_period),
                       "lsp_quality": log_uniform(*self.lsp_quality)}
            return NestedTemplateSignal(amplitude=amp, frequency=numax, linewidth=numax / log_uniform(5.0, 100.0),
                                        shape=float(rng.uniform(0.0, 1.0)),
                                        dnu_factor=float(star["dnu"]) / large_separation(numax), **lsp)

        if cls == "solar_like":
            numax = float(star["numax"])
            q = log_uniform(5.0, 100.0)
            return SolarLikeSignal(SolarLikeStar(numax=numax, amp=amp, Q=q,
                                                 dnu_factor=float(star["dnu"]) / large_separation(numax)))
        if cls == "mode":
            return self.mode.draw(float(self.amplitude.mean_log(star["numax"], star["teff"])), rng)
        if cls == "sinusoid":
            k = int(rng.integers(1, 4))
            return SinusoidSignal(frequencies=[1.0 / log_uniform(5.0, 500.0) for _ in range(k)],
                                  amplitudes=amp * rng.uniform(0.5, 2.0, k),
                                  phases=rng.uniform(0, 2 * np.pi, k))
        if cls == "long_period":
            period = log_uniform(50.0, 1000.0)
            coherent = rng.random() < 0.5
            return LongPeriodSignal(sigma=3 * amp, period=period,
                                    sinusoid_frequency=1.0 / (period * rng.uniform(5, 10))
                                    if coherent else np.nan,
                                    sinusoid_amplitude=3 * amp if coherent else 0.0,
                                    sinusoid_phase=rng.uniform(0, 2 * np.pi))
        return ConstantSignal()


def default_population(**kw) -> PopulationModel:
    """The toy population of the hierarchical study (``simulate_physics`` defaults) as a model."""
    hyper = Hyperparameters(mu_M=float(np.log10(1.2)), sig_M=0.08, f=np.array([0.05, -0.02]),
                            s=np.array([0.015, 0.008]), eta=0.05)
    return PopulationModel(hyper, **kw)


def numax_range_microhertz(model: PopulationModel) -> tuple[float, float]:
    """Approximate νmax range [µHz] of a population (at its mean mass and branch temperature)."""
    out = []
    for l in model.log_l_range:
        tau = model.tau3 + model.beta * (l - 3.0)
        y = A[0] @ np.array([model.hyper.mu_M, l, tau]) + B0[0] + model.hyper.f[0]
        out.append(float(per_day_to_microhertz(10**y)))
    return min(out), max(out)

