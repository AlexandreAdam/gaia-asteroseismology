"""T1's prior on a star's seismic parameters, in one place: what the networks are trained under and what the per-star
stage's interim prior is built from (PLAN T1.22; the model book's "The prior, in one place").

Two readers, one definition. The training prior (``simulation.template_prior.TemplatePrior.from_seismic``) draws each
parameter's coordinate φ from e^{−|φ|⁴}: flat over a **core** (φ ∈ [−1, 1]) with smooth shoulders. The per-star stage
(``star_inference.star_stage``, NPE-IS's ``amortized.importance_terms.Box``, the grid's LSP integral
``star_inference.lsp_marginal.LSPPrior.from_seismic``) takes a uniform interim prior over a **support** that contains
the core. Both are derived from a ``SeismicPrior``, never written twice:

    template   A ∈ [A_lo, A_hi] (cut at A_cap),  P = 1/ν_c ∈ [P_lo, P_hi],  Q ∈ [Q_lo, Q_hi],  n = ν_c/Δν ∈ [n_lo, n_hi],
               s ∈ [0, 1];
    stage      x = log₁₀ ν_c ∈ [x_lo, x_hi] (the core and part of its shoulders),  u = log₁₀ n over n's core,
               Q ∈ [Q_lo, Q_hi];
    LSP        σ_L ∈ [σ_lo, σ_hi] (cut at σ_cap),  P_L ∈ [P_L,lo, P_L,hi],  Q_L ∈ [Q_L,lo, Q_L,hi], the same core in both.

**The LSP's edge tied to ν_c** (``lsp_cycles`` = K > 0; A61's decision T1.6L (f)). An LSP lasts many oscillation cycles
(OGLE's sequence D: 17 at the 5th percentile, 127 at the median), and an LSP that the prior excludes is taken by the
oscillation term instead (A61: capture five to seven times more often below the prior's edge). So the LSP's shortest
period follows the star's own ν_c,

    P_L ≥ P_min(ν_c) = clip(K / ν_c, P_clip,lo, P_clip,hi),   i.e.   log₁₀ ν_L ≤ t(x) = clip(x − log₁₀ K, −log₁₀ P_clip,hi,
    −log₁₀ P_clip,lo),

never shorter than P_clip,lo (the core's own edge) and never longer than P_clip,hi (so 1/P_clip,hi … 1/P_L,hi always
remains, for the most luminous stars). In training ν_L is redrawn until it passes (``TemplatePrior``), so ν_c's
marginal is unchanged; in the stage the LSP's prior is uniform over the allowed region **normalized at each x**,

    p(z_L | x) = 1[log₁₀ ν_L ≤ t(x)] / (Δσ · V_ν(x) · ΔQ_L),   V_ν(x) = t(x) − log₁₀(1/P_L,hi),

so that no ν_c is favoured by how much LSP room it leaves. Ties two parts of θ to each other, nothing to the star.

**Versions** (``PRIORS``): ``t1-v1``, the prior every run used until 2026-12-03 (the default everywhere: the gold
references, the bright grid, studies 62 and 95); ``t1-dr4``, T1's domain from log L 2.0 (2026-12-02): ν_c's core to
2 d⁻¹ (DR4's candidates' scaling ν_max to ~16 µHz at their 99th percentile), the stage's x to 2.5 d⁻¹, and the LSP's
core from 30 d with K = 10 (at least ten oscillation cycles). A run names its version (``--prior``, required: no task
picks one for it, 2026-12-05); a change of any number is a new version. The classes' own defaults (``TemplatePrior()``,
``LSPPrior()``, ``GridPriors()``) are ``T1_V1``'s fields, for the library and its tests; tasks build from a version.

Symbols
-------
=====================  ==========  ===============================================================================
code                   math        meaning
=====================  ==========  ===============================================================================
``amplitude_core``     A_lo, A_hi  the core of the total rms [relative flux]
``amplitude_cap``      A_cap       its shoulder's cut
``period_core``        P_lo, P_hi  the core of 1/ν_c [d]
``q_core``             Q_lo, Q_hi  the core of the central mode's quality (Q = ½ at φ = −∞ in training)
``orders_core``        n_lo, n_hi  the core of n = ν_c/Δν
``core_x``             —           ν_c's core in x = log₁₀ ν_c [log₁₀ d⁻¹]
``stage_x``            x_lo, x_hi  the stage's support of x = log₁₀ ν_c [log₁₀ d⁻¹]
``lsp_sigma_core``     σ_lo, σ_hi  the LSP's rms [relative flux]
``lsp_sigma_cap``      σ_cap       its shoulder's cut
``lsp_period_core``    P_L         the LSP's period [d]
``lsp_q_core``         Q_L         the LSP's quality
``lsp_cycles``         K           P_L ≥ K/ν_c (0: no edge tied to ν_c)
``lsp_period_clip``    P_clip      the range P_min(ν_c) is clipped to [d]
``t``                  t(x)        the largest log₁₀ ν_L allowed at x
=====================  ==========  ===============================================================================

Reference: the model and the code (notes/model), Chapter B9, "The training prior", and Chapter B6, "T1's two
networks"; the lab notebook (notes/lab_notebook), Chapter A61, "Decisions" (the LSP's edge with ν_max).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SeismicPrior:
    """One version of T1's seismic prior (module docstring)."""

    name: str
    amplitude_core: tuple = (1e-5, 0.3)
    amplitude_cap: float = 0.5
    period_core: tuple = (2.0, 1000.0)
    q_core: tuple = (0.5, 1e4)
    orders_core: tuple = (1.2, 15.0)
    stage_x: tuple = (-3.6, 0.3)
    lsp_sigma_core: tuple = (1e-4, 0.5)
    lsp_sigma_cap: float = 1.0
    lsp_period_core: tuple = (300.0, 2000.0)
    lsp_q_core: tuple = (1.0, 30.0)
    lsp_cycles: float = 0.0
    lsp_period_clip: tuple = (300.0, 1000.0)

    def __post_init__(self):
        core_x = self.core_x
        if not (self.stage_x[0] <= core_x[0] and self.stage_x[1] >= core_x[1] - 1e-12):
            raise ValueError(f"{self.name}: the stage's x {self.stage_x} must contain ν_c's core {core_x}")
        lo, hi = self.lsp_period_clip
        if self.lsp_cycles < 0 or not (self.lsp_period_core[0] <= lo < hi < self.lsp_period_core[1]):
            raise ValueError(f"{self.name}: K ≥ 0 and P_L,lo ≤ P_clip,lo < P_clip,hi < P_L,hi")

    @property
    def core_x(self) -> tuple:
        """ν_c's core in x = log₁₀ ν_c [log₁₀ d⁻¹]: (log₁₀ 1/P_hi, log₁₀ 1/P_lo)."""
        return float(np.log10(1.0 / self.period_core[1])), float(np.log10(1.0 / self.period_core[0]))

    @property
    def stage_u(self) -> tuple:
        """The stage's support of u = log₁₀ n: n's core."""
        return float(np.log10(self.orders_core[0])), float(np.log10(self.orders_core[1]))

    @property
    def lsp_log_frequency_range(self) -> tuple:
        """The support of log₁₀ ν_L [log₁₀ d⁻¹]: the LSP's period core."""
        return float(np.log10(1.0 / self.lsp_period_core[1])), float(np.log10(1.0 / self.lsp_period_core[0]))

    def lsp_log_frequency_top(self, x) -> np.ndarray:
        """t(x): the largest log₁₀ ν_L allowed at x = log₁₀ ν_c (module docstring); the support's top without an edge."""
        return lsp_log_frequency_top(x, self.lsp_cycles, self.lsp_period_clip, self.lsp_period_core)

    def lsp_log_frequency_width(self, x) -> np.ndarray:
        """V_ν(x): the allowed width of log₁₀ ν_L at x."""
        return self.lsp_log_frequency_top(x) - self.lsp_log_frequency_range[0]


def lsp_log_frequency_top(x, cycles: float, period_clip, period_core) -> np.ndarray:
    """t(x) for an edge of ``cycles`` = K (0: none, the core's top), clipped to ``period_clip`` [d] (module docstring)."""
    x = np.asarray(x, float)
    if not cycles:
        return np.full(x.shape, np.log10(1.0 / period_core[0]))
    lo, hi = period_clip
    return np.clip(x - np.log10(cycles), np.log10(1.0 / hi), np.log10(1.0 / lo))


T1_V1 = SeismicPrior("t1-v1")
T1_DR4 = SeismicPrior("t1-dr4", period_core=(0.5, 1000.0), stage_x=(-3.6, 0.4), lsp_period_core=(30.0, 2000.0),
                      lsp_cycles=10.0, lsp_period_clip=(30.0, 1000.0))
PRIORS = {p.name: p for p in (T1_V1, T1_DR4)}


def seismic_prior(name: str) -> SeismicPrior:
    """The version ``name`` (``PRIORS``). No default: every run names its prior (decision 3 of
    design/single_source_of_truth.md, 2026-12-05); runs made before name ``t1-v1``."""
    if not name:
        raise ValueError(f"every run names its prior (--prior): one of {sorted(PRIORS)}; runs before 2026-12-03 used t1-v1")
    if name not in PRIORS:
        raise ValueError(f"prior {name!r}: one of {sorted(PRIORS)}")
    return PRIORS[name]
