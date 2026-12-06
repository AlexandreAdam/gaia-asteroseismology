"""The training prior of the nested template: broad draws of θ = (A, ν_c, Γ, s, c), and with ``lsp`` of a long
secondary period's (σ_L, ν_L, Q_L) (lab notebook A18, A45; M10.1a, T1.13).

The amortized design trains its networks on simulations drawn from a prior that must *contain* every population
fitted later, not resemble one (A18, "The prior: three distributions"). This module is that prior for the signal
of one star, the nested template of ``stars.solar_like`` (``simulation.waveforms.NestedTemplateSignal``):

    φ_A = (log₁₀ A − m_A)/h_A,              the total rms, reaching far below Gaia's noise, capped at A_cap;
    φ_ν = (log₁₀ ν_c − m_ν)/h_ν,            ν_c = 1/P, the central mode's natural frequency;
    φ_Q = (log₁₀(Q − ½) − m_Q)/h_Q,         Γ = ν_c / Q, from Q = ½ (red noise, at φ_Q = −∞) to near-coherent;
    s ~ U(s_lo, s_hi),                      the shape, one mode (0) to solar-like (1); [0, 1] by default,
                                            [0, 0] for the one-mode slice;
    φ_n = (log₁₀(n − 1) − m_n)/h_n,         n = ν_c/Δν, the orders between modes; n > 1 (the side modes at positive
                                            frequency) at φ_n = −∞; the template keeps c = ν_c/(n Δν_SR(ν_c));

each φ drawn from the super-Gaussian e^{−|φ|⁴} (``edges="soft"``, lab notebook A28, A30): a flat core over the
ranges below (φ ∈ [−1, 1]), smooth shoulders past them, and the physical limits (Q = ½, n = 1) at −∞. The amplitude's
shoulder is cut at A_cap (``amplitude_cap``), where no star of T1's domain reaches (A30): the flux model's limit, not a
physical one. m and h are the centre and half-width of each core in its coordinate (``coordinates``): the head's
coordinates are these (``amortized.parameters``), so the prior is e^{−|φ|⁴} in them. ``edges="box"`` keeps the earlier
prior, log-uniform A, P and Q on their ranges, for the studies that used it.

**The LSP** (``lsp=True``; T1.13's one model, the template plus an LSP in every star): an SHO term of rms σ_L, natural
frequency ν_L = 1/P_L and quality Q_L, drawn in the same way, e^{−|φ|⁴} in

    φ_σ = (log₁₀ σ_L − m_σ)/h_σ,   φ_L = (log₁₀ ν_L − m_L)/h_L,   φ_QL = (log₁₀(Q_L − ½) − m_QL)/h_QL,

their cores the interim prior's box (``star_inference.lsp_marginal.LSPPrior``: σ_L 10⁻⁴–0.5, reaching far below the
noise so that a star without an LSP is the corner of small σ_L; P_L 300–2000 d; Q_L 1–30), with soft shoulders rather
than walls (A28); σ_L's shoulder cut at ``lsp_sigma_cap`` as A's is, and Q_L in the template's coordinate of Q, its
limit ½ at −∞. Off by default: the template alone, as every head before T1.13's was trained.

**The version** (``from_seismic``): every range comes from ``stars.seismic_prior``, T1's one definition of the prior,
shared with the per-star stage's interim prior; ``TemplatePrior()`` is its ``t1-v1``. Its ``t1-dr4`` ties the LSP's
shortest period to ν_c, P_L ≥ clip(K/ν_c, …): ν_L is redrawn from its e^{−|φ|⁴} until it passes, so ν_c's marginal is
unchanged and the LSP's conditional is the core's shape truncated at the edge.

No scaling relation is in this prior: n does not follow Δν_SR or any law, so every Δν law the population may fit, the
one measured with *Kepler* included, lies inside it (A30, "the training prior covers every population").

Every draw is valid: n > 1 puts every side mode at a positive frequency (ν_c − Δν > 0), so no draw is rejected. The
super-Gaussian is drawn by rejection from the uniform on |φ| ≤ ``PHI_MAX`` (beyond it e^{−|φ|⁴} < 10⁻¹⁰), accepted with
probability e^{−|φ|⁴}. Draws do not depend on the star yet: the
population-synthesis prior (M10.1b) will tie them to L, T_eff and the Galaxy. There is no point mass at A = 0 or at
s ∈ {0, 1}: the classes are regions of θ (A18, "Classes as regions").

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``amplitude``       A           total rms of the signal [relative flux]
``frequency``       ν_c         natural frequency of the central mode [d⁻¹]
``linewidth``       Γ           its linewidth ν_c / Q [d⁻¹]
``shape``           s           how much of the solar-like template is present, 0 … 1
``dnu_factor``      c           Δν / Δν_SR(ν_c)
``amplitude_range``  A_lo, A_hi  range of A
``period_range``    P_lo, P_hi  range of 1/ν_c [d]
``q_range``         Q_lo, Q_hi  range of the central mode's quality factor
``orders_range``    n_lo, n_hi  the core of n = ν_c/Δν (φ_n = ∓1)
``amplitude_cap``   A_cap       the amplitude's shoulder cut [relative flux]
``edges``           —           "soft" (super-Gaussian shoulders) or "box" (log-uniform on the ranges)
``Q_LIMIT``         ½           the quality factor's physical limit
``Q_CORE_OFFSET``   —           Q − ½ at φ_Q = −1 when the range starts at the limit
``n``               n           orders between modes, ν_c/Δν
``shape_range``     s_lo, s_hi  range of s
``lsp``             —           draw a long secondary period too
``lsp_sigma_range``  —          the core of σ_L [relative flux]
``lsp_period_range``  —         the core of P_L = 1/ν_L [d]
``lsp_q_range``     —           the core of Q_L
``lsp_sigma_cap``   —           σ_L's shoulder cut [relative flux]
``lsp_cycles``      K           the LSP's period at least K/ν_c, clipped to ``lsp_period_clip`` (0: no edge; T1.22)
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B7, "The training data", and Chapter B2, "One family: the
nested template"; the lab notebook (notes/lab_notebook), Chapter A18, "What is inferred: one model, classes as regions",
and Chapter A30, "The Δν prior in orders".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..stars.seismic_prior import T1_V1
from ..stars.solar_like import large_separation
from .waveforms import NestedTemplateSignal

PARAMETERS = ("amplitude", "frequency", "linewidth", "shape", "dnu_factor")
LSP_PARAMETERS = ("lsp_sigma", "lsp_period", "lsp_quality")
ORDERS_EXPONENT = 4.0           # the super-Gaussian's p (A28)
PHI_MAX = 2.2
Q_LIMIT = 0.5                   # the quality factor's physical limit, at φ_Q = −∞
Q_CORE_OFFSET = 0.5             # Q − ½ at φ_Q = −1 (Q = 1) when the range starts at the limit
EDGES = ("soft", "box")


def super_gaussian(rng, n: int, p: float = ORDERS_EXPONENT) -> np.ndarray:
    """n draws of φ ~ e^{−|φ|^p} (module docstring)."""
    out = np.empty(0)
    while out.size < n:
        phi = rng.uniform(-PHI_MAX, PHI_MAX, 2 * (n - out.size) + 16)
        out = np.concatenate([out, phi[rng.random(phi.size) < np.exp(-np.abs(phi) ** p)]])
    return out[:n]


def super_gaussian_upto(rng, n: int, upper: float, p: float = ORDERS_EXPONENT) -> np.ndarray:
    """n draws of φ ~ e^{−|φ|^p} truncated at φ ≤ ``upper``."""
    out = np.empty(0)
    while out.size < n:
        phi = super_gaussian(rng, 2 * (n - out.size) + 16, p)
        out = np.concatenate([out, phi[phi <= upper]])
    return out[:n]


def log_range(lo, hi) -> tuple:
    """(m, h): the centre and half-width of [log₁₀ lo, log₁₀ hi]."""
    a, b = np.log10(lo), np.log10(hi)
    return float((a + b) / 2), float((b - a) / 2)


def orders_coordinate(orders_range) -> tuple:
    """(m_n, h_n): the centre and half-width of u = log₁₀(n − 1) over the core of n."""
    a, b = np.log10(orders_range[0] - 1.0), np.log10(orders_range[1] - 1.0)
    return float((a + b) / 2), float((b - a) / 2)


@dataclass(frozen=True)
class TemplatePrior:
    """The training prior of the nested template (module docstring)."""

    amplitude_range: tuple = T1_V1.amplitude_core          # the defaults: ``stars.seismic_prior``'s t1-v1
    period_range: tuple = T1_V1.period_core
    q_range: tuple = T1_V1.q_core
    orders_range: tuple = T1_V1.orders_core
    shape_range: tuple = (0.0, 1.0)
    amplitude_cap: float = T1_V1.amplitude_cap
    edges: str = "soft"
    lsp: bool = False
    lsp_sigma_range: tuple = T1_V1.lsp_sigma_core
    lsp_period_range: tuple = T1_V1.lsp_period_core
    lsp_q_range: tuple = T1_V1.lsp_q_core
    lsp_sigma_cap: float = T1_V1.lsp_sigma_cap
    lsp_cycles: float = T1_V1.lsp_cycles    # P_L ≥ K/ν_c (0: no edge tied to ν_c)
    lsp_period_clip: tuple = T1_V1.lsp_period_clip

    @classmethod
    def from_seismic(cls, prior, lsp: bool = False, **overrides) -> TemplatePrior:
        """The training prior of a ``stars.seismic_prior.SeismicPrior`` version (T1's one definition); ``overrides``:
        fields that are not the version's (``shape_range``, ``edges``: the one-mode slice, the box's edges)."""
        return cls(**overrides, amplitude_range=tuple(prior.amplitude_core), period_range=tuple(prior.period_core),
                   q_range=tuple(prior.q_core), orders_range=tuple(prior.orders_core),
                   amplitude_cap=prior.amplitude_cap, lsp=lsp, lsp_sigma_range=tuple(prior.lsp_sigma_core),
                   lsp_period_range=tuple(prior.lsp_period_core), lsp_q_range=tuple(prior.lsp_q_core),
                   lsp_sigma_cap=prior.lsp_sigma_cap, lsp_cycles=prior.lsp_cycles,
                   lsp_period_clip=tuple(prior.lsp_period_clip))

    def __post_init__(self):
        a, p, q = self.amplitude_range, self.period_range, self.q_range
        n = self.orders_range
        if not (0 < a[0] < a[1] and 0 < p[0] < p[1] and 0.5 <= q[0] < q[1] and 1 < n[0] < n[1]
                and 0 <= self.shape_range[0] <= self.shape_range[1] <= 1):
            raise ValueError("need 0 < A_lo < A_hi, 0 < P_lo < P_hi, ½ ≤ Q_lo < Q_hi, 1 < n_lo < n_hi, 0 ≤ s_lo ≤ s_hi ≤ 1")
        for lo, hi in (self.lsp_sigma_range, self.lsp_period_range, self.lsp_q_range):
            if not 0 < lo < hi:
                raise ValueError("the LSP's ranges need 0 < lo < hi")
        if not (self.lsp_q_range[0] > Q_LIMIT and self.lsp_sigma_cap >= self.lsp_sigma_range[1]):
            raise ValueError("the LSP's Q above ½; its σ cap at or above its range")
        if self.edges not in EDGES or not self.amplitude_cap >= a[1]:
            raise ValueError(f"edges one of {EDGES}; the amplitude's cap at or above its range")

    def coordinates(self) -> dict:
        """(m, h) of each bounded parameter's coordinate (module docstring): the head's (``amortized.parameters``)."""
        p_lo, p_hi = self.period_range
        out = {"amplitude": log_range(*self.amplitude_range), "frequency": log_range(1.0 / p_hi, 1.0 / p_lo),
               "linewidth": log_range(max(self.q_range[0] - Q_LIMIT, Q_CORE_OFFSET), self.q_range[1] - Q_LIMIT),
               "dnu_factor": orders_coordinate(self.orders_range)}
        if self.lsp:                         # the head's names: lsp_frequency is ν_L = 1/P_L
            l_lo, l_hi = self.lsp_period_range
            out.update(lsp_sigma=log_range(*self.lsp_sigma_range), lsp_frequency=log_range(1.0 / l_hi, 1.0 / l_lo),
                       lsp_quality=log_range(self.lsp_q_range[0] - Q_LIMIT, self.lsp_q_range[1] - Q_LIMIT))
        return out

    def amplitude_upper(self) -> float:
        """φ_A at the amplitude's cap."""
        m, h = self.coordinates()["amplitude"]
        return float((np.log10(self.amplitude_cap) - m) / h)

    def lsp_sigma_upper(self) -> float:
        """φ_σ at σ_L's cap."""
        m, h = self.coordinates()["lsp_sigma"]
        return float((np.log10(self.lsp_sigma_cap) - m) / h)

    def sample(self, n: int, rng) -> dict:
        """n draws, as arrays named by ``PARAMETERS`` (and ``LSP_PARAMETERS`` with ``lsp``)."""
        def log_uniform(lo, hi):
            return np.exp(rng.uniform(np.log(lo), np.log(hi), n))

        co = self.coordinates()
        if self.edges == "box":
            amplitude = log_uniform(*self.amplitude_range)
            frequency = 1.0 / log_uniform(*self.period_range)
            q = log_uniform(*self.q_range)
        else:
            (ma, ha), (mf, hf), (mq, hq) = co["amplitude"], co["frequency"], co["linewidth"]
            amplitude = 10 ** (ma + ha * super_gaussian_upto(rng, n, self.amplitude_upper()))
            frequency = 10 ** (mf + hf * super_gaussian(rng, n))
            q = Q_LIMIT + 10 ** (mq + hq * super_gaussian(rng, n))
        shape = rng.uniform(*self.shape_range, n)
        m, h = co["dnu_factor"]
        orders = 1.0 + 10 ** (m + h * super_gaussian(rng, n))
        dnu_factor = frequency / (orders * large_separation(frequency))
        out = dict(amplitude=amplitude, frequency=frequency, linewidth=frequency / q, shape=shape,
                   dnu_factor=dnu_factor)
        if self.lsp:                         # drawn after the template's, so that its draws are unchanged
            if self.edges == "box":
                sig, nu, ql = (log_uniform(*self.lsp_sigma_range), 1.0 / log_uniform(*self.lsp_period_range),
                               log_uniform(*self.lsp_q_range))
            else:
                (ms, hs), (ml, hl), (mq, hq) = (co[k] for k in ("lsp_sigma", "lsp_frequency", "lsp_quality"))
                sig = 10 ** (ms + hs * super_gaussian_upto(rng, n, self.lsp_sigma_upper()))
                nu = 10 ** (ml + hl * super_gaussian(rng, n))
                if self.lsp_cycles:          # ν_L redrawn below the edge tied to ν_c: ν_c's marginal unchanged
                    from ..stars.seismic_prior import lsp_log_frequency_top
                    top = lsp_log_frequency_top(np.log10(frequency), self.lsp_cycles, self.lsp_period_clip,
                                                self.lsp_period_range)
                    bad = np.log10(nu) > top
                    while bad.any():
                        nu[bad] = 10 ** (ml + hl * super_gaussian(rng, int(bad.sum())))
                        bad = np.log10(nu) > top
                ql = Q_LIMIT + 10 ** (mq + hq * super_gaussian(rng, n))
            out.update(lsp_sigma=sig, lsp_period=1.0 / nu, lsp_quality=ql)
        return out

    def draw(self, rng) -> NestedTemplateSignal:
        """One signal from the prior."""
        theta = {k: float(v[0]) for k, v in self.sample(1, rng).items()}
        return NestedTemplateSignal(**theta)
