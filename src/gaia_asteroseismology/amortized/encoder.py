"""The star encoder: a standard pre-norm transformer over a star's epochs, one summary vector out (M10.4; A18).

The core is deliberately standard; what is specific to Gaia is only how the inputs enter it.

**Inputs** (``stream.pack``, one star): rows k = 1…n with Δt_k (float64), values v_k (``stream.VALUE_FEATURES``),
a mask, and the star's context c (``stream.CONTEXT``).

**Epoch tokens.** Relative time by random Fourier features at fixed frequencies f_j, log-uniform in [f_min, f_max]
(drawn once from ``key``, not trained),

    φ_k = (sin 2π f_j Δt_k, cos 2π f_j Δt_k)_{j=1…F},

with the phases 2π f_j Δt_k computed in float64 (they reach ~10⁵ rad) and only the features cast to float32. The
values enter through ``token_features`` (the one place where flux is rescaled), in one of two ways (``inputs``):
"raw", asinh(y/σ), asinh(y/y₀), log10 σ, flags, scan angle; or "mixture" (lab notebook A29), the row's Z score through
the star's per-band outlier mixture and its outlier responsibility (``input_mixture``) in place of the two asinh, the
bands' centres and scales entering the context instead. The token is

    h_k = W_e [φ_k, u(v_k)] + b_e ∈ ℝ^D.

There is no positional index: the rows are a set, ordered only by their times, so the encoder is invariant to the
order of the rows and to padding (tests).

**The star token.** Absolute information (magnitude, colour, L, T_eff, sky position, number of
rows) enters once, as an extra token h_0 = MLP(u_c(c)) + e_star prepended to the epoch tokens (``context_features``).
With "mixture" inputs the context also has, per band, a presence flag, log₁₀ s_b, asinh(s_b/σ̃_b) and asinh(μ_b/σ̃_b)
(σ̃_b the band's median error), so the map from the rows is invertible. It attends to every epoch and every epoch to
it, so the star's properties reach every layer. With ``context="rows"`` (T1.22, 2026-12-03) the star token carries the
standardized log n alone: the training prior draws θ without regard to the star (no scaling relation), so G, colour, L
and T_eff carry no information on θ in training and lie off its range on DR4, and the sky position adds nothing the
rows' Δt and ψ do not give while inviting the simulator's sky-dependent details; n stays, since attention averages over
the rows and loses their count. ``band_flags=False`` drops the three band flags from the tokens (constant in a G-only
network); time is read from the rows' intervals only (no start time: the signal is stationary and the instrument's time-dependent effects are corrected
at the input, lab notebook A27).

**The periodogram's peaks** (``periodogram`` = k > 0; the student's suggestion, 2026-11-30, lab notebook A54): the
comb of alias peaks the likelihood resolves and the network must otherwise infer from ~100 noisy rows is handed to it.
Each star's generalized Lomb–Scargle periodogram (Zechmeister & Kürster 2009: weights w_k = 1/σ_k² on the G rows, a
floating mean) on a fixed linear grid of ``periodogram_n`` frequencies from 2.5 × 10⁻⁴ d⁻¹ (the LSP's periods) to
``periodogram_max`` (by default ``PERIODOGRAM_RANGE``'s 0.6 d⁻¹ in 2048 points; T1.22's networks 2.4 d⁻¹ in 8192, ν_max to
~25 µHz, as T1's domain since 2026-12-02 needs; a step near 0.6/T for DR4's baseline T in both),

    p(f) = (SS·YC² + CC·YS² − 2 CS·YC·YS) / (YY (CC SS − CS²)) ∈ [0, 1],

with YC = Σ w ỹ cos 2πfΔt, CC = Σ w cos² − (Σ w cos)², … (ỹ the weighted-centred values, Σ w = 1), and its k highest
local maxima, by power, each refined between grid points by the parabola through its three, enter the context as 3k
features: (log₁₀ f − c_f)/s_f, p and log(p/(1 − p))/4 (zeros for a
missing peak). **The sums** (Σ w e^{iφ}, Σ w ỹ e^{iφ} and Σ w e^{2iφ}, φ = 2πfΔt, which give C, S, YC, YS, CC, SS and
CS) are a type-1 non-uniform FFT on the linear grid f = f₀ + k Δf: with θ_j = 2πΔf Δt_j,

    Σ_j c_j e^{2πi f_k Δt_j} = Σ_j (c_j e^{2πi f₀ Δt_j}) e^{i k θ_j},

computed by Gaussian gridding (Greengard & Lee 2004; ``nufft_type1``): each row spread over ±8 points of a grid twice
the modes' number with the kernel e^{−θ²/4τ}, one FFT, and the kernel's transform divided out, the modes centred
(k = k′ + N/2) to keep that division small; the double-angle sums are the same at 2θ and 2f₀. O((n + N) log N) instead
of the direct n × N sums (``method="direct"``, kept for checks), matching them to ~10⁻⁸ relatively (tested). They also
go **straight to the head**, appended to the encoder's output beside z (no MLP between:
an MLP on a raw log f is smooth by construction, its spectral bias, while the head must place sharp mass on a peak):
per peak, ``PEAK_RFF`` pairs (sin, cos)(2π ω_j log₁₀ f) at fixed ω_j log-uniform over ``PEAK_OMEGA`` cycles per dex
(scales from 10⁻³ to 1 dex: a bright star's peak to the whole range), its p and its log-odds; so the summary the head
reads grows by k (2·``PEAK_RFF`` + 2). Computed from the rows the likelihood sees, so training, the per-star stage and every
method read the same features, with no gradient through them: in training by the loader's workers on the CPUs while
the GPU trains (``periodogram.py``, the same algorithm in NumPy, packed as ``batch["peaks"]``), at inference by
``encode`` itself on the device, all stars at once (the NUFFT's memory is a few grids a star).

**Blocks** (L of them, pre-norm): h ← h + MHA(LN h, mask), h ← h + MLP(LN h), with H heads and an MLP of width
r·D (GELU). Padded rows are masked as keys. **Summary**: z = W_s LN(h_0^{(L)}) ∈ ℝ^S, the star token's final state.
**The skip** (``skip`` = K > 0, lab notebook A29): the output is [z, g(u_c)] ∈ ℝ^{S+K}, g a small MLP of the context
features, so that the head reads the star's measured properties directly, not only through the summary.

**Size handles** (``EncoderConfig``): width D, depth L, heads H, MLP ratio r, number of frequencies F and the summary
size S. ``max_rows`` is the longest star accepted, chosen from Gaia DR4's sampling (study 19, 2026-11-14: on the nominal
scanning law at 20 000 positions, median 93 transits per position, 99.9th percentile 243, maximum 318, about 3 rows
per transit, so at most ~950 rows with no transit lost and ~630 among simulated stars): 1024. DR5 (twice the baseline) would double it. The cost of one star is
about 2 n P_block + 4 n² D L multiply-adds for P_block the parameters of the blocks (``flops_per_star``).

Every layer computes in float32 (the package enables float64 for the likelihood; the encoder asks for float32
explicitly), except the Fourier phases.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``width``           D           token width
``depth``           L           number of transformer blocks
``heads``           H           attention heads
``mlp_ratio``       r           MLP width / D
``n_frequencies``   F           Fourier frequencies of Δt (2F features)
``f_min, f_max``    —           range of the frequencies [d⁻¹]
``summary``         S           size of the summary vector z
``max_rows``        n_max       longest star accepted
``dt``              Δt_k        time since the star's first epoch [d]
``frequencies``     f_j         the Fourier frequencies [d⁻¹]
``inputs``          —           how the rows' values enter: "raw" or "mixture"
``skip``            K           size of the context's skip into the output (0: none)
``periodogram``     k           the periodogram's peaks in the context (0: none)
``periodogram_max``  —          the periodogram grid's top frequency [d⁻¹] (0.6 by default; T1.22's networks 2.4)
``periodogram_n``   N           its number of points (2048; T1.22's 8192: the same step, ~0.6/T)
``context``         —           what of the star enters: "star" (G, BP−RP, L, T_eff, sky, n) or "rows" (n only)
``band_flags``      —           the rows' band flags in the tokens (off in T1.22's G-only networks)
``p``               p(f)        the generalized Lomb–Scargle power at f
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B8, "The star encoder"; how it was chosen: the lab notebook (notes/lab_notebook),
Chapters A19 and A29.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .input_mixture import BANDS, star_inputs
from .periodogram import (
    NUFFT_HALF_WIDTH,
    NUFFT_OVERSAMPLING,
    PEAK_CENTRE,
    PEAK_SCALE,
    PERIODOGRAM_N,
    PERIODOGRAM_RANGE,
)
from .stream import CONTEXT, VALUE_FEATURES

F32 = jnp.float32
MAX_ROWS_DR4 = 1024

# Fixed rescalings of the context, so every feature is of order one (centres and scales from the default preset's
# stream, 2026-11-14; they need not be exact).
G_CENTRE, G_SCALE = 10.5, 2.0
BP_RP_CENTRE, BP_RP_SCALE = 1.5, 0.5
LOG_L_CENTRE, LOG_L_SCALE = 3.4, 0.7         # log10 L/L☉
LOG_TEFF_CENTRE, LOG_TEFF_SCALE = 3.58, 0.05
LOG_ROWS_CENTRE, LOG_ROWS_SCALE = 5.4, 0.5
Y_SCALE = 0.01                               # y₀, relative flux
LOG_SIGMA_CENTRE, LOG_SIGMA_SCALE = -2.4, 0.5
LOG_S_CENTRE, LOG_S_FLOOR = -2.5, 1e-5           # log10 of a band's scale s_b (mixture inputs)
INPUTS = ("raw", "mixture")
BAND_FLAG_COLUMNS = (3, 4, 5)                    # the band flags' columns in ``token_features`` / ``mixture_features``


@dataclass(frozen=True)
class EncoderConfig:
    """The encoder's size and inputs (module docstring)."""

    width: int = 128
    depth: int = 4
    heads: int = 4
    mlp_ratio: int = 4
    n_frequencies: int = 64
    f_min: float = 1.0 / 4000.0     # half the inverse of DR4's ~2000 d baseline
    f_max: float = 16.0             # beyond the 106 min field-of-view pairs (13.6 d⁻¹) and the 6 h spin
    summary: int = 128
    max_rows: int = MAX_ROWS_DR4
    inputs: str = "raw"             # "raw" or "mixture" (lab notebook A29)
    skip: int = 0                   # the context's skip into the output (0: none)
    population: bool = False        # conditioned on a population: its centre and widths in (x, log Δν) as context
    periodogram: int = 0            # the k highest peaks of the star's periodogram as context (0: none)
    context: str = "star"           # "star": G, BP−RP, L, T_eff, sky, n (11); "rows": log n only (T1.22)
    periodogram_max: float = PERIODOGRAM_RANGE[1]   # the periodogram grid's top [d⁻¹] (T1.22: 2.4, ν_max to ~25 µHz)
    periodogram_n: int = PERIODOGRAM_N              # its points (T1.22: 8192, the same step)
    band_flags: bool = True         # the rows' three band flags (constant in a G-only network; T1.22 drops them)
    population_null: float = 0.0    # the share of training stars given the null population (study 119 v1)

    def __post_init__(self):
        if self.width % self.heads:
            raise ValueError("width must be a multiple of heads")
        if self.inputs not in INPUTS:
            raise ValueError(f"inputs must be one of {INPUTS}")
        if self.skip < 0:
            raise ValueError("skip must be ≥ 0")
        if self.periodogram < 0:
            raise ValueError("periodogram (the number of peaks) must be ≥ 0")
        if self.periodogram_n < 3 or not self.periodogram_max > PERIODOGRAM_RANGE[0]:
            raise ValueError("the periodogram grid needs ≥ 3 points and a top above its start")
        if self.context not in CONTEXTS:
            raise ValueError(f"context must be one of {CONTEXTS}")

    @property
    def n_context(self) -> int:
        return (CONTEXT_SIZES[self.context] + (N_BAND_FEATURES * len(BANDS) if self.inputs == "mixture" else 0)
                + (N_POPULATION_FEATURES if self.population else 0) + 3 * self.periodogram)

    @property
    def n_token_features(self) -> int:
        """Each row's features beside the Fourier features: 9, or 6 without the band flags."""
        return N_TOKEN_FEATURES - (0 if self.band_flags else 3)

    @property
    def output_size(self) -> int:
        """What the head reads: the summary, the skip and the periodogram's peaks."""
        return self.summary + self.skip + self.periodogram * (2 * PEAK_RFF + 2)


N_TOKEN_FEATURES = 7 + 2       # token_features without the Fourier features (both inputs)
N_CONTEXT_FEATURES = 11        # context_features
CONTEXTS = ("star", "rows")
CONTEXT_SIZES = {"star": N_CONTEXT_FEATURES, "rows": 1}
N_BAND_FEATURES = 4            # per band, with mixture inputs: present, log10 s_b, asinh(s_b/σ̃_b), asinh(μ_b/σ̃_b)
N_POPULATION_FEATURES = 4      # with a population: its centre (m_x, m_d) and log widths (log s_x, log s_d)
POPULATION_CENTRES = (-1.65, -2.1, -1.3, -1.3)   # x, log Δν [log₁₀ d⁻¹]; log₁₀ s_x, log₁₀ s_d [dex]: the
POPULATION_SCALES = (1.0, 1.0, 0.4, 0.4)         # training range's middle and half-span, so each feature is order one


PEAK_RFF = 16                       # Fourier pairs of log₁₀ f per peak, straight to the head
PEAK_OMEGA = (0.5, 500.0)           # their frequencies [cycles per dex]: scales from ~10⁻³ to ~1 dex
PEAK_OMEGAS = tuple(float(w) for w in PEAK_OMEGA[0] * (PEAK_OMEGA[1] / PEAK_OMEGA[0])
                    ** ((0.5 + np.arange(PEAK_RFF)) / PEAK_RFF))   # fixed, evenly in log




def nufft_type1(theta, c, n_modes: int):
    """F_k = Σ_j c_j e^{i k θ_j} for k = 0 … n_modes − 1 (module docstring): the type-1 non-uniform FFT by Gaussian
    gridding (Greengard & Lee 2004), the modes centred (k = k′ + N/2) so that the deconvolution stays small."""
    m = NUFFT_OVERSAMPLING * n_modes
    half = n_modes // 2
    theta = jnp.asarray(theta, jnp.float64)
    c = jnp.asarray(c, jnp.complex128) * jnp.exp(1j * half * theta)
    tau = np.pi * NUFFT_HALF_WIDTH / (n_modes ** 2 * NUFFT_OVERSAMPLING * (NUFFT_OVERSAMPLING - 0.5))
    h = 2 * np.pi / m
    th = jnp.mod(-theta, 2 * np.pi)                       # e^{+ikθ} = e^{−ik(−θ)}: the FFT's sign
    l0 = jnp.round(th / h).astype(jnp.int32)
    idx = l0[:, None] + jnp.arange(-NUFFT_HALF_WIDTH, NUFFT_HALF_WIDTH + 1)[None, :]
    spread = c[:, None] * jnp.exp(-(idx * h - th[:, None]) ** 2 / (4 * tau))
    grid = jnp.zeros(m, jnp.complex128).at[jnp.mod(idx, m).ravel()].add(spread.ravel())
    k = jnp.arange(-half, n_modes - half)
    return jnp.fft.fft(grid)[jnp.mod(k, m)] / m * np.sqrt(np.pi / tau) * jnp.exp(k ** 2 * tau)


def _sums_direct(t, w, wy, f):
    """(Σ w e^{iφ}, Σ w ỹ e^{iφ}, Σ w e^{2iφ}) at φ = 2π f t by direct sums: an n × N table of cosines and sines."""
    phase = 2 * jnp.pi * t[:, None] * jnp.asarray(f, jnp.float64)[None, :]
    c, s = jnp.cos(phase).astype(F32), jnp.sin(phase).astype(F32)
    c2, s2 = c * c - s * s, 2 * c * s                     # the double angle, without two more trig tables
    w32, wy32 = w.astype(F32), wy.astype(F32)
    return w32 @ c + 1j * (w32 @ s), wy32 @ c + 1j * (wy32 @ s), w32 @ c2 + 1j * (w32 @ s2)


def _sums_nufft(t, w, wy, f_max: float = PERIODOGRAM_RANGE[1], n_grid: int = PERIODOGRAM_N):
    """The same three sums on the linear grid from ``PERIODOGRAM_RANGE[0]`` to ``f_max`` (``n_grid`` points) by three
    type-1 NUFFTs (module docstring)."""
    f0, f1 = PERIODOGRAM_RANGE[0], f_max
    df = (f1 - f0) / (n_grid - 1)
    theta = 2 * jnp.pi * df * t                           # f = f0 + k df: e^{2πift} = e^{2πif0 t} e^{ikθ}
    shift = jnp.exp(2j * jnp.pi * f0 * t)
    s1 = nufft_type1(theta, w * shift, n_grid)
    sy = nufft_type1(theta, wy * shift, n_grid)
    s2 = nufft_type1(2 * theta, w * shift ** 2, n_grid)    # at 2f = 2f0 + k (2 df)
    return s1, sy, s2


def periodogram_power(dt, values, mask, frequencies=None, method: str = "nufft", f_max: float = PERIODOGRAM_RANGE[1],
                      n_grid: int = PERIODOGRAM_N):
    """The generalized Lomb–Scargle power p(f) of a star's G rows on the grid (module docstring), (N,) float32; zeros
    for a star with fewer than three G rows. ``method``: "nufft" (the default, three type-1 NUFFTs; the grid must be
    ``PERIODOGRAM_RANGE``'s) or "direct" (the n × N sums; any ``frequencies``)."""
    col = {k: values[:, i] for i, k in enumerate(VALUE_FEATURES)}
    w = jnp.where(mask & (col["band_G"] > 0), 1.0 / jnp.maximum(col["sigma"], 1e-12) ** 2, 0.0).astype(jnp.float64)
    total = jnp.sum(w)
    w = w / jnp.maximum(total, 1e-300)
    y = col["y"].astype(jnp.float64)
    yc = y - jnp.sum(w * y)
    t = jnp.asarray(dt, jnp.float64)
    if method == "nufft":
        if frequencies is not None:
            raise ValueError("the NUFFT computes the periodogram on PERIODOGRAM_RANGE's grid only: method='direct'")
        s1, sy, s2 = _sums_nufft(t, w, w * yc, f_max, n_grid)
    elif method == "direct":
        f = jnp.linspace(PERIODOGRAM_RANGE[0], f_max, n_grid) if frequencies is None else frequencies
        s1, sy, s2 = _sums_direct(t, w, w * yc, f)
    else:
        raise ValueError(f"method {method!r}: 'nufft' or 'direct'")
    C, S = jnp.real(s1).astype(F32), jnp.imag(s1).astype(F32)
    YC, YS = jnp.real(sy).astype(F32), jnp.imag(sy).astype(F32)
    CC = 0.5 * (1 + jnp.real(s2).astype(F32)) - C ** 2
    SS = 0.5 * (1 - jnp.real(s2).astype(F32)) - S ** 2
    CS = 0.5 * jnp.imag(s2).astype(F32) - C * S
    YY = jnp.sum(w * yc ** 2).astype(F32)
    p = (SS * YC ** 2 + CC * YS ** 2 - 2 * CS * YC * YS) / jnp.maximum(YY * (CC * SS - CS ** 2), 1e-30)
    enough = jnp.sum(mask & (col["band_G"] > 0)) >= 3
    return jnp.where(enough, jnp.clip(p, 0.0, 1.0), 0.0).astype(F32)


def periodogram_features(dt, values, mask, k: int, f_max: float = PERIODOGRAM_RANGE[1], n_grid: int = PERIODOGRAM_N):
    """The k highest local maxima of the star's periodogram as 3k order-one features (module docstring), on the grid
    to ``f_max`` with ``n_grid`` points."""
    f = jnp.linspace(PERIODOGRAM_RANGE[0], f_max, n_grid)
    p = periodogram_power(dt, values, mask, f_max=f_max, n_grid=n_grid)
    left = jnp.concatenate([jnp.full(1, -1.0, F32), p[:-1]])
    right = jnp.concatenate([p[1:], jnp.full(1, -1.0, F32)])
    peak = (p > left) & (p >= right) & (p > 0)
    score, idx = jax.lax.top_k(jnp.where(peak, p, -1.0), k)
    found = score > 0
    power = jnp.where(found, score, 0.0)
    lo, hi = jnp.clip(idx - 1, 0, f.size - 1), jnp.clip(idx + 1, 0, f.size - 1)
    curve = p[lo] - 2 * p[idx] + p[hi]                    # each peak refined by the parabola through its three points
    shift = jnp.where(curve < 0, jnp.clip(0.5 * (p[lo] - p[hi]) / jnp.where(curve < 0, curve, -1.0), -0.5, 0.5), 0.0)
    f_peak = f[idx] + shift * (f[1] - f[0])
    logf = jnp.where(found, (jnp.log10(f_peak) - PEAK_CENTRE) / PEAK_SCALE, 0.0)
    odds = jnp.where(found, jnp.log(jnp.clip(power, 1e-6, 1 - 1e-6) / jnp.clip(1 - power, 1e-6, 1.0)) / 4.0, 0.0)
    return jax.lax.stop_gradient(jnp.stack([logf, power, odds], axis=1).reshape(-1).astype(F32))


def peak_head_features(peaks, k: int):
    """The peaks (``periodogram_features``' 3k) as the head reads them (module docstring), k (2·PEAK_RFF + 2)."""
    q = peaks.reshape(k, 3)
    logf = q[:, 0] * PEAK_SCALE + PEAK_CENTRE
    present = (q[:, 1] > 0)[:, None]
    phase = 2 * jnp.pi * logf[:, None] * jnp.asarray(PEAK_OMEGAS, F32)[None, :]
    rff = jnp.where(present, jnp.concatenate([jnp.sin(phase), jnp.cos(phase)], axis=1), 0.0)
    return jnp.concatenate([rff, q[:, 1:3]], axis=1).reshape(-1).astype(F32)


def population_features(population):
    """The population's centre (m_x, m_d) and widths (s_x, s_d) [dex] as order-one features (4,)."""
    p = jnp.asarray(population, jnp.float64)
    raw = jnp.stack([p[0], p[1], jnp.log10(p[2]), jnp.log10(p[3])])
    return ((raw - jnp.asarray(POPULATION_CENTRES)) / jnp.asarray(POPULATION_SCALES)).astype(F32)


def token_features(values):
    """u(v): the rows' values as order-one features (n, 9): asinh(y/σ)/3, asinh(y/y₀), standardized log10 σ, the three
    band flags, the second field of view, sin ψ, cos ψ."""
    col = {k: values[:, i] for i, k in enumerate(VALUE_FEATURES)}
    y, sigma = col["y"], jnp.maximum(col["sigma"], 1e-12)
    return jnp.stack([jnp.arcsinh(y / sigma) / 3.0, jnp.arcsinh(y / Y_SCALE),
                      (jnp.log10(sigma) - LOG_SIGMA_CENTRE) / LOG_SIGMA_SCALE,
                      col["band_G"], col["band_BP"], col["band_RP"], col["fov_2"], col["sin_psi"], col["cos_psi"]],
                     axis=1).astype(F32)


def mixture_features(values, mask):
    """u(v) with mixture inputs (n, 9) and the bands' features (12,): the rows' Z score through the star's outlier
    mixture /3 and their responsibility in place of the two asinh (``input_mixture``; lab notebook A29)."""
    col = {k: values[:, i] for i, k in enumerate(VALUE_FEATURES)}
    sigma = jnp.maximum(col["sigma"], 1e-12)
    flags = jnp.stack([col[b] for b in BANDS], axis=1)
    z, gamma, band = star_inputs(col["y"], sigma, flags, mask)
    rows = jnp.stack([z / 3.0, gamma, (jnp.log10(sigma) - LOG_SIGMA_CENTRE) / LOG_SIGMA_SCALE,
                      col["band_G"], col["band_BP"], col["band_RP"], col["fov_2"], col["sin_psi"], col["cos_psi"]],
                     axis=1).astype(F32)
    noise = jnp.maximum(band["noise"], 1e-12)
    per_band = jnp.stack([band["present"].astype(jnp.float64),
                          band["present"] * (jnp.log10(band["scale"] + LOG_S_FLOOR) - LOG_S_CENTRE),
                          jnp.arcsinh(band["scale"] / noise) / 3.0, jnp.arcsinh(band["centre"] / noise) / 3.0], axis=1)
    return rows, per_band.reshape(-1).astype(F32)


def context_features(context):
    """u_c(c): the star's context as order-one features (11,): G, BP−RP, log L, log T_eff (0 when missing, with
    a flag each), the unit vector of (ra, dec), log n."""
    c = {k: context[i] for i, k in enumerate(CONTEXT)}
    def standard(x, centre, scale):
        ok = jnp.isfinite(x)
        return jnp.where(ok, (x - centre) / scale, 0.0), (~ok).astype(context.dtype)
    log_l, no_l = standard(jnp.log10(jnp.where(c["L"] > 0, c["L"], jnp.nan)), LOG_L_CENTRE, LOG_L_SCALE)
    log_t, no_t = standard(jnp.log10(jnp.where(c["Teff"] > 0, c["Teff"], jnp.nan)), LOG_TEFF_CENTRE, LOG_TEFF_SCALE)
    g, _ = standard(c["G"], G_CENTRE, G_SCALE)
    bp_rp, _ = standard(c["bp_rp"], BP_RP_CENTRE, BP_RP_SCALE)
    ra, dec = jnp.radians(c["ra"]), jnp.radians(c["dec"])
    return jnp.stack([g, bp_rp, log_l, no_l, log_t, no_t,
                      jnp.cos(dec) * jnp.cos(ra), jnp.cos(dec) * jnp.sin(ra), jnp.sin(dec),
                      (jnp.log(jnp.maximum(c["n_rows"], 1.0)) - LOG_ROWS_CENTRE) / LOG_ROWS_SCALE,
                      jnp.ones_like(c["G"])]).astype(F32)


def rows_context_features(context):
    """u_c(c) with ``context="rows"`` (T1.22): the standardized log n alone (1,). Nothing of the star: no magnitude,
    colour, L, T_eff or sky position (the training prior holds no relation between θ and them, and the sampling
    pattern reaches the network through the rows' Δt and ψ). n stays: attention averages over the rows and would lose
    their count, which sets the posterior's width."""
    n = context[CONTEXT.index("n_rows")]
    return jnp.stack([(jnp.log(jnp.maximum(n, 1.0)) - LOG_ROWS_CENTRE) / LOG_ROWS_SCALE]).astype(F32)


def fourier_features(dt, frequencies):
    """φ: (sin, cos) of 2π f_j Δt_k, phases in float64, features in float32 (n, 2F)."""
    phase = 2 * jnp.pi * jnp.asarray(dt, jnp.float64)[:, None] * jnp.asarray(frequencies, jnp.float64)[None, :]
    return jnp.concatenate([jnp.sin(phase), jnp.cos(phase)], axis=1).astype(F32)


class Block(eqx.Module):
    """One pre-norm transformer block: attention, then an MLP, each with a residual."""

    norm1: eqx.nn.LayerNorm
    attention: eqx.nn.MultiheadAttention
    norm2: eqx.nn.LayerNorm
    mlp: eqx.nn.MLP

    def __init__(self, width: int, heads: int, mlp_ratio: int, key):
        k1, k2 = jax.random.split(key)
        self.norm1 = eqx.nn.LayerNorm(width, dtype=F32)
        self.attention = eqx.nn.MultiheadAttention(heads, width, dtype=F32, key=k1)
        self.norm2 = eqx.nn.LayerNorm(width, dtype=F32)
        self.mlp = eqx.nn.MLP(width, width, mlp_ratio * width, depth=1, activation=jax.nn.gelu, dtype=F32, key=k2)

    def __call__(self, h, mask):
        x = jax.vmap(self.norm1)(h)
        h = h + self.attention(x, x, x, mask=mask)
        return h + jax.vmap(self.mlp)(jax.vmap(self.norm2)(h))


class StarEncoder(eqx.Module):
    """The encoder (module docstring): one star's (dt, values, mask, context) → z ∈ ℝ^S. ``encode`` maps a batch."""

    config: EncoderConfig = eqx.field(static=True)
    frequencies: jax.Array
    token_embedding: eqx.nn.Linear
    context_embedding: eqx.nn.MLP
    star_token: jax.Array
    blocks: tuple
    norm: eqx.nn.LayerNorm
    readout: eqx.nn.Linear
    skip: eqx.nn.MLP | None

    def __init__(self, config: EncoderConfig, key):
        k_f, k_t, k_c, k_s, k_b, k_r, k_k = jax.random.split(key, 7)
        self.config = config
        u = jax.random.uniform(k_f, (config.n_frequencies,), jnp.float64)
        self.frequencies = jnp.sort(config.f_min * (config.f_max / config.f_min) ** u)
        d = config.width
        self.token_embedding = eqx.nn.Linear(2 * config.n_frequencies + config.n_token_features, d, dtype=F32,
                                             key=k_t)
        self.context_embedding = eqx.nn.MLP(config.n_context, d, d, depth=1, activation=jax.nn.gelu, dtype=F32,
                                            key=k_c)
        self.star_token = 0.02 * jax.random.normal(k_s, (d,), F32)
        self.blocks = tuple(Block(d, config.heads, config.mlp_ratio, k)
                            for k in jax.random.split(k_b, config.depth))
        self.norm = eqx.nn.LayerNorm(d, dtype=F32)
        self.readout = eqx.nn.Linear(d, config.summary, dtype=F32, key=k_r)
        self.skip = (eqx.nn.MLP(config.n_context, config.skip, d, depth=1, activation=jax.nn.gelu, dtype=F32, key=k_k)
                     if config.skip else None)

    def __call__(self, dt, values, mask, context, peaks=None):
        frequencies = jax.lax.stop_gradient(self.frequencies)
        u_c = (context_features if self.config.context == "star" else rows_context_features)(context[:len(CONTEXT)])
        if self.config.population:                      # the population follows the star's context (posterior.py)
            u_c = jnp.concatenate([u_c, population_features(context[len(CONTEXT):len(CONTEXT) + 4])])
        if self.config.periodogram:                     # the periodogram's peaks (``encode`` passes them in)
            if peaks is None:
                peaks = periodogram_features(dt, values, mask, self.config.periodogram, self.config.periodogram_max,
                                             self.config.periodogram_n)
            u_c = jnp.concatenate([u_c, peaks])
        if self.config.inputs == "mixture":
            rows, bands = mixture_features(values, mask)
            u_c = jnp.concatenate([u_c, bands])
        else:
            rows = token_features(values)
        if not self.config.band_flags:
            rows = rows[:, np.array([j for j in range(N_TOKEN_FEATURES) if j not in BAND_FLAG_COLUMNS])]
        tokens = jnp.concatenate([fourier_features(dt, frequencies), rows], axis=1)
        h = jax.vmap(self.token_embedding)(tokens)
        star = self.context_embedding(u_c) + self.star_token
        h = jnp.concatenate([star[None], h], axis=0)
        keys = jnp.concatenate([jnp.ones(1, bool), mask])
        attend = jnp.broadcast_to(keys[None, :], (keys.size, keys.size))
        for block in self.blocks:
            h = block(h, attend)
        out = self.readout(self.norm(h[0]))
        if self.skip is not None:
            out = jnp.concatenate([out, self.skip(u_c)])
        if self.config.periodogram:                     # the peaks straight to the head (module docstring)
            out = jnp.concatenate([out, peak_head_features(peaks, self.config.periodogram)])
        return out

    def encode(self, batch: dict):
        """z for a batch of ``stream.pack`` (B, S + K), the skip's K included."""
        n = batch["dt"].shape[1]
        if n > self.config.max_rows:
            raise ValueError(f"batch padded to {n} rows; this encoder accepts at most {self.config.max_rows}")
        dt, values = jnp.asarray(batch["dt"], jnp.float64), jnp.asarray(batch["values"])
        mask, context = jnp.asarray(batch["mask"]), jnp.asarray(batch["context"], jnp.float64)
        if not self.config.periodogram:
            return jax.vmap(self)(dt, values, mask, context)
        k = self.config.periodogram
        if "peaks" in batch:                              # training: the loader computed them (``periodogram.py``)
            peaks = jnp.asarray(batch["peaks"], F32)
        else:                                             # inference: here, the NUFFT on the device, all stars at once
            f_max, n_grid = self.config.periodogram_max, self.config.periodogram_n
            peaks = jax.vmap(lambda a, b, c: periodogram_features(a, b, c, k, f_max, n_grid))(dt, values, mask)
        return jax.vmap(self)(dt, values, mask, context, peaks)


def n_parameters(model) -> int:
    """Trainable parameters (the Fourier frequencies excluded: they are fixed)."""
    leaves = jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_inexact_array))
    return int(sum(x.size for x in leaves) - model.frequencies.size)


def flops_per_star(config: EncoderConfig, n_rows: int) -> float:
    """Approximate forward floating-point operations for one star of n rows (module docstring)."""
    d, n = config.width, n_rows + 1
    per_block = 4 * d * d + 2 * config.mlp_ratio * d * d
    embed = (2 * config.n_frequencies + config.n_token_features) * d
    return float(2 * n * (config.depth * per_block + embed) + 4 * n * n * d * config.depth)


def describe(config: EncoderConfig, n_rows: int = 225) -> str:
    """A short table of the encoder: its configuration, parameters and cost at n rows."""
    model = StarEncoder(config, jax.random.PRNGKey(0))
    lines = [f"{k:14s} {v}" for k, v in asdict(config).items()]
    lines += [f"{'parameters':14s} {n_parameters(model):,}",
              f"{'GFLOP/star':14s} {flops_per_star(config, n_rows) / 1e9:.3f} (forward, {n_rows} rows)"]
    return "\n".join(lines)

