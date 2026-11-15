"""The star encoder: a standard pre-norm transformer over a star's epochs, one summary vector out (M10.4; A18).

The core is deliberately standard; what is specific to Gaia is only how the inputs enter it.

**Inputs** (``stream.pack``, one star): rows k = 1…n with Δt_k (float64), values v_k (``stream.VALUE_FEATURES``),
a mask, and the star's context c (``stream.CONTEXT``).

**Epoch tokens.** Relative time by random Fourier features at fixed frequencies f_j, log-uniform in [f_min, f_max]
(drawn once from ``key``, not trained),

    φ_k = (sin 2π f_j Δt_k, cos 2π f_j Δt_k)_{j=1…F},

with the phases 2π f_j Δt_k computed in float64 (they reach ~10⁵ rad) and only the features cast to float32. The
values enter through ``token_features`` (the one place where flux is rescaled: asinh(y/σ), asinh(y/y₀),
log10 σ, flags, scan angle), and the token is

    h_k = W_e [φ_k, u(v_k)] + b_e ∈ ℝ^D.

There is no positional index: the rows are a set, ordered only by their times, so the encoder is invariant to the
order of the rows and to padding (tests).

**The star token.** Absolute information (the start time t₀, magnitude, colour, L, T_eff, sky position, number of
rows) enters once, as an extra token h_0 = MLP(u_c(c)) + e_star prepended to the epoch tokens (``context_features``).
It attends to every epoch and every epoch to it, so the absolute time and the star's properties reach every layer,
while the oscillation, whose phase is random, is read from relative times only.

**Blocks** (L of them, pre-norm): h ← h + MHA(LN h, mask), h ← h + MLP(LN h), with H heads and an MLP of width
r·D (GELU). Padded rows are masked as keys. **Summary**: z = W_s LN(h_0^{(L)}) ∈ ℝ^S, the star token's final state.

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
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B10, "The star encoder"; how it was chosen: the lab notebook (notes/lab_notebook),
Chapter A19.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import equinox as eqx
import jax
import jax.numpy as jnp

from .stream import CONTEXT, VALUE_FEATURES

F32 = jnp.float32
MAX_ROWS_DR4 = 1024

# Fixed rescalings of the context, so every feature is of order one (centres and scales from the default preset's
# stream, 2026-11-14; they need not be exact).
T0_CENTRE, T0_SCALE = 1800.0, 100.0          # d
G_CENTRE, G_SCALE = 10.5, 2.0
BP_RP_CENTRE, BP_RP_SCALE = 1.5, 0.5
LOG_L_CENTRE, LOG_L_SCALE = 3.4, 0.7         # log10 L/L☉
LOG_TEFF_CENTRE, LOG_TEFF_SCALE = 3.58, 0.05
LOG_ROWS_CENTRE, LOG_ROWS_SCALE = 5.4, 0.5
Y_SCALE = 0.01                               # y₀, relative flux
LOG_SIGMA_CENTRE, LOG_SIGMA_SCALE = -2.4, 0.5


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

    def __post_init__(self):
        if self.width % self.heads:
            raise ValueError("width must be a multiple of heads")


N_TOKEN_FEATURES = 7 + 2       # token_features without the Fourier features
N_CONTEXT_FEATURES = 12        # context_features


def token_features(values):
    """u(v): the rows' values as order-one features (n, 9): asinh(y/σ)/3, asinh(y/y₀), standardized log10 σ, the three
    band flags, the second field of view, sin ψ, cos ψ."""
    col = {k: values[:, i] for i, k in enumerate(VALUE_FEATURES)}
    y, sigma = col["y"], jnp.maximum(col["sigma"], 1e-12)
    return jnp.stack([jnp.arcsinh(y / sigma) / 3.0, jnp.arcsinh(y / Y_SCALE),
                      (jnp.log10(sigma) - LOG_SIGMA_CENTRE) / LOG_SIGMA_SCALE,
                      col["band_G"], col["band_BP"], col["band_RP"], col["fov_2"], col["sin_psi"], col["cos_psi"]],
                     axis=1).astype(F32)


def context_features(context):
    """u_c(c): the star's context as order-one features (12,): t₀, G, BP−RP, log L, log T_eff (0 when missing, with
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
    return jnp.stack([(c["t0"] - T0_CENTRE) / T0_SCALE, g, bp_rp, log_l, no_l, log_t, no_t,
                      jnp.cos(dec) * jnp.cos(ra), jnp.cos(dec) * jnp.sin(ra), jnp.sin(dec),
                      (jnp.log(jnp.maximum(c["n_rows"], 1.0)) - LOG_ROWS_CENTRE) / LOG_ROWS_SCALE,
                      jnp.ones_like(c["t0"])]).astype(F32)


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

    def __init__(self, config: EncoderConfig, key):
        k_f, k_t, k_c, k_s, k_b, k_r = jax.random.split(key, 6)
        self.config = config
        u = jax.random.uniform(k_f, (config.n_frequencies,), jnp.float64)
        self.frequencies = jnp.sort(config.f_min * (config.f_max / config.f_min) ** u)
        d = config.width
        self.token_embedding = eqx.nn.Linear(2 * config.n_frequencies + N_TOKEN_FEATURES, d, dtype=F32, key=k_t)
        self.context_embedding = eqx.nn.MLP(N_CONTEXT_FEATURES, d, d, depth=1, activation=jax.nn.gelu, dtype=F32,
                                            key=k_c)
        self.star_token = 0.02 * jax.random.normal(k_s, (d,), F32)
        self.blocks = tuple(Block(d, config.heads, config.mlp_ratio, k)
                            for k in jax.random.split(k_b, config.depth))
        self.norm = eqx.nn.LayerNorm(d, dtype=F32)
        self.readout = eqx.nn.Linear(d, config.summary, dtype=F32, key=k_r)

    def __call__(self, dt, values, mask, context):
        frequencies = jax.lax.stop_gradient(self.frequencies)
        tokens = jnp.concatenate([fourier_features(dt, frequencies), token_features(values)], axis=1)
        h = jax.vmap(self.token_embedding)(tokens)
        star = self.context_embedding(context_features(context)) + self.star_token
        h = jnp.concatenate([star[None], h], axis=0)
        keys = jnp.concatenate([jnp.ones(1, bool), mask])
        attend = jnp.broadcast_to(keys[None, :], (keys.size, keys.size))
        for block in self.blocks:
            h = block(h, attend)
        return self.readout(self.norm(h[0]))

    def encode(self, batch: dict):
        """z for a batch of ``stream.pack`` (B, S)."""
        n = batch["dt"].shape[1]
        if n > self.config.max_rows:
            raise ValueError(f"batch padded to {n} rows; this encoder accepts at most {self.config.max_rows}")
        return jax.vmap(self)(jnp.asarray(batch["dt"], jnp.float64), jnp.asarray(batch["values"]),
                              jnp.asarray(batch["mask"]), jnp.asarray(batch["context"], jnp.float64))


def n_parameters(model) -> int:
    """Trainable parameters (the Fourier frequencies excluded: they are fixed)."""
    leaves = jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_inexact_array))
    return int(sum(x.size for x in leaves) - model.frequencies.size)


def flops_per_star(config: EncoderConfig, n_rows: int) -> float:
    """Approximate forward floating-point operations for one star of n rows (module docstring)."""
    d, n = config.width, n_rows + 1
    per_block = 4 * d * d + 2 * config.mlp_ratio * d * d
    embed = (2 * config.n_frequencies + N_TOKEN_FEATURES) * d
    return float(2 * n * (config.depth * per_block + embed) + 4 * n * n * d * config.depth)


def describe(config: EncoderConfig, n_rows: int = 225) -> str:
    """A short table of the encoder: its configuration, parameters and cost at n rows."""
    model = StarEncoder(config, jax.random.PRNGKey(0))
    lines = [f"{k:14s} {v}" for k, v in asdict(config).items()]
    lines += [f"{'parameters':14s} {n_parameters(model):,}",
              f"{'GFLOP/star':14s} {flops_per_star(config, n_rows) / 1e9:.3f} (forward, {n_rows} rows)"]
    return "\n".join(lines)

