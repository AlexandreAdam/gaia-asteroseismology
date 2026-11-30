"""The score head: a star's posterior q(φ | z) as an energy-based diffusion model (M10.4; lab notebook A19).

**What is learned.** For a linear diffusion of the parameters φ (``sde``: x_t = μ φ + σ ε), the head is a scalar
energy E(x, t, z) whose negative gradient is the score of the noised posterior,

    s(x, t, z) = −∇ₓ E(x, t, z) ≈ ∇ₓ log q_t(x | z),

so −E is log q_t up to a constant in x, and the score is a gradient by construction (conservative). Scores add:
the population posterior is sampled by passing the samplers an extra score (``extra_score``), e.g. the change of
prior −∇ log π_train + ∇ log p_Λ (A18), which is exact at t = 0 and an approximation at t > 0.

**A score network, the default** (``parameterization="score"``, ``ScoreHead``; study 24, lab notebook A24): the same body and preconditioning with a
vector output, s = −x/s_t² − σ_d F(x/s_t, c)/(s_t σ_t), F zero at initialization; it is cheaper per evaluation (no backward
pass) and has no energy. Everything else (loss, samplers, density through the trace of ∇ₓs) is shared; ``build_head``
picks the class. Study 24 chose it: on the cosine SDE it gives the more accurate density at a tenth of
the width and about the same cost per step; the energy (``parameterization="energy"``) remains available.

**The energy** is built around the reference marginal N(0, s_t² I) of the SDE (``sde.SDE.scale``),

    E(x, t, z) = ‖x‖² / (2 s_t²) + σ_d h(x / s_t, c) / σ_t,        c = [z, Fourier(ℓ), λ/8],

with λ = log(μ_t/σ_t) the log signal-to-noise ratio and ℓ = (λ − λ_min)/(λ_max − λ_min) ∈ [0, 1] its position between
the SDE's ends (``conditioning="log_snr"``, the default). The head is told the noise level, not the time: for VP,
cosine and the straight path λ → ∞ as t → 0 with dλ/dt ~ 1/t, so the low-noise end, where narrow posteriors are
resolved, is a sliver of t that Fourier features of t barely see (lab notebook A22, the target section).
``conditioning="time"`` gives c = [z, Fourier(t/T), λ/8], the conditioning of study 20.

with h a network whose last layer starts at zero: a fresh head is exactly the reference Gaussian at every t, and
its samples and density are N(0, v I). The input x/s_t is of order one at every t and for every SDE, and the 1/σ_t
lets the score grow as 1/σ near the data, where a narrow posterior needs it.

**This is EDM's preconditioning** (Karras et al. 2022) for every linear SDE: in x̃ = x/μ, with σ̃ = σ/μ = e^{−λ} and
σ_d the data scale (``sde.data_scale``), the score is −x̃/(σ̃² + σ_d²) − σ_d F/(σ̃ √(σ̃² + σ_d²)), which is EDM's
denoiser D = c_skip x̃ + c_out F(c_in x̃) with c_skip = σ_d²/(σ̃² + σ_d²), c_out = σ̃ σ_d/√(σ̃² + σ_d²),
c_in = 1/√(σ̃² + σ_d²) (= μ/s_t: our input x/s_t), turned into a score, s = (D − x̃)/σ̃². The noise input differs:
Fourier features of λ = −ln σ̃ instead of EDM's c_noise = ¼ ln σ̃, an affine map of the same variable.

**The loss** is denoising score matching (Vincent 2011; Song et al. 2021) with EDM's weighting (the default,
``loss_weighting="edm"``),

    L = E_{λ ~ U(λ_min, λ_max), ε ~ N(0,I), (φ, z)} w(λ) ‖σ_t s(μ_t φ + σ_t ε, t, z) + ε‖²,     w = 1 + σ̃²/σ_d²,

which is EDM's λ(σ) = 1/σ̃² + 1/σ_d² on ‖D − φ‖² (= σ̃² ‖σ s + ε‖²): unit weight on the network's output F at every noise
level. At low noise w → 1, the ε weighting (``loss_weighting="epsilon"``); at high noise, where the ε error is of order
σ_d²/σ̃², w lifts it to order one. The noise level is drawn uniform in λ (``time_sampling="log_snr"``, the default),
not from EDM's log-normal (ln σ̃ ~ N(−1.2, 1.2²), which puts a draw below σ̃ = 10⁻³ about once in 10⁶): the narrow
posteriors are resolved at the low-noise end (study 20, lab notebook A21). **"focused"** (``time_sampling="focused"``,
2026-11-30, lab notebook A54): study 62's validation loss per noise level showed the low-noise end at the ε loss's
floor, d, from the start of training (the noise finer than any structure the posteriors have: no network, however
good, gets below it there), while the levels near the alias comb's scale (σ ~ 10⁻² of the prior's width, λ ≈ 4–5)
were still learning at 4 × 10⁶ steps. So λ is drawn from a normal of centre ``focus_centre`` and width
``focus_width`` truncated to the range, with a share ``focus_floor`` still uniform over it: about 10 % of the draws
above λ = 7 instead of 28 %, the rest where there is something to learn. The range itself, and so where the samplers
stop, is unchanged.

with K draws of (t, ε) per star (``samples_per_star``), since the encoder is the expensive part. Two optional terms
come from Tweedie's second-order identity, Cov[ε | x_t] = I + σ_t² ∇ₓs = I − σ_t² ∇²ₓE (lab notebook A22; the model
book B9): the second-order term (Meng et al. 2021, Lu et al. 2022), with weight α (``second_order_weight``),

    α ‖I − σ_t² ∇²ₓE − (ε − ε̂)(ε − ε̂)ᵀ‖²_F,      ε̂ = −σ_t sg[s],

which trains the Jacobian the density integrates, and a hinge on Tweedie's bound ∇²ₓE ⪯ I/σ_t², which no blurred
density violates, with weight η (``tweedie_weight``),

    η relu(λ_max(σ_t² ∇²ₓE) − 1)².

Both use the Hessian of E (d ≤ 5); both are off by default. ``time_sampling="time"`` draws t uniform instead (study
20's comparison). Training
differentiates the score, so the gradient goes through ∇ₓ E (double back-propagation).

**Sampling and the density** are in ``solvers``.

**The network** h: the input x/s_t and the condition c, each mapped to width W and added; R residual blocks, each
LN, then a FiLM modulation by c, x ← x (1 + γ(c)) + β(c), then an MLP (W → rW → W, GELU, smooth so that ∇ₓE is),
added back; LN and a linear map to one output, initialized at zero. Float32. The population parameters Λ will join
c when the hyperprior exists (A18).

**Handles** (``HeadConfig``): the inferred parameters, the SDE, width W, blocks R, MLP ratio r, time frequencies,
draws per star K, how training draws t, what the head is conditioned on (λ or t); the solver and its steps are chosen when sampling (``solvers``).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``x``               x           noised standardized parameters (``parameters.ParameterSpace``)
``z``               z           the encoder's summary of the star
``t``               t           diffusion time, ε (data) … T (noise)
``lam``             λ           log(μ_t/σ_t), the log signal-to-noise ratio; ℓ its position in [λ_min, λ_max]
``energy``          E           the energy; s = −∇ₓE
``sde``                         the diffusion (``sde.SDE``): μ, σ, f, g², s_t
``width``           W           width of the residual stream
``blocks``          R           residual blocks
``mlp_ratio``       r           MLP width / W
``samples_per_star``  K         (t, ε) draws per star in the loss
``second_order_weight``  α      weight of the second-order Tweedie term
``parameterization``  —         "energy" (E, s = −∇ₓE) or "score" (s directly)
``tweedie_weight``  η           weight of the hinge on Tweedie's bound
``loss_weighting``  w           "edm" (1 + σ̃²/σ_d²) or "epsilon" (1)
``focus_centre``    —           "focused" sampling: the normal part's centre in λ
``focus_width``     —           its width in λ
``focus_floor``     —           the share of draws still uniform in λ
``data_scale``      σ_d         the data scale of the preconditioning (``sde.SDE.data_scale``)
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B9, "The score head"; how it was chosen: the lab notebook (notes/lab_notebook),
Chapters A19, A21, A22, A23.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import equinox as eqx
import jax
import jax.numpy as jnp

from .parameters import ONE_MODE_SIGNAL
from .sde import SDE, straight_matched

F32 = jnp.float32
GRIDS = ("time", "log_snr")
TIME_SAMPLINGS = GRIDS + ("focused",)
LOSS_WEIGHTINGS = ("edm", "epsilon")
# The default SDE (study 33, 2026-11-17): the straight path with its end at cosine's λ(T), its smallest noise σ(ε) =
# 10⁻⁵; as good as cosine (study 24's choice) with the plainer path. COSINE_EPSILON: cosine's ε for σ(ε) = 10⁻⁵, as
# ``benchmarks.matched("cosine", 1e-5)`` finds it.
COSINE_EPSILON = 2.5735863440346043e-09
STRAIGHT_EPSILON = 1e-5
PARAMETERIZATIONS = ("energy", "score")


@dataclass(frozen=True)
class HeadConfig:
    """What the head infers, its diffusion and its size (module docstring)."""

    parameters: tuple = ONE_MODE_SIGNAL
    sde: SDE = field(default_factory=lambda: straight_matched(STRAIGHT_EPSILON))
    width: int = 256
    blocks: int = 4
    mlp_ratio: int = 2
    time_frequencies: int = 16
    samples_per_star: int = 4
    time_sampling: str = "log_snr"
    conditioning: str = "log_snr"
    second_order_weight: float = 0.0
    tweedie_weight: float = 0.0
    parameterization: str = "score"
    loss_weighting: str = "edm"
    focus_centre: float = 1.5         # "focused" time sampling: the normal part's centre and width in λ, and the
    focus_width: float = 3.0          # uniform floor's share (module docstring)
    focus_floor: float = 0.2

    def __post_init__(self):
        if self.parameterization not in PARAMETERIZATIONS:
            raise ValueError(f"parameterization must be one of {PARAMETERIZATIONS}")
        if self.loss_weighting not in LOSS_WEIGHTINGS:
            raise ValueError(f"loss_weighting must be one of {LOSS_WEIGHTINGS}")
        if self.time_sampling not in TIME_SAMPLINGS:
            raise ValueError(f"time_sampling must be one of {TIME_SAMPLINGS}")
        if not (self.focus_width > 0 and 0 <= self.focus_floor <= 1):
            raise ValueError("focus_width must be > 0 and focus_floor in [0, 1]")
        if self.conditioning not in GRIDS:
            raise ValueError(f"conditioning must be one of {GRIDS}")
        if "linewidth" in self.parameters and "frequency" not in self.parameters:
            raise ValueError("the linewidth is inferred through Q = ν_c / Γ: infer the frequency with it")


def time_features(t, n: int):
    """Fourier features of t ∈ [0, 1]: (sin, cos)(π 2^j t), j < n/2, and t (n + 1,)."""
    k = jnp.pi * 2.0 ** jnp.arange(n // 2, dtype=F32)
    return jnp.concatenate([jnp.sin(k * t), jnp.cos(k * t), jnp.atleast_1d(t)]).astype(F32)


class FiLMBlock(eqx.Module):
    """LN, modulation by the condition, MLP, residual."""

    norm: eqx.nn.LayerNorm
    film: eqx.nn.Linear
    mlp: eqx.nn.MLP

    def __init__(self, width, condition, mlp_ratio, key):
        k1, k2 = jax.random.split(key)
        self.norm = eqx.nn.LayerNorm(width, use_weight=False, use_bias=False, dtype=F32)
        film = eqx.nn.Linear(condition, 2 * width, dtype=F32, key=k1)
        self.film = eqx.tree_at(lambda m: (m.weight, m.bias), film,
                                (jnp.zeros_like(film.weight), jnp.zeros_like(film.bias)))
        self.mlp = eqx.nn.MLP(width, width, mlp_ratio * width, depth=1, activation=jax.nn.gelu, dtype=F32, key=k2)

    def __call__(self, h, c):
        gamma, beta = jnp.split(self.film(c), 2)
        return h + self.mlp(self.norm(h) * (1 + gamma) + beta)


class EnergyHead(eqx.Module):
    """E(x, t, z) (module docstring), for one star and one point; ``jax.vmap`` maps a batch."""

    config: HeadConfig = eqx.field(static=True)
    summary: int = eqx.field(static=True)
    embed: eqx.nn.Linear
    condition: eqx.nn.Linear
    blocks: tuple
    norm: eqx.nn.LayerNorm
    out: eqx.nn.Linear

    def __init__(self, config: HeadConfig, summary: int, key):
        k_e, k_c, k_b, k_o = jax.random.split(key, 4)
        self.config, self.summary = config, summary
        d, w = len(config.parameters), config.width
        condition = summary + config.time_frequencies // 2 * 2 + 2
        self.embed = eqx.nn.Linear(d, w, dtype=F32, key=k_e)
        self.condition = eqx.nn.Linear(condition, w, dtype=F32, key=k_c)
        self.blocks = tuple(FiLMBlock(w, condition, config.mlp_ratio, k)
                            for k in jax.random.split(k_b, config.blocks))
        self.norm = eqx.nn.LayerNorm(w, dtype=F32)
        out = eqx.nn.Linear(w, "scalar", dtype=F32, key=k_o)
        self.out = eqx.tree_at(lambda m: (m.weight, m.bias), out,
                               (jnp.zeros_like(out.weight), jnp.zeros_like(out.bias)))

    @property
    def sde(self) -> SDE:
        return self.config.sde

    def energy(self, x, t, z):
        sde, t = self.sde, jnp.asarray(t, F32)
        x = jnp.asarray(x, F32)
        s, sigma = sde.scale(t), sde.sigma(t)
        c = jnp.concatenate([jnp.asarray(z, F32), self.noise_features(t)])
        h = self.embed(x / s) + self.condition(c)
        for block in self.blocks:
            h = block(h, c)
        return 0.5 * jnp.sum(x**2) / s**2 + sde.data_scale * self.out(self.norm(h)) / sigma

    def noise_features(self, t):
        """The noise level as the head sees it: Fourier(ℓ) and λ/8, or Fourier(t/T) and λ/8 (module docstring)."""
        sde, t = self.sde, jnp.asarray(t, F32)
        lam = sde.log_snr(t)
        if self.config.conditioning == "time":
            position = t / sde.T
        else:
            lam_min, lam_max = sde.log_snr(jnp.asarray(sde.T, F32)), sde.log_snr(jnp.asarray(sde.epsilon, F32))
            position = jnp.clip((lam - lam_min) / (lam_max - lam_min), 0.0, 1.0)
        return jnp.concatenate([time_features(position, self.config.time_frequencies), jnp.atleast_1d(lam / 8)])

    def score(self, x, t, z):
        return -jax.grad(self.energy)(jnp.asarray(x, F32), t, z)

    def __call__(self, x, t, z):
        return self.score(x, t, z)


class ScoreHead(EnergyHead):
    """The score network (``parameterization="score"``): the same body and preconditioning as ``EnergyHead``, its last
    layer giving a vector, s(x, t, z) = −x/s_t² − F(x/s_t, c)/(s_t σ_t), F zero at initialization (module docstring).
    It has no energy."""

    def __init__(self, config: HeadConfig, summary: int, key):
        super().__init__(config, summary, key)
        d, k_o = len(config.parameters), jax.random.split(key, 5)[-1]
        out = eqx.nn.Linear(config.width, d, dtype=F32, key=k_o)
        self.out = eqx.tree_at(lambda m: (m.weight, m.bias), out,
                               (jnp.zeros_like(out.weight), jnp.zeros_like(out.bias)))

    def energy(self, x, t, z):
        raise TypeError("a score network has no energy: use parameterization='energy'")

    def score(self, x, t, z):
        sde, t = self.sde, jnp.asarray(t, F32)
        x = jnp.asarray(x, F32)
        s, sigma = sde.scale(t), sde.sigma(t)
        c = jnp.concatenate([jnp.asarray(z, F32), self.noise_features(t)])
        h = self.embed(x / s) + self.condition(c)
        for block in self.blocks:
            h = block(h, c)
        return -x / s**2 - sde.data_scale * self.out(self.norm(h)) / (s * sigma)


def build_head(config: HeadConfig, summary: int, key) -> EnergyHead:
    """The head ``config.parameterization`` asks for: an energy (``EnergyHead``) or a score network (``ScoreHead``)."""
    return (ScoreHead if config.parameterization == "score" else EnergyHead)(config, summary, key)


def score_jacobian(head: EnergyHead, x, t, z):
    """∇ₓs (d, d) at one point, forward-mode through the score: minus the Hessian of E for an energy head."""
    return jax.jacfwd(head.score)(jnp.asarray(x, F32), t, z)


def draw_log_snr(config: HeadConfig, sde, key, shape):
    """The training's noise levels λ (module docstring): uniform over the SDE's range, or, with "focused", a truncated
    normal with a uniform floor."""
    lam_lo, lam_hi = sde.log_snr(jnp.asarray(sde.T, F32)), sde.log_snr(jnp.asarray(sde.epsilon, F32))
    lam = jax.random.uniform(key, shape, F32, lam_lo, lam_hi)
    if config.time_sampling != "focused":
        return lam
    c, w = config.focus_centre, config.focus_width
    kn, kf = jax.random.split(jax.random.fold_in(key, 1))
    normal = c + w * jax.random.truncated_normal(kn, (lam_lo - c) / w, (lam_hi - c) / w, shape, F32)
    return jnp.where(jax.random.uniform(kf, shape) < config.focus_floor, lam, normal)


def score_matching_loss(head: EnergyHead, phi, z, key, log_snr=None):
    """L of the module docstring for a batch: φ (B, d), z (B, S), K draws of (t, ε) per star; with ``log_snr``, every
    draw at that one noise level λ (the loss per noise level, a validation measure)."""
    b, d = phi.shape
    sde, k = head.sde, head.config.samples_per_star
    kt, ke = jax.random.split(key)
    if log_snr is not None:
        t = sde.time_at_log_snr(jnp.full((b, k), log_snr, F32))
    elif head.config.time_sampling == "time":
        t = jax.random.uniform(kt, (b, k), F32, sde.epsilon, sde.T)
    else:
        t = sde.time_at_log_snr(draw_log_snr(head.config, sde, kt, (b, k)))
    eps = jax.random.normal(ke, (b, k, d), F32)
    x = sde.perturb(phi[:, None, :], t[..., None], eps)
    s = jax.vmap(jax.vmap(head.score, in_axes=(0, 0, None)))(x, t, z)
    sigma = sde.sigma(t)
    weight = 1.0 + jnp.exp(-2 * sde.log_snr(t)) / sde.data_scale**2 if head.config.loss_weighting == "edm" else 1.0
    loss = jnp.mean(weight * jnp.sum((sigma[..., None] * s + eps) ** 2, -1))
    alpha, eta = head.config.second_order_weight, head.config.tweedie_weight
    if alpha or eta:
        jac = jax.vmap(jax.vmap(lambda xi, ti, zi: score_jacobian(head, xi, ti, zi), in_axes=(0, 0, None)))(
            x, t, z)                                                                                # (B, K, d, d)
        curvature = -sigma[..., None, None] ** 2 * 0.5 * (jac + jnp.swapaxes(jac, -1, -2))
        if alpha:
            residual = eps + sigma[..., None] * jax.lax.stop_gradient(s)                        # ε − ε̂
            target = residual[..., :, None] * residual[..., None, :]
            covariance = jnp.eye(d, dtype=F32) + sigma[..., None, None] ** 2 * jac             # I + σ² ∇ₓs
            loss = loss + alpha * jnp.mean(jnp.sum((covariance - target) ** 2, (-2, -1)))
        if eta:
            top = jnp.linalg.eigvalsh(curvature)[..., -1]
            loss = loss + eta * jnp.mean(jax.nn.relu(top - 1.0) ** 2)
    return loss.astype(F32)
