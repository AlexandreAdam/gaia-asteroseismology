"""The score head: a star's posterior q(φ | z) as an energy-based diffusion model (M10.4; lab notebook A19).

**What is learned.** For a linear diffusion of the parameters φ (``sde``: x_t = μ φ + σ ε), the head is a scalar
energy E(x, t, z) whose negative gradient is the score of the noised posterior,

    s(x, t, z) = −∇ₓ E(x, t, z) ≈ ∇ₓ log q_t(x | z),

so −E is log q_t up to a constant in x, and the score is a gradient by construction (conservative). Scores add:
the population posterior is sampled by passing the samplers an extra score (``extra_score``), e.g. the change of
prior −∇ log π_train + ∇ log p_Λ (A18), which is exact at t = 0 and an approximation at t > 0.

**A score network instead** (``parameterization="score"``, ``ScoreHead``): the same body and preconditioning with a
vector output, s = −x/s_t² − F(x/s_t, c)/(s_t σ_t), F zero at initialization; it is cheaper per evaluation (no backward
pass) and has no energy. Everything else (loss, samplers, density through the trace of ∇ₓs) is shared; ``build_head``
picks the class. Which gives the better density per unit of compute is study 24's question (lab notebook A24).

**The energy** is built around the reference marginal N(0, s_t² I) of the SDE (``sde.SDE.scale``),

    E(x, t, z) = ‖x‖² / (2 s_t²) + h(x / s_t, c) / σ_t,        c = [z, Fourier(ℓ), λ/8],

with λ = log(μ_t/σ_t) the log signal-to-noise ratio and ℓ = (λ − λ_min)/(λ_max − λ_min) ∈ [0, 1] its position between
the SDE's ends (``conditioning="log_snr"``, the default). The head is told the noise level, not the time: for VP,
cosine and the straight path λ → ∞ as t → 0 with dλ/dt ~ 1/t, so the low-noise end, where narrow posteriors are
resolved, is a sliver of t that Fourier features of t barely see (lab notebook A22, the target section).
``conditioning="time"`` gives c = [z, Fourier(t/T), λ/8], the conditioning of study 20.

with h a network whose last layer starts at zero: a fresh head is exactly the reference Gaussian at every t, and
its samples and density are N(0, v I). The input x/s_t is of order one at every t and for every SDE, and the 1/σ_t
lets the score grow as 1/σ near the data, where a narrow posterior needs it.

**The loss** is denoising score matching with the ε weighting (Vincent 2011; Song et al. 2021):

    L = E_{t ~ U(ε,T), ε ~ N(0,I), (φ, z)} ‖σ_t s(μ_t φ + σ_t ε, t, z) + ε‖²,

with K draws of (t, ε) per star (``samples_per_star``), since the encoder is the expensive part. Two optional terms
come from Tweedie's second-order identity, Cov[ε | x_t] = I + σ_t² ∇ₓs = I − σ_t² ∇²ₓE (lab notebook A22; the model
book B11): the second-order term (Meng et al. 2021, Lu et al. 2022), with weight α (``second_order_weight``),

    α ‖I − σ_t² ∇²ₓE − (ε − ε̂)(ε − ε̂)ᵀ‖²_F,      ε̂ = −σ_t sg[s],

which trains the Jacobian the density integrates, and a hinge on Tweedie's bound ∇²ₓE ⪯ I/σ_t², which no blurred
density violates, with weight η (``tweedie_weight``),

    η relu(λ_max(σ_t² ∇²ₓE) − 1)².

Both use the Hessian of E (d ≤ 5); both are off by default. t is drawn
uniform in t or uniform in log(μ/σ) (``time_sampling``); with the ε weighting, the second spends more of the
training on the low-noise end, where narrow posteriors are resolved. Training
differentiates the score, so the gradient goes through ∇ₓ E (double back-propagation).

**Sampling** starts from N(0, s_T² I) and integrates from T to ε in N steps, either the probability-flow ODE with
Heun's method (``sample_ode``),

    dx/dt = f x − ½ g² [s(x, t, z) + extra(x, t)],

or the reverse SDE with Euler–Maruyama (``sample_sde``), dx = [f x − g² (s + extra)] dt + g dW̄, returning the
noise-free mean of the last step. The N steps are uniform in log(μ/σ) by default (``grid="log_snr"``), or in t
(``"time"``); for VE and TSVE the two coincide, for VP, cosine and the straight path the log-SNR grid is far more
accurate at a given N (the toy problem of A19). With ``grid="stiffness"`` the probability-flow ODE takes its own steps
per sample instead, sized to the local stiffness,

    Δλ = c / max(ρ, ρ₀),      ρ = ‖∂(dx/dλ)/∂x‖₂ = ‖f I + ½ g² (∇²ₓE − ∇ₓ extra)‖₂ / |dλ/dt|,

the Jacobian exact (forward-mode through the score: a Hessian of E). The floor ρ₀ = 1/4 keeps the step below 4c
where the flow is nearly still: in λ-time the true ODE's rates are of order one (lab notebook A22), and the density's
divergence integral changes on that scale even where ρ is small; about half the evaluations
of the fixed grid at a given accuracy (study 20's targets, lab notebook A23); ``steps`` is then ignored and ``c``
(default 0.25) sets the accuracy. **The density** (``log_prob``) integrates the probability-flow ODE forwards from
x_ε = φ with the instantaneous change of variables,

    log q(φ | z) = log N(x_T; 0, s_T² I) + ∫_ε^T ∇·(dx/dt) dt,      ∇·(dx/dt) = d f + ½ g² tr ∇²ₓE,

the trace exact (d ≤ 5: one Hessian of E per evaluation), and q at t = ε standing for q at t = 0.

**The network** h: the input x/s_t and the condition c, each mapped to width W and added; R residual blocks, each
LN, then a FiLM modulation by c, x ← x (1 + γ(c)) + β(c), then an MLP (W → rW → W, GELU, smooth so that ∇ₓE is),
added back; LN and a linear map to one output, initialized at zero. Float32. The population parameters Λ will join
c when the hyperprior exists (A18).

**Handles** (``HeadConfig``): the inferred parameters, the SDE, width W, blocks R, MLP ratio r, time frequencies,
draws per star K, how training draws t, what the head is conditioned on (λ or t); the number of steps N and their grid are chosen when sampling.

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
``steps``           N           integration steps for sampling and density (fixed grids)
``c``               c           the stiffness grid's step in units of 1/ρ
``rho``             ρ, ρ₀       the drift's stiffness in λ-time, and its floor
``extra_score``                 a score added to s when sampling (prior change, likelihood)
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B11, "The score head"; how it was chosen: the lab notebook (notes/lab_notebook),
Chapters A19, A21, A22, A23.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import equinox as eqx
import jax
import jax.numpy as jnp

from .parameters import ONE_MODE
from .sde import SDE, VP

F32 = jnp.float32
GRIDS = ("time", "log_snr")
PARAMETERIZATIONS = ("energy", "score")
SOLVER_GRIDS = GRIDS + ("stiffness",)
STIFFNESS_C = 0.25
STIFFNESS_DLAM_MIN = 1e-3
STIFFNESS_RATE_FLOOR = 0.25
STIFFNESS_MAX_STEPS = 4000


@dataclass(frozen=True)
class HeadConfig:
    """What the head infers, its diffusion and its size (module docstring)."""

    parameters: tuple = ONE_MODE
    sde: SDE = field(default_factory=VP)
    width: int = 256
    blocks: int = 4
    mlp_ratio: int = 2
    time_frequencies: int = 16
    samples_per_star: int = 4
    time_sampling: str = "time"
    conditioning: str = "log_snr"
    second_order_weight: float = 0.0
    tweedie_weight: float = 0.0
    parameterization: str = "energy"

    def __post_init__(self):
        if self.parameterization not in PARAMETERIZATIONS:
            raise ValueError(f"parameterization must be one of {PARAMETERIZATIONS}")
        if self.time_sampling not in GRIDS:
            raise ValueError(f"time_sampling must be one of {GRIDS}")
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
        return 0.5 * jnp.sum(x**2) / s**2 + self.out(self.norm(h)) / sigma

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
        return -x / s**2 - self.out(self.norm(h)) / (s * sigma)


def build_head(config: HeadConfig, summary: int, key) -> EnergyHead:
    """The head ``config.parameterization`` asks for: an energy (``EnergyHead``) or a score network (``ScoreHead``)."""
    return (ScoreHead if config.parameterization == "score" else EnergyHead)(config, summary, key)


def score_jacobian(head: EnergyHead, x, t, z):
    """∇ₓs (d, d) at one point, forward-mode through the score: minus the Hessian of E for an energy head."""
    return jax.jacfwd(head.score)(jnp.asarray(x, F32), t, z)


def score_matching_loss(head: EnergyHead, phi, z, key):
    """L of the module docstring for a batch: φ (B, d), z (B, S), K draws of (t, ε) per star."""
    b, d = phi.shape
    sde, k = head.sde, head.config.samples_per_star
    kt, ke = jax.random.split(key)
    if head.config.time_sampling == "time":
        t = jax.random.uniform(kt, (b, k), F32, sde.epsilon, sde.T)
    else:
        lam_lo, lam_hi = sde.log_snr(jnp.asarray(sde.T, F32)), sde.log_snr(jnp.asarray(sde.epsilon, F32))
        t = sde.time_at_log_snr(jax.random.uniform(kt, (b, k), F32, lam_lo, lam_hi))
    eps = jax.random.normal(ke, (b, k, d), F32)
    x = sde.perturb(phi[:, None, :], t[..., None], eps)
    s = jax.vmap(jax.vmap(head.score, in_axes=(0, 0, None)))(x, t, z)
    sigma = sde.sigma(t)
    loss = jnp.mean(jnp.sum((sigma[..., None] * s + eps) ** 2, -1))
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


def _no_extra(x, t):
    return jnp.zeros_like(x)


def probability_flow(head: EnergyHead, x, t, z, extra_score=None):
    """dx/dt of the probability-flow ODE at one point."""
    extra = extra_score or _no_extra
    sde = head.sde
    return (sde.f(t) * x - 0.5 * sde.g2(t) * (head.score(x, t, z) + extra(x, t))).astype(F32)


def time_grid(sde: SDE, steps: int, grid: str = "log_snr"):
    """steps + 1 times from T down to ε, uniform in t or in log(μ/σ) (``grid``)."""
    if grid == "time":
        return jnp.linspace(sde.T, sde.epsilon, steps + 1, dtype=F32)
    if grid != "log_snr":
        raise ValueError(f"grid must be one of {GRIDS}")
    lam = jnp.linspace(sde.log_snr(sde.T), sde.log_snr(sde.epsilon), steps + 1)
    return sde.time_at_log_snr(lam).at[0].set(sde.T).at[-1].set(sde.epsilon).astype(F32)


def _time_at(sde: SDE, lam):
    """t(λ), exact at the two ends."""
    lam_T, lam_eps = sde.log_snr(jnp.asarray(sde.T, F32)), sde.log_snr(jnp.asarray(sde.epsilon, F32))
    t = sde.time_at_log_snr(lam)
    return jnp.where(lam <= lam_T + 1e-6, sde.T, jnp.where(lam >= lam_eps - 1e-6, sde.epsilon, t)).astype(F32)


def stiffness_flow(head: EnergyHead, z, x0, c: float = STIFFNESS_C, extra_score=None, density: bool = False):
    """The probability-flow ODE for points x0 (n, d), Heun with per-point steps Δλ = c/ρ (module docstring).

    Towards the data (``density=False``: x0 drawn at T) or towards the noise (``density=True``: x0 = φ at ε, the
    divergence integrated along). Returns the end points (n, d), the divergence integrals (n,) and the steps taken (n,).
    """
    sde, d = head.sde, x0.shape[-1]
    extra = extra_score or _no_extra
    lam_T, lam_eps = sde.log_snr(jnp.asarray(sde.T, F32)), sde.log_snr(jnp.asarray(sde.epsilon, F32))
    start, end = (lam_eps, lam_T) if density else (lam_T, lam_eps)
    sign = jnp.sign(end - start)

    def flow(x, t):
        return probability_flow(head, x, t, z, extra_score)

    def divergence(x, t):
        return d * sde.f(t) - 0.5 * sde.g2(t) * (jnp.trace(score_jacobian(head, x, t, z))
                                                  + jnp.trace(jax.jacfwd(lambda y: extra(y, t))(x)))

    def rate(x, t):
        return jnp.linalg.norm(jax.jacfwd(flow)(x, t), 2) / jnp.maximum(jnp.abs(jax.grad(sde.log_snr)(t)), 1e-12)

    def one_step(x, acc, lam):
        t0 = _time_at(sde, lam)
        dlam = jnp.maximum(c / jnp.maximum(rate(x, t0), STIFFNESS_RATE_FLOOR), STIFFNESS_DLAM_MIN)
        lam1 = jnp.where(sign * (lam + sign * dlam - end) > 0, end, lam + sign * dlam)
        t1 = _time_at(sde, lam1)
        h = t1 - t0
        k1, k2 = flow(x, t0), None
        k2 = flow(x + h * k1, t1)
        if density:
            acc = acc + h * (divergence(x, t0) + divergence(x + h * k1, t1)) / 2
        return (x + h * (k1 + k2) / 2).astype(F32), jnp.asarray(acc, F32), lam1.astype(F32)

    def one(x):
        def cond(state):
            _, _, lam, i = state
            return (jnp.abs(lam - end) >= 1e-6) & (i < STIFFNESS_MAX_STEPS)

        def body(state):
            x, acc, lam, i = state
            return (*one_step(x, acc, lam), i + 1)

        x, acc, _, steps = jax.lax.while_loop(cond, body, (jnp.asarray(x, F32), jnp.zeros((), F32),
                                                           jnp.asarray(start, F32), jnp.asarray(0)))
        return x, acc, steps

    return jax.vmap(one)(x0)


def integrate_ode(head: EnergyHead, z, x0, steps: int = 32, extra_score=None, grid: str = "log_snr",
                  c: float = STIFFNESS_C):
    """The probability-flow ODE from given points x0 (n, d) at T to ε, Heun's method, on a fixed grid of ``steps``
    (``grid`` "log_snr" or "time") or with steps sized to the stiffness (``grid="stiffness"``, ``c``): the same noise
    through different solvers."""
    if grid == "stiffness":
        return stiffness_flow(head, z, x0, c, extra_score)[0]
    v = jax.vmap(lambda x, t: probability_flow(head, x, t, z, extra_score), in_axes=(0, None))
    ts = time_grid(head.sde, steps, grid)

    def step(x, pair):
        t0, t1 = pair
        dt = t1 - t0
        k1 = v(x, t0)
        k2 = v(x + dt * k1, t1)
        return (x + dt * (k1 + k2) / 2).astype(F32), None

    x, _ = jax.lax.scan(step, jnp.asarray(x0, F32), (ts[:-1], ts[1:]))
    return x


def sample_ode(head: EnergyHead, z, key, n: int, steps: int = 32, extra_score=None, grid: str = "log_snr",
               c: float = STIFFNESS_C):
    """n draws of φ for one star (n, d): ``integrate_ode`` from n draws of the reference Gaussian at T."""
    x0 = head.sde.prior_sample(key, (n, len(head.config.parameters)))
    return integrate_ode(head, z, x0, steps, extra_score, grid, c)


def sample_sde(head: EnergyHead, z, key, n: int, steps: int = 256, extra_score=None, grid: str = "log_snr"):
    """n draws of φ for one star (n, d): the reverse SDE from T to ε, Euler–Maruyama, the last step's mean."""
    sde, d = head.sde, len(head.config.parameters)
    extra = extra_score or _no_extra
    score = jax.vmap(lambda x, t: (head.score(x, t, z) + extra(x, t)).astype(F32), in_axes=(0, None))
    ts = time_grid(sde, steps, grid)
    k0, kw = jax.random.split(key)

    def step(carry, inputs):
        x, _ = carry
        t0, t1, k = inputs
        h = t0 - t1
        mean = x - h * (sde.f(t0) * x - sde.g2(t0) * score(x, t0))
        return (mean + jnp.sqrt(sde.g2(t0) * h) * jax.random.normal(k, x.shape, F32), mean), None

    x0 = sde.prior_sample(k0, (n, d))
    (_, mean), _ = jax.lax.scan(step, (x0, x0), (ts[:-1], ts[1:], jax.random.split(kw, steps)))
    return mean


def log_prob(head: EnergyHead, phi, z, steps: int = 32, grid: str = "log_snr", c: float = STIFFNESS_C):
    """log q(φ | z) for one star at points φ (n, d): the probability-flow ODE from ε to T, exact divergence (Heun), on
    a fixed grid or with steps sized to the stiffness (``grid="stiffness"``)."""
    sde = head.sde
    if grid == "stiffness":
        end, integral, _ = stiffness_flow(head, z, jnp.asarray(phi, F32), c, density=True)
        return sde.prior_log_prob(end) + integral
    d = phi.shape[-1]
    ts = time_grid(sde, steps, grid)[::-1]

    def field(x, t):
        divergence = d * sde.f(t) - 0.5 * sde.g2(t) * jnp.trace(score_jacobian(head, x, t, z))
        return probability_flow(head, x, t, z), divergence

    def one(x_start):
        def step(carry, pair):
            x, total = carry
            t0, t1 = pair
            dt = t1 - t0
            v1, d1 = field(x, t0)
            v2, d2 = field(x + dt * v1, t1)
            return (x + dt * (v1 + v2) / 2, total + dt * (d1 + d2) / 2), None

        (x_end, integral), _ = jax.lax.scan(step, (jnp.asarray(x_start, F32), jnp.zeros((), F32)),
                                            (ts[:-1], ts[1:]))
        return sde.prior_log_prob(x_end) + integral

    return jax.vmap(one)(phi)
