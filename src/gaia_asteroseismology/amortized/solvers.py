"""Sampling a head and its density: the probability-flow ODE, the reverse SDE, and the steps they take (M10.4c; lab
notebook A21, A23).

**Sampling** starts from N(0, s_T² I) and integrates from T to ε in N steps, either the probability-flow ODE (``sample_ode``),

    dx/dt = f x − ½ g² [s(x, t, z) + extra(x, t)],

by an explicit Runge–Kutta method (``method``: "euler", "heun", the default, or "rk4"; one, two or four evaluations of
the score a step, errors of order N⁻¹, N⁻², N⁻⁴), or the reverse SDE with Euler–Maruyama (``sample_sde``,
"euler_maruyama"), dx = [f x − g² (s + extra)] dt + g dW̄, returning the noise-free mean of the last step; ``sample``
picks one by name, as ``score_models``' solvers do. The N steps (``grid``) are uniform in λ = log(μ/σ) by default
("log_snr"); "edm" is Karras et al.'s (2022) grid in σ̃ = σ/μ = e^{−λ},

    σ̃_i = (σ̃_T^{1/ρ} + (i/N)(σ̃_ε^{1/ρ} − σ̃_T^{1/ρ}))^ρ,      ρ = 7,

whose steps in λ grow towards the data, Δλ ∝ σ̃^{−1/ρ} (ρ → ∞ is the uniform λ grid): finer than the λ grid at high
noise, coarser near the data, where our narrowest posteriors are resolved (their σ̃ reaches 10⁻⁵, far below images'); "time"
is uniform in t. For VE and TSVE the λ and t grids coincide; for VP, cosine and the straight path the λ grid is far more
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

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``head``                        the score head (``score.EnergyHead`` or ``score.ScoreHead``)
``steps``           N           integration steps for sampling and density (fixed grids)
``c``               c           the stiffness grid's step in units of 1/ρ
``method``          —           the solver: euler, heun, rk4 (ODE), euler_maruyama (SDE)
``EDM_RHO``         ρ           the exponent of EDM's grid (7)
``rho``             ρ, ρ₀       the drift's stiffness in λ-time, and its floor
``extra_score``                 a score added to s when sampling (prior change, likelihood)
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B11, "The score head"; how it was chosen: the lab notebook
(notes/lab_notebook), Chapters A21 and A23.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .score import F32, GRIDS, EnergyHead, score_jacobian
from .sde import SDE

FIXED_GRIDS = GRIDS + ("edm",)
SOLVER_GRIDS = FIXED_GRIDS + ("stiffness",)
EDM_RHO = 7.0
# Butcher tableaus (a, b, c) of the explicit Runge–Kutta methods: stages k_i = F(y + h Σ_j a_ij k_j, t + c_i h),
# y ← y + h Σ_i b_i k_i.
TABLEAUS = {
    "euler": (((),), (1.0,), (0.0,)),
    "heun": (((), (1.0,)), (0.5, 0.5), (0.0, 1.0)),
    "rk4": (((), (0.5,), (0.0, 0.5), (0.0, 0.0, 1.0)), (1 / 6, 1 / 3, 1 / 3, 1 / 6), (0.0, 0.5, 0.5, 1.0)),
}
ODE_METHODS = tuple(TABLEAUS)
METHODS = ODE_METHODS + ("euler_maruyama",)
STIFFNESS_C = 0.25
STIFFNESS_DLAM_MIN = 1e-3
STIFFNESS_RATE_FLOOR = 0.25
STIFFNESS_MAX_STEPS = 4000


def _no_extra(x, t):
    return jnp.zeros_like(x)


def probability_flow(head: EnergyHead, x, t, z, extra_score=None):
    """dx/dt of the probability-flow ODE at one point."""
    extra = extra_score or _no_extra
    sde = head.sde
    return (sde.f(t) * x - 0.5 * sde.g2(t) * (head.score(x, t, z) + extra(x, t))).astype(F32)


def time_grid(sde: SDE, steps: int, grid: str = "log_snr", rho: float = EDM_RHO):
    """steps + 1 times from T down to ε (module docstring): uniform in t, uniform in λ, or EDM's grid (``grid``)."""
    if grid == "time":
        return jnp.linspace(sde.T, sde.epsilon, steps + 1, dtype=F32)
    lam_T, lam_eps = sde.log_snr(jnp.asarray(sde.T, F32)), sde.log_snr(jnp.asarray(sde.epsilon, F32))
    if grid == "log_snr":
        lam = jnp.linspace(lam_T, lam_eps, steps + 1)
    elif grid == "edm":
        hi, lo = jnp.exp(-lam_T / rho), jnp.exp(-lam_eps / rho)          # σ̃^{1/ρ} at T and at ε
        lam = -rho * jnp.log(hi + jnp.linspace(0.0, 1.0, steps + 1) * (lo - hi))
    else:
        raise ValueError(f"grid must be one of {FIXED_GRIDS}")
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


def _explicit_rk(field, state, ts, method: str):
    """Integrate d(state)/dt = field(state, t) over the times ``ts`` with an explicit Runge–Kutta ``method``
    (``TABLEAUS``); ``state`` and ``field``'s value are pytrees of the same shape."""
    if method not in TABLEAUS:
        raise ValueError(f"method must be one of {ODE_METHODS}")
    a, b, c = TABLEAUS[method]
    axpy = lambda y, h, k: jax.tree.map(lambda u, v: u + h * v, y, k)      # noqa: E731

    def step(y, pair):
        t0, t1 = pair
        h = t1 - t0
        ks = []
        for i, ci in enumerate(c):
            yi = y
            for j, aij in enumerate(a[i]):
                if aij:
                    yi = axpy(yi, h * aij, ks[j])
            ks.append(field(yi, t0 + ci * h))
        for bi, k in zip(b, ks, strict=True):
            y = axpy(y, h * bi, k)
        return jax.tree.map(lambda u: u.astype(F32), y), None

    y, _ = jax.lax.scan(step, state, (ts[:-1], ts[1:]))
    return y


def integrate_ode(head: EnergyHead, z, x0, steps: int = 32, extra_score=None, grid: str = "log_snr",
                  c: float = STIFFNESS_C, method: str = "heun"):
    """The probability-flow ODE from given points x0 (n, d) at T to ε: ``method`` (Euler, Heun, RK4) on a fixed grid of
    ``steps`` (``grid`` "log_snr", "edm" or "time"), or Heun with steps sized to the stiffness (``grid="stiffness"``,
    ``c``): the same noise through different solvers."""
    if grid == "stiffness":
        if method != "heun":
            raise ValueError("the stiffness grid is Heun's")
        return stiffness_flow(head, z, x0, c, extra_score)[0]
    v = jax.vmap(lambda x, t: probability_flow(head, x, t, z, extra_score), in_axes=(0, None))
    return _explicit_rk(v, jnp.asarray(x0, F32), time_grid(head.sde, steps, grid), method)


def sample_ode(head: EnergyHead, z, key, n: int, steps: int = 32, extra_score=None, grid: str = "log_snr",
               c: float = STIFFNESS_C, method: str = "heun"):
    """n draws of φ for one star (n, d): ``integrate_ode`` from n draws of the reference Gaussian at T."""
    x0 = head.sde.prior_sample(key, (n, len(head.config.parameters)))
    return integrate_ode(head, z, x0, steps, extra_score, grid, c, method)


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


def log_prob(head: EnergyHead, phi, z, steps: int = 32, grid: str = "log_snr", c: float = STIFFNESS_C,
             method: str = "heun"):
    """log q(φ | z) for one star at points φ (n, d): the probability-flow ODE from ε to T with the exact divergence
    integrated along, by ``method`` on a fixed grid, or Heun with steps sized to the stiffness (``grid="stiffness"``)."""
    sde = head.sde
    if grid == "stiffness":
        if method != "heun":
            raise ValueError("the stiffness grid is Heun's")
        end, integral, _ = stiffness_flow(head, z, jnp.asarray(phi, F32), c, density=True)
        return sde.prior_log_prob(end) + integral
    d = phi.shape[-1]
    ts = time_grid(sde, steps, grid)[::-1]

    def field(state, t):
        x, _ = state
        divergence = d * sde.f(t) - 0.5 * sde.g2(t) * jnp.trace(score_jacobian(head, x, t, z))
        return probability_flow(head, x, t, z), divergence

    def one(x_start):
        x_end, integral = _explicit_rk(field, (jnp.asarray(x_start, F32), jnp.zeros((), F32)), ts, method)
        return sde.prior_log_prob(x_end) + integral

    return jax.vmap(one)(phi)


def sample(head: EnergyHead, z, key, n: int, method: str = "heun", steps: int | None = None, extra_score=None,
           grid: str = "log_snr", c: float = STIFFNESS_C):
    """n draws of φ for one star (n, d) by the solver named ``method``: "euler", "heun" or "rk4" (the probability-flow
    ODE, 32 steps by default) or "euler_maruyama" (the reverse SDE, 256 steps by default)."""
    if method == "euler_maruyama":
        return sample_sde(head, z, key, n, 256 if steps is None else steps, extra_score, grid)
    return sample_ode(head, z, key, n, 32 if steps is None else steps, extra_score, grid, c, method)
