"""The guided sampler: the network's probability-flow ODE with the population's guidance, each draw's exact density from
the discretized steps (T1.15 (c′); lab notebook A53, "The guided sampler we build first").

**The flow.** From x_T ~ N(0, s_T² I) to φ at t = ε, Heun's method on NPE's grid (``solvers.time_grid``),

    dx/dt = f(t) x − ½ g(t)² [s_θ(x, t) + h_t(x)],

the network's score s_θ (a score network; its Jacobian J = ∇ₓs_θ by forward-mode differentiation) and a guidance term
h_t (``GUIDANCES``):

* ``"none"``: h = 0 (NPE's own flow);
* ``"tmpd"``: Tweedie moment projection. The denoiser's mean and covariance at x,

      φ̂₀ = (x + σ_t² s_θ)/μ_t,      C_t = (σ_t²/μ_t²)(I + σ_t² J_sym),

  J_sym the symmetrized Jacobian; its 2 × 2 block on the tilted coordinates used where it is a covariance (trace and
  determinant positive), else the prior's own Tweedie covariance (1/v_π + μ_t²/σ_t²)⁻¹ I there (a differentiable guard:
  an eigenvalue floor's derivative is undefined at equal eigenvalues, NaN for an isotropic posterior; C = 0 there made
  the guidance diverge on an untrained network); then on
  the tilted coordinates (s: ν_c's and the orders'), with the tilt's Gaussian N(m, S) over the prior's N(0, v_π I),

      h_t = (1/μ_t) (I + σ_t² J)ᵀ_{·,s} [ −(S + C_ss)⁻¹ (φ̂₀,s − m) + (v_π I + C_ss)⁻¹ φ̂₀,s ],

  the gradient of log N(φ̂₀,s; m, S + C_ss) − log N(φ̂₀,s; 0, v_π I + C_ss) through φ̂₀, C held fixed in that
  formula (as TMPD does); the step's Jacobian, for the density, differentiates the map as applied, C's dependence
  on x included (a stop-gradient there gives another map's density: a toy's ESS fell from its true value to 0.07);
* ``"dps"``: the same with C = 0 (the tilt at the denoised mean);
* ``"noised"``, ``"matched"``: ``population_guidance``'s forms (the matched one a control only).

**The density.** Each Heun step is a map F_j(x); along each draw's own path,

    log q(φ) = log N(x_T; 0, s_T² I) − Σ_j log |det ∂F_j/∂x (x_j)|,

exact for what was drawn, the discretization included, whatever h is (forward-mode Jacobians, d × d).

**The density at any point** (``log_density``): the same guided field integrated backwards, from ε to T, with its
exact divergence (the trace of the velocity's Jacobian, the guidance's included),

    log q(φ) = log N(x_T; 0, s_T² I) + ∫_ε^T ∇·v(x_t, t) dt,

Heun on the same grid: the continuous flow's density, which the sampled map's matches to the integrator's error. A
defensive mixture of two flows needs it (each draw's density under the other: A54, "the mixture").

**A 2-D head as a proposal in (x, u)** (``FlowPair``; A67): a head inferring only (φ_ν, φ_n) gives draws of
x = m_ν + h_ν φ_ν and u = log₁₀ n, n = 1 + 10^{m_n + h_n φ_n}, with log q(x, u) = log q(φ) − log h_ν − log(h_n (n − 1)/n),
and its density at any (x, u) by the inverse map and ``log_density``; a product with a proposal in the other
coordinates makes it a proposal for the star's term (``importance_terms.Product``, as the hybrid's grid).

**The stochastic route** (``sample_sde_with_weights``): the guided reverse SDE (Euler–Maruyama, optionally with
Langevin corrector steps), each path weighted on the path-space target, the tilted density at x₀ times the exact forward
noising chain; its log weight's negative is the draw's effective density for the same IS step (A53, C4).

**SMC** (``smc``): twisted sequential Monte Carlo on the network's reverse chain (TDS), each guidance's twist its
potential, resampling when the ESS halves, the exact tilt applied at the end (S1: the network chain tilted by r); with
the exact L π, the remainder to the path-space target carried (S2: unbiased for Z = ∫ L π r); with the network's
density, its error at the denoised point added to the twist at checkpoints (S3′), and Metropolis–Hastings moves there
(S4) (A53, B1 and S1–S4). Any explicit density may stand in for the network's (``fit_mixture``, a mixture fitted to
its draws), and a Jacobian-free guidance may serve at high noise (``guide_high``): both keep it exact.

**With a star's exact likelihood** (production, A54): ``phi_log_target`` writes the star's integrand as a density in φ,
the pointwise likelihood at z(φ) (``z_of_phi``, ``to_z``'s map in JAX), the interim prior, the map's Jacobian and the
auxiliary conditional (``aux_conditional``), so that ``smc``'s ``log_lpi`` integrates to the term itself.

**Tempering** (``tempered_smc``; A53, T): an SMC sampler at t = ε from an explicit reference ρ (a wide mixture fitted
to S1's weighted draws, ``mixture_sample`` its draws) through ρ^{1−β} (L π r)^β, adaptive β, random-walk MH moves: a
corrector for the stars whose guided draws are flagged, with no network calls of its own.

**To the star's term's coordinates.** The term integrates over z = (log₁₀ ν_c, log₁₀ n, log₁₀ Q, s); φ also holds the
amplitude and the band ratios (``a``), integrated otherwise. So the draws' density is carried to z by the map's
Jacobian (diagonal: dz/dφ = h_ν, h_n (n − 1)/n, h_Q (Q − ½)/Q, κ s(1 − s)) and an auxiliary conditional ρ(a | core) is
divided out: any normalized ρ leaves the estimate unbiased, and the closer to the flow's own conditional the smaller its
variance, so ρ is the linear-Gaussian regression of a on the core coordinates fitted to the draws (``to_z``):

    log q_z = log q(φ) − log |det ∂z/∂φ_core| − log ρ(a | φ_core).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``phi``             φ           the network's standardized coordinates, (n, d)
``log_q``           log q(φ)    each draw's exact log density in φ
``m``, ``S``        m, S        the tilt's Gaussian in the tilted coordinates (``population_guidance.phi_gaussian``)
``v_prior``         v_π         the training prior's variance (its Gaussian stand-in)
``C``               C_t         the denoiser's covariance (Tweedie, second order)
``z``               z           (log₁₀ ν_c, log₁₀ n, log₁₀ Q, s): the star's term's coordinates
``log_q_z``         log q_z     the draws' log density in z, the auxiliary conditional divided out
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A53, "The guided sampler we build first".
"""
from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .population_guidance import PRIOR_VARIANCE, _coordinates, _log_gauss, extra_score, phi_gaussian
from .solvers import time_grid

F32 = jnp.float32
GUIDANCES = ("none", "tmpd", "dps", "noised", "matched")
CORE = ("frequency", "dnu_factor", "linewidth", "shape")          # the term's coordinates, in z's order: x, u, q, s
LSP_CORE = ("lsp_sigma", "lsp_frequency", "lsp_quality")          # with the LSP: log₁₀ σ_L, log₁₀ ν_L, log₁₀ Q_L


class NoGuidance(eqx.Module):
    """h = 0."""

    def __call__(self, x, t, s, jac):
        return jnp.zeros_like(x)

    def log_value(self, x, t, s, jac):
        return jnp.zeros((), x.dtype)


class TweedieGuidance(eqx.Module):
    """Tweedie moment projection (``"tmpd"``) or, with ``covariance=False``, DPS (module docstring)."""

    m: jax.Array
    big_s: jax.Array
    sde: object = eqx.field(static=True)
    i_nu: int = eqx.field(static=True)
    i_n: int = eqx.field(static=True)
    covariance: bool = eqx.field(static=True)

    def __call__(self, x, t, s, jac):
        mu, sig = self.sde.mu(t), self.sde.sigma(t)
        idx = jnp.array([self.i_nu, self.i_n])
        phi0 = (x + sig**2 * s) / mu
        p = phi0[idx]
        c_ss = self._c_ss(x, t, jac) if self.covariance else jnp.zeros((2, 2), x.dtype)
        g = (-jnp.linalg.solve(self.big_s + c_ss, p - self.m)
             + jnp.linalg.solve(PRIOR_VARIANCE * jnp.eye(2, dtype=x.dtype) + c_ss, p))
        dphi0 = (jnp.eye(x.shape[0], dtype=x.dtype) + sig**2 * jac) / mu           # ∂φ̂₀/∂x
        return (dphi0[idx].T @ g).astype(x.dtype)

    def log_value(self, x, t, s, jac):
        """The twist this guidance is the gradient of (C held fixed): log N(φ̂₀,s; m, S + C_ss) − log N(φ̂₀,s; 0,
        v_π I + C_ss) (SMC's potentials)."""
        mu, sig = self.sde.mu(t), self.sde.sigma(t)
        idx = jnp.array([self.i_nu, self.i_n])
        p = ((x + sig**2 * s) / mu)[idx]
        c_ss = self._c_ss(x, t, jac) if self.covariance else jnp.zeros((2, 2), x.dtype)
        return (_log_gauss(p, self.m, self.big_s + c_ss)
                - _log_gauss(p, jnp.zeros(2, x.dtype), PRIOR_VARIANCE * jnp.eye(2, dtype=x.dtype) + c_ss))

    def _c_ss(self, x, t, jac):
        """The tilted block of C_t from the symmetrized Jacobian, used where it is a covariance (trace and determinant
        positive); else the prior's own Tweedie covariance, (1/v_π + μ_t²/σ_t²)⁻¹ I: bounded, so that a network whose
        Jacobian fails the test (an untrained one did, everywhere) cannot turn the guidance into DPS against a narrow
        population, which diverges. No eigendecomposition: its derivative is undefined at equal eigenvalues (an
        isotropic posterior), and the density differentiates this map. No stop_gradient either: h is defined with C held
        fixed, but the map the flow applies depends on x through C, and the density needs that map's true Jacobian."""
        mu, sig = self.sde.mu(t), self.sde.sigma(t)
        idx = jnp.array([self.i_nu, self.i_n])
        sym = 0.5 * (jac + jac.T)
        c_raw = (sig**2 / mu**2) * (jnp.eye(2, dtype=x.dtype) + sig**2 * sym[jnp.ix_(idx, idx)])
        ok = (jnp.trace(c_raw) > 0) & (jnp.linalg.det(c_raw) > 0)
        c_prior = jnp.eye(2, dtype=x.dtype) / (1.0 / PRIOR_VARIANCE + mu**2 / sig**2)
        return jnp.where(ok, c_raw, c_prior)


class ExtraGuidance(eqx.Module):
    """``population_guidance``'s forms, which need neither the score nor its Jacobian."""

    extra: eqx.Module

    def __call__(self, x, t, s, jac):
        return self.extra(x, t)

    def log_value(self, x, t, s, jac):
        return self.extra.log_value(x, t)


def guidance(form: str, space, sde, pop_mean, pop_cov, post_pairs=None):
    """The guidance module of ``form`` (``GUIDANCES``) for one star's tilt N(pop_mean, pop_cov) over (log ν_c, log Δν)."""
    if form not in GUIDANCES:
        raise ValueError(f"form must be one of {GUIDANCES}")
    if form == "none":
        return NoGuidance()
    i_nu, i_n, coords = _coordinates(space)
    if form in ("tmpd", "dps"):
        m, s = phi_gaussian(coords, pop_mean, pop_cov)
        return TweedieGuidance(jnp.asarray(m, F32), jnp.asarray(s, F32), sde, i_nu, i_n, form == "tmpd")
    return ExtraGuidance(extra_score(space, sde, pop_mean, pop_cov, form, post_pairs))


def _needs_jacobian(guide) -> bool:
    return isinstance(guide, TweedieGuidance)


def _velocity(head, z, guide, x, t):
    sde = head.sde

    def score(y):
        return head.score(y, t, z)
    s = score(x)
    jac = jax.jacfwd(score)(x) if _needs_jacobian(guide) else None
    return sde.f(t) * x - 0.5 * sde.g2(t) * (s + guide(x, t, s, jac))


@eqx.filter_jit
def sample_with_density(head, z, guide, key, n: int, steps: int = 32):
    """n draws of φ for one star (encoding ``z``) and each draw's exact log density (module docstring): (φ (n, d),
    log q (n,))."""
    d = len(head.config.parameters)
    x0 = head.sde.prior_sample(key, (n, d))
    log_q0 = head.sde.prior_log_prob(x0)
    ts = time_grid(head.sde, steps)

    def one(x, log_q):
        def step(carry, pair):
            y, lq = carry
            t0, t1 = pair
            h = t1 - t0

            def heun(u):
                k1 = _velocity(head, z, guide, u, t0)
                k2 = _velocity(head, z, guide, u + h * k1, t1)
                return u + 0.5 * h * (k1 + k2)
            y1 = heun(y)
            _, logdet = jnp.linalg.slogdet(jax.jacfwd(heun)(y))
            return (y1.astype(F32), lq - logdet), None
        (y, lq), _ = jax.lax.scan(step, (x, log_q), (ts[:-1], ts[1:]))
        return y, lq
    return jax.vmap(one)(x0, log_q0)


@eqx.filter_jit
def log_density(head, z, guide, phi, steps: int = 32):
    """log q(φ) of the flow guided by ``guide`` at given points φ (n, d) for one star (module docstring, "The density
    at any point"): the reverse probability-flow ODE with its exact divergence."""
    ts = time_grid(head.sde, steps)[::-1]                  # from ε to T

    def field(x, t):
        v = _velocity(head, z, guide, x, t)
        div = jnp.trace(jax.jacfwd(lambda y: _velocity(head, z, guide, y, t))(x))
        return v, div

    def one(x):
        def step(carry, pair):
            y, acc = carry
            t0, t1 = pair
            h = t1 - t0
            v1, d1 = field(y, t0)
            v2, d2 = field(y + h * v1, t1)
            return ((y + 0.5 * h * (v1 + v2)).astype(F32), acc + 0.5 * h * (d1 + d2)), None
        (x_t, acc), _ = jax.lax.scan(step, (jnp.asarray(x, F32), jnp.zeros((), F32)), (ts[:-1], ts[1:]))
        return head.sde.prior_log_prob(x_t) + acc
    return jax.vmap(one)(jnp.asarray(phi, F32))


class FlowPair:
    """A 2-D head's flow as a proposal in (x, u) (module docstring, "A 2-D head as a proposal"): ``sample(n, rng)`` and
    ``log_density(xu)`` (the reverse ODE at any point), always in full batches of ``batch`` (the last padded), so that
    the compiled shapes do not depend on n."""

    def __init__(self, head, space, z, guide, steps: int = 32, batch: int = 1024):
        if tuple(space.names) != ("frequency", "dnu_factor"):
            raise ValueError(f"FlowPair needs a head inferring (frequency, dnu_factor), not {space.names}")
        self.head, self.z, self.guide, self.steps, self.batch = head, z, guide, steps, batch
        self.m_nu, self.h_nu, self.m_n, self.h_n = _coordinates(space)[2]

    def _xu(self, phi):
        phi = np.asarray(phi, float)
        x = self.m_nu + self.h_nu * phi[:, 0]
        n = 1.0 + 10.0 ** (self.m_n + self.h_n * phi[:, 1])
        log_jac = np.log(self.h_nu) + np.log(self.h_n * (n - 1.0) / n)
        return np.column_stack([x, np.log10(n)]), log_jac

    def sample(self, n, rng):
        key = jax.random.PRNGKey(int(rng.integers(2**31 - 1)))
        out = [self._xu(np.asarray(sample_with_density(self.head, self.z, self.guide, jax.random.fold_in(key, b),
                                                         self.batch, self.steps)[0]))[0]
               for b in range(0, n, self.batch)]
        return np.concatenate(out)[:n] if out else np.zeros((0, 2))

    def log_density(self, xu):
        xu = np.atleast_2d(np.asarray(xu, float))
        ok = xu[:, 1] > 0                                  # n > 1
        phi = np.column_stack([(xu[:, 0] - self.m_nu) / self.h_nu,
                               (np.log10(np.where(ok, 10.0 ** xu[:, 1] - 1.0, 1.0)) - self.m_n) / self.h_n])
        pad = np.concatenate([phi, np.zeros((-len(phi) % self.batch, 2))])
        lq = np.concatenate([np.asarray(log_density(self.head, self.z, self.guide, pad[b:b + self.batch], self.steps))
                             for b in range(0, len(pad), self.batch)])[:len(phi)] if len(phi) else np.zeros(0)
        _, log_jac = self._xu(phi)
        return np.where(ok & np.isfinite(lq), lq - log_jac, -np.inf)


def _log_normal(x, mean, var):
    """log N(x; mean, var I) for a scalar var."""
    d = x.shape[-1]
    return -0.5 * jnp.sum((x - mean) ** 2) / var - 0.5 * d * jnp.log(2 * jnp.pi * var)


@eqx.filter_jit
def sample_sde_with_weights(head, z, guide, key, n: int, steps: int = 64, corrector: int = 0,
                            corrector_scale: float = 0.1):
    """The stochastic route (A53, C4): n paths of the guided reverse SDE by Euler–Maruyama, with ``corrector`` Langevin
    steps at each level (predictor–corrector, step ε_L = ``corrector_scale`` σ_t²), and each path's log weight on the
    path-space target π*(x_{0:N}) = target(x₀) Π_j q(x_{j+1} | x_j), q the exact forward noising chain:

        log w_path = Σ_j log q(x_{j+1} | x_j) − log N(x_N; 0, s_T² I) − Σ_j log p_rev(x_j | x_{j+1})
                     + Σ_corrector [log L(x_old | x_new) − log K(x_new | x_old)],

    the corrector's backward kernel L the same Langevin step taken from the new point (any normalized L leaves the
    estimate unbiased). Then w = target(x₀) e^{log w_path} and E[w] = ∫ target exactly; the IS step takes
    log q_eff = −log w_path as the draw's density (``estimate_from_draws``, ``to_z``). Returns (x₀ (n, d), log q_eff)."""
    sde = head.sde
    d = len(head.config.parameters)
    k0, key = jax.random.split(key)
    x_n = sde.prior_sample(k0, (n, d))
    ts = time_grid(sde, steps)

    def one(x, k):
        log_w = -_log_normal(x, 0.0, sde.scale(sde.T) ** 2)

        def drift(y, t):
            s = head.score(y, t, z)
            jac = jax.jacfwd(lambda u: head.score(u, t, z))(y) if _needs_jacobian(guide) else None
            return s + guide(y, t, s, jac)

        def step(carry, pair):
            y, lw, kk = carry
            t0, t1 = pair                                     # t1 < t0: from more noise to less
            h = t1 - t0
            kk, k1, k2 = jax.random.split(kk, 3)
            mean = y + (sde.f(t0) * y - sde.g2(t0) * drift(y, t0)) * h
            var = sde.g2(t0) * jnp.abs(h)
            y1 = mean + jnp.sqrt(var) * jax.random.normal(k1, y.shape)
            lw = lw - _log_normal(y1, mean, var)
            a = sde.mu(t0) / sde.mu(t1)                       # the forward kernel from t1 to t0
            fvar = sde.sigma(t0) ** 2 - a**2 * sde.sigma(t1) ** 2
            lw = lw + _log_normal(y, a * y1, fvar)

            def correct(c, kc):
                yc, lwc = c
                eps = corrector_scale * sde.sigma(t1) ** 2
                m_f = yc + eps * drift(yc, t1)
                y2 = m_f + jnp.sqrt(2 * eps) * jax.random.normal(kc, yc.shape)
                m_b = y2 + eps * drift(y2, t1)
                return (y2.astype(F32), (lwc + _log_normal(yc, m_b, 2 * eps) - _log_normal(y2, m_f, 2 * eps)).astype(F32)), None
            if corrector:
                (y1, lw), _ = jax.lax.scan(correct, (y1.astype(F32), lw.astype(F32)), jax.random.split(k2, corrector))
            return (y1.astype(F32), lw.astype(F32), kk), None
        (x0, lw, _), _ = jax.lax.scan(step, (x, log_w.astype(F32), k), (ts[:-1], ts[1:]))
        return x0, -lw
    return jax.vmap(one)(x_n, jax.random.split(key, n))


@eqx.filter_jit
def smc(head, z, guide, log_tilt, key, n: int, steps: int = 256, threshold: float = 0.5, log_lpi=None, log_net=None,
        levels: tuple = (), betas: tuple = (), mh_moves: int = 0, mh_scale: float = 2.38, guide_high=None,
        sigma_switch: float = 0.0):
    """Twisted sequential Monte Carlo on the network's reverse chain (TDS, Wu et al. 2023; A53, B1 and S1–S4).

    **S1** (``log_lpi`` None): n particles from x_N ~ N(0, s_T² I), moved by the guided Euler–Maruyama step K, weighted by

        G_j = p_θ(x_j | x_{j+1}) r̃_j(x_j) / [K(x_j | x_{j+1}) r̃_{j+1}(x_{j+1})],

    p_θ the unguided step, r̃ the twist, resampled (systematic) when the ESS falls below ``threshold`` n; at the end
    multiplied by the exact tilt over the twist, ``log_tilt(x₀)`` − log r̃_ε(x₀). The particles then target the
    network chain's marginal tilted by r, and the product of the mean weights is an unbiased estimate of its
    normalizing constant ∫ p_θ(x₀) r(x₀) dx₀.

    **S2** (``log_lpi``, the exact log L π at φ): each particle also carries the remainder that turns the network's
    weight into the path-space weight on the target L π r (x₀) Π_j q(x_{j+1} | x_j), q the exact forward noising step,

        log R = log Lπ(x₀) − log N(x_N; 0, s_T² I) + Σ_j log q(x_{j+1} | x_j) − Σ_j log p_θ(x_j | x_{j+1}),

    inherited at resampling, which goes on the twisted weights alone (resampling on any positive weights, the rest
    carried, keeps the estimate exact); then Ẑ is unbiased for Z = ∫ L π r and the weights returned are the path-space
    ones.

    **S3′** (also ``log_net``, the network's noised marginal log p_θ,t(x), and checkpoint ``levels`` with their
    ``betas``, ``checkpoints``): the twist takes the network's error at the denoised point,

        r̃′_j(x_j) = r̃_j(x_j) [Lπ(φ̂₀(x_c)) / p_θ,ε(φ̂₀(x_c))]^{β_c},

    φ̂₀ Tweedie's mean, c the latest checkpoint at or above level j (x_c the particle's state there): resampling then
    favours the particles the network under-weighs. Any positive twist telescopes, so Ẑ stays exact.

    **S4** (``mh_moves`` > 0): at each checkpoint, after resampling, random-walk Metropolis–Hastings moves leave

        ψ_c(x) = p_θ,t_c(x) r̃′_c(x)

    invariant (the proposal's covariance the particles' times ``mh_scale``²/d). In the path-space frame, whose
    intermediate target is ψ_c(x_c) Π_{j≥c} q(x_{j+1} | x_j) with the forward noising as backward kernel, a ψ_c-invariant
    move leaves each particle's full weight unchanged (Del Moral et al. 2006); the full weight is the twisted weight
    times R times p_θ,t(x_c), so R absorbs log p_θ,t(x_old) − log p_θ,t(x_new).

    **The density and the high-noise guidance are free.** ``log_net`` need not be the network's density: any explicit
    positive function of (x, t) keeps every step above exact (a twist telescopes; the MH frame holds for any explicit
    ψ_c), and only its closeness to the network's noised marginal sets the variance, so a mixture fitted to the network's
    own draws (``fit_mixture``) replaces the ODE's density. Likewise ``guide_high``, a guidance used (proposal and twist)
    at the levels whose σ_t is above ``sigma_switch``, e.g. one that needs no score Jacobian; at the switch the twist
    changes at a fixed state, the weights multiplied by the new twist over the old.

    Returns (x₀ (n, d), normalized log weights (n,), log Ẑ, the number of resamplings, the MH acceptance rate)."""
    sde = head.sde
    d = len(head.config.parameters)
    k0, key = jax.random.split(key)
    ts = time_grid(sde, steps)
    if (levels or mh_moves) and (log_lpi is None or log_net is None):
        raise ValueError("checkpoints and MH moves need log_lpi and log_net")
    is_cp = np.zeros(steps + 1, bool)
    beta_at = np.zeros(steps + 1, np.float32)
    for lv, b in zip(levels, betas, strict=True):
        is_cp[lv], beta_at[lv] = True, b
    is_cp, beta_at = jnp.asarray(is_cp), jnp.asarray(beta_at)

    with jax.ensure_compile_time_eval():
        below = np.flatnonzero(np.asarray(sde.sigma(time_grid(sde, steps))) <= sigma_switch)
    switch = 0 if guide_high is None else (int(below[0]) if len(below) else steps)   # the first low-noise level

    def score_jac(x, t, need):
        def score(y):
            return head.score(y, t, z)
        return score(x), (jax.jacfwd(score)(x) if need else jnp.zeros((d, d), x.dtype))

    def twist(guide, need):
        return lambda x, t, s, jac: guide.log_value(x, t, s, jac if need else None)

    def error_at(x, t, s):                   # log [Lπ / p_θ,ε] at Tweedie's mean, floored (``ERROR_FLOOR``)
        phi0 = (x + sde.sigma(t) ** 2 * s) / sde.mu(t)
        return jnp.maximum(log_lpi(phi0) - log_net(phi0, sde.epsilon), ERROR_FLOOR)

    def normalize(lw):
        return lw - jax.scipy.special.logsumexp(lw)

    g0 = guide_high if switch > 0 else guide
    x = sde.prior_sample(k0, (n, d))
    s, jac = jax.vmap(score_jac, in_axes=(0, None, None))(x, ts[0], _needs_jacobian(g0))
    tw = jax.vmap(twist(g0, _needs_jacobian(g0)), in_axes=(0, None, 0, 0))(x, ts[0], s, jac)   # the guidance's twist
    err = jnp.zeros(n)                                                    # the latest checkpoint's error, its β
    beta = jnp.zeros(())
    log_z = jax.scipy.special.logsumexp(tw) - jnp.log(n)
    lw = normalize(tw)
    res = -jax.vmap(lambda xi: _log_normal(xi, 0.0, sde.scale(sde.T) ** 2))(x)

    def make_step(guide):
        need = _needs_jacobian(guide)
        tw_fn = twist(guide, need)

        def step(carry, inp):
            x, s, jac, tw, err, beta, lw, log_z, n_res, acc, kk, res = carry
            t0, t1, cp, b1 = inp
            h = t1 - t0
            kk, k_move, k_res, k_mh = jax.random.split(kk, 4)
            var = sde.g2(t0) * jnp.abs(h)
            base = x + (sde.f(t0) * x - sde.g2(t0) * s) * h
            guided = jax.vmap(lambda xi, si, ji: guide(xi, t0, si, ji if need else None))(x, s, jac)
            mean = base - sde.g2(t0) * guided * h
            x1 = mean + jnp.sqrt(var) * jax.random.normal(k_move, x.shape)
            log_ratio = (-0.5 * jnp.sum((x1 - base) ** 2, axis=1) + 0.5 * jnp.sum((x1 - mean) ** 2, axis=1)) / var
            a = sde.mu(t0) / sde.mu(t1)                                    # the forward step from t1 back up to t0
            fvar = sde.sigma(t0) ** 2 - a**2 * sde.sigma(t1) ** 2
            res1 = (res + jax.vmap(lambda xo, xn: _log_normal(xo, a * xn, fvar))(x, x1)
                    - jax.vmap(lambda xn, b: _log_normal(xn, b, var))(x1, base))
            s1, jac1 = jax.vmap(score_jac, in_axes=(0, None, None))(x1, t1, need)
            tw1 = jax.vmap(tw_fn, in_axes=(0, None, 0, 0))(x1, t1, s1, jac1)
            if levels:
                err1 = jnp.where(cp, jax.vmap(error_at, in_axes=(0, None, 0))(x1, t1, s1), err)
                beta1 = jnp.where(cp, b1, beta)
            else:
                err1, beta1 = err, beta
            lw1 = lw + log_ratio + (tw1 + beta1 * err1) - (tw + beta * err)
            log_z = log_z + jax.scipy.special.logsumexp(lw1)
            lw1 = normalize(lw1)
            ess = 1.0 / jnp.sum(jnp.exp(2 * lw1))
            u = (jax.random.uniform(k_res) + jnp.arange(n)) / n
            idx = jnp.clip(jnp.searchsorted(jnp.cumsum(jnp.exp(lw1)), u), 0, n - 1)
            do = ess < threshold * n
            pick = lambda v: jnp.where(do, v[idx], v)                                     # noqa: E731
            x1, s1, jac1, tw1, err1, res1 = pick(x1), pick(s1), pick(jac1), pick(tw1), pick(err1), pick(res1)
            lw1 = jnp.where(do, jnp.full(n, -jnp.log(n)), lw1)

            def move(c, km):
                xm, sm, jm, twm, em, nm, am = c          # nm: log p_θ,t at the particle
                w = jnp.exp(lw1)
                mu_p = w @ xm
                cov = (xm - mu_p).T @ ((xm - mu_p) * w[:, None]) + 1e-8 * jnp.eye(d)
                chol = jnp.linalg.cholesky(cov * mh_scale**2 / d)
                k1, k2 = jax.random.split(km)
                xp = xm + jax.random.normal(k1, xm.shape) @ chol.T
                sp, jp = jax.vmap(score_jac, in_axes=(0, None, None))(xp, t1, need)
                twp = jax.vmap(tw_fn, in_axes=(0, None, 0, 0))(xp, t1, sp, jp)
                ep = jax.vmap(error_at, in_axes=(0, None, 0))(xp, t1, sp)
                np_ = jax.vmap(log_net, in_axes=(0, None))(xp, t1)
                accept = (jnp.log(jax.random.uniform(k2, (n,)))
                          < (np_ + twp + beta1 * ep) - (nm + twm + beta1 * em))
                sel = lambda new, old: jnp.where(accept.reshape((-1,) + (1,) * (new.ndim - 1)), new, old)  # noqa: E731
                return (sel(xp, xm), sel(sp, sm), sel(jp, jm), sel(twp, twm), sel(ep, em), sel(np_, nm),
                        am + jnp.mean(accept)), None
            if mh_moves:
                n_old = jax.vmap(log_net, in_axes=(0, None))(x1, t1)
                (xm, sm, jm, twm, em, n_new, am), _ = jax.lax.scan(
                    move, (x1, s1, jac1, tw1, err1, n_old, jnp.zeros(())), jax.random.split(k_mh, mh_moves))
                res_m = res1 + n_old - n_new
                x1, s1, jac1, tw1, err1, res1 = (jnp.where(cp, new, old) for new, old in
                                                 ((xm, x1), (sm, s1), (jm, jac1), (twm, tw1), (em, err1), (res_m, res1)))
                acc = acc + jnp.where(cp, am / mh_moves, 0.0)
            return (x1.astype(F32), s1.astype(F32), jac1.astype(F32), tw1.astype(F32), err1.astype(F32),
                    beta1.astype(F32), lw1.astype(F32), log_z.astype(F32), n_res + do.astype(jnp.int32),
                    acc.astype(F32), kk, res1.astype(F32)), None
        return step

    carry = (x.astype(F32), s.astype(F32), jac.astype(F32), tw.astype(F32), err.astype(F32), beta.astype(F32),
             lw.astype(F32), log_z.astype(F32), jnp.zeros((), jnp.int32), jnp.zeros((), F32), key, res.astype(F32))
    inputs = (ts[:-1], ts[1:], is_cp[1:], beta_at[1:])
    if switch > 0:                                   # the high-noise guidance down to level `switch`, then the twist swapped
        carry, _ = jax.lax.scan(make_step(guide_high), carry, jax.tree_util.tree_map(lambda v: v[:switch], inputs))
        x, s, jac, tw, err, beta, lw, log_z, n_res, acc, kk, res = carry
        need = _needs_jacobian(guide)
        s, jac = jax.vmap(score_jac, in_axes=(0, None, None))(x, ts[switch], need)
        tw_new = jax.vmap(twist(guide, need), in_axes=(0, None, 0, 0))(x, ts[switch], s, jac)
        lw = lw + tw_new - tw
        log_z = log_z + jax.scipy.special.logsumexp(lw)
        lw = normalize(lw)
        carry = (x, s.astype(F32), jac.astype(F32), tw_new.astype(F32), err, beta, lw.astype(F32), log_z.astype(F32),
                 n_res, acc, kk, res)
        inputs = jax.tree_util.tree_map(lambda v: v[switch:], inputs)
    (x, s, jac, tw, err, beta, lw, log_z, n_res, acc, _, res), _ = jax.lax.scan(make_step(guide), carry, inputs)
    final = lw + jax.vmap(log_tilt)(x) - (tw + beta * err)
    if log_lpi is not None:
        final = final + res + jax.vmap(log_lpi)(x)
    log_z = log_z + jax.scipy.special.logsumexp(final)
    return x, normalize(final), log_z, n_res, acc / max(len(levels), 1)


def checkpoints(steps: int, n_checkpoints: int, sigma_max: float, sde) -> tuple:
    """The levels (indices into the steps, 1 … steps) where S3′'s twist takes the network's error: ``n_checkpoints``
    evenly spaced among the levels whose noise σ_t is below ``sigma_max``, the last at t = ε; and their β, rising
    linearly to 1."""
    ts = np.asarray(time_grid(sde, steps))
    sig = np.asarray(sde.sigma(jnp.asarray(ts)))
    low = np.flatnonzero(sig[1:] <= sigma_max) + 1
    idx = np.unique(np.round(np.linspace(low[0], steps, n_checkpoints)).astype(int))
    betas = np.linspace(1.0 / len(idx), 1.0, len(idx))
    return tuple(int(i) for i in idx), tuple(float(b) for b in betas)


def to_z(space, phi, log_q, lsp: bool = False):
    """The draws in z and their log density there, the auxiliary coordinates divided out by a linear-Gaussian
    conditional fitted to the draws (module docstring): (z (n, 4), log q_z (n,)). ``lsp``: the one model's head
    (``parameters.TEMPLATE_G_LSP``), z then (n, 7) with (log₁₀ σ_L, log₁₀ ν_L, log₁₀ Q_L) after (x, u, q, s), as
    ``importance_terms.Box.of(..., lsp_box)`` orders them: σ_L and ν_L are the head's coordinates scaled (Jacobian
    h), Q_L's is log₁₀(Q_L − ½) (Jacobian h (Q_L − ½)/Q_L, as the template's Q)."""
    names = list(space.names)
    if lsp and not all(n in names for n in LSP_CORE):
        raise ValueError(f"to_z(lsp=True) needs a head inferring {LSP_CORE}; this one infers {names}")
    core = [names.index(n) for n in CORE + (LSP_CORE if lsp else ())]
    aux = [i for i in range(len(names)) if i not in core]
    phi, log_q = np.asarray(phi, float), np.asarray(log_q, float)
    ok = np.all(np.isfinite(phi), axis=1) & np.isfinite(log_q)
    c = dict(zip(names, zip(space.centres, space.scales, strict=True), strict=True))
    raw = {n: c[n][0] + c[n][1] * phi[:, names.index(n)] for n in CORE}
    n_orders = 1.0 + 10.0 ** raw["dnu_factor"]
    q = 0.5 + 10.0 ** raw["linewidth"]
    s = 1.0 / (1.0 + np.exp(-raw["shape"]))
    z = np.stack([raw["frequency"], np.log10(n_orders), np.log10(q), s], axis=-1)
    log_jac = (np.log(c["frequency"][1]) + np.log(c["dnu_factor"][1] * (n_orders - 1.0) / n_orders)
               + np.log(c["linewidth"][1] * (q - 0.5) / q) + np.log(c["shape"][1] * s * (1.0 - s)))
    if lsp:
        raw.update({n: c[n][0] + c[n][1] * phi[:, names.index(n)] for n in LSP_CORE})
        q_l = 0.5 + 10.0 ** raw["lsp_quality"]
        z = np.column_stack([z, raw["lsp_sigma"], raw["lsp_frequency"], np.log10(q_l)])
        log_jac = (log_jac + np.log(c["lsp_sigma"][1]) + np.log(c["lsp_frequency"][1])
                   + np.log(c["lsp_quality"][1] * (q_l - 0.5) / q_l))
    log_rho = np.zeros(len(phi))
    if aux:
        a, b = phi[:, aux], phi[:, core]
        design = np.column_stack([np.ones(len(b)), b])
        coef, *_ = np.linalg.lstsq(design[ok], a[ok], rcond=None)
        resid = a - design @ coef
        cov = np.atleast_2d(np.cov(resid[ok], rowvar=False)) + 1e-9 * np.eye(len(aux))
        inv = np.linalg.inv(cov)
        log_rho = (-0.5 * np.einsum("ij,jk,ik->i", resid, inv, resid)
                   - 0.5 * np.linalg.slogdet(2 * np.pi * cov)[1])
    out = np.where(ok, log_q - log_jac - log_rho, np.nan)
    return z, out


OUTSIDE = -1e30          # log Lπ outside the box: zero weight, finite (SMC normalizes weights; all −∞ would give NaN)
ERROR_FLOOR = -1e4       # S3′'s twist error floored: a particle whose denoised point leaves the box (log Lπ = OUTSIDE)
                         # and comes back would add −10³⁰ then +10³⁰ to its log weight, which float32 cannot cancel
                         # (study 94: a star's log Ẑ of 7.6 × 10²²); any positive twist telescopes, so the floor keeps
                         # the estimate exact, and the final weight still takes the true log Lπ


def aux_conditional(space, phi, lsp: bool = False) -> dict:
    """``to_z``'s auxiliary conditional ρ(a | φ_core), the linear-Gaussian regression of the auxiliary coordinates (the
    amplitude, the band ratios) on the core ones, fitted to draws ``phi``, as arrays for ``phi_log_target``."""
    names = list(space.names)
    core = [names.index(n) for n in CORE + (LSP_CORE if lsp else ())]
    aux = [i for i in range(len(names)) if i not in core]
    phi = np.asarray(phi, float)
    ok = np.all(np.isfinite(phi), axis=1)
    if not aux:
        return {"core": core, "aux": aux}
    design = np.column_stack([np.ones(int(ok.sum())), phi[ok][:, core]])
    coef, *_ = np.linalg.lstsq(design, phi[ok][:, aux], rcond=None)
    resid = phi[ok][:, aux] - design @ coef
    cov = np.atleast_2d(np.cov(resid, rowvar=False)) + 1e-9 * np.eye(len(aux))
    return {"core": core, "aux": aux, "coef": coef, "inv": np.linalg.inv(cov),
            "logdet": float(np.linalg.slogdet(2 * np.pi * cov)[1])}


def z_of_phi(space, phi, lsp: bool = False):
    """One point's z and log |det ∂z/∂φ_core|, traceable: ``to_z``'s map (module docstring) in JAX."""
    c = dict(zip(space.names, zip(space.centres, space.scales, strict=True), strict=True))
    names = list(space.names)

    def raw(n):
        return c[n][0] + c[n][1] * phi[names.index(n)]
    n_orders = 1.0 + 10.0 ** raw("dnu_factor")
    q = 0.5 + 10.0 ** raw("linewidth")
    s = jax.nn.sigmoid(raw("shape"))
    z = [raw("frequency"), jnp.log10(n_orders), jnp.log10(q), s]
    log_jac = (jnp.log(c["frequency"][1]) + jnp.log(c["dnu_factor"][1] * (n_orders - 1.0) / n_orders)
               + jnp.log(c["linewidth"][1] * (q - 0.5) / q) + jnp.log(c["shape"][1] * s * (1.0 - s)))
    if lsp:
        q_l = 0.5 + 10.0 ** raw("lsp_quality")
        z += [raw("lsp_sigma"), raw("lsp_frequency"), jnp.log10(q_l)]
        log_jac = (log_jac + jnp.log(c["lsp_sigma"][1]) + jnp.log(c["lsp_frequency"][1])
                   + jnp.log(c["lsp_quality"][1] * (q_l - 0.5) / q_l))
    return jnp.stack(z), log_jac


def phi_log_target(space, point, lo, hi, log_prior: float, aux: dict, lsp: bool = False):
    """log of the star's integrand as a density in φ, for ``smc``'s ``log_lpi``: the pointwise likelihood ``point`` (a
    ``CellEvaluator.point_function``, of θ = (ν_c, Γ, s, c[, σ_L, ν_L, Q_L])) at z(φ), the interim prior inside the box
    [``lo``, ``hi``] (``log_prior`` its constant), the map's Jacobian, and the auxiliary conditional ρ(a | φ_core)
    (``aux_conditional``): its integral over φ is the term's over z, any normalized ρ keeping it exact. Outside the box
    ``OUTSIDE``, finite."""
    from .nested_reference import theta_of_z_jax
    lo, hi = jnp.asarray(lo), jnp.asarray(hi)
    core, idx = jnp.asarray(aux["core"]), jnp.asarray(aux["aux"], int)

    def f(phi):
        phi = jnp.asarray(phi, jnp.float64)
        z, log_jac = z_of_phi(space, phi, lsp)
        inside = jnp.all((z >= lo) & (z <= hi))
        zs = jnp.where(inside, z, 0.5 * (lo + hi))
        th = theta_of_z_jax(zs)
        if lsp:
            th = jnp.concatenate([th, 10.0 ** zs[4:7]])
        ll = point(th)
        log_rho = 0.0
        if aux["aux"]:
            r = phi[idx] - jnp.concatenate([jnp.ones(1), phi[core]]) @ jnp.asarray(aux["coef"])
            log_rho = -0.5 * r @ jnp.asarray(aux["inv"]) @ r - 0.5 * aux["logdet"]
        out = ll + log_prior + log_jac + log_rho
        return jnp.where(inside & jnp.isfinite(out), out, OUTSIDE).astype(F32)
    return f


class MixtureScore(eqx.Module):
    """A stand-in network whose posterior is a Gaussian mixture in φ, Σ_k w_k N(m_k, S_k): its noised density stays a
    mixture, Σ_k w_k N(x; μ_t m_k, μ_t² S_k + σ_t² I), so its score is exact at every t (the toys of A53 and the tests;
    a known answer for any sampler). ``score(x, t, z)`` as a head's, ``z`` ignored."""

    w: jax.Array
    m: jax.Array
    s: jax.Array
    sde: object = eqx.field(static=True)
    config: object = eqx.field(static=True)

    def log_pt(self, x, t):
        mu, sig = self.sde.mu(t), self.sde.sigma(t)
        cov = mu**2 * self.s + sig**2 * jnp.eye(self.m.shape[1])
        d = x - mu * self.m
        lp = (-0.5 * jnp.einsum("ki,kij,kj->k", d, jnp.linalg.inv(cov), d)
              - 0.5 * jnp.linalg.slogdet(2 * jnp.pi * cov)[1])
        return jax.scipy.special.logsumexp(jnp.log(self.w) + lp)

    def score(self, x, t, z):
        return jax.grad(self.log_pt)(x, t)


def mixture_sample(mix: MixtureScore, key, n: int):
    """n draws of a ``MixtureScore``'s density at t = ε (μ ≈ 1, σ ≈ 0: the mixture itself) and their log density."""
    k1, k2 = jax.random.split(key)
    comp = jax.random.choice(k1, len(mix.w), (n,), p=mix.w)
    chol = jnp.linalg.cholesky(mix.s)
    x = mix.m[comp] + jnp.einsum("nij,nj->ni", chol[comp], jax.random.normal(k2, (n, mix.m.shape[1])))
    return x, jax.vmap(lambda y: mix.log_pt(y, mix.sde.epsilon))(x)


def mixture_score(weights, means, covs, sde, parameters) -> MixtureScore:
    """``MixtureScore`` from arrays, its ``config.parameters`` the names of φ's coordinates."""
    from types import SimpleNamespace
    return MixtureScore(jnp.asarray(weights, F32) / jnp.sum(jnp.asarray(weights, F32)), jnp.asarray(means, F32),
                        jnp.asarray(covs, F32), sde, SimpleNamespace(parameters=tuple(parameters)))


def fit_mixture(phi, sde, parameters, log_w=None, n_components: int = 3, inflate: float = 1.0, iters: int = 100,
                seed: int = 0, min_ess: float = 0.0) -> MixtureScore:
    """A Gaussian mixture fitted to draws (weighted EM, k-means++ start), its covariances scaled by ``inflate``² (heavier
    tails, for a density used in a denominator), as a ``MixtureScore``: its ``log_pt(x, t)`` is the mixture noised
    exactly, a cheap explicit stand-in for the network's noised marginal in ``smc`` (``log_net``), or ``tempered_smc``'s
    reference. With ``min_ess``, the weights are tempered, w^α with the largest α ≤ 1 that keeps their effective size at
    least ``min_ess`` of the draws: degenerate weights (one draw dominating) would fit a point."""
    from .importance_terms import fit_gaussian_mixture
    g = fit_gaussian_mixture(phi, log_w, n_components=n_components, inflate=inflate, min_ess=min_ess, iters=iters,
                             seed=seed)
    return mixture_score(g.w, g.m, g.s, sde, parameters)


def tempered_smc(phi, log_q, log_target, log_ref, key, mh_moves: int = 5, mh_scale: float = 2.38,
                 target_ess: float = 0.5, max_stages: int = 100, sample_ref=None, independent_moves: int = 0):
    """Correct a proposal by tempering (an SMC sampler, Del Moral, Doucet & Jasra 2006; A53, T). The path starts from
    an explicit normalized reference ρ (``log_ref``): from draws φ ~ q with log density ``log_q`` (ρ's own draws,
    ``mixture_sample``, q = ρ; or other draws, weighted ρ/q; ρ must not be fitted to the draws it then weighs, which
    biases Ẑ upward: ρ is largest exactly at them), then γ_β = ρ^{1−β} (target)^β, β from 0 to 1, each β chosen by bisection so that the ESS of the
    incremental weights is ``target_ess`` n (adaptive tempering, Jasra et al. 2011), then resampling (multinomial) and
    ``mh_moves`` random-walk MH steps invariant to γ_β (proposal covariance the particles' times ``mh_scale``²/d).

        log Ẑ = log mean(ρ/q) + Σ_stages log Σ_i W_i (target/ρ)^{Δβ},

    unbiased for a fixed schedule (the adaptive one adds a bias that vanishes with n). With ``sample_ref`` (key, n →
    draws of ρ), each stage also makes ``independent_moves`` independence MH moves proposing from ρ (acceptance
    γ_β(x′) ρ(x) / [γ_β(x) ρ(x′)]): they jump between modes that ρ covers, which the random walk cannot. ``log_target``,
    ``log_ref``: one φ → a scalar (vmapped here). Returns (φ, normalized log weights, log Ẑ, the number of stages, the mean MH
    acceptance)."""
    x = jnp.asarray(phi, F32)
    n, d = x.shape
    lt = jax.vmap(log_target)(x).astype(F32)
    lr = jax.vmap(log_ref)(x).astype(F32)
    lw0 = lr - jnp.asarray(log_q, F32)
    log_z = float(jax.scipy.special.logsumexp(lw0) - jnp.log(n))
    lw = lw0 - jax.scipy.special.logsumexp(lw0)
    beta, stages, accs = 0.0, 0, []

    @jax.jit
    def move(x, lt, lr, beta, key):
        def one(c, kk):
            x, lt, lr, a = c
            cov = jnp.cov(x, rowvar=False).reshape(d, d) + 1e-8 * jnp.eye(d)
            chol = jnp.linalg.cholesky(cov * mh_scale**2 / d)
            k1, k2 = jax.random.split(kk)
            xp = (x + jax.random.normal(k1, x.shape) @ chol.T).astype(x.dtype)
            ltp, lrp = jax.vmap(log_target)(xp).astype(lt.dtype), jax.vmap(log_ref)(xp).astype(lr.dtype)
            ok = jnp.log(jax.random.uniform(k2, (n,))) < beta * (ltp - lt) + (1 - beta) * (lrp - lr)
            ok = ok & jnp.isfinite(ltp) & jnp.isfinite(lrp)
            return (jnp.where(ok[:, None], xp, x), jnp.where(ok, ltp, lt), jnp.where(ok, lrp, lr),
                    a + jnp.mean(ok).astype(a.dtype)), None
        def indep(c, kk):
            x, lt, lr, a = c
            k1, k2 = jax.random.split(kk)
            xp = sample_ref(k1, n).astype(x.dtype)
            ltp, lrp = jax.vmap(log_target)(xp).astype(lt.dtype), jax.vmap(log_ref)(xp).astype(lr.dtype)
            ok = jnp.log(jax.random.uniform(k2, (n,))) < beta * (ltp - lt) + (1 - beta) * (lrp - lr) - (lrp - lr)
            ok = ok & jnp.isfinite(ltp) & jnp.isfinite(lrp)
            return (jnp.where(ok[:, None], xp, x), jnp.where(ok, ltp, lt), jnp.where(ok, lrp, lr),
                    a + jnp.mean(ok).astype(a.dtype)), None
        k_rw, k_in = jax.random.split(key)
        c = (x, lt, lr, jnp.zeros((), x.dtype))
        if mh_moves:
            c, _ = jax.lax.scan(one, c, jax.random.split(k_rw, mh_moves))
        if independent_moves:
            c, _ = jax.lax.scan(indep, c, jax.random.split(k_in, independent_moves))
        x, lt, lr, a = c
        return x, lt, lr, a / max(mh_moves + independent_moves, 1)

    def ess(delta, b):
        v = lw + b * delta
        return float(jnp.exp(-jax.scipy.special.logsumexp(2 * (v - jax.scipy.special.logsumexp(v)))))

    while True:
        key, k_res, k_mh = jax.random.split(key, 3)
        if float(1.0 / jnp.sum(jnp.exp(2 * lw))) < target_ess * n or beta > 0:     # resample, then move at β
            idx = jax.random.choice(k_res, n, (n,), p=jnp.exp(lw))
            x, lt, lr = x[idx], lt[idx], lr[idx]
            lw = jnp.full(n, -jnp.log(n))
        if beta > 0 and (mh_moves or independent_moves):
            x, lt, lr, a = move(x, lt, lr, beta, k_mh)
            accs.append(float(a))
        if beta >= 1.0 or stages >= max_stages:
            break
        delta = jnp.where(jnp.isfinite(lt), lt - lr, -jnp.inf)
        if ess(delta, 1.0 - beta) >= target_ess * n:
            step = 1.0 - beta
        else:
            lo, hi = 0.0, 1.0 - beta
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if ess(delta, mid) >= target_ess * n else (lo, mid)
            step = max(lo, 1e-6)
        inc = step * delta
        log_z += float(jax.scipy.special.logsumexp(lw + inc))
        lw = lw + inc
        lw = lw - jax.scipy.special.logsumexp(lw)
        beta, stages = min(beta + step, 1.0), stages + 1
    return x, lw, log_z, stages, float(np.mean(accs)) if accs else 0.0
