"""The population added to the network's sampler: guided NPE-IS's draws (T1.15 (c′); lab notebook A52).

NPE draws a star's posterior under the training prior π, p(φ | D) ∝ L π, by the probability-flow ODE of its diffusion
in the standardized coordinates φ (``solvers``). A star's term in the population fit needs it under the population,
p_Λ(φ | D) ∝ L π r_Λ, with r_Λ = p_Λ / π the ratio of the population's density to the prior's in the coordinates the
population constrains, (x, y) = (log₁₀ ν_c, log₁₀ Δν). At t → 0 the target's score is the posterior's plus ∇ log r_Λ,
so the sampler is given an extra score e(φ_t, t) (``PosteriorModel.sample(extra_score=)``). In φ, with ν_c's coordinate
φ_ν = (x − m_ν)/h_ν and Δν's through the orders n = ν_c/Δν, φ_n = (log₁₀(n − 1) − m_n)/h_n,

    log r_Λ(φ) = log N((x, y); m, S) + log |∂(x, y)/∂(φ_ν, φ_n)| − log π(φ_ν, φ_n),
    |∂(x, y)/∂(φ_ν, φ_n)| = h_ν h_n (n − 1)/n,      log π = −φ_ν⁴ − φ_n⁴ + const

(the training prior's super-Gaussian, ``simulation.template_prior``). At t > 0 the exact extra score,
∇ log E[r_Λ(φ₀) | φ_t], is not known; two forms (``FORMS``):

* ``"matched"`` (a control only): the Gaussian part of the deformation made exact at every t. The posterior's mean
  and covariance in (φ_ν, φ_n) from the star's unguided draws (NPE-IS's, drawn anyway), N(m₀, S₀); the target's
  Gaussian, its precision P* = S₀⁻¹ + S_φ⁻¹ − I/v_π and mean S*(S₀⁻¹ m₀ + S_φ⁻¹ m_φ) (``matched_target``); then

      e = ∇ log N(φ_t; μ_t m*, μ_t² S* + σ_t² I) − ∇ log N(φ_t; μ_t m₀, μ_t² S₀ + σ_t² I),

  the noised target's score less the noised posterior's: exact when the posterior is Gaussian, and the network's own
  score carries what is not. On a toy (a broad Gaussian posterior, a population a tenth of its width) the draws land
  on the target and keep nearly every draw effective; but our posteriors are multimodal (aliases), and one Gaussian of
  their global moments lies between the modes: every trajectory is pulled toward a target on none of them (A53). Kept
  as the control that measures what a local guidance is worth;
* ``"noised"`` (the default until A53's Tweedie moment projection is built): the *ratio* noised, without the
  posterior's moments. The population linearized at its centre into a Gaussian in
  (φ_ν, φ_n), N(m_φ, S_φ), the prior taken as the Gaussian of its variance, N(0, v_π I), v_π = Γ(3/4)/Γ(1/4), both
  convolved with the diffusion's noise:

      e = ∇ log N(φ_t; μ_t m_φ, μ_t² S_φ + σ_t² I) − ∇ log N(φ_t; 0, μ_t² v_π I + σ_t² I).

  At high noise the two terms cancel (each pulls as −φ/σ_t²), at low noise e → ∇ log r_Λ; exact when the likelihood
  is flat (the posterior then the prior). Adding the population's noised score alone, without the prior's, contracts
  the draws twice at high noise and collapses them (a toy: every draw on one point);
* ``"noisy"``: ∇ log r_Λ at the noisy point φ_t, exact at t → 0, but ill-posed for a narrow population: its curvature
  in φ, ~1/σ_φ² ≈ 700 for 0.05 dex, is applied at full noise and the flow diverges (a toy: every draw NaN). Kept for
  the record and the tests.

Neither needs to be exact: the draws are only the proposal (kernels on them, ``importance_terms.head_proposal``), and the
weights correct to the target. Each star has its own population centre m (the relations at its L and T_eff).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``pop_mean``        m           the population's centre in (log₁₀ ν_c, log₁₀ Δν) [log d⁻¹]
``pop_cov``         S           its covariance there [dex²]
``v_prior``         v_π         the training prior's variance in each coordinate
``phi``             φ           the network's standardized coordinates
``mu``, ``sigma``   μ_t, σ_t    the diffusion's scale and noise at t (x_t = μ_t φ + σ_t ε)
``form``            —           "noisy" or "noised" (above)
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A52, "Guidance: the population in the sampler".
"""
from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

FORMS = ("noised", "matched", "noisy")
PRIOR_EXPONENT = 4.0                 # the training prior's e^{−|φ|⁴} (template_prior.ORDERS_EXPONENT)
PRIOR_VARIANCE = 0.33799            # its variance, Γ(3/4)/Γ(1/4): the Gaussian standing for it at t > 0


def _coordinates(space):
    """(index, m, h) of ν_c's and the orders' coordinates in ``space`` (``parameters.ParameterSpace``)."""
    names = list(space.names)
    if "frequency" not in names or "dnu_factor" not in names:
        raise ValueError(f"guidance needs the frequency and the Δν factor among the inferred parameters, not {names}")
    i_nu, i_n = names.index("frequency"), names.index("dnu_factor")
    return i_nu, i_n, (float(space.centres[i_nu]), float(space.scales[i_nu]),
                       float(space.centres[i_n]), float(space.scales[i_n]))


def xy_of_phi(phi_nu, phi_n, coords):
    """(x, y) = (log₁₀ ν_c, log₁₀ Δν) and log₁₀ n from the two coordinates."""
    m_nu, h_nu, m_n, h_n = coords
    x = m_nu + h_nu * phi_nu
    log_n = jnp.log10(1.0 + 10.0 ** (m_n + h_n * phi_n))
    return x, x - log_n, log_n


def log_ratio(phi_nu, phi_n, coords, pop_mean, pop_cov):
    """log r_Λ at (φ_ν, φ_n) (module docstring), up to a constant."""
    m_nu, h_nu, m_n, h_n = coords
    x, y, log_n = xy_of_phi(phi_nu, phi_n, coords)
    d = jnp.stack([x, y]) - jnp.asarray(pop_mean)
    log_pop = -0.5 * d @ jnp.linalg.solve(jnp.asarray(pop_cov), d)
    n = 10.0 ** log_n
    log_jac = jnp.log(h_nu * h_n * (n - 1.0) / n)
    return log_pop + log_jac + jnp.abs(phi_nu) ** PRIOR_EXPONENT + jnp.abs(phi_n) ** PRIOR_EXPONENT


def phi_gaussian(coords, pop_mean, pop_cov):
    """The population as a Gaussian in (φ_ν, φ_n): its centre, and its covariance by the map's Jacobian there."""
    m_nu, h_nu, m_n, h_n = coords
    x0, y0 = float(pop_mean[0]), float(pop_mean[1])
    log_n0 = x0 - y0
    phi_nu0 = (x0 - m_nu) / h_nu
    phi_n0 = (np.log10(10.0**log_n0 - 1.0) - m_n) / h_n
    n0 = 10.0**log_n0
    # ∂(x, y)/∂(φ_ν, φ_n) at the centre, inverted to carry S into φ
    jac = np.array([[h_nu, 0.0], [h_nu, -h_n * (n0 - 1.0) / n0]])
    inv = np.linalg.inv(jac)
    return np.array([phi_nu0, phi_n0]), inv @ np.asarray(pop_cov) @ inv.T


def matched_target(post_mean, post_cov, m_phi, s_phi):
    """The Gaussian target in (φ_ν, φ_n): the posterior's Gaussian times the population's over the prior's,
    precision P* = P₀ + P_Λ − I/v_π (floored at the population's, so that it stays positive), and its mean."""
    p0, pl = np.linalg.inv(np.asarray(post_cov)), np.linalg.inv(np.asarray(s_phi))
    p_star = p0 + pl - np.eye(2) / PRIOR_VARIANCE
    vals, vecs = np.linalg.eigh(p_star)
    p_star = vecs @ np.diag(np.maximum(vals, np.linalg.eigvalsh(pl).min())) @ vecs.T
    cov = np.linalg.inv(p_star)
    return cov @ (p0 @ np.asarray(post_mean) + pl @ np.asarray(m_phi)), cov


def _place(x, g, i_nu, i_n, d):
    return jnp.zeros(d, x.dtype).at[i_nu].set(g[0].astype(x.dtype)).at[i_n].set(g[1].astype(x.dtype))


class GaussianGuidance(eqx.Module):
    """e = ∇ log N(φ_t; μ_t a, μ_t² A + σ_t² I) − ∇ log N(φ_t; μ_t b, μ_t² B + σ_t² I) on (φ_ν, φ_n): the "matched"
    form (a, A the target's Gaussian, b, B the posterior's) and the "noised" one (a, A the population's, b = 0,
    B = v_π I). A pytree: its arrays change from star to star, its structure does not, so the compiled sampler is
    reused (a closure per star would recompile it every time)."""

    a: jax.Array
    big_a: jax.Array
    b: jax.Array
    big_b: jax.Array
    sde: object = eqx.field(static=True)
    i_nu: int = eqx.field(static=True)
    i_n: int = eqx.field(static=True)
    d: int = eqx.field(static=True)

    def __call__(self, x, t):
        mu, sig = self.sde.mu(t), self.sde.sigma(t)
        xs = jnp.stack([x[self.i_nu], x[self.i_n]])
        eye = jnp.eye(2)
        g = (-jnp.linalg.solve(mu**2 * self.big_a + sig**2 * eye, xs - mu * self.a)
             + jnp.linalg.solve(mu**2 * self.big_b + sig**2 * eye, xs - mu * self.b))
        return _place(x, g, self.i_nu, self.i_n, self.d)

    def log_value(self, x, t):
        """The twist whose gradient this guidance is: log N(φ_t,s; μ_t a, μ_t² A + σ_t² I) − log N(φ_t,s; μ_t b,
        μ_t² B + σ_t² I) (SMC's potentials, ``guided_flow.smc``)."""
        mu, sig = self.sde.mu(t), self.sde.sigma(t)
        xs = jnp.stack([x[self.i_nu], x[self.i_n]])
        eye = jnp.eye(2)
        return _log_gauss(xs, mu * self.a, mu**2 * self.big_a + sig**2 * eye) - _log_gauss(
            xs, mu * self.b, mu**2 * self.big_b + sig**2 * eye)


def _log_gauss(x, mean, cov):
    d = x - mean
    return -0.5 * d @ jnp.linalg.solve(cov, d) - 0.5 * jnp.linalg.slogdet(2 * jnp.pi * cov)[1]


class NoisyGuidance(eqx.Module):
    """The "noisy" form: ∇ log r_Λ at the noisy point (kept for the record: it diverges for a narrow population)."""

    pop_mean: jax.Array
    pop_cov: jax.Array
    coords: tuple = eqx.field(static=True)
    i_nu: int = eqx.field(static=True)
    i_n: int = eqx.field(static=True)
    d: int = eqx.field(static=True)

    def __call__(self, x, t):
        g = jax.grad(lambda p: log_ratio(p[0], p[1], self.coords, self.pop_mean, self.pop_cov))(
            jnp.stack([x[self.i_nu], x[self.i_n]]))
        return _place(x, g, self.i_nu, self.i_n, self.d)


def phi_pair_of_z(space, z) -> np.ndarray:
    """(φ_ν, φ_n) of draws in z = (log₁₀ ν_c, log₁₀ n, …) (``importance_terms``' coordinates), (n, 2)."""
    _, _, (m_nu, h_nu, m_n, h_n) = _coordinates(space)
    z = np.asarray(z)
    return np.stack([(z[:, 0] - m_nu) / h_nu, (np.log10(10.0 ** z[:, 1] - 1.0) - m_n) / h_n], axis=-1)


def extra_score(space, sde, pop_mean, pop_cov, form: str = "noised", post_pairs=None):
    """The extra score e(φ_t, t) for one star (module docstring), for ``PosteriorModel.sample(extra_score=)``;
    ``post_pairs`` (n, 2): unguided draws' (φ_ν, φ_n) (``phi_pair_of_z``), whose moments the "matched" form needs."""
    if form not in FORMS:
        raise ValueError(f"form must be one of {FORMS}")
    i_nu, i_n, coords = _coordinates(space)
    d = space.dim
    f32 = jnp.float32
    if form == "noisy":
        return NoisyGuidance(jnp.asarray(pop_mean, f32), jnp.asarray(pop_cov, f32), coords, i_nu, i_n, d)
    m_phi, s_phi = phi_gaussian(coords, pop_mean, pop_cov)
    if form == "noised":
        return GaussianGuidance(jnp.asarray(m_phi, f32), jnp.asarray(s_phi, f32), jnp.zeros(2, f32),
                                PRIOR_VARIANCE * jnp.eye(2, dtype=f32), sde, i_nu, i_n, d)
    if post_pairs is None:
        raise ValueError("the matched form needs the unguided draws' (φ_ν, φ_n) (post_pairs)")
    sub = np.asarray(post_pairs, float)
    sub = sub[np.all(np.isfinite(sub), axis=1)]
    m0, s0 = sub.mean(axis=0), np.cov(sub, rowvar=False) + 1e-6 * np.eye(2)
    m_star, s_star = matched_target(m0, s0, m_phi, s_phi)
    return GaussianGuidance(jnp.asarray(m_star, f32), jnp.asarray(s_star, f32), jnp.asarray(m0, f32),
                            jnp.asarray(s0, f32), sde, i_nu, i_n, d)
