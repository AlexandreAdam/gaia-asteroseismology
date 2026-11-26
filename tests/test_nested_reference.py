"""The gold sample's reference (``amortized.nested_reference``): nested slice sampling under the envelope prior gives
every population density's term at once. Against a stand-in likelihood Gaussian in z, the terms are exact in closed
form: N(m_xu; μ_Λ, C_xu + S_Λ) / (the box's width in q and s)."""
import jax
import jax.numpy as jnp
import numpy as np

from gaia_asteroseismology.amortized import importance_terms as it
from gaia_asteroseismology.amortized import nested_reference as nr
from gaia_asteroseismology.star_inference.star_stage import U_RANGE

BOX = it.Box.of((-3.0, np.log10(0.5)), U_RANGE, (2.0, 200.0))
M = np.array([-1.3, 0.75, 1.3, 0.5])
C = np.diag([0.03, 0.05, 0.1, 0.1]) ** 2
WIDTHS = np.array([0.05, 0.02])


class Stand:
    def point_function(self):
        inv, logdet = jnp.asarray(np.linalg.inv(C)), float(np.linalg.slogdet(2 * np.pi * C)[1])

        def f(th):
            nu_c, gamma, s, c = th[0], th[1], th[2], th[3]
            z = jnp.stack([jnp.log10(nu_c), jnp.log10(nu_c / (c * nr.large_separation(nu_c))),
                           jnp.log10(nu_c / gamma), s])
            d = z - jnp.asarray(M)
            return -0.5 * d @ inv @ d - 0.5 * logdet
        return f


def density(mx, md):
    norm = np.log(2 * np.pi * WIDTHS[0] * WIDTHS[1])
    return lambda x, u: -0.5 * ((x - mx) / WIDTHS[0]) ** 2 - 0.5 * ((x - u - md) / WIDTHS[1]) ** 2 - norm


def exact(mx, md):
    a_inv = np.array([[1.0, 0.0], [1.0, -1.0]])                     # (x, d) → (x, u) and back: its own inverse
    cov_p = a_inv @ np.diag(WIDTHS**2) @ a_inv.T
    mean_p = np.array([mx, mx - md])
    v = C[:2, :2] + cov_p
    d = M[:2] - mean_p
    log_qs = -np.log((BOX.hi[2] - BOX.lo[2]) * (BOX.hi[3] - BOX.lo[3]))
    return log_qs - 0.5 * d @ np.linalg.inv(v) @ d - 0.5 * np.linalg.slogdet(2 * np.pi * v)[1]


def test_nested_sampling_gives_every_density_s_term():
    centres = np.array([[-1.3, -2.05], [-1.25, -2.03], [-1.36, -2.07]])   # (x, d = x − u): at the likelihood, two off
    dens = [density(*c) for c in centres]
    r = nr.nested_terms(Stand(), BOX, dens, centres, WIDTHS, jax.random.PRNGKey(0), np.random.default_rng(0),
                        n_live=500, inner_steps=20)
    assert r.converged
    for j, c in enumerate(centres):
        assert abs(r.terms[j] - exact(*c)) < 4 * max(r.terms_sd[j], 0.03), (j, r.terms[j], exact(*c))
