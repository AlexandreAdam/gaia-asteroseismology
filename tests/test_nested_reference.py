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


class StandLSP(Stand):
    """The stand-in with three more dimensions, the LSP's z, Gaussian well inside the LSP's box."""
    M_L = np.array([-2.0, -2.9, 0.7])
    S_L = np.array([0.1, 0.05, 0.1])

    def point_function(self):
        f4 = super().point_function()
        m, s = jnp.asarray(self.M_L), jnp.asarray(self.S_L)
        norm = float(np.sum(np.log(np.sqrt(2 * np.pi) * self.S_L)))

        def f(th):
            d = (jnp.log10(th[4:7]) - m) / s
            return f4(th[:4]) - 0.5 * jnp.sum(d**2) - norm
        return f


def test_nested_sampling_with_the_lsp_integrates_its_three_parameters():
    """With ``lsp_box`` the LSP's parameters are integrated over their uniform prior: each term is the template's exact
    one less the log of the LSP box's volume (the LSP's Gaussian lies inside it)."""
    from gaia_asteroseismology.star_inference.lsp_marginal import LSPPrior
    lb = LSPPrior().box()
    log_vol = float(np.sum(np.log(lb[:, 1] - lb[:, 0])))
    centres = np.array([[-1.3, -2.05], [-1.25, -2.03]])
    dens = [density(*c) for c in centres]
    r = nr.nested_terms(StandLSP(), BOX, dens, centres, WIDTHS, jax.random.PRNGKey(1), np.random.default_rng(1),
                        n_live=500, inner_steps=20, lsp_box=lb)
    assert r.converged and r.z.shape[1] == 7
    for j, c in enumerate(centres):
        want = exact(*c) - log_vol
        assert abs(r.terms[j] - want) < 4 * max(r.terms_sd[j], 0.05), (j, r.terms[j], want)


def test_under_the_interim_prior_the_dead_points_serve_any_density():
    """Production's nested sampling (α = 1: the box alone, the interim prior): its terms are right within their errors
    (≈ 0.2 nat at 300 live points: the evidence's noise, common to every density), and a density's term rebuilt from the
    stored dead points alone, as a later population model would, is the run's own (design §2b)."""
    centres = np.array([[-1.3, -2.05], [-1.25, -2.03], [-1.33, -2.06]])
    dens = [density(*c) for c in centres]
    r = nr.nested_terms(Stand(), BOX, dens, centres, WIDTHS, jax.random.PRNGKey(2), np.random.default_rng(2),
                        n_live=300, inner_steps=20, alpha=1.0)
    assert r.converged
    for j, c in enumerate(centres):
        assert abs(r.terms[j] - exact(*c)) < 4 * max(r.terms_sd[j], 0.05), (j, r.terms[j], exact(*c))
    area = (BOX.hi[0] - BOX.lo[0]) * (BOX.hi[1] - BOX.lo[1])
    z, lw = np.asarray(r.z, float), np.asarray(r.log_w, float)
    lw -= np.logaddexp.reduce(lw)
    rebuilt = r.log_c + r.log_z_env + np.logaddexp.reduce(lw + np.asarray(dens[2](z[:, 0], z[:, 1]), float)
                                                          + np.log(area))
    assert abs(rebuilt - r.terms[2]) < 0.01


def test_runs_stepped_together_are_the_runs_alone():
    """``nested_runs`` vectorizes the sampler over runs and freezes a run once it has converged: each run is the one
    ``nested_terms`` gives with its key and generator."""
    centres = np.array([[-1.3, -2.05], [-1.36, -2.07]])
    dens = [density(*c) for c in centres]
    keys = [jax.random.PRNGKey(5), jax.random.PRNGKey(6)]
    together = nr.nested_runs(Stand(), BOX, dens, centres, WIDTHS, keys,
                              [np.random.default_rng(5), np.random.default_rng(6)], n_live=200, inner_steps=10)
    for r, (key, seed) in enumerate(zip(keys, (5, 6), strict=True)):
        alone = nr.nested_terms(Stand(), BOX, dens, centres, WIDTHS, key, np.random.default_rng(seed), n_live=200,
                                inner_steps=10)
        assert together[r].iterations == alone.iterations and together[r].n_evaluations == alone.n_evaluations
        np.testing.assert_allclose(together[r].terms, alone.terms, atol=1e-6)
