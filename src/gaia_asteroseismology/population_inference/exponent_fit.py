"""The population fit with the scaling relations' exponents free, on each star's stored likelihood (T1.8's first form,
T1.14e; the full rehearsal, study 66).

**The relations** in T1.8's variables (lab notebook A31), in log₁₀ relative to the Sun, x = (m, l, τ):

    log νmax = c_ν + a_g log g + b_ν τ + γ_ν φ,      log g = m − l + 4 τ,
    log Δν   = c_Δ + a_ρ log ρ̄ + b_Δ τ + γ_Δ φ,      log ρ̄ = m − 1.5 l + 6 τ,

φ = [Fe/H], so that y = A x + c with x = (m, l, τ, φ), A = [[a_g, −a_g, 4a_g + b_ν, γ_ν], [a_ρ, −1.5a_ρ, 6a_ρ + b_Δ, γ_Δ]]
and c = b₀ + f (b₀ the solar values, ``scaling_relations``). The textbook law is a_g = 1, b_ν = −½, a_ρ = ½, b_Δ = 0, f = 0: A is then
``scaling_relations.A``. Each relation has an intrinsic scatter s.

**The latents' population** (A35: a population density for the latents, fitted with everything else): the mass
m = μ_M + k (φ − E φ) + N(0, σ_M²), its dependence on the metallicity at fixed L and T_eff (A31: the isochrones' 0.36 dex
per dex; ignored, it fakes a metallicity term or bends the exponents wherever [Fe/H] correlates with L); the luminosity
l ~ N(μ_l, σ_l²); the temperature along the giant branch, τ = τ₀ + β (l − 3) + N(0, σ_τ²); the metallicity
φ = μ_φ + ρ (l − 3) + N(0, σ_φ²). Without it (flat priors on l and τ, the hierarchical model's), Gaia's 0.08 dex luminosities dilute the
slopes: a_g came out at 0.86 for a true 1, the bias growing with the stars' number (2026-11-24). **The measurements**,
the hierarchical model's: l̂ = l + N(0, σ_L²), a share η of outliers with σ_L² + σ_out²; τ̂ = τ + N(0, σ_T²); a few anchors
m̂ = m + N(0, σ_A²); the catalogue's φ̂ = φ + N(0, σ_φ̂²), each star's error (A47's error model; its shared offset cannot be
fitted here, absorbed by f and μ_M, and is the spectroscopic validation's to bound). Everything is Gaussian given the outlier state z: the measurements o give x | o ~ N(μ_x|o, Σ_x|o)
and their own evidence N(o; H μ_x, H Σ_x Hᵀ + R_z), and then

    y | o ~ N(A μ_x|o + c,  A Σ_x|o Aᵀ + diag s²),

and with the star's light-curve likelihood a Gaussian mixture L(y) = Σ_p e^{λ_p} N(y; μ_p, S_p) (its stored cells:
``components_from_cells``), the star's marginal is closed form,

    log Z_n(θ) = log Σ_z w_z N(o; H μ_x, H Σ_x Hᵀ + R_z) Σ_p e^{λ_p} N(μ_p; A μ_x|o,z + c, A Σ_x|o,z Aᵀ + diag s² + S_p).

θ = (a_g, b_ν, a_ρ, b_Δ, f_ν, f_Δ, log s_ν, log s_Δ, μ_M, log σ_M, logit η, μ_l, log σ_l, τ₀, β, log σ_τ, γ_ν, γ_Δ, k,
μ_φ, log σ_φ, ρ) is fitted (a survey without metallicities holds the last six fixed: ``NO_METALLICITY``) by maximising Σ_n log Z_n plus weak
priors (``PRIOR_WIDTHS``), with L-BFGS on JAX's exact gradient; its errors from the Hessian.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``a_g``, ``b_nu``   a_g, b_ν    νmax's exponents of g and of T_eff (beyond g's)
``a_rho``, ``b_dnu``  a_ρ, b_Δ  Δν's exponents of ρ̄ and of T_eff
``f``               f           the relations' offsets from the solar values [dex]
``s``               s           their intrinsic scatter [dex]
``lw``, ``mu``, ``S``  λ_p, μ_p, S_p  a star's mixture components (log weight, mean, covariance)
``theta``           θ           the fitted parameters (module docstring)
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A31, "The relations to measure", and Chapter A35, "The
population fit"; PLAN T1.8, T1.14e.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hierarchical_model import SIG_A, SIG_L, SIG_OUT, SIG_T
from .scaling_relations import B0

NAMES = ("a_g", "b_nu", "a_rho", "b_dnu", "f_nu", "f_dnu", "log_s_nu", "log_s_dnu", "mu_M", "log_sig_M", "logit_eta",
         "mu_l", "log_sig_l", "tau0", "beta", "log_sig_tau", "gamma_nu", "gamma_dnu", "k_feh", "mu_feh", "log_sig_feh",
         "rho_feh")
NO_METALLICITY = {"gamma_nu": 0.0, "gamma_dnu": 0.0, "k_feh": 0.0, "mu_feh": 0.0, "log_sig_feh": float(np.log(0.3)),
                  "rho_feh": 0.0}
MISSING = 1e6              # an absent anchor's variance: it informs nothing
FLAT_LATENTS = {"log_sig_l": float(np.log(10.0)), "beta": 0.0, "log_sig_tau": float(np.log(10.0))}   # the M5 model's
TEXTBOOK = {"a_g": 1.0, "b_nu": -0.5, "a_rho": 0.5, "b_dnu": 0.0, "f_nu": 0.0, "f_dnu": 0.0,
            "log_s_nu": float(np.log(0.01)), "log_s_dnu": float(np.log(0.01)), "gamma_nu": 0.0, "gamma_dnu": 0.0,
            "k_feh": 0.0}
# weak priors about TEXTBOOK; the scatters' (a factor of e^1.5 ≈ 4 either way) keeps the optimum finite where the data
# hardly constrain a scatter (a few hundred stars), without steering it where they do
PRIOR_WIDTHS = {"a_g": 0.5, "b_nu": 2.0, "a_rho": 0.5, "b_dnu": 2.0, "f_nu": 0.3, "f_dnu": 0.3, "log_s_nu": 1.5,
                "log_s_dnu": 1.5, "gamma_nu": 1.0, "gamma_dnu": 1.0, "k_feh": 1.0}
KEEP = 20.0                # cells kept within this many nats of a star's best
MAX_COMPONENTS = 400


def exponent_matrix(a_g, b_nu, a_rho, b_dnu, gamma_nu=0.0, gamma_dnu=0.0):
    """A of the module docstring (numpy or JAX scalars), (2, 4)."""
    import jax.numpy as jnp
    return jnp.array([[a_g, -a_g, 4 * a_g + b_nu, gamma_nu], [a_rho, -1.5 * a_rho, 6 * a_rho + b_dnu, gamma_dnu]])


def components_from_cells(cells: dict, u_edges, keep: float = KEEP, max_components: int = MAX_COMPONENTS):
    """A star's stored cells (``star_inference.star_stage``) as a Gaussian mixture in y = (log₁₀ νmax, log₁₀ Δν):
    each cell refined in u one component (its centre, the covariance of a uniform cell in (x, u), sheared to
    (x, x − u)), each column cell one component per u bin (weighted by its profile); the cells within ``keep`` nats of
    the best, at most ``max_components``. Returns (λ, μ (K, 2), S (K, 2, 2))."""
    x_lo, x_hi, u_lo, u_hi = (np.asarray(cells[k], float) for k in ("x_lo", "x_hi", "u_lo", "u_hi"))
    lm = np.asarray(cells["log_mass"], float)
    prof = np.asarray(cells["u_profile"], float)
    edges = np.asarray(u_edges, float)
    ok = lm >= lm.max() - keep
    lw, mu, S = [], [], []
    for i in np.flatnonzero(ok):
        xc, vx = (x_lo[i] + x_hi[i]) / 2, (x_hi[i] - x_lo[i]) ** 2 / 12
        if np.all(np.isfinite(prof[i])):                      # a column cell: one component per u bin
            n_u = prof.shape[1]
            for j in range(n_u):
                uc, vu = (edges[j] + edges[j + 1]) / 2, (edges[j + 1] - edges[j]) ** 2 / 12
                lw.append(lm[i] + prof[i, j] - np.log(n_u))
                mu.append((xc, xc - uc))
                S.append(((vx, vx), (vx, vx + vu)))
        else:
            uc, vu = (u_lo[i] + u_hi[i]) / 2, (u_hi[i] - u_lo[i]) ** 2 / 12
            lw.append(lm[i])
            mu.append((xc, xc - uc))
            S.append(((vx, vx), (vx, vx + vu)))
    lw, mu, S = np.array(lw), np.array(mu, float), np.array(S, float)
    top = np.argsort(lw)[::-1][:max_components]
    return lw[top], mu[top], S[top]


def components_from_truth(logy, width: float = 1e-3):
    """A star whose light curve fixed y exactly (to ``width`` dex): one narrow component, the population fit's own
    check, the per-star method left out."""
    return np.zeros(1), np.asarray(logy, float)[None, :], np.eye(2)[None] * width**2


@dataclass
class Survey:
    """The stars' mixtures padded to (N, K), and their measurements (log₁₀ relative to the Sun; NaN: no anchor, no
    metallicity): Gaia's L and T_eff, the anchors' masses, the catalogue's [Fe/H] and its error."""

    lw: np.ndarray
    mu: np.ndarray
    S: np.ndarray
    L_obs: np.ndarray
    T_obs: np.ndarray
    M_obs: np.ndarray
    F_obs: np.ndarray | None = None
    F_err: np.ndarray | None = None

    def __post_init__(self):
        n = len(self.L_obs)
        if self.F_obs is None:
            self.F_obs = np.full(n, np.nan)
        if self.F_err is None:
            self.F_err = np.full(n, 0.1)

    @property
    def has_metallicity(self) -> bool:
        return bool(np.any(np.isfinite(np.asarray(self.F_obs))))

    @classmethod
    def build(cls, comps, L_obs, T_obs, M_obs, F_obs=None, F_err=None) -> Survey:
        k = max(len(c[0]) for c in comps)
        n = len(comps)
        lw = np.full((n, k), -np.inf)
        mu = np.zeros((n, k, 2))
        S = np.tile(np.eye(2), (n, k, 1, 1))
        for i, (a, b, c) in enumerate(comps):
            lw[i, : len(a)], mu[i, : len(a)], S[i, : len(a)] = a - np.max(a), b, c
        return cls(lw, mu, S, np.asarray(L_obs, float), np.asarray(T_obs, float), np.asarray(M_obs, float),
                   None if F_obs is None else np.asarray(F_obs, float),
                   None if F_err is None else np.broadcast_to(np.asarray(F_err, float), (n,)).copy())


def _unpack(th):
    import jax.numpy as jnp
    p = dict(zip(NAMES, [th[i] for i in range(len(NAMES))], strict=True))
    A = exponent_matrix(p["a_g"], p["b_nu"], p["a_rho"], p["b_dnu"], p["gamma_nu"], p["gamma_dnu"])
    c = jnp.asarray(B0) + jnp.array([p["f_nu"], p["f_dnu"]])
    s2 = jnp.exp(2 * jnp.array([p["log_s_nu"], p["log_s_dnu"]]))
    eta = 1 / (1 + jnp.exp(-p["logit_eta"]))
    return p, A, c, s2, eta


def log_likelihood(th, data: Survey):
    """Σ_n log Z_n(θ) (module docstring), JAX."""
    import jax.numpy as jnp
    from jax.scipy.special import logsumexp
    p, A, c, s2, eta = _unpack(th)
    var_M, var_l, var_t, var_f = (jnp.exp(2 * p[k]) for k in ("log_sig_M", "log_sig_l", "log_sig_tau", "log_sig_feh"))
    beta, k, rho = p["beta"], p["k_feh"], p["rho_feh"]
    # x = (m, l, τ, φ) = μ_x + B z, z independent with variances D (module docstring)
    mu_x = jnp.array([p["mu_M"], p["mu_l"], p["tau0"] + beta * (p["mu_l"] - 3.0), p["mu_feh"] + rho * (p["mu_l"] - 3.0)])
    B = jnp.array([[1.0, k * rho, 0.0, k], [0.0, 1.0, 0.0, 0.0], [0.0, beta, 1.0, 0.0], [0.0, rho, 0.0, 1.0]])
    cov_x = B @ jnp.diag(jnp.array([var_M, var_l, var_t, var_f])) @ B.T
    anchored, measured = jnp.isfinite(data.M_obs), jnp.isfinite(data.F_obs)
    o = jnp.stack([jnp.where(anchored, data.M_obs, 0.0), data.L_obs, data.T_obs,
                   jnp.where(measured, data.F_obs, 0.0)], -1)                                     # (N, 4); H = I
    var_anchor = jnp.where(anchored, SIG_A**2, MISSING)
    var_feh = jnp.where(measured, data.F_err**2, MISSING)
    absent = 0.5 * jnp.log(2 * jnp.pi * MISSING) * ((~anchored).astype(float) + (~measured).astype(float))
    out = []
    for log_w, var_lo in ((jnp.log1p(-eta), SIG_L**2), (jnp.log(eta), SIG_L**2 + SIG_OUT**2)):
        R = jnp.stack([var_anchor, jnp.full_like(var_anchor, var_lo), jnp.full_like(var_anchor, SIG_T**2), var_feh], -1)
        Sig_o = cov_x[None] + jnp.einsum("nk,kj->nkj", R, jnp.eye(4))                            # (N, 4, 4)
        Sig_o_inv = jnp.linalg.inv(Sig_o)
        r = o - mu_x
        _, logdet_o = jnp.linalg.slogdet(Sig_o)
        log_po = -0.5 * (4 * jnp.log(2 * jnp.pi) + logdet_o + jnp.einsum("ni,nij,nj->n", r, Sig_o_inv, r)) + absent
        gain = jnp.einsum("ij,njk->nik", cov_x, Sig_o_inv)                                         # (N, 4, 4)
        mean_post = mu_x + jnp.einsum("nij,nj->ni", gain, r)
        cov_post = cov_x[None] - jnp.einsum("nij,jk->nik", gain, cov_x)
        my = mean_post @ A.T + c                                                                   # (N, 2)
        cy = jnp.einsum("ij,njk,lk->nil", A, cov_post, A) + jnp.diag(s2)                          # (N, 2, 2)
        C = cy[:, None] + data.S                                                                   # (N, K, 2, 2)
        d = data.mu - my[:, None]
        det = C[..., 0, 0] * C[..., 1, 1] - C[..., 0, 1] * C[..., 1, 0]
        quad = (C[..., 1, 1] * d[..., 0] ** 2 - 2 * C[..., 0, 1] * d[..., 0] * d[..., 1]
                + C[..., 0, 0] * d[..., 1] ** 2) / det
        comp = data.lw - 0.5 * (jnp.log((2 * jnp.pi) ** 2 * det) + quad)
        out.append(log_w + log_po + logsumexp(comp, axis=1))
    return jnp.sum(jnp.logaddexp(out[0], out[1]))


def log_prior(th):
    import jax.numpy as jnp
    lp = 0.0
    for i, n in enumerate(NAMES):
        if n in PRIOR_WIDTHS:
            lp = lp - 0.5 * ((th[i] - TEXTBOOK[n]) / PRIOR_WIDTHS[n]) ** 2
    return lp + jnp.asarray(0.0)


def start(data: Survey) -> np.ndarray:
    """θ at the textbook law, the mass population from a typical giant, small scatters."""
    good = np.isfinite(data.L_obs) & np.isfinite(data.T_obs)
    l, t = data.L_obs[good], data.T_obs[good]
    beta = float(np.polyfit(l - 3.0, t, 1)[0])
    feh = []
    if data.has_metallicity:
        ok = good & np.isfinite(data.F_obs)
        rho = float(np.polyfit(data.L_obs[ok] - 3.0, data.F_obs[ok], 1)[0])
        resid = data.F_obs[ok] - rho * (data.L_obs[ok] - 3.0)
        feh = [0.0, 0.0, 0.0, float(np.median(resid)), np.log(max(np.std(resid), 0.05)), rho]
    else:
        feh = [NO_METALLICITY[k] for k in ("gamma_nu", "gamma_dnu", "k_feh", "mu_feh", "log_sig_feh", "rho_feh")]
    return np.array([1.0, -0.5, 0.5, 0.0, 0.0, 0.0, np.log(0.02), np.log(0.01), np.log10(1.2), np.log(0.1),
                     np.log(0.05 / 0.95), float(np.median(l)), np.log(max(np.std(l), 0.05)),
                     float(np.median(t - beta * (l - 3.0))), beta, np.log(0.01), *feh])


def fit(data: Survey, theta0=None, maxiter: int = 5000, fixed: dict | None = None) -> dict:
    """The maximum a posteriori θ and its covariance (module docstring); ``fixed``: parameters held at given values
    (e.g. the exponents at the textbook's, or a latent population broad and flat: ``FLAT_LATENTS``)."""
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize
    jax.config.update("jax_enable_x64", True)
    arrays = Survey(*(jnp.asarray(v) for v in (data.lw, data.mu, data.S, data.L_obs, data.T_obs, data.M_obs,
                                               data.F_obs, data.F_err)))
    th0 = start(data) if theta0 is None else np.asarray(theta0, float)
    fixed = {**({} if data.has_metallicity else NO_METALLICITY), **(fixed or {})}
    for k, v in fixed.items():
        th0[NAMES.index(k)] = v
    free = np.array([n not in fixed for n in NAMES])
    base = jnp.asarray(th0)
    idx = np.flatnonzero(free)                                          # static, for jit
    full = lambda t: base.at[idx].set(t)                                # noqa: E731
    f = jax.jit(lambda t: -(log_likelihood(full(t), arrays) + log_prior(full(t))))
    g = jax.jit(jax.grad(f))
    res = minimize(lambda t: float(f(jnp.asarray(t))), th0[free], jac=lambda t: np.asarray(g(jnp.asarray(t))),
                   method="L-BFGS-B", options={"maxiter": maxiter, "maxfun": 4 * maxiter, "ftol": 1e-12, "gtol": 1e-7})
    H = np.asarray(jax.hessian(f)(jnp.asarray(res.x)))
    try:
        cov_free = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov_free = np.full(H.shape, np.nan)
    x = np.asarray(full(jnp.asarray(res.x)))
    cov = np.zeros((len(NAMES), len(NAMES)))
    cov[np.ix_(free, free)] = cov_free
    err = np.sqrt(np.clip(np.diag(cov), 0, None))
    return {"theta": dict(zip(NAMES, x.tolist(), strict=True)), "error": dict(zip(NAMES, err.tolist(), strict=True)),
            "covariance": cov.tolist(), "neg_log_post": float(res.fun), "converged": bool(res.success),
            "message": str(res.message), "iterations": int(res.nit)}


def truth_theta(hyper, textbook: dict | None = None, population=None) -> dict:
    """θ of a population model's ``Hyperparameters`` (and the exponents, textbook by default); with ``population`` (a
    ``PopulationModel``), its latents' distribution too (l uniform over its range: the Gaussian's moments)."""
    t = {**TEXTBOOK, **(textbook or {})}
    return {**t, "f_nu": float(hyper.f[0]), "f_dnu": float(hyper.f[1]), "log_s_nu": float(np.log(hyper.s[0])),
            "log_s_dnu": float(np.log(hyper.s[1])), "mu_M": float(hyper.mu_M), "log_sig_M": float(np.log(hyper.sig_M)),
            "logit_eta": float(np.log(hyper.eta / (1 - hyper.eta))),
            **({} if population is None else {
                "mu_l": float(np.mean(population.log_l_range)),
                "log_sig_l": float(np.log((population.log_l_range[1] - population.log_l_range[0]) / np.sqrt(12))),
                "tau0": float(population.tau3), "beta": float(population.beta),
                "log_sig_tau": float(np.log(population.sig_tau)),
                **({"gamma_nu": float(population.feh_terms[0]), "gamma_dnu": float(population.feh_terms[1]),
                    "k_feh": float(population.mass_feh_slope), "mu_feh": float(population.feh_mean + population.feh_offset),
                    "log_sig_feh": float(np.log(population.feh_sd)), "rho_feh": float(population.feh_l_slope)}
                   if population.metallicity else NO_METALLICITY)})}
