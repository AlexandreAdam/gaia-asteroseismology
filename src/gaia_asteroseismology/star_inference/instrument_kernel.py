"""The quiet stars' noise model v5 as one star's covariance, for its Gaussian likelihood (2026-12-09; PLAN T1.31 (0);
DR4 book, "The refit v5").

v5 was fitted to pairs of epochs (``noise_parts.fit_v5``), but each of its terms is a covariance between any two epochs
of a star, so one star's G-band epochs y (its mean and the second field's offset as nuisance columns X) are

    y ~ N(0, λ C_noise + K_signal + X Λ Xᵀ),

    C_noise[i, j] = δ_ij (s σ_i² + j² + a² b_i)                        the white part
                  + κ_W² e^{−|τ|/ℓ_W}                                   the weeks term
                  + κ_D² e^{−|τ|/ℓ_D}                                   the drift (ℓ_D ≫ the mission, κ_D² = D ℓ_D)
                  + e_i e_j e^{−|τ|/ℓ_E}                                the early term, e_i = a_{p(i)}
                  + κ_r² Σ_F b_i^F b_j^F e^{−|τ|/ℓ_r}                   the large-error term, within field F,

τ = t_j − t_i, b_i^F = b_i 1[F(i) = F], and the field offset a column 1[F(i) = 2] of prior variance 2τ_o² (so that a
pair in different fields gains 2τ_o², as in v5; the star's mean, of prior ``MEAN_PRIOR``², takes field 1's offset and
the drift's constant part). The drift's random walk, Var(d) = 2Dτ, is the exponential's limit: 2κ_D²(1 − e^{−τ/ℓ_D}) =
2Dτ (1 − τ/2ℓ_D + …), 0.15 % off at 3000 d for ``DRIFT_MEMORY``. Every term is quasiseparable, a tinygp state-space
kernel of one state: ``Modulated`` multiplies a kernel's observation by a weight carried with each epoch (e_i, or
b_i^F), so the cost stays linear in the epochs. Differencing two rows gives back ``noise_parts.pair_variance``'s
v5 variance exactly (up to the drift's limit).

**Gaussian, not Student-t.** The pair fit's Student-t was an estimator robust to stars of different noise levels and
to outlier epochs; per star the residual tail is mild (study 124 ``tail-sources``: ν ≈ 10–25). So one star's noise is
Gaussian with its own scale λ. The pair fit's V is the Student-t's variance (``noise_parts._student_nll`` takes the
scale V(ν − 2)/ν), so the matching scale is λ ~ c Inv-Gamma(ν/2, ν/2), c = (ν − 2)/ν, of mean 1 (corrected
2026-12-09: ``dr4-noise-v5-calibrate-v0`` ran without c, a prior too wide by ν/(ν − 2)). ``scale_nodes`` gives λ as
the conditional means of ``N_SCALE`` equal-probability bins of that prior, whose mean is then 1 (2026-12-10: the bins'
midpoints, used before, had mean 0.86–0.96 at the fitted ν = 4–9, the variance too small), and ``scale_mixture_loglike`` the star's likelihood
averaged over them. With ``nu`` None, λ = 1: the population's mean covariance. The per-star fit of the same terms,
with the scale's prior fitted and an outlier class, is ``noise_star_fit``.

**Drawing it** (``draw_noise``; 2026-12-11, PLAN T1.35 (2) (f)): the simulators plant the same noise, λ from its
prior and then N(0, λ C_noise) with the second field's offset, the drift as its random walk from the star's first
epoch (the exponential less its constant, which the star's mean takes).

**Switches** (``TERMS``, the ablation's ladder, PLAN T1.31 (a)): "white" (s σ² + j² + a² b; off: σ² alone), "fov",
"weeks", "drift", "early", "large".

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``theta``           θ           a v5 θ (``noise_parts.NAMES_V5``), relative flux and days
``t``               t_i         epoch times [d], sorted
``sigma``           σ_i         reported errors [relative flux]
``fov``             F(i)        each epoch's field of view, 1 or 2
``early_1``         1[p(i)=0]   epoch before ``noise_parts.EARLY_EDGES``[0]
``early_2``         1[p(i)=1]   epoch between the two edges
``big_1``, ``big_2`` b_i^F      large-error epoch (σ over ``noise_parts.LARGE`` × the star's median) in field F
``drift_memory``    ℓ_D         the drift's exponential memory [d]
``scale``           λ           the star's noise scale
``nu``              ν           the pair fit's Student-t degrees of freedom (λ's prior, with c = (ν − 2)/ν)
==================  ==========  ===============================================================

Reference: the DR4 book (notes/dr4_book), "The refit v5" and "What the noise fits have taught us".
"""
from __future__ import annotations

from typing import NamedTuple

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from tinygp.kernels import quasisep as qs

from . import noise_parts as npt
from .marginal_likelihood import GPSolver, marginal_loglike

TERMS = ("white", "fov", "weeks", "drift", "early", "large")
DRIFT_MEMORY = 1.0e6       # ℓ_D [d]: 2κ_D²(1 − e^{−τ/ℓ_D}) within 0.15 % of 2Dτ at 3000 d
MEAN_PRIOR = 1.0           # the star's mean's prior rms [relative flux]: flat over any light curve
N_SCALE = 8                # λ's nodes


class EpochInputs(NamedTuple):
    """One star's epochs as the kernels' input (a pytree; ``t`` sorted)."""

    t: np.ndarray
    early_1: np.ndarray
    early_2: np.ndarray
    big_1: np.ndarray
    big_2: np.ndarray


def epoch_inputs(t, sigma, fov) -> EpochInputs:
    """The kernels' inputs for epochs at ``t`` (sorted) with errors ``sigma`` and fields ``fov`` (1, 2)."""
    t, sigma, fov = np.asarray(t, float), np.asarray(sigma, float), np.asarray(fov, int)
    if np.any(np.diff(t) < 0):
        raise ValueError("epochs must be sorted in time")
    per = npt.period_of(t)
    big = (sigma > npt.LARGE * np.median(sigma)).astype(float)
    return EpochInputs(t, (per == 0).astype(float), (per == 1).astype(float), big * (fov == 1), big * (fov == 2))


class OnTime(qs.Wrapper):
    """A kernel of time alone, on ``EpochInputs``."""

    def coord_to_sortable(self, X):
        return X.t

    def observation_model(self, X):
        return self.kernel.observation_model(X.t)

    def transition_matrix(self, X1, X2):
        return self.kernel.transition_matrix(X1.t, X2.t)


class Modulated(OnTime):
    """w(X) · a kernel of time, w(X) = Σ_k weights[k] · X[slots[k]]: covariance w_i w_j k(τ)."""

    weights: tuple
    slots: tuple = eqx.field(static=True)

    def observation_model(self, X):
        w = sum(c * getattr(X, s) for c, s in zip(self.weights, self.slots, strict=True))
        return w * self.kernel.observation_model(X.t)


def noise_kernel(theta: dict, terms=TERMS, drift_memory: float = DRIFT_MEMORY, scale=1.0):
    """λ × C_noise's correlated part (module docstring) for the switched-on ``terms``, a tinygp kernel on
    ``EpochInputs`` (λ = ``scale`` in each term's amplitude: tinygp cannot scale a sum); None if no term is on."""
    r = jnp.sqrt(scale)
    parts = []
    if "weeks" in terms and theta.get("kappa_w", 0.0):
        parts.append(OnTime(qs.Exp(scale=theta["ell_w"], sigma=r * theta["kappa_w"])))
    if "drift" in terms and theta.get("drift", 0.0):
        parts.append(OnTime(qs.Exp(scale=drift_memory, sigma=r * jnp.sqrt(theta["drift"] * drift_memory))))
    if "early" in terms and (theta.get("kappa_e1", 0.0) or theta.get("kappa_e2", 0.0)):
        parts.append(Modulated(qs.Exp(scale=theta["ell_e"]), (r * theta["kappa_e1"], r * theta["kappa_e2"]),
                               ("early_1", "early_2")))
    if "large" in terms and theta.get("kappa_r", 0.0):
        for slot in ("big_1", "big_2"):
            parts.append(Modulated(qs.Exp(scale=theta["ell_r"]), (r * theta["kappa_r"],), (slot,)))
    if not parts:
        return None
    k = parts[0]
    for p in parts[1:]:
        k = k + p
    return k


def noise_diagonal(theta: dict, X: EpochInputs, sigma, terms=TERMS):
    """C_noise's diagonal white part: s σ² + j² + a² b (or σ² with "white" off)."""
    sigma = jnp.asarray(sigma, float)
    if "white" not in terms:
        return sigma ** 2
    big = jnp.asarray(X.big_1) + jnp.asarray(X.big_2)
    return theta["s"] * sigma ** 2 + theta["j"] ** 2 + theta.get("white_big", 0.0) ** 2 * big


def nuisance_columns(fov, theta: dict, terms=TERMS):
    """X and Λ: the star's mean (prior ``MEAN_PRIOR``²) and, with "fov", the second field's offset (prior 2τ_o²)."""
    fov = np.asarray(fov, int)
    cols, prior = [np.ones(fov.size)], [MEAN_PRIOR ** 2]
    if "fov" in terms and (fov == 1).any() and (fov == 2).any():
        cols.append((fov == 2).astype(float))
        prior.append(2 * theta["tau_o"] ** 2)
    return np.column_stack(cols), jnp.asarray(prior)


def loglike(theta: dict, X: EpochInputs, y, sigma, fov, terms=TERMS, scale=1.0, signal_kernel=None,
            drift_memory: float = DRIFT_MEMORY) -> float:
    """log N(y; 0, λ C_noise + K_signal + XΛXᵀ) (module docstring); ``signal_kernel`` a kernel on ``EpochInputs``
    (``OnTime`` of a time kernel) or None for a quiet star."""
    k = noise_kernel(theta, terms, drift_memory, scale)
    if signal_kernel is not None:
        k = signal_kernel if k is None else k + signal_kernel
    if k is None:
        k = OnTime(qs.Exp(scale=1.0, sigma=0.0))
    diag = scale * noise_diagonal(theta, X, sigma, terms)
    cols, prior = nuisance_columns(fov, theta, terms)
    return marginal_loglike(GPSolver(k, X, diag), jnp.asarray(y, float), cols, prior).log_likelihood


def scale_nodes(nu: float, n: int = N_SCALE) -> np.ndarray:
    """λ at ``n`` equal-probability bins of c Inv-Gamma(ν/2, ν/2), c = (ν − 2)/ν (mean 1), each node its bin's
    conditional mean, so the nodes' mean is the prior's, 1 (module docstring). For Inv-Gamma(α, β) and a bin
    (q_{k−1}, q_k), E[x | bin] = n β/(α − 1) [F_{α−1}(q_k) − F_{α−1}(q_{k−1})], F_{α−1} the Inv-Gamma(α − 1, β) CDF."""
    from scipy.stats import invgamma
    a, b = nu / 2, nu / 2
    edges = invgamma.ppf(np.arange(n + 1) / n, a=a, scale=b)
    mass = np.diff(invgamma.cdf(edges, a=a - 1, scale=b))
    return (nu - 2) / nu * n * b / (a - 1) * mass


def scale_mixture_loglike(theta: dict, X: EpochInputs, y, sigma, fov, nu: float | None, terms=TERMS,
                          signal_kernel=None, n: int = N_SCALE) -> float:
    """The star's log likelihood averaged over λ's nodes (``scale_nodes``); λ = 1 with ``nu`` None."""
    if nu is None:
        return float(loglike(theta, X, y, sigma, fov, terms, 1.0, signal_kernel))
    ll = np.array([float(loglike(theta, X, y, sigma, fov, terms, lam, signal_kernel))
                   for lam in scale_nodes(nu, n)])
    return float(np.logaddexp.reduce(ll) - np.log(n))


def dense_parts(theta: dict, X: EpochInputs, sigma, fov, terms=TERMS, drift_memory: float = DRIFT_MEMORY):
    """C_noise (λ = 1) as a dense matrix, and the nuisance columns X with their prior Λ (numpy)."""
    t = np.asarray(X.t, float)
    tau = np.abs(t[:, None] - t[None, :])
    C = np.diag(np.asarray(noise_diagonal(theta, X, sigma, terms)))
    if "weeks" in terms:
        C = C + theta["kappa_w"] ** 2 * np.exp(-tau / theta["ell_w"])
    if "drift" in terms:
        C = C + theta["drift"] * drift_memory * np.exp(-tau / drift_memory)
    if "early" in terms:
        e = theta["kappa_e1"] * np.asarray(X.early_1) + theta["kappa_e2"] * np.asarray(X.early_2)
        C = C + np.outer(e, e) * np.exp(-tau / theta["ell_e"])
    if "large" in terms and theta.get("kappa_r", 0.0):
        for b in (np.asarray(X.big_1), np.asarray(X.big_2)):
            C = C + theta["kappa_r"] ** 2 * np.outer(b, b) * np.exp(-tau / theta["ell_r"])
    cols, prior = nuisance_columns(fov, theta, terms)
    return C, cols, np.asarray(prior)


def dense_noise(theta: dict, X: EpochInputs, sigma, fov, terms=TERMS, drift_memory: float = DRIFT_MEMORY):
    """λ = 1's C_noise + XΛXᵀ as a dense matrix (numpy; for tests and small checks)."""
    C, cols, prior = dense_parts(theta, X, sigma, fov, terms, drift_memory)
    return C + cols @ np.diag(prior) @ cols.T


def draw_noise(theta: dict, t, sigma, fov, rng, terms=TERMS, scale: bool = True) -> tuple[np.ndarray, float]:
    """One star's noise drawn from the one noise model, as the stage's likelihood takes it (module docstring): λ from
    its prior c Inv-Gamma(ν/2, ν/2) (λ = 1 without ν or with ``scale`` off), then λ C_noise plus the second field's
    offset of variance 2τ_o² (the star's mean left out: a constant the stage marginalises). The drift is drawn as the
    random walk from the star's first epoch, covariance 2D min(t_i − t₀, t_j − t₀): the exponential of long memory
    less its constant part, which the mean takes (every difference of two epochs the same). Epochs in any order;
    returns (the noise at them, λ)."""
    t, sigma, fov = np.asarray(t, float), np.asarray(sigma, float), np.asarray(fov)
    o = np.argsort(t, kind="stable")
    nu = theta.get("nu") if scale else None
    lam = 1.0
    if nu is not None:
        nu = float(nu)
        lam = float((nu - 2) / nu * (nu / 2) / rng.gamma(nu / 2))      # c Inv-Gamma(ν/2, ν/2)
    ts = t[o]
    X = epoch_inputs(ts, sigma[o], fov[o])
    C, cols, prior = dense_parts(theta, X, sigma[o], fov[o], tuple(k for k in terms if k != "drift"))
    if "drift" in terms:
        C = C + 2 * theta["drift"] * (np.minimum(ts[:, None], ts[None, :]) - ts[0])
    prior = np.asarray(prior, float)
    L = np.linalg.cholesky(lam * C)
    keep = np.arange(len(prior)) > 0                                    # column 0 is the star's mean
    noise = L @ rng.standard_normal(t.size) + cols[:, keep] @ (np.sqrt(prior[keep]) * rng.standard_normal(keep.sum()))
    out = np.empty(t.size)
    out[o] = noise
    return out, lam


LAMBDA_GRID = np.exp(np.linspace(np.log(0.1), np.log(20.0), 41))   # λ̂'s grid (0.13 in ln λ)


def _dense_loglike(S, y):
    from scipy.linalg import cho_factor, cho_solve
    c = cho_factor(S, lower=True)
    return float(-0.5 * (y @ cho_solve(c, y) + 2 * np.sum(np.log(np.diag(c[0]))) + y.size * np.log(2 * np.pi)))


def star_calibration(theta: dict, t, y, sigma, fov, nu: float, rng, terms=TERMS, per_bin: int = 40) -> dict:
    """One held-out quiet star judged by its own Gaussian likelihood (dense; numpy): ``ll_one`` at λ = 1,
    ``ll_mixture`` over λ's prior (``scale_nodes``), ``lam_hat`` its λ on ``LAMBDA_GRID``, ``q`` = yᵀS(1)⁻¹y/(n − 1)
    (a χ²/(n − 1) under λ = 1, λ χ²/(n − 1) under the scale mixture), and its pairs (``noise_parts.star_pairs_v3``)
    with the variance split into the noise's part ``vn`` (scaled by λ) and the field offset's ``vf`` (not)."""
    t, y, sigma, fov = (np.asarray(a) for a in (t, y, sigma, fov))
    X = epoch_inputs(t, sigma, fov)
    C, cols, prior = dense_parts(theta, X, sigma, fov, terms)
    B = cols @ np.diag(prior) @ cols.T

    def ll(lam):
        return _dense_loglike(lam * C + B, y)
    from scipy.linalg import cho_factor, cho_solve
    q = float(y @ cho_solve(cho_factor(C + B, lower=True), y)) / (y.size - 1)
    grid = np.array([ll(lam) for lam in LAMBDA_GRID])
    mix = np.array([ll(lam) for lam in scale_nodes(nu)])
    P = npt.star_pairs_v3(t, y, sigma, rng, per_bin=per_bin, fov=fov)
    vf = 2 * theta["tau_o"] ** 2 * P["p"] if "fov" in terms else np.zeros(P["p"].size)
    vn = npt.pair_variance({**theta, "tau_o": 0.0}, P)
    return {"n": int(y.size), "q": q, "ll_one": ll(1.0), "ll_mixture": float(np.logaddexp.reduce(mix) - np.log(mix.size)),
            "lam_hat": float(LAMBDA_GRID[np.argmax(grid)]), "d": P["d"], "lag": P["lag"], "vn": vn, "vf": vf}


QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def calibration_summary(stars: list, nu: float, rng, draws: int = 20) -> dict:
    """A G bin's held-out stars (``star_calibration``'s records) summed up: the log likelihoods' totals at λ = 1 and over
    λ's prior; ``q``'s quantiles against those predicted under λ = 1 (χ²/(n − 1)) and under the scale mixture
    (λ χ²/(n − 1), λ from its prior), ``draws`` draws a star; λ̂'s quantiles against the prior's; and var z by lag bin
    (``noise_parts.LAG_EDGES``), z = d/√(λ v_n + v_f), at λ = 1 and at each star's λ̂, with the share beyond 3."""
    from scipy.stats import invgamma
    n = np.array([s["n"] for s in stars])
    q = np.array([s["q"] for s in stars])
    lam = np.array([s["lam_hat"] for s in stars])
    chi = rng.chisquare(np.repeat(n - 1, draws)) / np.repeat(n - 1, draws)
    lam_prior = (nu - 2) / nu * invgamma.rvs(a=nu / 2, scale=nu / 2, size=chi.size, random_state=rng)
    edges = np.asarray(npt.LAG_EDGES)
    by_lag = {}
    for name, scale in (("one", np.ones(len(stars))), ("lam_hat", lam)):
        z = np.concatenate([s["d"] / np.sqrt(k * s["vn"] + s["vf"]) for s, k in zip(stars, scale, strict=True)])
        lb = np.digitize(np.concatenate([s["lag"] for s in stars]), edges) - 1
        cells = [z[lb == k] for k in range(len(edges) - 1)]
        by_lag[name] = {"var_z": [float(np.var(c)) if c.size >= 50 else None for c in cells],
                        "above3": [float(np.mean(np.abs(c) > 3)) if c.size >= 50 else None for c in cells],
                        "pairs": [int(c.size) for c in cells]}
    return {"stars": len(stars), "nu": nu, "epochs_median": float(np.median(n)),
            "ll_one": float(sum(s["ll_one"] for s in stars)), "ll_mixture": float(sum(s["ll_mixture"] for s in stars)),
            "quantiles": list(QUANTILES), "q": np.quantile(q, QUANTILES).tolist(),
            "q_if_one": np.quantile(chi, QUANTILES).tolist(),
            "q_if_mixture": np.quantile(lam_prior * chi, QUANTILES).tolist(),
            "lam_hat": np.quantile(lam, QUANTILES).tolist(),
            "lam_prior": ((nu - 2) / nu * invgamma.ppf(QUANTILES, a=nu / 2, scale=nu / 2)).tolist(),
            "by_lag": by_lag}
