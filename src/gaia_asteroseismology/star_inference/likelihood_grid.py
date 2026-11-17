"""One star's likelihood of one class on its grid, and the evidence it gives (design M5, D7).

For class k with cells c (``class_priors``), the grid stores the amplitude-marginalised likelihood
L_c = ∫ p(y | θ_c, σ) p(σ | θ_c) dσ (``class_evidence``, by Laplace) separately from the prior mass
w_c, so that

    log Z_k = log Σ_c w_c L_c,       P(c | y, k) = w_c L_c / Z_k,

and any other prior on the same cells (the population's, M5b) gives its evidence by reweighting,
without refitting. The amplitude's prior is inside L_c (it is a function of θ); only the masses of
the class parameters can be reweighted.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``values``          θ_c         cell parameters, shape (n, p)
``log_mass``        log w_c     normalised log prior mass of each cell
``log_likelihood``  log L_c     amplitude-marginalised log likelihood of each cell
``sigma_hat``       σ̂_c         the amplitude at the maximum of each cell's integrand
``sigma_ln_sd``     1/√H_c      width of the amplitude's posterior in ln σ
``log_evidence``    log Z_k     the class's evidence
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Appendix BB, "What a grid stores, and reweighting".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True)
class LikelihoodGrid:
    """A class's per-cell likelihood and prior mass for one star (module docstring)."""

    class_name: str
    parameters: tuple
    values: np.ndarray
    log_mass: np.ndarray
    log_likelihood: np.ndarray
    sigma_hat: np.ndarray | None = None
    sigma_ln_sd: np.ndarray | None = None

    @property
    def log_evidence(self) -> float:
        return float(logsumexp(self.log_mass + self.log_likelihood)) if self.log_mass.size else \
            float("-inf")

    def reweighted(self, log_mass) -> float:
        """log Z under another (normalised) prior on the same cells."""
        log_mass = np.asarray(log_mass, float)
        return float(logsumexp(log_mass - logsumexp(log_mass) + self.log_likelihood))

    def posterior(self) -> np.ndarray:
        """P(c | y, k), the posterior mass of each cell."""
        lp = self.log_mass + self.log_likelihood
        return np.exp(lp - logsumexp(lp))

    def marginal(self, parameter: str) -> tuple[np.ndarray, np.ndarray]:
        """The posterior of one parameter: its distinct grid values and their mass."""
        j = self.parameters.index(parameter)
        values, inverse = np.unique(self.values[:, j], return_inverse=True)
        return values, np.bincount(inverse, self.posterior(), minlength=values.size)

    def best(self) -> dict:
        """The parameters of the cell with the largest posterior mass."""
        c = int(np.argmax(self.log_mass + self.log_likelihood))
        out = dict(zip(self.parameters, self.values[c], strict=True))
        if self.sigma_hat is not None:
            out["sigma"] = float(self.sigma_hat[c])
        return out


def class_probabilities(grids: dict, log_weights: dict | None = None) -> dict:
    """P(k | y) = π_k Z_k / Σ π Z over the classes of ``grids`` (equal π_k by default)."""
    names = list(grids)
    lw = np.array([0.0 if log_weights is None else log_weights[k] for k in names])
    lz = np.array([grids[k].log_evidence for k in names]) + lw
    p = np.exp(lz - logsumexp(lz))
    return dict(zip(names, p.tolist(), strict=True))
