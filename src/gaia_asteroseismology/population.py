"""
Toy population of stochastically driven, damped-oscillator light curves.

Each star has N modes; mode k is a celerite2 SHO term (a damped harmonic
oscillator driven by white noise) with period P_k, quality factor Q_k and rms
amplitude a_k. The population law fixes the distribution of (P_1, ratios, Q, a).
Defaults are loosely semi-regular / Mira-like long-period variables (LPVs), the
classes of interest here; change the dataclass for other classes.

PSD convention used throughout this package: one-sided, cycles per day,
    k(tau) = int_0^inf P(f) cos(2 pi f tau) df,   P(f) = sqrt(8 pi) S_celerite(2 pi f).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import celerite2
from celerite2 import terms

PSD_NORM = np.sqrt(8 * np.pi)


@dataclass
class Star:
    periods: np.ndarray      # [d]
    Qs: np.ndarray
    amps: np.ndarray         # rms per mode [mag]

    def kernel(self):
        k = None
        for P, Q, a in zip(self.periods, self.Qs, self.amps):
            term = terms.SHOTerm(sigma=a, rho=P, Q=Q)
            k = term if k is None else k + term
        return k

    def psd(self, f):
        return PSD_NORM * self.kernel().get_psd(2 * np.pi * np.asarray(f))

    def acf(self, tau):
        return self.kernel().get_value(np.asarray(tau, float))


@dataclass
class OscillatorPopulation:
    n_modes: int = 3
    logP1_median: float = np.log(200.0)     # dominant period [d]
    logP1_sd: float = 0.5
    period_ratios: tuple = (1.0, 0.52, 0.35)  # P_k / P_1 (fundamental, overtones)
    ratio_sd: float = 0.03                    # log-scatter of the ratios
    logamp1_median: float = np.log(0.15)      # rms of mode 1 [mag]
    logamp1_sd: float = 0.5
    amp_ratios: tuple = (1.0, 0.4, 0.2)
    logQ_range: tuple = (np.log(3.0), np.log(60.0))   # log-uniform
    sigma_obs: float = 0.01                   # per-transit white noise [mag]

    def draw(self, n, rng=None):
        rng = np.random.default_rng(rng)
        m = self.n_modes
        r = np.asarray(self.period_ratios[:m])
        ar = np.asarray(self.amp_ratios[:m])
        P1 = np.exp(rng.normal(self.logP1_median, self.logP1_sd, n))
        ratios = r * np.exp(rng.normal(0, self.ratio_sd, (n, m)))
        ratios[:, 0] = 1.0
        a1 = np.exp(rng.normal(self.logamp1_median, self.logamp1_sd, n))
        Qs = np.exp(rng.uniform(*self.logQ_range, (n, m)))
        return [Star(P1[i] * ratios[i], Qs[i], a1[i] * ar) for i in range(n)]

    def mean_psd(self, f, n_mc=4000, rng=0):
        """Population-averaged PSD <P_star(f)> (Monte Carlo over the law)."""
        stars = self.draw(n_mc, rng)
        return np.mean([s.psd(f) for s in stars], axis=0)


def simulate(star, t, sigma_obs=0.0, rng=None):
    """Exact GP draw of a star's light curve at times t (+ white noise)."""
    rng = np.random.default_rng(rng)
    t = np.asarray(t, float)
    o = np.argsort(t)
    gp = celerite2.GaussianProcess(star.kernel(), mean=0.0)
    gp.compute(t[o], diag=1e-10 * np.ones(t.size), check_sorted=False)
    y = np.empty(t.size)
    y[o] = gp.dot_tril(rng.standard_normal(t.size))   # L z with K = L L^T
    return y + sigma_obs * rng.standard_normal(t.size)
