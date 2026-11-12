"""Toy populations of variable stars: random star models to simulate.

*Pre-evidence pipeline* (studies 01–07 and the golden-number regression): kept for those studies; the evidence pipeline
(M5) uses ``star_inference.class_evidence`` and ``signal_models`` instead.

Two toy populations:

* ``OscillatorPopulation`` draws ``MultiModeStar``s (semi-regular / Mira-like variables): the
  dominant period log-normal, overtone period ratios with log scatter, amplitudes log-normal with
  fixed ratios, and Q log-uniform. ``mean_psd`` is the population-averaged spectrum ⟨P(f)⟩.
* ``draw_solar_like_star`` draws a ``SolarLikeStar``: P = 1/νmax log-uniform, Q log-uniform,
  and Δν scattered about its scaling relation by c_Δν = 10^N(0, s), s in dex.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``P_range``         —           range of 1/νmax for solar-like draws [d]
``Q_range``         —           range of Q for solar-like draws
``dnu_scatter_dex`` s           log10 scatter of c_Δν
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A2 (the toy population of studies 01-02).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..stars.oscillators import MultiModeStar
from ..stars.solar_like import SolarLikeStar


@dataclass
class OscillatorPopulation:
    """Population law of multi-mode long-period variables; see the module docstring."""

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
        return [MultiModeStar(P1[i] * ratios[i], Qs[i], a1[i] * ar) for i in range(n)]

    def mean_psd(self, f, n_mc=4000, rng=0):
        """Population-averaged PSD <P_star(f)> (Monte Carlo over the law)."""
        stars = self.draw(n_mc, rng)
        return np.mean([s.psd(f) for s in stars], axis=0)


def draw_solar_like_star(rng, P_range=(5.0, 500.0), Q_range=(5.0, 100.0), amp=1.0,
                         dnu_scatter_dex=0.02, **kw):
    """A ``SolarLikeStar`` with 1/νmax and Q log-uniform and Δν scattered by ``dnu_scatter_dex``."""
    P = np.exp(rng.uniform(np.log(P_range[0]), np.log(P_range[1])))
    Q = np.exp(rng.uniform(np.log(Q_range[0]), np.log(Q_range[1])))
    return SolarLikeStar(numax=1.0 / P, amp=amp, Q=Q,
                         dnu_factor=10 ** rng.normal(0, dnu_scatter_dex), **kw)

