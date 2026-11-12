"""A star with a few independent oscillation modes, each a stochastically driven damped oscillator.

*Pre-evidence pipeline* (studies 01–07 and the golden-number regression): kept for those studies; the evidence pipeline
(M5) uses ``star_inference.class_evidence`` and ``signal_models`` instead.

Mode k has period P_k, quality factor Q_k and rms amplitude a_k, and contributes one celerite2
SHO term (``star_model.SHOMode(a_k, P_k, Q_k)``). The modes are independent, so the kernel and
the PSD are sums over modes:

    k(τ) = Σ_k k_SHO(τ; a_k, P_k, Q_k),        P(f) = Σ_k P_SHO(f; a_k, P_k, Q_k).

This describes semi-regular and Mira-like long-period variables (a fundamental mode and
overtones), the population model of the bandpower forecast.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``periods``         P_k         undamped period of mode k [d]
``Qs``              Q_k         quality factor of mode k
``amps``            a_k         rms amplitude of mode k (units of the light curve)
``tau``             τ           time lag [d]
``acf``             k(τ)        autocovariance
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A2 (the toy population of studies 01-02).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..conventions import one_sided_psd
from .star_model import SHOMode, kernel_from_modes


@dataclass
class MultiModeStar:
    """Independent SHO modes with periods, quality factors and rms amplitudes (``StarModel``)."""

    periods: np.ndarray      # [d]
    Qs: np.ndarray
    amps: np.ndarray         # rms per mode [mag]

    def kernel_terms(self):
        """One SHO mode per (period, Q, rms) triple (``StarModel`` protocol)."""
        return tuple(SHOMode(a, P, Q) for P, Q, a in zip(self.periods, self.Qs, self.amps, strict=True))

    def kernel(self):
        return kernel_from_modes(self.kernel_terms())

    @property
    def params(self):
        return dict(periods=np.array(self.periods, float), Qs=np.array(self.Qs, float),
                    amps=np.array(self.amps, float))

    def psd(self, f):
        return one_sided_psd(self.kernel(), f)

    def acf(self, tau):
        return self.kernel().get_value(np.asarray(tau, float))
