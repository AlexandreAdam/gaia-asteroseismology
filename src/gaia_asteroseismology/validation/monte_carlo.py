"""Single-star recovery experiments: simulate stars at one sky latitude and S/N, grid their likelihoods.

*Pre-evidence pipeline* (studies 01–07 and the golden-number regression): kept for those studies; the evidence pipeline
(M5) uses ``star_inference.class_evidence`` and ``signal_models`` instead.

One trial, from its own seed:
1. draw an ecliptic longitude uniformly and the DR4 epochs there (``GaiaDR4Sampler``), redrawing
   until there are at least 10;
2. draw a ``SolarLikeStar`` (``draw_solar_like_star``: 1/νmax log-uniform in [5, 500] d, Q
   log-uniform in [5, 100], central-mode rms 1) and its light curve with white noise σ = 1 / (S/N);
3. evaluate the sinusoid, one-mode GP and solar-like template likelihood grids over
   ``frequency_grid(T)``, stored as float32.

``run`` spreads the trials over worker processes. Each worker builds one sampler when it starts
(``init_worker``) and keeps it in a module-level variable: building the scanning law takes about a
second, so it is per-process state for speed; every random choice still comes from the trial's
own seed, so results do not depend on the number of workers.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``beta``            β           ecliptic latitude [deg]
``snr``             S/N         rms of the central mode / per-epoch noise
``P_range``         —           range of 1/νmax [d]
``Q_range``         —           range of Q
``seed``            —           base seed; trial i uses seed·1000003 + i
``ls, gp, gps``     log L(f)    sinusoid, one-mode GP and template likelihood grids
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A3 (studies 03-04).
"""
from __future__ import annotations

import os
from multiprocessing import Pool

import numpy as np

from ..coordinates import ecliptic_to_unit_vector
from ..simulation import GaiaDR4Sampler, draw_light_curve, draw_solar_like_star
from ..star_inference.frequency_grid import frequency_grid
from ..star_inference.gaussian_process_likelihood import gp_loglike_grid
from ..star_inference.sinusoid_likelihood import sinusoid_loglike_grid

_SAMPLER = None   # one per worker process, built by init_worker


def worker_count():
    """Worker processes for the Monte Carlo steps: $GAIA_SEISMO_PROCS, else all cores."""
    return int(os.getenv("GAIA_SEISMO_PROCS", os.cpu_count() or 1))


def init_worker():
    """Build this process's sampler (see the module docstring)."""
    global _SAMPLER
    _SAMPLER = GaiaDR4Sampler()


def recovery_trial(args):
    """One trial: ``args = (seed, beta, snr, P_range, Q_range, do_gp)``; returns a dict of results."""
    seed, beta, snr, P_range, Q_range, do_gp = args
    rng = np.random.default_rng(seed)
    t = np.array([])
    while t.size < 10:
        t = _SAMPLER.epochs(ecliptic_to_unit_vector(rng.uniform(0, 360), beta), rng).t
    T = t.max() - t.min()
    fr = frequency_grid(T)
    star = draw_solar_like_star(rng, P_range=P_range, Q_range=Q_range, amp=1.0)
    sig = 1.0 / snr
    y = draw_light_curve(star, t, sig, rng, jitter=1e-12)
    out = dict(numax=star.numax, Q=star.Q, dnu=star.dnu, beta=beta, snr=snr, n=t.size, T=T,
               ls=sinusoid_loglike_grid(t, y, sig, fr).astype(np.float32))
    if do_gp:
        out["gp"] = gp_loglike_grid(t, y, sig, fr).astype(np.float32)
        out["gps"] = gp_loglike_grid(t, y, sig, fr, model="seismic").astype(np.float32)
    out["t"], out["y"], out["sig"] = t, y, sig
    return out


def run(n_star, beta, snr, P_range=(5.0, 500.0), Q_range=(5.0, 100.0), do_gp=True,
        seed=0, procs=None):
    """``n_star`` trials at latitude ``beta`` and ``snr``, in parallel; a list of result dicts."""
    args = [(seed * 1_000_003 + i, beta, snr, P_range, Q_range, do_gp) for i in range(n_star)]
    with Pool(procs or worker_count(), initializer=init_worker) as pool:
        res = pool.map(recovery_trial, args, chunksize=4)
    return res
