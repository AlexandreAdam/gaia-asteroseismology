"""Monte Carlo engine for single-star recovery experiments (parallel over stars)."""
from __future__ import annotations

import numpy as np
from multiprocessing import Pool

from .common import n_procs
from .coordinates import ecliptic_to_unit_vector
from .sampling import GaiaDR4Sampler
from .likelihoods.gaussian_process import gp_loglike_grid
from .likelihoods.sinusoid import sinusoid_loglike_grid
from .spectral.frequency_grid import frequency_grid
from .stars.populations import draw_light_curve, draw_solar_like_star

_S = None


def _init():
    global _S
    _S = GaiaDR4Sampler()


def _one(args):
    seed, beta, snr, P_range, Q_range, do_gp = args
    rng = np.random.default_rng(seed)
    t = np.array([])
    while t.size < 10:
        t = _S.epochs(ecliptic_to_unit_vector(rng.uniform(0, 360), beta), rng).t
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
    args = [(seed * 1_000_003 + i, beta, snr, P_range, Q_range, do_gp) for i in range(n_star)]
    with Pool(procs or n_procs(), initializer=_init) as pool:
        res = pool.map(_one, args, chunksize=4)
    return res


def success(f_hat, numax, dnu, T):
    """nu_max recovered to within the mode envelope (+-1.5 Delta nu), or 2/T."""
    return np.abs(f_hat - numax) < np.maximum(1.5 * dnu, 2.0 / T)
