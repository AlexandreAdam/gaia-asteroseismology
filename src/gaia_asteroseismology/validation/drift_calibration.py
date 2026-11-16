"""How well simulated stars calibrate the instrument's drift: each star against a quiet twin (study 28).

For a star drawn by the self-challenge's generative model, its Fisher information on the amplitude of a G-band drift of
period P is F(P) = bᵀ S⁻¹ b with b a cosine or a sine of period P at its G rows and S its covariance, its own nuisance
columns integrated out (``star_inference.drift_information``). Its quiet twin has the same rows, errors and columns and no
signal. The ratio R(P) = F(P) / F_quiet(P) is how many quiet stars the star is worth for the drift. Each star's band
ratios r are drawn about the law r^law(T_eff) with a log-normal scatter s_r (``stars.band_ratios``). Readings:

    model    S = R K Rᵀ + D + XΛXᵀ with the star's own ratios (known, or fitted: the ratios are covariance parameters,
             orthogonal to the drift, so this is the first-order answer)
    law      the estimator built on S_a, the same with the law's ratios, while the truth is S: its information
             (bᵀS_a⁻¹b)² / (bᵀ S_a⁻¹ S S_a⁻¹ b)
    white    the signal treated as white noise of the same variance, r_b² A² added to each row's variance
    g_only   the model on the G rows alone, against the quiet twin's G rows

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``PERIODS``         P           drift periods [d]
``R_*``             R(P)        a reading's information over the quiet twin's
``ratio_scatter``   s_r         log-normal scatter of the band ratios about the law
``K``               K           the signal's covariance at the rows' times (G band)
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A27, "Study 28"; the model and the code (notes/model),
Chapter B12, "The instrument, learned from the data".
"""
from __future__ import annotations

import numpy as np

from ..observations.hdf5_files import lightcurves_from_exchange
from ..star_inference.drift_information import drift_columns, drift_information, per_frequency
from ..star_inference.evidence_pipeline import star_data
from ..star_inference.marginal_likelihood import DiagonalSolver
from ..star_inference.multiband import MultibandSolver
from ..star_inference.signal_models import mode_kernel, sho_term
from ..stars.band_ratios import DEFAULT_SCATTER, draw_ratio, ratio_law
from .self_challenge import ChallengeConfig, draw_challenge, exchange_attrs

PERIODS = np.array([10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0])
READINGS = ("model", "law", "white", "g_only")


def draw(n: int, library, rng, prior=None) -> list:
    """n stars of the self-challenge (the default preset; ``prior`` replaces the class draw): (light curve, source,
    signal) for each star that cleaning keeps."""
    config = ChallengeConfig(n_stars=n, epoch_library=library, library_split="train", signal_prior=prior)
    challenge = draw_challenge(config, rng)
    lcf = lightcurves_from_exchange(challenge.sources, challenge.rows, exchange_attrs())
    by_id = {int(s): sig for s, sig in zip(challenge.sources["source_id"], challenge.signals, strict=True)}
    return [(lc, src, by_id[int(src.source_id)]) for lc, src in zip(lcf.lightcurves, lcf.sources, strict=True)]


def likelihood_kernel(signal):
    """The simulated signal's covariance as the likelihood's kernel (None for a constant star); a coherent mode at the
    likelihood's coherent edge."""
    if not hasattr(signal, "kernel_terms"):
        return None
    if getattr(signal, "variability_class", None) == "mode":
        return mode_kernel(signal.sigma, signal.frequency, signal.linewidth)
    terms = [sho_term(m.sigma, 1.0 / m.period, m.Q) for m in signal.kernel_terms()]
    kernel = terms[0]
    for term in terms[1:]:
        kernel = kernel + term
    return kernel


def misspecified(B, X, prior_var, var, K, band, r_true, r_assumed) -> np.ndarray:
    """Per drift period, the information of the estimator built on the assumed ratios when the truth has others
    (module docstring), dense."""
    nuisance = X @ (np.asarray(prior_var, float)[:, None] * X.T)
    rt, ra = np.asarray(r_true)[band], np.asarray(r_assumed)[band]
    S = np.outer(rt, rt) * K + np.diag(var) + nuisance
    Sa = np.outer(ra, ra) * K + np.diag(var) + nuisance
    AB = np.linalg.solve(Sa, B)
    f = np.sum(B * AB, axis=0)
    v = np.sum(AB * (S @ AB), axis=0)
    return (f**2 / v).reshape(-1, 2).mean(axis=1)


def information(lc, src, signal, seed: int = 0, ratio_scatter: float = DEFAULT_SCATTER) -> dict:
    """Each reading's information per drift period, the quiet twin's, and the star's ratios (module docstring)."""
    data = star_data(lc, src)
    t, band, var = np.asarray(data.t), np.asarray(data.band), np.asarray(data.sigma, float) ** 2
    frequencies = 1.0 / PERIODS
    B = drift_columns(t, band, frequencies, bands=(0,))
    k = len(frequencies)

    def info(solver, rows=None):
        if rows is None:
            return per_frequency(drift_information(solver, B, data.X, data.prior_var), k)[0]
        X = data.X[rows]
        used = np.any(X != 0, axis=0)
        return per_frequency(drift_information(solver, B[rows], X[:, used], np.asarray(data.prior_var)[used]), k)[0]

    quiet = info(DiagonalSolver(var))
    g = band == 0
    out = {"quiet": quiet, "quiet_g": info(DiagonalSolver(var[g]), g)}
    kernel = likelihood_kernel(signal)
    law = ratio_law(src.Teff)
    ratio = draw_ratio(src.Teff, np.random.default_rng([seed, int(src.source_id)]), ratio_scatter)
    out["ratio"] = np.array(ratio[1:])
    if kernel is None:                                          # a constant star is its own quiet twin
        out.update({"model": quiet, "law": quiet, "white": quiet, "g_only": out["quiet_g"]})
        return out
    out["model"] = info(MultibandSolver(kernel, t, band, np.sqrt(var), ratio))
    out["law"] = misspecified(B, data.X, data.prior_var, var, np.asarray(kernel(t, t)), band, ratio, law)
    out["white"] = info(DiagonalSolver(var + np.asarray(ratio)[band] ** 2 * signal.variance))
    out["g_only"] = info(MultibandSolver(kernel, t[g], band[g], np.sqrt(var[g]), ratio), g)
    return out


def describe(signal) -> dict:
    """The star's class, its frequency (νmax, a mode's ν, or 1/period) and its signal's rms in G."""
    truth = signal.truth() if hasattr(signal, "truth") else {}
    nu = np.nan
    for key in ("numax", "frequency"):
        value = truth.get(key)
        if value is not None and np.isfinite(value) and value > 0:
            nu = float(value)
            break
    if not np.isfinite(nu) and hasattr(signal, "period"):
        nu = 1.0 / float(signal.period)
    return {"variability_class": getattr(signal, "variability_class", "constant"), "nu": nu,
            "amplitude": float(np.sqrt(signal.variance)) if hasattr(signal, "variance") else 0.0}


def measure(stars, seed: int = 0, ratio_scatter: float = DEFAULT_SCATTER, min_rows: int = 10) -> dict:
    """The readings of every star with at least ``min_rows`` rows, as arrays (``R_*``: (stars, periods))."""
    rows = []
    for lc, src, signal in stars:
        if lc.t.size < min_rows:
            continue
        info = information(lc, src, signal, seed, ratio_scatter)
        rows.append({**describe(signal), "source_id": int(src.source_id), "teff": float(src.Teff),
                     "G": float(src.G), "sigma": float(np.median(lc.error)),
                     "transits": int(np.unique(np.round(lc.t, 3)).size), "ratio": info["ratio"],
                     **{f"R_{r}": info[r] / info["quiet"] for r in ("model", "law", "white")},
                     "R_g_only": info["g_only"] / info["quiet_g"]})
    if not rows:
        return {}
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}
