"""Misspecification on Gaia's sampling, exactly, in shards: what an unmodelled long secondary period or a wrong jitter
does to ν_max and Δν (studies 52 and 53; T1.13, T1.15; lab notebook A45).

* ``misspecification-grid --experiment E``: index i takes the i-th DR4-like sampling of the epoch library (``seed``;
  transits lost at the library's rate; G band, the epoch error of a ``g_mag`` star) and runs experiment E's grid on it
  with the exact engine (``validation.misspecification``: a Gaussian light curve, the pseudo-true fit of a wrong model,
  the Fisher matrix), one compilation per model on these epochs. Writes ``rows_<i>.npz``, one row per configuration.

  - ``lsp``: the truth the nested template plus an LSP (an SHO of period ``periods``, quality ``lsp_quality``, rms
    ``ratios`` times the oscillation's); (a) unmodelled: the template alone fitted, the pseudo-true ν_max and Δν
    against the truth in units of the right analysis's Fisher error (template and LSP fitted); (b) modelled: that
    Fisher error against the same star without an LSP.
  - ``jitter``: the truth the template plus white noise of rms √(σ² + j²), j = ``jitter_ratios`` × σ; the fit holds the
    jitter at ρ j (ρ over ``rho``: a jitter model wrong by that factor, e.g. constant over a sky it varies on) and fits
    the template; the pseudo-true ν_max, Δν and amplitude against the truth, in units of the Fisher error of the right
    analysis (the jitter known).

  The template: ν_c over ``nu_c`` [d⁻¹], quality ``mode_quality``, s = 1, c = 1, rms A = S/N × σ over ``snr``.
* ``misspecification-summary --from-stage S --from-count N``: the shards into one ``results.npz``.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``bias_nu``         —           (pseudo-true − true) log₁₀ ν_max over the right analysis's σ
``bias_dnu``        —           the same for log₁₀ Δν
``bias_amp``        —           the same for log₁₀ A (jitter)
``loss_nu``         —           σ(log ν_max) with an LSP modelled over without one (lsp)
``rho``             ρ           the held jitter over the true one (jitter)
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A44, "Choosing the per-star computation"; PLAN T1.13,
T1.15.
"""
from __future__ import annotations

import itertools

import numpy as np

from .registry import task

BOUNDS5 = [(None, None), (None, None), (0.0, 1.0), (None, None), (None, None)]


def floats(text: str) -> list[float]:
    return [float(v) for v in text.split(",") if v.strip()]


def sampling(index: int, n_samplings: int, seed: int):
    """The epochs of the index-th position of a library of ``n_samplings`` (sorted times [d])."""
    from ..simulation.epoch_library import build_epoch_library
    rng = np.random.default_rng(seed)
    lib = build_epoch_library(n_samplings, rng)
    return np.sort(lib.epochs(index, np.random.default_rng(seed + 1 + index)).t)


def epoch_error(g_mag: float) -> float:
    from ..simulation.photometric_noise import per_transit_error
    return float(per_transit_error(g_mag)) * np.log(10) / 2.5          # relative flux


def log_dnu_gradient(x) -> np.ndarray:
    """∂ log₁₀ Δν / ∂x for Δν = c Δν_SR(ν_c) (x the template's coordinates)."""
    from ..stars.solar_like import large_separation
    h = 1e-5
    slope = (np.log10(large_separation(10 ** (x[0] + h))) - np.log10(large_separation(10 ** (x[0] - h)))) / (2 * h)
    return np.array([slope, 0.0, 0.0, 1.0, 0.0])


def template_errors(F, x) -> tuple[float, float, float]:
    """σ(log ν_c), σ(log Δν), σ(log A) from a Fisher matrix whose first five parameters are the template's."""
    C = np.linalg.inv(F)[:5, :5]
    g = log_dnu_gradient(x)
    return float(np.sqrt(C[0, 0])), float(np.sqrt(g @ C @ g)), float(np.sqrt(C[4, 4]))


def lsp_rows(t, sig, nu_c, snr, periods, ratios, mode_quality, lsp_quality):
    from ..validation import misspecification as ms
    s_obs = np.full(t.size, sig)
    plain = ms.TemplateFit(t, s_obs, free=ms.PARAMETERS)
    full = ms.TemplateFit(t, s_obs, free=ms.PARAMETERS + ms.LSP, lsp=True)
    rows = []
    for nu, sn in itertools.product(nu_c, snr):
        a = sn * sig
        x = ms.x_of((nu, nu / mode_quality, 1.0, 1.0, a))
        hold = dict(zip(ms.PARAMETERS, x, strict=True))
        K_osc = ms.template_covariance(t, x) + ms.noise_covariance(s_obs)
        none = template_errors(plain.fisher(x, hold), x)
        for period, ratio in itertools.product(periods, ratios):
            lsp = (np.log10(ratio * a), np.log10(1 / period), np.log10(lsp_quality))
            K_true = K_osc + ms.sho_covariance(t, [(ratio * a, 1 / period, lsp_quality)])
            right = template_errors(full.fisher(np.r_[x, lsp], {**hold, **dict(zip(ms.LSP, lsp, strict=True))}), x)
            p, value = plain.pseudo_true(K_true, hold, bounds=BOUNDS5)
            g = log_dnu_gradient(x)
            rows.append({"nu_c": nu, "snr": sn, "period": period, "ratio": ratio, "rows": t.size,
                         "bias_nu": (p[0] - x[0]) / right[0], "bias_dnu": float(g @ (p - x)) / right[1],
                         "loss_nu": right[0] / none[0], "loss_dnu": right[1] / none[1], "kl": value})
    return rows


def jitter_rows(t, sig, nu_c, snr, jitter_ratios, rho, mode_quality):
    from ..validation import misspecification as ms
    s_obs = np.full(t.size, sig)
    fit = ms.TemplateFit(t, s_obs, free=ms.PARAMETERS)
    rows = []
    for nu, sn, jr in itertools.product(nu_c, snr, jitter_ratios):
        a, j = sn * sig, jr * sig
        x = ms.x_of((nu, nu / mode_quality, 1.0, 1.0, a))
        hold = {**dict(zip(ms.PARAMETERS, x, strict=True)), "jitter": j}
        K_true = ms.template_covariance(t, x) + ms.noise_covariance(s_obs, 1.0, j)
        right = template_errors(fit.fisher(x, hold), x)
        g = log_dnu_gradient(x)
        for r in rho:
            p, value = fit.pseudo_true(K_true, {**hold, "jitter": r * j}, bounds=BOUNDS5)
            rows.append({"nu_c": nu, "snr": sn, "jitter_ratio": jr, "rho": r, "rows": t.size,
                         "bias_nu": (p[0] - x[0]) / right[0], "bias_dnu": float(g @ (p - x)) / right[1],
                         "bias_amp": (p[4] - x[4]) / right[2], "kl": value})
    return rows


@task("misspecification-grid")
def misspecification_grid(ctx, experiment: str = "lsp", n_samplings: int = 24, seed: int = 52, g_mag: float = 11.0,
                          nu_c: str = "0.012,0.03,0.075,0.19", snr: str = "0.3,3", mode_quality: float = 20.0,
                          periods: str = "400,800,1500", ratios: str = "0.5,2,8", lsp_quality: float = 5.0,
                          jitter_ratios: str = "0.5,1,2", rho: str = "0.5,0.8,1.25,2"):
    """Experiment ``experiment`` on this index's sampling (module docstring)."""
    t = sampling(ctx.index, n_samplings, seed)
    sig = epoch_error(g_mag)
    if experiment == "lsp":
        rows = lsp_rows(t, sig, floats(nu_c), floats(snr), floats(periods), floats(ratios), mode_quality, lsp_quality)
    elif experiment == "jitter":
        rows = jitter_rows(t, sig, floats(nu_c), floats(snr), floats(jitter_ratios), floats(rho), mode_quality)
    else:
        raise ValueError("experiment must be 'lsp' or 'jitter'")
    for r in rows:
        r["sampling"] = ctx.index
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    table = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    tmp = ctx.output_dir / f"rows_{ctx.index:03d}.tmp.npz"
    np.savez(tmp, **table)
    tmp.replace(ctx.output_dir / f"rows_{ctx.index:03d}.npz")
    return {"configurations": len(rows), "epochs": int(t.size)}


@task("misspecification-summary")
def misspecification_summary(ctx, from_stage: str = "grid", from_count: int = 0):
    """The shards into ``results.npz`` (module docstring)."""
    if from_count < 1:
        raise ValueError("misspecification-summary needs --from-count")
    files = [ctx.stage_dir(from_stage) / f"rows_{i:03d}.npz" for i in range(from_count)]
    missing = [i for i, f in enumerate(files) if not f.exists()]
    if missing:
        raise RuntimeError(f"stage {from_stage}: shards {missing} are missing")
    parts = [dict(np.load(f)) for f in files]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ctx.output_dir / "results.npz", **out)
    return {"rows": int(out["nu_c"].size)}
