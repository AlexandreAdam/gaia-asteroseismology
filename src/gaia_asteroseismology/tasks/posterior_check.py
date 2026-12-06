"""A trained posterior against the exact likelihood on fresh validation stars, as tasks (study 32; lab notebook A29).

* ``posterior-check --model-stage S``: index i reads the posterior model ``S/model_<i>.eqx`` (``train-posterior``'s
  export) and draws ``n_stars`` one-mode stars from the validation split of the stream (the library of
  ``--source-run``, the ``calibrated`` preset, a fixed seed, so every model sees the same stars). In chunks of stars, the
  head's N draws and density (RK4 at 128 steps) and the exact likelihood (``amortized.exact.check``; the outlier
  mixture by EM with the outlier width max(10 σ, o_min)) give each star's importance efficiency ε and Pareto k̂; the
  rank of the true value among the draws, for each of (A, ν_c, Γ), says whether the posterior is calibrated:

      u_p = (1/N) Σ_n 1[θ_p^{(n)} < θ_p^{true}],   uniform on [0, 1] for a calibrated posterior.

  Per star are also recorded its number of outlier rows (the truth), rows, and signal-to-noise A/σ̃. Writes
  ``check_<i>.npz``.
* ``check-summary --stages a,b,… --counts …``: every ``check_<i>.npz`` of those stages into ``checks.npz``, and the
  training stages' histories (``train-summary``'s format) into ``summary.json``: what is fetched.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``n_stars``         —           validation stars a model is checked on
``n_draws``         N           the head's draws per star
``u``               u_p         the truth's rank among the draws, per parameter
``floor``           o_min       the smallest outlier width of the exact likelihood [relative flux]
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A29, "Study 32"; the model and the code (notes/model),
Chapter B10, "Two routes to exact samples".
"""
from __future__ import annotations

import json

import numpy as np

from ..star_inference.instrument_model import OUTLIER_FLOOR
from .registry import task

LIBRARY = "library.h5"
CHECKED = ("amplitude", "frequency", "linewidth")


def validation_stars(n_stars: int, seed: int, library=None, preset: str = "calibrated",
                     floor: float = OUTLIER_FLOOR, *, prior: str):
    """n one-mode validation stars: their tokens, their ``StarData`` (the exact likelihood's), and per star the number
    of outlier rows, rows and A/σ̃."""
    from ..amortized.stream import challenge_config, draw_stars, stream_rng
    from ..simulation.epoch_library import read_epoch_library
    from ..simulation.template_prior import TemplatePrior
    from ..star_inference.evidence_pipeline import star_data
    from ..star_inference.instrument_model import likelihood_instrument
    lib = read_epoch_library(library) if library is not None else None
    from ..stars.seismic_prior import seismic_prior
    prior = TemplatePrior.from_seismic(seismic_prior(prior), shape_range=(0.0, 0.0))   # the version's one-mode slice
    tokens, lcf, challenge = draw_stars(n_stars, stream_rng(seed, "validation", 0), library=lib, split="validation",
                                        prior=prior, preset=preset)
    rate = challenge_config(1, preset=preset).outlier_rate
    inst = likelihood_instrument(rate, floor)
    data = [star_data(lc, src, instrument=inst) for lc, src in zip(lcf.lightcurves, lcf.sources, strict=True)]
    n_out = dict(zip(challenge.truth["source_id"], challenge.truth["n_outliers"], strict=True))
    info = {"outliers": np.array([int(n_out[t.source_id]) for t in tokens]),
            "rows": np.array([t.values.shape[0] for t in tokens]),
            "snr": np.array([t.theta[0] / np.median(t.values[:, 1]) for t in tokens])}
    return tokens, data, info


@task("posterior-check")
def posterior_check(ctx, model_stage: str = "model", source_run: str = "", library_stage: str = "library",
                    n_stars: int = 256, n_draws: int = 128, chunk: int = 32, steps: int = 128, seed: int = 32,
                    preset: str = "calibrated", floor: float = OUTLIER_FLOOR, prior: str = ""):
    """Check model i of ``model_stage`` against the exact likelihood (module docstring); ``prior``: the seismic prior's
    version the model was trained under, required."""
    import jax

    from ..amortized.checkpoints import load_portable
    from ..amortized.exact import check
    from ..amortized.stream import PARAMS

    root = ctx.output_root.parent / source_run if source_run else ctx.output_root
    library = root / library_stage / LIBRARY
    model, _ = load_portable(ctx.stage_dir(model_stage) / f"model_{ctx.index:02d}.eqx")
    tokens, data, info = validation_stars(n_stars, seed, library if library.exists() else None, preset, floor,
                                          prior=prior)
    eff, khat, ranks = [], [], []
    for start in range(0, len(tokens), chunk):
        t, d = tokens[start:start + chunk], data[start:start + chunk]
        out = check(model, t, d, jax.random.PRNGKey(seed + start), n_draws=n_draws, steps=steps)
        eff.append(out["efficiency"])
        khat.append(out["k_hat"])
        truth = np.stack([s.theta for s in t])
        ranks.append(np.stack([np.mean(out["theta"][:, :, PARAMS.index(p)] < truth[:, None, PARAMS.index(p)], axis=1)
                               for p in CHECKED], axis=1))
    out = ctx.output_dir
    out.mkdir(parents=True, exist_ok=True)
    result = {"efficiency": np.concatenate(eff), "k_hat": np.concatenate(khat), "ranks": np.concatenate(ranks), **info}
    np.savez(out / f"check_{ctx.index:02d}.npz", **result)
    with_out = result["outliers"] > 0
    return {"stars": len(tokens), "with_outliers": int(with_out.sum()),
            "efficiency_median": float(np.median(result["efficiency"])),
            "efficiency_median_outliers": float(np.median(result["efficiency"][with_out])) if with_out.any() else None}


@task("check-summary")
def check_summary(ctx, stages: str = "", counts: str = "", train_stages: str = ""):
    """``check_<i>.npz`` of the check stages into ``checks.npz``, the training histories into ``summary.json``."""
    from .posterior_training import train_summary
    names = [n for n in stages.split(",") if n]
    numbers = [int(c) for c in counts.split(",")] if counts else [1] * len(names)
    arrays = {}
    for name, count in zip(names, numbers, strict=True):
        for i in range(count):
            f = ctx.stage_dir(name) / f"check_{i:02d}.npz"
            if f.exists():
                with np.load(f) as z:
                    arrays.update({f"{name}/{i}/{k}": z[k] for k in z.files})
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ctx.output_dir / "checks.npz", **arrays)
    if train_stages:
        train_summary(ctx, stages=train_stages, counts=counts)
    (ctx.output_dir / "grid.json").write_text(json.dumps({"stages": names, "counts": numbers}))
    return {"checks": len({k.rsplit("/", 1)[0] for k in arrays})}
