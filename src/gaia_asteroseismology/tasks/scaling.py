"""The benchmark of the posterior head on synthetic posteriors: score network against energy (study 24; lab notebook A24).

* ``scaling-run``: index i of the stage trains configuration i of ``scaling_grid()`` (SDE, parameterization, width W,
  loss weights α, η, seed) on the synthetic family of ``amortized.benchmarks`` with log₁₀ w on [``log_width_min``, −0.5] and every SDE's
  smallest noise at ``sigma_zero``; at each checkpoint it evaluates the averaged head on the fixed conditions (the four
  kinds at the half decades of ``eval_widths``; ``benchmarks.evaluate_head``) and keeps the training seconds. It writes
  ``run_<i>.npz`` (arrays only: ``<step>/<metric>`` over the conditions, the losses, the seconds per checkpoint, the
  configuration) and, in ``run_<i>/``, the averaged head at every checkpoint in ``amortized.checkpoints``' layout
  (``hyperparameters.json``, ``script_params.json``, ``checkpoint_step…_n.eqx``, ``loss.txt``; ``load_model`` rebuilds it).
* ``scaling-summary --runs-stage runs --n-runs N``: gathers the N run files into ``scaling.npz`` (keys prefixed
  ``<i>/``) and ``grid.json``, the summary that is fetched.

The grid: SDE ∈ {cosine, VE} × head ∈ {score network, energy} × loss ∈ {first order, second-order Tweedie term and hinge
(α = η = 1)}, width 512, seed 0: 8 configurations (``--grid head``). ``--grid second_order`` (study 27): the
score network on cosine under (α, η) ∈ {(0, 0), (0, 1), (0.1, 0), (1, 0), (1, 1)}, seeds 0 and 1: 10 configurations.
``--grid straight`` (study 33): the score network on the straight path, first order, at its own range (λ down to
λ(T) = ln((1 − T)/T) = −6.9) and with its end matched to cosine's λ(T) (T = 1/(1 + e^{λ_cos(T)}), so that training,
drawn uniform in λ, covers the same range as cosine's and only the path differs), seeds 0 and 1: 4 configurations.
``--accurate-steps N`` adds the density, its efficiency and k̂ computed with RK4 at N steps (samples and density from
the same nearly converged flow) beside Heun at ``steps``. What it answers (A24, A25): which head gives the most accurate
normalized density, and the smallest error on the population term, after the same training, and at what cost per step. ``--quick`` replaces the sizes by toy ones (a laptop check of every
stage); ``--config-index j`` trains configuration j whatever the index (the smoke run, on the slowest one: index 3, cosine,
energy, second order).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``width``           W           the head's width (4 blocks)
``parameterization``  —         "score" (a score network) or "energy"
``alpha``           α           weight of the second-order Tweedie term
``eta``             η           weight of the hinge on Tweedie's bound
``log_width_min``   log₁₀ w     the narrowest member of the training family
``sigma_zero``      σ₀          every SDE's smallest noise level
``steps``           —           training steps; ``checkpoints`` the steps evaluated
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A24, "The scaling run"; the model and the code (notes/model),
Chapter B9, "The score head".
"""
from __future__ import annotations

import dataclasses
import json

import numpy as np

from .registry import task

SDE_NAMES = ("cosine", "ve")
HEADS = ("score", "energy")
LOSSES = ((0.0, 0.0), (1.0, 1.0))
WIDTH = 512
EVAL_WIDTHS = (-4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5)
PARAMETERS = ("amplitude", "frequency", "linewidth")


SECOND_ORDER = ((0.0, 0.0), (0.0, 1.0), (0.1, 0.0), (1.0, 0.0), (1.0, 1.0))
SEEDS = (0, 1)
STRAIGHT_RANGES = ("own", "cosine")


def scaling_grid(name: str = "head") -> list[dict]:
    """The configurations of a grid (module docstring), in index order: ``head``, study 24's 8 (SDE × head × loss);
    ``second_order``, study 27's 10 (the chosen head, the score network on cosine, under five (α, η) × two seeds)."""
    if name == "head":
        return [{"sde": sde, "parameterization": head, "width": WIDTH, "alpha": a, "eta": e, "seed": 0}
                for sde in SDE_NAMES for head in HEADS for a, e in LOSSES]
    if name == "second_order":
        return [{"sde": "cosine", "parameterization": "score", "width": WIDTH, "alpha": a, "eta": e, "seed": seed}
                for a, e in SECOND_ORDER for seed in SEEDS]
    if name == "straight":
        return [{"sde": "straight", "parameterization": "score", "width": WIDTH, "alpha": 0.0, "eta": 0.0, "seed": seed,
                 "range": r} for r in STRAIGHT_RANGES for seed in SEEDS]
    raise ValueError(f"grid {name!r}: head, second_order or straight")


def straight_matched(sigma_zero: float):
    """The straight path whose end has cosine's λ(T) (``--grid straight``, range "cosine")."""
    import jax.numpy as jnp

    from ..amortized.benchmarks import matched
    cos = matched("cosine", sigma_zero)
    lam = float(jnp.log(cos.mu(jnp.float64(cos.T)) / cos.sigma(jnp.float64(cos.T))))
    return dataclasses.replace(matched("straight", sigma_zero), T=float(1.0 / (1.0 + np.exp(lam))))


@task("scaling-run")
def scaling_run(ctx, steps: int = 200_000, checkpoints: str = "10000,30000,100000,200000", batch: int = 256,
                sigma_rel: float = 0.05, log_width_min: float = -4.0, sigma_zero: float = 1e-5, n_samples: int = 1000,
                n_exact: int = 20_000, config_index: int = -1, quick: bool = False, grid: str = "head",
                accurate_steps: int = 0):
    """Train configuration ``index`` of the grid (or ``config_index``, for a smoke run) and evaluate it at each
    checkpoint."""
    import jax

    from ..amortized.benchmarks import (
        evaluate_head,
        exact_samples,
        matched,
        test_conditions,
        train_head,
    )
    from ..amortized.score import HeadConfig
    from ..amortized.trainer import Training

    index = ctx.index if config_index < 0 else config_index
    cfg = scaling_grid(grid)[index]
    width, widths, eval_sizes = cfg["width"], EVAL_WIDTHS, {}
    stops = tuple(int(c) for c in checkpoints.split(","))
    if quick:
        width, steps, batch, stops, n_samples, n_exact = 16, 200, 16, (100, 200), 60, 300
        widths = (-3.0, -1.0)
        eval_sizes = {"n_density": 20, "steps": 8, "reference_steps": 16, "n_projections": 8, "n_tweedie": 8,
                      "n_levels": 3, "noise_sizes": {"n_levels": 3, "n_points": 8, "n_paths": 16}}
        accurate_steps = min(accurate_steps, 8)
    if accurate_steps:
        eval_sizes["accurate"] = ("rk4", accurate_steps)
    log_width = (log_width_min, -0.5)
    sde = straight_matched(sigma_zero) if cfg.get("range") == "cosine" else matched(cfg["sde"], sigma_zero)
    config = HeadConfig(parameters=PARAMETERS, sde=sde, width=width, blocks=4,
                        time_sampling="log_snr", second_order_weight=cfg["alpha"], tweedie_weight=cfg["eta"],
                        parameterization=cfg["parameterization"])
    conditions = test_conditions(widths)
    exact = exact_samples(conditions, n=n_exact)
    results = {}
    training = Training(steps=steps, batch=batch, sigma_rel=sigma_rel, posthoc=())   # no post-hoc snapshots: 11 GB
    out = ctx.output_dir
    run_dir = out / f"run_{ctx.index:02d}"
    script_params = {**dataclasses.asdict(training), "log_width": list(log_width), "seed": cfg["seed"],
                     "key": 2026 + 1000 * cfg["seed"] + index, "checkpoints": list(stops)}

    def on_checkpoint(step, head, seconds, loss):
        metrics = evaluate_head(head, conditions, exact, jax.random.PRNGKey(24), log_width, n_samples=n_samples,
                                **eval_sizes)
        for name, values in metrics.items():
            results[f"{step}/{name}"] = np.asarray(values)
        results[f"{step}/seconds"] = np.asarray(seconds)

    head, seconds, losses = train_head(config, jax.random.PRNGKey(script_params["key"]), training, log_width, stops,
                                       on_checkpoint, path=run_dir, script_params=script_params)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"run_{ctx.index:02d}.npz", losses=losses, checkpoints=np.asarray(stops),
             eval_widths=np.asarray(widths),
             config=np.asarray(json.dumps({**cfg, "steps": steps, "width": width, "grid": grid,
                                           "accurate_steps": accurate_steps})),
             **results)
    last = stops[-1]
    return {"config": cfg, "seconds_per_step": seconds / steps,
            "efficiency_narrowest": float(np.median(results[f"{last}/efficiency"][::len(widths)]))}


@task("scaling-summary")
def scaling_summary(ctx, runs_stage: str = "runs", n_runs: int = 8):
    """Gather the run files into one summary (module docstring)."""
    source = ctx.stage_dir(runs_stage)
    merged, grid, missing = {}, [], []
    for i in range(n_runs):
        path = source / f"run_{i:02d}.npz"
        if not path.exists():
            missing.append(i)
            continue
        with np.load(path) as f:
            for key in f.files:
                merged[f"{i}/{key}"] = f[key]
            grid.append({"index": i, **json.loads(str(f["config"]))})
    out = ctx.output_dir
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "scaling.npz", **merged)
    (out / "grid.json").write_text(json.dumps({"runs": grid, "missing": missing}, indent=1))
    return {"runs": len(grid), "missing": missing}
