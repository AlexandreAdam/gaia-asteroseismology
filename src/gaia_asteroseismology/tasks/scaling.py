"""The scaling run of the score head on synthetic posteriors (study 24; lab notebook A24).

* ``scaling-run``: index i of the stage trains configuration i of ``scaling_grid()`` (SDE, width W, loss weights α, η,
  seed) on the synthetic family of ``amortized.benchmarks`` with log₁₀ w on [``log_width_min``, −0.5] and every SDE's
  smallest noise at ``sigma_zero``; at each checkpoint it evaluates the averaged head on the fixed conditions (the four
  kinds at the half decades of ``eval_widths``; ``benchmarks.evaluate_head``) and keeps the training seconds. It writes
  ``run_<i>.npz`` (arrays only: ``<step>/<metric>`` over the conditions, the losses, the seconds per checkpoint, the
  configuration) and the head's final weights ``run_<i>.eqx`` in the stage's directory.
* ``scaling-summary --runs-stage runs --n-runs N``: gathers the N run files into ``scaling.npz`` (keys prefixed
  ``<i>/``) and ``grid.json``, the summary that is fetched.

The grid: SDE ∈ {cosine, VE} × W ∈ {128, 256, 512} × (α, η) ∈ {(0, 0), (0.3, 1), (1, 1)}, seed 0; and seeds 1, 2 for
cosine at W = 512 with each loss: 24 configurations. ``--quick`` replaces the sizes by toy ones (a laptop check of every
stage); ``--config-index j`` trains configuration j whatever the index (the smoke run, on the slowest one).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``width``           W           the head's width (4 blocks)
``alpha``           α           weight of the second-order Tweedie term
``eta``             η           weight of the hinge on Tweedie's bound
``log_width_min``   log₁₀ w     the narrowest member of the training family
``sigma_zero``      σ₀          every SDE's smallest noise level
``steps``           —           training steps; ``checkpoints`` the steps evaluated
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A24, "The scaling run"; the model and the code (notes/model),
Chapter B11, "The score head".
"""
from __future__ import annotations

import json

import numpy as np

from .registry import task

SDE_NAMES = ("cosine", "ve")
WIDTHS = (128, 256, 512)
LOSSES = ((0.0, 0.0), (0.3, 1.0), (1.0, 1.0))
EXTRA_SEEDS = (1, 2)
EVAL_WIDTHS = (-4.5, -4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5)
PARAMETERS = ("amplitude", "frequency", "linewidth")


def scaling_grid() -> list[dict]:
    """The 24 configurations of the scaling run (module docstring), in index order."""
    rows = [{"sde": sde, "width": w, "alpha": a, "eta": e, "seed": 0}
            for sde in SDE_NAMES for w in WIDTHS for a, e in LOSSES]
    rows += [{"sde": "cosine", "width": 512, "alpha": a, "eta": e, "seed": s} for a, e in LOSSES for s in EXTRA_SEEDS]
    return rows


@task("scaling-run")
def scaling_run(ctx, steps: int = 400_000, checkpoints: str = "10000,30000,100000,400000", batch: int = 256,
                ema: float = 0.9999, log_width_min: float = -4.5, sigma_zero: float = 10**-5.5, n_samples: int = 1000,
                n_exact: int = 20_000, config_index: int = -1, quick: bool = False):
    """Train configuration ``index`` of the grid (or ``config_index``, for a smoke run) and evaluate it at each
    checkpoint."""
    import equinox as eqx
    import jax

    from ..amortized.benchmarks import (
        Training,
        evaluate_head,
        exact_samples,
        matched,
        test_conditions,
        train_head,
    )
    from ..amortized.score import HeadConfig

    index = ctx.index if config_index < 0 else config_index
    cfg = scaling_grid()[index]
    width, widths, eval_sizes = cfg["width"], EVAL_WIDTHS, {}
    stops = tuple(int(c) for c in checkpoints.split(","))
    if quick:
        width, steps, batch, stops, n_samples, n_exact = 16, 200, 16, (100, 200), 60, 300
        widths = (-4.0, -1.0)
        eval_sizes = {"n_density": 20, "steps": 8, "reference_steps": 16, "n_projections": 8, "n_tweedie": 8,
                      "n_levels": 3}
    log_width = (log_width_min, -0.5)
    config = HeadConfig(parameters=PARAMETERS, sde=matched(cfg["sde"], sigma_zero), width=width, blocks=4,
                        time_sampling="log_snr", second_order_weight=cfg["alpha"], tweedie_weight=cfg["eta"])
    conditions = test_conditions(widths)
    exact = exact_samples(conditions, n=n_exact)
    results = {}

    def on_checkpoint(step, head, seconds):
        metrics = evaluate_head(head, conditions, exact, jax.random.PRNGKey(24), log_width, n_samples=n_samples,
                                **eval_sizes)
        for name, values in metrics.items():
            results[f"{step}/{name}"] = np.asarray(values)
        results[f"{step}/seconds"] = np.asarray(seconds)

    head, seconds, losses = train_head(config, jax.random.PRNGKey(2026 + 1000 * cfg["seed"] + index),
                                       Training(steps=steps, batch=batch, ema=ema), log_width, stops, on_checkpoint)
    out = ctx.output_dir
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"run_{ctx.index:02d}.npz", losses=losses, checkpoints=np.asarray(stops),
             eval_widths=np.asarray(widths), config=np.asarray(json.dumps({**cfg, "steps": steps, "width": width})),
             **results)
    eqx.tree_serialise_leaves(out / f"run_{ctx.index:02d}.eqx", head)
    last = stops[-1]
    return {"config": cfg, "seconds_per_step": seconds / steps,
            "efficiency_narrowest": float(np.median(results[f"{last}/efficiency"][::len(widths)]))}


@task("scaling-summary")
def scaling_summary(ctx, runs_stage: str = "runs", n_runs: int = 24):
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
