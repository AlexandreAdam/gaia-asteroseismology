"""The training prior's shape at its edges, as tasks: a box against super-Gaussian shoulders (study 29; lab notebook A27).

* ``prior-shape-run --steps N --checkpoints a,b,…``: index i trains configuration i of ``prior_shape_grid`` (the prior
  of the bounded coordinate, "box", "soft8" or "soft4", × seeds 0 and 1; the chosen head: score network, cosine SDE,
  σ(ε) = 10⁻⁵, width 512, first order, the default training configuration) on the family of
  ``amortized.prior_shapes`` and evaluates it at each checkpoint (``prior_shapes.evaluate``: density error, efficiency,
  k̂ and the share past the box's walls, by Heun at 32 steps and RK4 at 128). Writes ``run_<i>.npz`` (``<step>/<metric>``
  over the conditions, the losses, the configuration); no weights are kept. ``--quick``: a toy run for tests.
* The summary is ``scaling-summary`` (``tasks.scaling``), which gathers ``run_<i>.npz`` into ``scaling.npz`` and
  ``grid.json``.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``shape``           π           the bounded coordinate's training prior
``seed``            —           the training's seed
``steps``           —           training steps
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A27, "Study 29".
"""
from __future__ import annotations

import dataclasses
import json

import numpy as np

from .registry import task

SEEDS = (0, 1)


def prior_shape_grid() -> list[dict]:
    """Every prior shape × seed, in that order."""
    from ..amortized.prior_shapes import SHAPES
    return [{"shape": shape, "seed": seed} for shape in SHAPES for seed in SEEDS]


@task("prior-shape-run")
def prior_shape_run(ctx, steps: int = 200_000, checkpoints: str = "30000,100000,200000", batch: int = 256,
                    sigma_zero: float = 1e-5, width: int = 512, quick: bool = False):
    """Train configuration i of the grid on its prior shape and evaluate it at each checkpoint (module docstring)."""
    import jax

    from ..amortized.benchmarks import matched
    from ..amortized.parameters import ONE_MODE_SIGNAL
    from ..amortized.prior_shapes import evaluate, train
    from ..amortized.score import HeadConfig
    from ..amortized.trainer import Training

    cfg = prior_shape_grid()[ctx.index]
    stops = tuple(int(c) for c in checkpoints.split(","))
    sizes = {}
    if quick:
        width, steps, batch, stops = 16, 60, 16, (30, 60)
        sizes = {"n_samples": 40, "n_density": 20, "solvers": (("heun", 4), ("rk4", 4))}
    config = HeadConfig(parameters=ONE_MODE_SIGNAL, sde=matched("cosine", sigma_zero), width=width, blocks=4)
    training = Training(steps=steps, batch=batch, posthoc=(), warmup=min(10_000, max(steps // 10, 1)))
    results = {}

    def on_checkpoint(step, head, seconds, loss):
        for name, values in evaluate(head, cfg["shape"], jax.random.PRNGKey(29), **sizes).items():
            results[f"{step}/{name}"] = np.asarray(values)
        results[f"{step}/seconds"] = np.asarray(seconds)

    key = jax.random.PRNGKey(2029 + 1000 * cfg["seed"] + ctx.index)
    result = train(config, cfg["shape"], key, training, checkpoints=stops, on_checkpoint=on_checkpoint,
                   script_params={**dataclasses.asdict(training), **cfg})
    out = ctx.output_dir
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"run_{ctx.index:02d}.npz", losses=result.losses[:, 1], checkpoints=np.asarray(stops),
             config=np.asarray(json.dumps({**cfg, "steps": steps, "width": width})), **results)
    last = stops[-1]
    return {"config": cfg, "seconds_per_step": result.seconds / steps,
            "efficiency_rk4": float(np.median(results[f"{last}/efficiency_{'rk44' if quick else 'rk4128'}"]))}
