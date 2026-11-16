"""The trainer: one training loop for every head, on synthetic targets or on the simulated stream (M10.4b; lab notebook
A24). Its conventions follow ``score_models``' ``Trainer`` (dev branch) so that the two train alike.

**A step.** For step i = 1, 2, …, the key k_i = fold_in(key, i) draws the batch (``data(k)``, inside the compiled step,
for targets drawn on the device; or the next batch of an iterator, for the stream) and the loss's noise; the gradient
of ``loss_fn(model, batch, k)`` is clipped to a global norm ``clip`` and Adam (β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸) takes
the step. The key depends on i only, so a resumed training draws what the uninterrupted one would have.

**A non-finite step is skipped.** When the loss or the gradient's norm is not finite, the weights, Adam's moments and
the averages keep their values (the step counter still advances); ``Result.skipped`` counts these steps. Without the
guard, one such gradient passes through the clipping (its norm is NaN) and makes every weight and average NaN for good,
as one run of study 27 did at step ~1.4 × 10⁵ (lab notebook A24).

**The learning rate** rises linearly over ``warmup`` steps, then (``schedule``)

    constant      η(i) = η₀                                                       (the default, EDM's)
    cosine        η(i) = η₀ · (f + (1 − f) · ½ (1 + cos(π min(1, i / steps)))),   f = ``lr_final``
    inverse_sqrt  η(i) = η₀ / √max(1, i / t_ref),                                 t_ref = ``decay_steps`` (EDM2)

each multiplied by min(1, i / warmup).

**The moving average** of the weights, θ̄_i = β_i θ̄_{i−1} + (1 − β_i) θ_i, is what is evaluated and saved (``ema``):

    power      β_i = (1 − 1/i)^{γ+1}, with γ from the relative width σ_rel (Karras et al. 2024, Algorithm 2: the root of
               γ³ + 7γ² + (16 − σ_rel⁻²)γ + (12 − σ_rel⁻²) = 0). The average's width is σ_rel times the training's
               length at every step, so it never remembers the starting network for long (σ_rel = 0.05 averages over
               the last ~5%: 10⁴ steps at 2 × 10⁵, like a decay of 0.9999 there).
    classical  β_i = min(β, (1 + i) / (10 + i)): a fixed decay β reached through a warm-up. Without one, a decay of
               0.9999 keeps e⁻¹ = 37% of the starting network at 10⁴ steps.

**The defaults** are the project's training configuration (2026-11-16; the model book, Chapter B11), EDM's
(Karras et al. 2022) with a standard architecture: Adam with η₀ = 10⁻³, a warm-up of 10⁴ steps then a constant rate
(the moving average does what a decay would, and a run can stop at any point), gradients clipped to a global norm of 1
(a guard; the norm is logged), the power-law average with σ_rel = 0.05, post-hoc averages tracked at 0.05 and
0.10 with a snapshot every 5000 steps (2.5% of 2 × 10⁵), 2 × 10⁵ steps; the head brings EDM's
preconditioning and loss weighting, and the noise drawn uniform in λ (``score``).

**Checkpoints** (``amortized.checkpoints``' layout, when ``path`` is given) are taken at the listed steps, every
``checkpoint_every`` steps, every ``checkpoint_minutes`` of training, at the last step, and when the time budget
``max_seconds`` runs out (training then stops, to be resumed by running it again with the same ``path``). A checkpoint
holds the averaged weights; ``optimizer_{n}.eqx`` holds what resuming needs, the online weights and Adam's moments.
``on_checkpoint(step, model, seconds, loss)`` is called at each, with the averaged model.

**Post-hoc averages** (Karras et al. 2024): with ``path``, the trainer also tracks power-law averages of the relative
widths ``posthoc`` (default 0.05 and 0.10) and saves a snapshot of each every ``snapshot_every`` steps and at the last
step (``checkpoints.save_snapshot``); ``posthoc.synthesize`` builds from them, after training, the average of any
other width. Their state is part of what resuming reads.

Symbols
-------
======================  ==========  ===============================================================
code                    math        meaning
======================  ==========  ===============================================================
``lr``                  η₀          the peak learning rate
``warmup``              —           steps of the linear warm-up
``steps``               —           training steps
``lr_final``            f           cosine's end, as a fraction of the peak
``decay_steps``         t_ref       the inverse square root's reference step (0: ``warmup``)
``clip``                —           the gradients' largest global norm
``sigma_rel``           σ_rel       the power-law average's relative width
``ema_decay``           β           the classical average's decay
``max_seconds``         —           the training time after which a checkpoint is taken and training stops
``posthoc``             σ_rel,k     the power-law averages tracked for post-hoc averaging (``posthoc``)
``snapshot_every``      —           steps between their snapshots
======================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A24, "The benchmark of the head", section "Design";
``score_models`` (dev), ``trainer`` and ``ema``; Karras, Aittala, Lehtinen, Hellsten, Aila & Laine 2024 (EDM2).
"""
from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from . import checkpoints as ck

F32 = jnp.float32
SCHEDULES = ("cosine", "inverse_sqrt", "constant")
AVERAGES = ("power", "classical")


@dataclass(frozen=True)
class Training:
    """The trainer's settings (module docstring)."""

    steps: int = 200_000
    batch: int = 256
    lr: float = 1e-3
    warmup: int = 10_000
    schedule: str = "constant"
    lr_final: float = 0.01
    decay_steps: int = 0
    clip: float = 1.0
    ema: str = "power"
    sigma_rel: float = 0.05
    ema_decay: float = 0.9999
    posthoc: tuple = (0.05, 0.10)
    snapshot_every: int = 5000
    checkpoint_every: int = 0
    checkpoint_minutes: float = 0.0
    log_every: int = 100

    def __post_init__(self):
        if self.schedule not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}")
        if self.ema not in AVERAGES:
            raise ValueError(f"ema must be one of {AVERAGES}")
        if not all(0 < r < 0.28 for r in (self.sigma_rel, *self.posthoc)):
            raise ValueError("sigma_rel and posthoc must be in (0, 0.28) (Karras et al. 2024)")


def learning_rate(i, training: Training):
    """η(i) (module docstring); ``i`` counts from 1."""
    warm = jnp.minimum(1.0, i / max(training.warmup, 1))
    if training.schedule == "cosine":
        progress = jnp.minimum(1.0, i / training.steps)
        f = training.lr_final
        return training.lr * warm * (f + (1 - f) * 0.5 * (1 + jnp.cos(jnp.pi * progress)))
    if training.schedule == "inverse_sqrt":
        t_ref = training.decay_steps or max(training.warmup, 1)
        return training.lr * warm / jnp.sqrt(jnp.maximum(1.0, i / t_ref))
    return training.lr * warm


def power_gamma(sigma_rel: float) -> float:
    """γ of the power-law average of relative width σ_rel (Karras et al. 2024, Algorithm 2)."""
    t = sigma_rel ** -2
    return float(np.roots([1.0, 7.0, 16.0 - t, 12.0 - t]).real.max())


def ema_beta(i, training: Training):
    """β_i (module docstring); ``i`` counts from 1, and β_1 = 0 for the power law (the average starts at θ_1)."""
    if training.ema == "power":
        gamma = power_gamma(training.sigma_rel)
        return jnp.exp((gamma + 1) * jnp.log1p(-1.0 / jnp.maximum(i, 1.0)))
    return jnp.minimum(training.ema_decay, (1 + i) / (10 + i))


def adam_step(params, grads, state, i, lr):
    """One Adam step (β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸) with bias correction; ``state`` = (m, v)."""
    m, v = state
    m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, m, grads)
    v = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, v, grads)
    update = jax.tree.map(lambda m, v: (-lr * (m / (1 - 0.9**i)) / (jnp.sqrt(v / (1 - 0.999**i)) + 1e-8)).astype(m.dtype),
                          m, v)
    return eqx.apply_updates(params, update), (m, v)


def clip_by_global_norm(grads, clip: float):
    """The gradients clipped to a global norm ``clip``, and their norm before clipping. Each leaf keeps its dtype (a
    float64 leaf, such as the encoder's fixed frequencies, must not promote the others)."""
    norm = jnp.sqrt(sum(jnp.sum(jnp.square(g.astype(F32))) for g in jax.tree.leaves(grads)))
    scale = jnp.minimum(1.0, clip / (norm + 1e-12))
    return jax.tree.map(lambda g: g * scale.astype(g.dtype), grads), norm


@dataclass
class Result:
    """What ``fit`` returns: the averaged model, the step reached, the training seconds (compilation included,
    checkpoints and callbacks not), the losses as (step, loss, gradient norm before clipping) every ``log_every``
    steps (the norm against ``clip`` tells how often clipping acts), why it stopped ("steps" or "time"), and the
    steps skipped in this call because their loss or gradient was not finite."""

    model: eqx.Module
    step: int
    seconds: float
    losses: np.ndarray
    stopped: str
    checkpoints: list = field(default_factory=list)
    skipped: int = 0


def _training_state(params, n_posthoc: int = 0):
    zeros = lambda: jax.tree.map(jnp.zeros_like, params)                   # noqa: E731
    return {"params": params, "m": zeros(), "v": zeros(), "posthoc": tuple(params for _ in range(n_posthoc))}


def _resume(path, model, params, static, n_posthoc: int):
    """(step, training state, averaged params) from the last checkpoint of ``path``, or a fresh start."""
    fresh = (0, _training_state(params, n_posthoc), params)
    if path is None or ck.last_checkpoint(path) == 0:
        return fresh
    n, step, file = ck.find_checkpoint(path)
    averaged = eqx.filter(eqx.tree_deserialise_leaves(file, model), eqx.is_inexact_array)
    try:
        state = ck.load_optimizer_state(path, _training_state(params, n_posthoc), n)
    except FileNotFoundError as err:
        raise FileNotFoundError(f"{path}: checkpoint {n} has no training state to resume from") from err
    return step, state, averaged


def fit(model, loss_fn, data, training: Training, key, path=None, checkpoints=(), on_checkpoint=None,
        max_seconds: float | None = None, hyperparameters: dict | None = None, script_params: dict | None = None,
        keep: int | None = None) -> Result:
    """Train ``model`` on ``loss_fn(model, batch, key)`` (module docstring).

    ``data`` is either a function of a key returning a batch (drawn inside the compiled step) or an iterator of
    batches. With ``path``, checkpoints are saved there (``hyperparameters`` default to the head's; ``script_params``
    to ``training``'s fields) and a training already in ``path`` is resumed from its last checkpoint."""
    params, static = eqx.partition(model, eqx.is_inexact_array)
    start, state, averaged = _resume(path, model, params, static, len(training.posthoc))
    gammas = tuple(power_gamma(r) for r in training.posthoc)
    on_device = callable(data)
    script_params = script_params if script_params is not None else dataclasses.asdict(training)

    def update(state, averaged, skipped, i, batch, k):
        k_data, k_loss = jax.random.split(k)
        if on_device:
            batch = data(k_data)
        loss, grads = jax.value_and_grad(lambda p: loss_fn(eqx.combine(p, static), batch, k_loss))(state["params"])
        grads, norm = clip_by_global_norm(grads, training.clip)
        params, (m, v) = adam_step(state["params"], grads, (state["m"], state["v"]), i, learning_rate(i, training))
        beta = ema_beta(i, training)
        new_averaged = jax.tree.map(lambda a, p: (beta * a + (1 - beta) * p).astype(a.dtype), averaged, params)
        posthoc = []
        for gamma, a in zip(gammas, state["posthoc"], strict=True):
            b = jnp.exp((gamma + 1) * jnp.log1p(-1.0 / jnp.maximum(i, 1.0)))
            posthoc.append(jax.tree.map(lambda a, p, b=b: (b * a + (1 - b) * p).astype(a.dtype), a, params))
        new = {"params": params, "m": m, "v": v, "posthoc": tuple(posthoc)}
        ok = jnp.isfinite(loss) & jnp.isfinite(norm)
        keep = lambda a, b: jax.tree.map(lambda x, y: jnp.where(ok, x, y), a, b)          # noqa: E731
        return keep(new, state), keep(new_averaged, averaged), loss, norm, skipped + (~ok).astype(jnp.int32)

    update = jax.jit(update)
    listed = set(int(c) for c in checkpoints)
    seconds, losses, saved, stopped = 0.0, [], [], "steps"
    last_save = 0.0
    loss = float("nan")
    skipped = jnp.zeros((), jnp.int32)
    for i in range(start + 1, training.steps + 1):
        tick = time.time()
        batch = None if on_device else next(data)
        state, averaged, loss_i, norm_i, skipped = update(state, averaged, skipped, jnp.asarray(i, F32), batch,
                                                          jax.random.fold_in(key, i))
        out_of_time = max_seconds is not None and seconds + time.time() - tick > max_seconds
        event = (i in listed or (training.checkpoint_every and i % training.checkpoint_every == 0)
                 or (path is not None and (i == training.steps or out_of_time
                     or (training.checkpoint_minutes and seconds - last_save > 60 * training.checkpoint_minutes))))
        if event or i % training.log_every == 0:
            loss = float(loss_i)                                   # waits for the step
            if i % training.log_every == 0:
                losses.append((i, loss, float(norm_i)))
        seconds += time.time() - tick
        if event:
            last_save = seconds
            current = eqx.combine(averaged, static)
            if path is not None:
                ck.save_checkpoint(path, current, i, optimizer_state=state, loss=loss,
                                   seconds_per_step=seconds / (i - start), hyperparameters=hyperparameters,
                                   script_params=script_params, keep=keep)
            saved.append(i)
            if on_checkpoint is not None:
                on_checkpoint(i, current, seconds, loss)
        if path is not None and training.posthoc and (i % training.snapshot_every == 0 or i == training.steps):
            for r, a in zip(training.posthoc, state["posthoc"], strict=True):
                ck.save_snapshot(path, eqx.combine(a, static), i, r, hyperparameters)
        if out_of_time:
            stopped = "time"
            break
    step = i if training.steps > start else start
    return Result(eqx.combine(averaged, static), step, seconds, np.array(losses).reshape(-1, 3), stopped, saved,
                  int(skipped))
