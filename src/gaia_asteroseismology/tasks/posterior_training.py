"""Training the amortized posterior on the stream (M10.4f; lab notebook A26; the model book, Chapters B7–B9).

* ``train-posterior``: index i of the stage trains one posterior model (``amortized.posterior``: encoder, head and
  parameter space) on the training stream (``amortized.loader.TrainingLoader``: worker processes draw stars from the
  epoch library's train split and cut them into batches of similar length, padded to ``stream.PAD_LADDER``) by
  ``amortized.trainer.fit`` in the default training configuration (the model book, Table B9). The library and the
  validation set come from a stored run (``--source-run``, e.g. ``m10-heldout-v0``; ``<output root>/../<run>``) or
  from stages of this run. Checkpoints go to ``model_<i>/`` (``amortized.checkpoints``' layout); training already there
  is resumed, so with ``--max-minutes`` below the Slurm limit a long training continues over resubmissions: when the
  budget runs out the task saves a checkpoint and fails (``TrainingIncomplete``), so the runner does not mark it done
  and ``resubmit`` runs it again. At each
  checkpoint the loss on a fixed slice of the validation set (``validation_batches`` batches, a fixed key) is
  recorded with the training loss in ``model_<i>/validation.json``, and the same loss at ``N_NOISE_LEVELS`` fixed noise
  levels, evenly spaced in λ = log(μ/σ) over the SDE's range (``validation_by_noise``): the averaged loss is dominated
  by high noise and can sit flat while the low noise levels, which the detected stars' narrow posteriors need, are
  still being learned (lab notebook A32). With ``--probe-run R``, the model is also measured at each checkpoint on
  the probe stars that have exact chains in run R (``head_probe``: efficiency, density error, width ratio, PQMass),
  the progress that the loss cannot show (``probe``). The time the step waits for the loader is
  measured: its share of the training time says whether the workers keep up (the smoke run sizes the CPUs from it).
  ``export-head --model-dir D --step N``: the checkpoint at step N of the training in D as a portable head file, while
  the training goes on, and with ``--sigma-rels`` the post-hoc averages of those widths at step N.
  The one-mode slice (s = 0; A, ν_c, Γ inferred) by default, the whole template with ``--template``, and its long
  secondary period too with ``--lsp`` (T1.13), on the G band alone with ``--g-only``; post-hoc
  averages tracked unless ``--no-posthoc``. When the run reaches its steps, the averaged model is exported as ``model_<i>.eqx`` (``checkpoints.export_model``).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``steps``           —           training steps (default 5 × 10⁵; lab notebook A32)
``batch``           B           stars per batch (the head draws K = 4 noise levels per star)
``n_workers``       W           loader worker processes (one CPU each; 12 by default, the smoke run's sizing, A26)
``sigma_zero``      σ₀          the SDE's smallest noise level (``benchmarks.matched``)
``max_minutes``     —           training time after which a checkpoint is taken and the task ends
``wait_share``      —           share of the training time spent waiting for a batch
``preset``          —           the stream's systematics (``stream.PRESETS``; ``calibrated``: the instrument applied
                                to the input, lab notebook A27)
``encoder_inputs``  —           how the rows enter the encoder: "raw" or "mixture" (lab notebook A29)
``skip``            K           size of the context's skip into the head (0: none; lab notebook A29)
``context``         —           what of the star the encoder reads: "star" (G, BP−RP, L, T_eff, sky, n) or "rows"
                                (n only; T1.22)
``domain``          S           train on the stars of a domain only ("t1": ``stars.selection.T1``; "": all)
``probe_run``       —           a run whose ``probe_stage`` holds the probe stars' chains (``head_probe``)
``init_from``       —           a model directory (``<run>/<stage>/model_<i>``, under the runs' root) whose weights
                                start this training, at ``init_checkpoint`` (0: its last), with a fresh optimizer
                                (the v2 stream's fine-tune from v1, PLAN T1.19 (b)); the architecture must match
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A26, "The stream into the trainer"; the model and the code
(notes/model), Chapter B9, "The training configuration".
"""
from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

from .registry import task

LIBRARY = "library.h5"
N_NOISE_LEVELS = 6


class TrainingIncomplete(RuntimeError):
    """The time budget ran out: the checkpoint is saved; the task fails so that it is resubmitted, not marked done."""


class TimedIterator:
    """An iterator that counts the seconds spent waiting for each item and the stars it delivered."""

    def __init__(self, it):
        self.it, self.seconds, self.stars = iter(it), 0.0, 0

    def __iter__(self):
        return self

    def __next__(self):
        t = time.time()
        item = next(self.it)
        self.seconds += time.time() - t
        self.stars += int(item["n_rows"].size)
        return item


def _validation_batches(shard_dirs, batch_size, n_batches):
    from ..amortized.loader import heldout_batches
    out = []
    for b in heldout_batches(shard_dirs, batch_size):
        out.append(b)
        if len(out) >= n_batches:
            break
    return out


def script_parameters(training, *, lsp: bool = False, g_only: bool = False, **options) -> dict:
    """The training's recorded settings (``script_params.json``, which a resumed training must match). ``lsp`` and
    ``g_only`` are recorded only when set: they were added after template-head-v0's training began, and a model trained
    before them is one with both off, so its resumption must not see a difference (2026-11-26: its train-more failed)."""
    out = {**dataclasses.asdict(training), **options}
    if lsp:
        out["lsp"] = True
    if g_only:
        out["g_only"] = True
    return out


def initial_weights(model, source, checkpoint: int | None = None):
    """``model`` with the weights of the training in ``source`` (a model directory) at ``checkpoint`` (None: its last);
    raises unless the two architectures and parameter spaces are the same."""
    from ..amortized import checkpoints as ck
    mine = json.loads(json.dumps(ck.model_hyperparameters(model)))         # as stored: tuples become lists
    theirs = ck.load_hyperparameters(source)
    if mine != theirs:
        differ = sorted(k for k in set(mine) | set(theirs) if mine.get(k) != theirs.get(k))
        raise ValueError(f"--init-from {source}: its architecture differs from this training's in {differ}")
    loaded, _, _ = ck.load_model(source, checkpoint)
    return loaded


def template_prior(template: bool, lsp: bool, prior: str):
    """The training prior of a run: the one-mode slice, or the template (with its LSP), of the ``stars.seismic_prior``
    version ``prior`` (required: every run names its prior, 2026-12-05; runs before named none and drew ``t1-v1``)."""
    from ..simulation.template_prior import TemplatePrior
    from ..stars.seismic_prior import seismic_prior
    sp = seismic_prior(prior)
    return TemplatePrior.from_seismic(sp, lsp) if template else TemplatePrior.from_seismic(sp, shape_range=(0.0, 0.0))


def stream_overrides(ctx, g_only: bool, preset: str, noise_table: str) -> dict | None:
    """The simulator's overrides of a training stream: the G band alone with ``g_only``; with ``noise_table``, the one
    noise model's table, which needs the v5 stream's preset and the G band alone."""
    from ..amortized.stream import G_ONLY
    if not noise_table:
        return G_ONLY if g_only else None
    if preset != "calibrated_v5" or not g_only:
        raise ValueError("--noise-table plants the one noise model (G's): it needs --preset calibrated_v5 and --g-only")
    from ..star_inference.noise_table import NoiseTable
    root = Path(ctx.output_root).parent
    return {**G_ONLY, "noise_table": NoiseTable.from_runs(
        [Path(d) if Path(d).is_absolute() else root / d for d in noise_table.split(",") if d.strip()])}


@task("train-posterior")
def train_posterior(ctx, source_run: str = "", library_stage: str = "library",
                    validation_stage: str = "validation-one-mode", template: bool = False, steps: int = 500_000,
                    batch: int = 256, n_workers: int = 12, seed: int = 0, sde: str = "straight-matched",
                    parameterization: str = "score", second_order_weight: float = 0.0, sigma_zero: float = 1e-5,
                    head_width: int = 512, head_blocks: int = 4, encoder_width: int = 128, encoder_depth: int = 4,
                    encoder_heads: int = 4, summary: int = 128, checkpoint_every: int = 10_000,
                    max_minutes: float = 0.0, validation_batches: int = 8, no_posthoc: bool = False,
                    warmup: int = 10_000, preset: str = "calibrated", encoder_inputs: str = "raw", skip: int = 0,
                    domain: str = "", probe_run: str = "", probe_stage: str = "chains", snapshot_every: int = 0,
                    model_stage: str = "", partial_ok: bool = False, lsp: bool = False, g_only: bool = False,
                    init_from: str = "", init_checkpoint: int = 0, parameters: str = "", population: bool = False,
                    periodogram: int = 0, time_sampling: str = "", context: str = "star",
                    no_band_flags: bool = False, prior: str = "", periodogram_max: float = 0.0,
                    periodogram_n: int = 0, population_null: float = 0.0, noise_table: str = ""):
    """Train posterior model i on the stream (module docstring). ``noise_table`` (the per-star fit's runs, comma
    separated; with ``--preset calibrated_v5`` and ``--g-only``): the one noise model planted in every training star
    (``ChallengeConfig.noise_table``); the validation stage must be drawn the same way. ``snapshot_every``: steps between the post-hoc
    averages' snapshots (0: a fortieth of the training). A long training as consecutive stages of one run:
    ``model_stage`` trains (and resumes) the model in that stage's directory rather than this one's, and exports there;
    ``partial_ok`` ends a stage whose time budget ran out successfully, its checkpoint saved, so that the next stage
    (``model_stage`` set to this one) starts after it and continues. ``lsp`` (with ``template``): every training star
    carries a long secondary period drawn from its prior, and the head infers its three parameters too (T1.13's one
    model; ``TemplatePrior(lsp=True)``, ``parameters.TEMPLATE_LSP``). ``g_only`` (with ``lsp``): the stars have G rows only
    and the head infers no band ratios (``TEMPLATE_G_LSP``), as the G-only likelihood it proposes for. ``parameters``
    "xd" (with the template): the head infers only ν_c and the spacing's factor c, the star's (x, log Δν), the other
    parameters left to the likelihood. ``population``: the network is conditioned on a population density in
    (x, log Δν), drawn around each training star's truth (``posterior.draw_population``): it learns the star's posterior
    under that population. ``periodogram`` k > 0: the k highest peaks of each star's Lomb–Scargle periodogram enter the
    encoder's context and go straight to the head as Fourier features (``encoder``'s module docstring).
    ``time_sampling`` "focused": the training's noise levels drawn mostly where the posteriors have structure, the
    rest uniform (``score``'s module docstring); "" keeps the head's default (uniform in λ). ``context`` "rows": the
    star token reads the number of rows alone, nothing of the star (T1.22; ``encoder``'s module docstring);
    ``no_band_flags``: the rows' band flags out of the tokens (constant in a G-only network). ``prior``: the training
    prior's version (``stars.seismic_prior``, T1's one definition, shared with the per-star stage's interim prior;
    T1.22's networks ``t1-dr4``: ν_c's core to 2 d⁻¹ and the LSP's edge tied to ν_c); the validation set must be drawn
    with the same (``training-set --prior``), and NPE-IS run with it (``star-stage --prior``). ``periodogram_max``,
    ``periodogram_n`` > 0: the periodogram's grid (the encoder's ``periodogram_max``, ``periodogram_n``).
    ``population_null`` (with ``population``): the share of training stars given the null population, so that the one
    network is also the unguided one (``posterior``'s module docstring; study 119 v1); the validation then records each
    mode's loss apart (``validation_loss_null``, ``validation_loss_real``)."""
    import jax

    from ..amortized import checkpoints as ck
    from ..amortized.benchmarks import matched
    from ..amortized.encoder import EncoderConfig
    from ..amortized.loader import TrainingLoader
    from ..amortized.parameters import ONE_MODE, TEMPLATE, TEMPLATE_G_LSP, TEMPLATE_LSP
    from ..amortized.posterior import build_posterior
    from ..amortized.score import HeadConfig
    from ..amortized.trainer import Training, fit

    root = ctx.output_root.parent / source_run if source_run else ctx.output_root
    library = root / library_stage / LIBRARY
    shards = sorted((root / validation_stage).glob("shard_*")) if validation_stage else []
    if lsp and not template:
        raise ValueError("--lsp needs --template: the LSP is trained with the whole template")
    prior_name = prior
    prior = template_prior(template, lsp, prior_name)
    if g_only and not lsp:
        raise ValueError("--g-only is built for the LSP head (--template --lsp)")
    names = ((TEMPLATE_G_LSP if g_only else TEMPLATE_LSP) if lsp else TEMPLATE) if template else ONE_MODE
    if parameters:
        if parameters != "xd" or not template:
            raise ValueError("--parameters takes 'xd' (ν_c and the spacing's factor), with --template")
        names = ("frequency", "dnu_factor")
    if population_null and not population:
        raise ValueError("--population-null needs --population")
    if not 0 <= population_null < 1:
        raise ValueError("--population-null is a share in [0, 1)")
    encoder = EncoderConfig(width=encoder_width, depth=encoder_depth, heads=encoder_heads, summary=summary,
                            inputs=encoder_inputs, skip=skip, population=population, periodogram=periodogram,
                            context=context, band_flags=not no_band_flags, population_null=population_null,
                            **({"periodogram_max": periodogram_max} if periodogram_max > 0 else {}),
                            **({"periodogram_n": periodogram_n} if periodogram_n > 0 else {}))
    head = HeadConfig(parameters=names, sde=matched(sde, sigma_zero), width=head_width, blocks=head_blocks,
                      second_order_weight=second_order_weight, parameterization=parameterization,
                      **({"time_sampling": time_sampling} if time_sampling else {}))
    key = jax.random.PRNGKey(seed + 1000 * ctx.index)
    k_init, k_fit, k_val = jax.random.split(key, 3)
    model = build_posterior(encoder, head, k_init, prior)
    training = Training(steps=steps, batch=batch, warmup=min(warmup, max(steps // 10, 1)),
                        checkpoint_every=checkpoint_every, posthoc=() if no_posthoc else (0.05, 0.10),
                        snapshot_every=snapshot_every if snapshot_every > 0 else max(steps // 40, 1), log_every=max(min(100, steps // 10), 1))
    home = ctx.stage_dir(model_stage) if model_stage else ctx.output_dir
    path = home / f"model_{ctx.index:02d}"
    path.mkdir(parents=True, exist_ok=True)
    if init_from and ck.last_checkpoint(path) == 0:     # a fresh start from another training's weights
        model = initial_weights(model, ctx.output_root.parent / init_from, init_checkpoint or None)
    validation = _validation_batches(shards, batch, validation_batches)
    record = path / "validation.json"
    history = json.loads(record.read_text()) if record.exists() else []

    sde_ = model.head.sde
    lam_lo = float(sde_.log_snr(jax.numpy.asarray(sde_.T, jax.numpy.float32)))
    lam_hi = float(sde_.log_snr(jax.numpy.asarray(sde_.epsilon, jax.numpy.float32)))
    levels = [lam_lo + (lam_hi - lam_lo) * (j + 0.5) / N_NOISE_LEVELS for j in range(N_NOISE_LEVELS)]

    def validation_loss(m, log_snr=None, mode=None):
        if not validation:
            return None
        return float(sum(float(m.loss(b, k_val, log_snr, mode)) for b in validation) / len(validation))

    probe = None
    if probe_run:
        from .head_probe import probe_during_training
        probe = probe_during_training(ctx.output_root.parent / probe_run / probe_stage)

    def on_checkpoint(step, m, seconds, loss):
        by_noise = {"log_snr": levels, "loss": [validation_loss(m, lam) for lam in levels]} if validation else None
        entry = {"step": step, "loss": loss, "validation_loss": validation_loss(m), "seconds": seconds,
                 "validation_by_noise": by_noise, "probe": probe(m) if probe else None}
        if population_null and validation:              # each mode apart: the unguided (null) and the conditioned
            entry["validation_loss_null"] = validation_loss(m, mode="null")
            entry["validation_loss_real"] = validation_loss(m, mode="real")
        history.append(entry)
        tmp = record.with_suffix(".tmp")
        tmp.write_text(json.dumps(history, indent=1))
        tmp.replace(record)

    script_params = script_parameters(training, n_workers=n_workers, seed=seed, source_run=source_run,
                                      template=template, lsp=lsp, g_only=g_only, sigma_zero=sigma_zero, preset=preset,
                                      encoder_inputs=encoder_inputs, skip=skip, domain=domain,
                                      **({"noise_table": noise_table} if noise_table else {}),
                                      **({"parameters": parameters} if parameters else {}),
                                      **({"population": True} if population else {}),
                                      **({"periodogram": periodogram} if periodogram else {}),
                                      **({"time_sampling": time_sampling} if time_sampling else {}),
                                      **({"context": context} if context != "star" else {}),
                                      **({"no_band_flags": True} if no_band_flags else {}),
                                      **({"prior": prior_name} if prior_name else {}),
                                      **({"periodogram_max": periodogram_max} if periodogram_max > 0 else {}),
                                      **({"periodogram_n": periodogram_n} if periodogram_n > 0 else {}),
                                      **({"init_from": init_from, "init_checkpoint": init_checkpoint} if init_from else {}))
    selection = None
    if domain:
        from ..stars.selection import DOMAINS
        selection = DOMAINS[domain]
    with TrainingLoader(library if library.exists() else None, seed=seed + 7 * ctx.index, batch_size=batch,
                        n_workers=n_workers, prior=prior, preset=preset, domain=selection,
                        overrides=stream_overrides(ctx, g_only, preset, noise_table),
                        periodogram=model.encoder.config.periodogram,
                        periodogram_grid=(model.encoder.config.periodogram_max,
                                          model.encoder.config.periodogram_n)) as loader:
        data = TimedIterator(loader)
        result = fit(model, lambda m, b, k: m.loss(b, k), data, training, k_fit, path=path, on_checkpoint=on_checkpoint,
                     max_seconds=60 * max_minutes if max_minutes > 0 else None, script_params=script_params)
    if result.stopped == "time" and partial_ok:
        return {"stopped": "time", "step": result.step, "seconds": result.seconds, "skipped": result.skipped,
                "wait_share": data.seconds / max(result.seconds, 1e-9), "continues": True}
    if result.stopped == "time":
        raise TrainingIncomplete(f"time budget reached at step {result.step} of {steps}; checkpoint saved in {path}: "
                                 "resubmit this task to continue")
    ck.export_model(path, home / f"model_{ctx.index:02d}.eqx")
    return {"stopped": result.stopped, "step": result.step, "seconds": result.seconds, "skipped": result.skipped,
            "wait_share": data.seconds / max(result.seconds, 1e-9),
            "stars_per_second": data.stars / max(result.seconds, 1e-9),
            "validation_loss": history[-1]["validation_loss"] if history else None}


@task("export-head")
def export_head(ctx, model_dir: str = "", step: int = 0, sigma_rels: str = ""):
    """One checkpoint of a training as a portable head file, ``model.eqx`` in this stage's directory, so that a head can
    be used while its training goes on (the learning rate is constant after the warm-up and the saved weights are the
    running average: a checkpoint is the model a run stopped there would have exported). ``model_dir``: the training's
    ``model_<i>/`` directory (relative paths under the project's folder of the results root); ``step``: the checkpoint's
    training step, which must exist, or −1 for the latest one (a training stopped short: Alexandre, 2026-12-06). ``sigma_rels``: also the post-hoc averages of these relative widths at that step
    (``amortized.posthoc.synthesize``, from the tracked widths' snapshots), as ``model_<σ_rel>.eqx``, each with its
    profile error (above 5 % it is not representable: written, and flagged in the result)."""
    from pathlib import Path

    from ..amortized import checkpoints as ck
    if not model_dir or not (step >= 1 or step == -1):
        raise ValueError("export-head needs --model-dir and --step (a checkpoint's step, or -1 for the latest)")
    path = Path(model_dir) if Path(model_dir).is_absolute() else ctx.output_root.parent / model_dir
    found = {s: n for n, s, _ in ck.checkpoints(path)}
    if step == -1:
        if not found:
            raise FileNotFoundError(f"no checkpoint in {path}")
        step = max(found)
    if step not in found:
        raise FileNotFoundError(f"no checkpoint at step {step} in {path} (have steps {sorted(found)})")
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    ck.export_model(path, ctx.output_dir / "model.eqx", found[step])
    widths = {}
    for sigma in (float(v) for v in sigma_rels.split(",") if v.strip()):
        from ..amortized.posthoc import MAX_PROFILE_ERROR, synthesize
        model, info = synthesize(path, sigma, step, check=False)
        ck.write_portable(ctx.output_dir / f"model_{sigma:g}.eqx", model,
                          {"hyperparameters": ck.load_hyperparameters(path),
                           "source": {"directory": path.name, "step": step, "sigma_rel": sigma,
                                      "profile_error": info["profile_error"]}})
        widths[f"{sigma:g}"] = {"profile_error": info["profile_error"],
                                "representable": info["profile_error"] <= MAX_PROFILE_ERROR}
    return {"step": step, "checkpoint": found[step], "widths": widths}


@task("train-summary")
def train_summary(ctx, stages: str = "model", counts: str = ""):
    """The results and validation histories of training stages, into ``summary.json`` (module docstring)."""
    from .provenance import read_marker
    names = [n for n in stages.split(",") if n]
    numbers = [int(c) for c in counts.split(",")] if counts else [1] * len(names)
    out = []
    for name, count in zip(names, numbers, strict=True):
        for i in range(count):
            marker = read_marker(ctx.stage_dir(name), i)
            record = ctx.stage_dir(name) / f"model_{i:02d}" / "validation.json"
            out.append({"stage": name, "index": i, "result": (marker or {}).get("result"),
                        "seconds": (marker or {}).get("seconds"),
                        "validation": json.loads(record.read_text()) if record.exists() else []})
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    (ctx.output_dir / "summary.json").write_text(json.dumps(out, indent=1))
    return {"entries": len(out), "done": sum(e["result"] is not None for e in out)}
