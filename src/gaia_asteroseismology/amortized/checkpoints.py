"""Checkpoints of a trained head: one directory per model, rebuilt from the directory alone (M10.4a; lab notebook A24).

The layout follows ``score_models`` (its ``dev`` branch, ``save_load_utils``), so that the two read alike:

    path/
    ├── hyperparameters.json            the model: its architecture and every argument that builds it, the SDE's included
    ├── script_params.json              the training settings (optional)
    ├── checkpoint_step{s:07d}_{n:03d}.eqx   the weights at checkpoint n, taken at step s
    ├── optimizer_{n:03d}.eqx           the optimizer's state at checkpoint n (optional)
    ├── checkpoint_step{s:07d}_emalength{σ:.3f}_{m:03d}.eqx   snapshot m of the power-law average of relative
    │                                   width σ, for post-hoc averages (``posthoc``; never pruned)
    └── loss.txt                        one line per checkpoint: n, step, loss, seconds per step

Checkpoints are numbered n = 1, 2, … in the order saved; the step is in the name. Weights are written with
``equinox.tree_serialise_leaves``, which stores the arrays only: reading them needs a skeleton of the same model, built
from ``hyperparameters.json`` (``build_model``), which is why that file holds every argument. The hyperparameters are
written once; saving a different model into the same directory is refused.

**What is kept.** Every weight checkpoint, by default: post-hoc moving averages (M10.4e) need every snapshot, so a
training directory grows (a width-512 head is 17 MB a checkpoint). ``keep`` prunes the oldest weights when no post-hoc
average is wanted. The optimizer's state, twice the weights' size, is needed only to resume, so only the latest
``keep_optimizers`` (default 1) are kept.

**The portable model** (``export_model``, ``load_portable``): one file holding one chosen model, a line of JSON (the
format, its hyperparameters, where it came from: directory, checkpoint, step, and the training settings) followed by
its weights; no optimizer state and no other snapshot. That file is what leaves the training directory (fetched from
ceph, shared, applied to DR4); the directory can then be deleted. The averaged weights synthesized after training
(M10.4e) are exported the same way.

The hyperparameters of a head are flat, as in ``score_models``: ``model_architecture`` (``"posterior_head"``),
``summary`` (the length of z), the fields of ``HeadConfig`` except ``sde``, ``sde`` (its name in ``sde.SDES``) and the
SDE's fields beside them. A whole posterior model (``posterior.PosteriorModel``: encoder, head and parameter space)
has ``model_architecture`` ``"posterior_model"`` and three groups, ``encoder`` (the fields of ``EncoderConfig``),
``head`` (the head's flat dictionary) and ``space`` (the names, centres and scales of ``ParameterSpace``).
``model_hyperparameters`` and ``build_model`` handle both.

Symbols
-------
=====================  ==========  ================================================================
code                   math        meaning
=====================  ==========  ================================================================
``n``, ``checkpoint``  n           the checkpoint's number, 1, 2, … in the order saved
``step``               s           the training step at which it was taken
``summary``            dim z       the length of the conditioning summary the head reads
``keep``               —           weight checkpoints kept (None: all)
``keep_optimizers``    —           optimizer states kept (the latest)
=====================  ==========  ================================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A24, "The benchmark of the head", section "What is built";
``score_models`` (dev), ``save_load_utils``.
"""
from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

import equinox as eqx
import jax

from .score import HeadConfig, build_head
from .sde import SDES

HYPERPARAMETERS, SCRIPT_PARAMS, LOSS_FILE = "hyperparameters", "script_params", "loss.txt"
CHECKPOINT = re.compile(r"^checkpoint_step(\d+)_(\d+)\.eqx$")
OPTIMIZER = re.compile(r"^optimizer_(\d+)\.eqx$")
SNAPSHOT = re.compile(r"^checkpoint_step(\d+)_emalength(\d+\.\d+)_(\d+)\.eqx$")
PORTABLE_FORMAT, PORTABLE_VERSION = "gaia-seismo-model", 1
SDE_NAMES = {cls: name for name, cls in SDES.items()}


# ------------------------------------------------------------------------------------------------ hyperparameters

def head_hyperparameters(head) -> dict:
    """The flat dictionary that rebuilds ``head`` (module docstring)."""
    config, sde = head.config, head.config.sde
    fields = {f.name: getattr(config, f.name) for f in dataclasses.fields(config) if f.name != "sde"}
    fields["parameters"] = list(fields["parameters"])
    clash = set(fields) & {f.name for f in dataclasses.fields(sde)}
    if clash:
        raise ValueError(f"HeadConfig and the SDE share field names {sorted(clash)}: the flat layout needs them apart")
    return {"model_architecture": "posterior_head", "summary": int(head.summary), **fields,
            "sde": SDE_NAMES[type(sde)], **dataclasses.asdict(sde)}


def posterior_hyperparameters(model) -> dict:
    """The dictionary that rebuilds a ``PosteriorModel`` (module docstring)."""
    space = model.space
    encoder = dataclasses.asdict(model.encoder.config)
    for name in ("population", "periodogram"):     # recorded only when on: older models resume as they were saved
        if not encoder.get(name):
            encoder.pop(name, None)
    from .periodogram import PERIODOGRAM_N, PERIODOGRAM_RANGE
    for name, default in (("context", "star"), ("band_flags", True), ("periodogram_max", PERIODOGRAM_RANGE[1]),
                          ("periodogram_n", PERIODOGRAM_N), ("population_null", 0.0)):  # likewise only when not the default
        if encoder.get(name) == default:
            encoder.pop(name, None)
    return {"model_architecture": "posterior_model", "encoder": encoder,
            "head": head_hyperparameters(model.head),
            "space": {"names": list(space.names), "centres": list(space.centres), "scales": list(space.scales)}}


def model_hyperparameters(model) -> dict:
    """The hyperparameters of a head or of a whole posterior model."""
    from .posterior import PosteriorModel
    return posterior_hyperparameters(model) if isinstance(model, PosteriorModel) else head_hyperparameters(model)


def head_config(hyperparameters: dict) -> tuple[HeadConfig, int]:
    """The ``HeadConfig`` and summary length written by ``head_hyperparameters``."""
    h = dict(hyperparameters)
    sde_cls = SDES[h.pop("sde")]
    sde_fields = {f.name for f in dataclasses.fields(sde_cls)}
    sde = sde_cls(**{k: h.pop(k) for k in list(h) if k in sde_fields})
    if h.pop("model_architecture") != "posterior_head":
        raise ValueError("not a posterior head")
    summary = int(h.pop("summary"))
    h["parameters"] = tuple(h["parameters"])
    return HeadConfig(sde=sde, **h), summary


def build_model(hyperparameters: dict, key=None):
    """An untrained model (the skeleton weights are read into) from its hyperparameters: a head or a posterior model."""
    key = jax.random.PRNGKey(0) if key is None else key
    kind = hyperparameters.get("model_architecture")
    if kind == "posterior_head":
        config, summary = head_config(hyperparameters)
        return build_head(config, summary, key)
    if kind == "posterior_model":
        from .encoder import EncoderConfig, StarEncoder
        from .parameters import ParameterSpace
        from .posterior import PosteriorModel
        encoder = EncoderConfig(**hyperparameters["encoder"])
        config, summary = head_config(hyperparameters["head"])
        if summary != encoder.output_size:
            raise ValueError(f"the head reads {summary} numbers, the encoder gives {encoder.output_size}")
        k_e, k_h = jax.random.split(key)
        sp = hyperparameters["space"]
        space = ParameterSpace(tuple(sp["names"]), tuple(sp["centres"]), tuple(sp["scales"]))
        return PosteriorModel(StarEncoder(encoder, k_e), build_head(config, summary, k_h), space)
    raise ValueError(f"unknown model_architecture {kind!r}")


def save_hyperparameters(path, hyperparameters: dict, key: str = HYPERPARAMETERS) -> Path:
    """Write ``key``.json once; an existing file must hold the same values."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    file = path / f"{key}.json"
    text = json.dumps(hyperparameters, indent=4, sort_keys=True)
    if file.exists():
        if json.loads(file.read_text()) != json.loads(text):
            raise ValueError(f"{file} holds different {key}: one model per directory")
        return file
    file.write_text(text + "\n")
    return file


def load_hyperparameters(path, key: str = HYPERPARAMETERS) -> dict:
    file = Path(path) / f"{key}.json"
    if not file.exists():
        raise FileNotFoundError(f"no {key}.json in {path}")
    return json.loads(file.read_text())


# ------------------------------------------------------------------------------------------------ checkpoints

def checkpoints(path) -> list[tuple[int, int, Path]]:
    """(n, step, file) of every checkpoint in ``path``, by n."""
    path = Path(path)
    found = [(int(m[2]), int(m[1]), f) for f in path.glob("checkpoint_*.eqx") if (m := CHECKPOINT.match(f.name))]
    return sorted(found)


def last_checkpoint(path) -> int:
    """The largest n in ``path``, 0 if none."""
    found = checkpoints(path) if Path(path).is_dir() else []
    return found[-1][0] if found else 0


def find_checkpoint(path, checkpoint: int | None = None) -> tuple[int, int, Path]:
    """(n, step, file) of checkpoint n, or of the last one."""
    found = checkpoints(path)
    if not found:
        raise FileNotFoundError(f"no checkpoint in {path}")
    if checkpoint is None:
        return found[-1]
    for entry in found:
        if entry[0] == checkpoint:
            return entry
    raise FileNotFoundError(f"checkpoint {checkpoint} not in {path} (have {[e[0] for e in found]})")


def snapshots(path) -> list[tuple[int, float, Path]]:
    """(step, σ_rel, file) of every post-hoc snapshot in ``path``, by step then σ_rel."""
    path = Path(path)
    found = [(int(m[1]), float(m[2]), f) for f in path.glob("checkpoint_step*_emalength*.eqx")
             if (m := SNAPSHOT.match(f.name))]
    return sorted(found)


def save_snapshot(path, model, step: int, sigma_rel: float, hyperparameters: dict | None = None) -> Path:
    """Save one snapshot of the power-law average of relative width ``sigma_rel`` (module docstring)."""
    path = Path(path)
    save_hyperparameters(path, hyperparameters if hyperparameters is not None else model_hyperparameters(model))
    m = sum(1 for _, s, _ in snapshots(path) if abs(s - sigma_rel) < 5e-4) + 1
    file = path / f"checkpoint_step{step:07d}_emalength{sigma_rel:.3f}_{m:03d}.eqx"
    eqx.tree_serialise_leaves(file, model)
    return file


def update_loss_file(path, checkpoint: int, step: int, loss: float, seconds_per_step: float):
    file = Path(path) / LOSS_FILE
    if not file.exists():
        file.write_text("checkpoint step loss seconds_per_step\n")
    with file.open("a") as f:
        f.write(f"{checkpoint} {step} {loss!r} {seconds_per_step!r}\n")


def read_loss_file(path) -> list[dict]:
    file = Path(path) / LOSS_FILE
    if not file.exists():
        return []
    rows = [line.split() for line in file.read_text().splitlines()[1:] if line.strip()]
    return [{"checkpoint": int(n), "step": int(s), "loss": float(l), "seconds_per_step": float(t)}
            for n, s, l, t in rows]


def load_global_step(path, checkpoint: int | None = None) -> int:
    """The step of checkpoint n (or of the last one), 0 if none: where a resumed training starts."""
    try:
        return find_checkpoint(path, checkpoint)[1]
    except FileNotFoundError:
        return 0


def save_checkpoint(path, model, step: int, optimizer_state=None, loss: float | None = None,
                    seconds_per_step: float | None = None, hyperparameters: dict | None = None,
                    script_params: dict | None = None, keep: int | None = None, keep_optimizers: int = 1) -> int:
    """Save ``model`` (and the optimizer's state) as the next checkpoint; returns its number n.

    ``hyperparameters`` default to ``model_hyperparameters(model)``; ``script_params`` (the training settings) are
    written once, like the hyperparameters. Then only the latest ``keep`` weight checkpoints (None: all) and the
    latest ``keep_optimizers`` optimizer states remain."""
    path = Path(path)
    save_hyperparameters(path, hyperparameters if hyperparameters is not None else model_hyperparameters(model))
    if script_params is not None:
        save_hyperparameters(path, script_params, SCRIPT_PARAMS)
    n = last_checkpoint(path) + 1
    eqx.tree_serialise_leaves(path / f"checkpoint_step{step:07d}_{n:03d}.eqx", model)
    if optimizer_state is not None:
        eqx.tree_serialise_leaves(path / f"optimizer_{n:03d}.eqx", optimizer_state)
    if loss is not None:
        update_loss_file(path, n, step, float(loss), float(seconds_per_step or 0.0))
    prune(path, keep, keep_optimizers)
    return n


def prune(path, keep: int | None = None, keep_optimizers: int | None = 1):
    """Delete all but the latest ``keep`` weight checkpoints and ``keep_optimizers`` optimizer states (None: keep all).
    The numbering goes on from the last checkpoint, so later ones never reuse a deleted number."""
    path = Path(path)
    if keep is not None:
        if keep < 1:
            raise ValueError("keep at least one checkpoint")
        for _, _, file in checkpoints(path)[:-keep]:
            file.unlink()
    if keep_optimizers is not None:
        states = sorted((int(m[1]), f) for f in path.glob("optimizer_*.eqx") if (m := OPTIMIZER.match(f.name)))
        for _, file in states[:len(states) - keep_optimizers] if keep_optimizers else states:
            file.unlink()


def load_model(path, checkpoint: int | None = None):
    """The model saved in ``path`` at checkpoint n (default: the last), rebuilt from ``hyperparameters.json``.
    Returns (model, n, step)."""
    n, step, file = find_checkpoint(path, checkpoint)
    model = eqx.tree_deserialise_leaves(file, build_model(load_hyperparameters(path)))
    return model, n, step


def load_optimizer_state(path, like, checkpoint: int | None = None):
    """The optimizer's state at checkpoint n (default: the last), read into ``like`` (a state of the same shape)."""
    n = find_checkpoint(path, checkpoint)[0]
    file = Path(path) / f"optimizer_{n:03d}.eqx"
    if not file.exists():
        raise FileNotFoundError(f"no optimizer state for checkpoint {n} in {path}")
    return eqx.tree_deserialise_leaves(file, like)


# ------------------------------------------------------------------------------------------------ portable model

def export_model(path, file, checkpoint: int | None = None) -> Path:
    """Write checkpoint n of the directory ``path`` (default: the last) as one portable file (module docstring)."""
    model, n, step = load_model(path, checkpoint)
    path = Path(path)
    header = {"format": PORTABLE_FORMAT, "version": PORTABLE_VERSION,
              "hyperparameters": load_hyperparameters(path),
              "source": {"directory": path.name, "checkpoint": n, "step": step},
              "script_params": load_hyperparameters(path, SCRIPT_PARAMS)
              if (path / f"{SCRIPT_PARAMS}.json").exists() else None}
    return write_portable(file, model, header)


def write_portable(file, model, header: dict) -> Path:
    """One line of JSON (``header``, which must hold ``hyperparameters``), then the weights."""
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    header = {"format": PORTABLE_FORMAT, "version": PORTABLE_VERSION, **header}
    with file.open("wb") as f:
        f.write((json.dumps(header, sort_keys=True) + "\n").encode())
        eqx.tree_serialise_leaves(f, model)
    return file


def load_portable(file):
    """The model in a portable file and its header (``export_model``). Returns (model, header)."""
    with Path(file).open("rb") as f:
        header = json.loads(f.readline().decode())
        if header.get("format") != PORTABLE_FORMAT:
            raise ValueError(f"{file} is not a {PORTABLE_FORMAT} file")
        if header.get("version") != PORTABLE_VERSION:
            raise ValueError(f"{file} is version {header.get('version')}; this code reads {PORTABLE_VERSION}")
        model = eqx.tree_deserialise_leaves(f, build_model(header["hyperparameters"]))
    return model, header
