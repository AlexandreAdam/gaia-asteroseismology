"""Batches for training, drawn by worker processes while the network trains; the held-out sets (M10.4; lab notebook A18).

**The training stream is infinite.** ``TrainingLoader`` starts W worker processes. Worker w draws pools of P · B stars
from the train split (``stream.draw_stars`` with ``stream_rng(seed, "train", w, k)`` for its k-th pool), cuts each pool
into P batches of B stars of similar length (``stream.buckets``) and puts them on a queue of at most Q batches; the
training loop takes batches from the queue while the GPU computes, so drawing overlaps training. The rate a loader can
sustain is W / (P · B · τ) pools per second for τ seconds a star; it must exceed what the network consumes, which
``benchmark`` measures. Batches are plain numpy dictionaries (``stream.pack``): the package never imports a training
framework; the loop hands them to JAX or PyTorch. With a network that reads the periodogram's peaks (``periodogram`` =
k), the workers also compute each star's peaks (``periodogram.batch_peaks``, NumPy) and pack them as ``peaks``, so
that the training step does not. With W = 0 the batches are drawn in the calling process
(deterministic; for tests and debugging).

**The held-out convention.** Training data is never stored; progress is counted in samples seen, not epochs. The
validation and test sets are fixed, stored sets (the ``training-set`` task with a library split), drawn
from positions of the library that training never uses and from random streams that cannot overlap the training
stream; validation serves training (stopping, model choice), the test set only the final evaluation. A new prior or
simulator means new held-out sets under a new name. ``heldout_batches`` reads a stored set into the same batches.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``n_workers``       W           worker processes drawing batches
``batch_size``      B           stars per batch
``pool_batches``    P           batches cut from one pool (length buckets)
``prefetch``        Q           batches kept ready on the queue
``tau``             τ           seconds to draw one star
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B7, "The training data"; how it was chosen: the lab notebook (notes/lab_notebook),
Chapters A18, A19.
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import time
from pathlib import Path

import numpy as np

from .stream import PAD_LADDER, buckets, cut_by_length, draw_stars, pack, stream_rng, tokens

WORKER_CHECK_SECONDS = 10.0          # how often a waiting loop checks that its workers are alive


def _draw_pool(library, seed, worker, k, batch_size, pool_batches, ladder, prior, preset, domain=None,
               overrides=None, periodogram=0):
    rng = stream_rng(seed, "train", worker, k)
    stars, _, _ = draw_stars(batch_size * pool_batches, rng, library=library, split="train", prior=prior,
                             preset=preset, overrides=overrides)
    if domain is not None:                   # T1's domain: only the stars the selection keeps (lab notebook A30)
        from .domain import select
        stars = select(stars, domain)
    batches = [pack(g, ladder) for g in buckets(stars, batch_size, rng)]
    k_peaks, *grid = periodogram if isinstance(periodogram, tuple) else (periodogram,)
    if k_peaks:                              # the periodogram's peaks, here on the CPUs while the GPU trains
        from .periodogram import batch_peaks
        for b in batches:
            b["peaks"] = batch_peaks(b, k_peaks, *grid)
    return batches


def _worker(library_path, seed, worker, batch_size, pool_batches, ladder, prior, preset, domain, out, stop,
            overrides=None, periodogram=0):
    from ..simulation.epoch_library import read_epoch_library
    library = read_epoch_library(library_path) if library_path else None
    k = 0
    while not stop.is_set():
        for batch in _draw_pool(library, seed, worker, k, batch_size, pool_batches, ladder, prior, preset, domain,
                                overrides, periodogram):
            while not stop.is_set():
                try:
                    out.put(batch, timeout=0.5)
                    break
                except queue.Full:
                    continue
        k += 1


class TrainingLoader:
    """The infinite training stream (module docstring). Use as a context manager, then iterate."""

    def __init__(self, library_path, *, seed: int, batch_size: int = 64, n_workers: int = 4, prefetch: int = 16,
                 pool_batches: int = 8, ladder=PAD_LADDER, prior=None, preset: str = "calibrated", domain=None,
                 overrides: dict | None = None, periodogram: int = 0, periodogram_grid: tuple = ()):
        self.library_path = str(library_path) if library_path else ""
        self.seed, self.batch_size, self.n_workers = seed, batch_size, n_workers
        self.prefetch, self.pool_batches, self.ladder = prefetch, pool_batches, ladder
        self.prior, self.preset, self.domain = prior, preset, domain
        self.overrides = overrides          # the simulator's settings changed (e.g. ``G_ONLY``: the G band alone)
        self.periodogram = periodogram      # k > 0: each batch carries its stars' k periodogram peaks (``peaks``)
        self.periodogram_grid = tuple(periodogram_grid)   # (f_max, n): the grid, as the encoder's; () the default
        self._peaks = (periodogram, *self.periodogram_grid) if self.periodogram_grid else periodogram
        self._procs, self._queue, self._stop = [], None, None

    def __enter__(self):
        if self.n_workers > 0:
            ctx = mp.get_context("spawn")
            self._queue, self._stop = ctx.Queue(self.prefetch), ctx.Event()
            self._procs = [ctx.Process(target=_worker, daemon=True,
                                       args=(self.library_path, self.seed, w, self.batch_size, self.pool_batches,
                                             self.ladder, self.prior, self.preset, self.domain, self._queue,
                                             self._stop, self.overrides, self._peaks))
                           for w in range(self.n_workers)]
            for p in self._procs:
                p.start()
        return self

    def __exit__(self, *exc):
        if self._stop is not None:
            self._stop.set()
            for p in self._procs:
                p.join(timeout=5)
                if p.is_alive():
                    p.terminate()
        self._procs = []

    def __iter__(self):
        if self.n_workers > 0:
            while True:
                try:
                    yield self._queue.get(timeout=WORKER_CHECK_SECONDS)
                except queue.Empty:
                    dead = [p.exitcode for p in self._procs if not p.is_alive()]
                    if dead:                               # a dead worker must not leave the GPU waiting forever
                        raise RuntimeError(f"{len(dead)} of {len(self._procs)} loader workers died "
                                           f"(exit codes {dead}); see their errors above") from None
        from ..simulation.epoch_library import read_epoch_library
        library = read_epoch_library(self.library_path) if self.library_path else None
        k = 0
        while True:
            yield from _draw_pool(library, self.seed, 0, k, self.batch_size, self.pool_batches, self.ladder,
                                  self.prior, self.preset, self.domain, self.overrides, self._peaks)
            k += 1


def benchmark(loader: TrainingLoader, n_batches: int = 20) -> dict:
    """Stars per second the loader delivers, over n batches after the first (its warm-up)."""
    with loader:
        it = iter(loader)
        next(it)
        t0 = time.time()
        rows = [next(it)["n_rows"] for _ in range(n_batches)]
        dt = time.time() - t0
    n = sum(r.size for r in rows)
    return {"stars_per_second": n / dt, "batches": n_batches, "seconds": dt,
            "rows_median": float(np.median(np.concatenate(rows)))}


def heldout_stars(shard_dir) -> list:
    """The stars of one stored held-out shard (``lightcurves.h5`` and ``params.h5``), as ``StarTokens``."""
    from ..observations.hdf5_files import read_lightcurves
    from .stream import LSP_ABSENT, read_params
    from .stream import PARAMS as STORED
    shard_dir = Path(shard_dir)
    lcf = read_lightcurves(shard_dir / "lightcurves.h5")
    columns = read_params(shard_dir / "params.h5")["columns"]
    row = {int(s): j for j, s in enumerate(columns["source_id"])}
    for k, nominal in (("ratio_bp", 1.4), ("ratio_rp", 0.8)):      # sets drawn before the ratios were (v0): the
        columns.setdefault(k, np.full(columns["source_id"].size, nominal))   # simulator's constant then
    for k, absent in LSP_ABSENT.items():                         # sets drawn before the LSP (T1.13): none
        columns.setdefault(k, np.full(columns["source_id"].size, absent))
    jitter = columns.get("jitter_fit")                          # the v2 stream's sets: folded into σ, as in training
    return [tokens(lc, src, [columns[k][row[int(src.source_id)]] for k in STORED],
                   0.0 if jitter is None else float(jitter[row[int(src.source_id)]]))
            for lc, src in zip(lcf.lightcurves, lcf.sources, strict=True)]


def heldout_batches(shard_dirs, batch_size: int = 256, ladder=PAD_LADDER):
    """A stored held-out set as batches, in a fixed order (by length within each shard)."""
    for d in shard_dirs:
        for group in cut_by_length(heldout_stars(d), batch_size, ladder):
            yield pack(group, ladder)
