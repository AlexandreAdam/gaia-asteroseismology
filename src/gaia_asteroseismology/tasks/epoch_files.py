"""DR4's raw epoch batches into the per-star stage's clean files (T1.14a; audit D2).

* ``epochs-to-clean --batches B --sources S --scan-law L``: index i of a stage of N (N = the number of batches) takes
  ``B/batch_<i>.zip`` (``observations.gaia_archive.fetch_raw_epochs``), or ``B/batch_<i>.npz`` (the Gaia mirror's,
  ``tasks.dr4_mirror``), and writes ``clean_<i>.h5``
  (``observations.gaia_epochs.clean_file_from_batch``): the batch's stars that are in S (gaia_source's columns as an
  ``.npz``, e.g. the star list), all three bands, ψ joined from L (``ScanLaw.write``'s ``.npz``), cleaned; and
  ``summary_<i>.json``, its counts, written last; a batch with no listed star that has epochs gives the summary
  alone (``clean_file`` null). DR4's transits inside the instrument's common windows (``observations.common_dimming``,
  register C7) are dropped and counted (``in_common_windows``) unless ``--keep-common-windows``; the file's header
  and the summary record the version dropped (``common_windows``, or ``kept``; T1.28 R5). A relative path is
  under the project's folder of the results root. A batch whose summary
  exists is done (a resubmitted array redoes only the missing ones). No directory is listed: each task
  opens its own batches, the scan law and the sources (ceph's metadata load). The exchange file in between is written
  to the node's temporary directory.

  With ``--per-task P --n-batches K``, index i takes batches iP … min((i + 1)P, K) − 1 in turn, each to its own
  ``clean_<k>.h5`` and ``summary_<k>.json`` as above, so a stage of ⌈K/P⌉ tasks covers K batches: rusty counts every
  array task against the 500 jobs a user may have submitted (CLAUDE.md), and 10⁶ stars are 1000 batches. What
  reads the files (``star-stage --splits``, ``quiet-epochs``) is unchanged.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``batches``         —           the directory of raw batches
``sources``         —           the stars' gaia_source columns (``.npz``)
``scan_law``        —           DR4's commanded scan law, compact (``.npz``)
``per_task``        P           batches a task takes
``n_batches``       K           batches in all (needed when P > 1)
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B1, "Light curves, sources and files"; PLAN T1.14a.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .registry import task


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


def clean_file_of(directory: Path, k: int) -> Path | None:
    """Batch k's clean file in ``directory`` (``clean_<k>.h5``), or None if its summary records none (no listed star had
    epochs). Raises if neither exists: ``epochs-to-clean`` not done for that batch. Opens at most two files; lists
    nothing."""
    path = Path(directory) / f"clean_{k:04d}.h5"
    if path.exists():
        return path
    summary = Path(directory) / f"summary_{k:04d}.json"
    if summary.exists() and json.loads(summary.read_text()).get("clean_file") is None:
        return None
    raise FileNotFoundError(f"{path}: no clean file and no summary saying the batch has none (epochs-to-clean {k} "
                            f"not done?)")


@task("epochs-to-clean")
def epochs_to_clean(ctx, batches: str = "", sources: str = "", scan_law: str = "", release: str = "DR4",
                    per_task: int = 1, n_batches: int = 0, keep_common_windows: bool = False):
    """This index's raw batches as clean files (module docstring)."""
    if not batches or not sources or not scan_law:
        raise ValueError("epochs-to-clean needs --batches, --sources and --scan-law")
    if per_task < 1 or (per_task > 1 and n_batches < 1):
        raise ValueError("epochs-to-clean: --per-task must be ≥ 1, and --n-batches is needed with --per-task > 1")
    first = ctx.index * per_task
    last = first + per_task if per_task == 1 else min(first + per_task, n_batches)
    if first >= last:
        raise ValueError(f"index {ctx.index} takes no batch: the stage has more tasks than ⌈{n_batches}/{per_task}⌉")
    loaded: dict = {}
    summaries = [_clean_batch(ctx, k, batches, sources, scan_law, release, loaded, not keep_common_windows)
                 for k in range(first, last)]
    if per_task == 1:
        return summaries[0]
    return {"batches": [s["batch"] for s in summaries], "stars": sum(s["stars"] for s in summaries)}


def _clean_batch(ctx, k: int, batches: str, sources: str, scan_law: str, release: str, loaded: dict,
                 drop_common_windows: bool = True) -> dict:
    """Batch k to its clean file and summary, unless its summary exists; the sources and the scan law are read once a
    task, when a batch first needs them (``loaded``)."""
    from ..observations.gaia_epochs import clean_file_from_batch
    from ..observations.scan_law import ScanLaw
    out = ctx.output_dir / f"clean_{k:04d}.h5"
    summary_path = ctx.output_dir / f"summary_{k:04d}.json"
    if summary_path.exists():                                  # written last: the clean file (if any) is complete
        return json.loads(summary_path.read_text())
    batch = _path(ctx, batches) / f"batch_{k:04d}.zip"
    if not batch.exists():                                     # the mirror's batches (``tasks.dr4_mirror``)
        batch = batch.with_suffix(".npz")
    if not batch.exists():
        raise FileNotFoundError(f"{batch.with_suffix('.zip')} (or .npz): no raw batch {k} (the stage's count and "
                                f"--per-task must match the batches')")
    if not loaded:
        with np.load(_path(ctx, sources), allow_pickle=False) as f:
            loaded["sources"] = {name: f[name] for name in f.files}
        loaded["scan_law"] = ScanLaw.read(_path(ctx, scan_law))
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    summary = clean_file_from_batch(batch, loaded["sources"], loaded["scan_law"], out, release, drop_common_windows)
    summary_path.write_text(json.dumps(summary, indent=1))
    print(summary, flush=True)
    return summary
