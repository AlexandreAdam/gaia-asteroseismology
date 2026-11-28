"""DR4's raw epoch batches into the per-star stage's clean files (T1.14a; audit D2).

* ``epochs-to-clean --batches B --sources S --scan-law L``: index i of a stage of N (N = the number of batches) takes
  ``B/batch_<i>.zip`` (``observations.gaia_archive.fetch_raw_epochs``) and writes ``clean_<i>.h5``
  (``observations.gaia_epochs.clean_file_from_batch``): the batch's stars that are in S (gaia_source's columns as an
  ``.npz``, e.g. the star list), all three bands, ψ joined from L (``ScanLaw.write``'s ``.npz``), cleaned; and
  ``summary_<i>.json``, its counts, written last; a batch with no listed star that has epochs gives the summary
  alone (``clean_file`` null). A relative path is under the project's folder of the results root. A task whose summary
  exists is done (a resubmitted array redoes only the missing ones). No directory is listed: each task
  opens its own batch, the scan law and the sources (ceph's metadata load). The exchange file in between is written
  to the node's temporary directory.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``batches``         —           the directory of raw batches
``sources``         —           the stars' gaia_source columns (``.npz``)
``scan_law``        —           DR4's commanded scan law, compact (``.npz``)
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
def epochs_to_clean(ctx, batches: str = "", sources: str = "", scan_law: str = "", release: str = "DR4"):
    """This index's raw batch as a clean file (module docstring)."""
    from ..observations.gaia_epochs import clean_file_from_batch
    from ..observations.scan_law import ScanLaw
    if not batches or not sources or not scan_law:
        raise ValueError("epochs-to-clean needs --batches, --sources and --scan-law")
    out = ctx.output_dir / f"clean_{ctx.index:04d}.h5"
    summary_path = ctx.output_dir / f"summary_{ctx.index:04d}.json"
    if summary_path.exists():                                  # written last: the clean file (if any) is complete
        return json.loads(summary_path.read_text())
    batch = _path(ctx, batches) / f"batch_{ctx.index:04d}.zip"
    if not batch.exists():
        raise FileNotFoundError(f"{batch}: no raw batch for index {ctx.index} (the stage's count is the batches')")
    with np.load(_path(ctx, sources), allow_pickle=False) as f:
        cols = {k: f[k] for k in f.files}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    summary = clean_file_from_batch(batch, cols, ScanLaw.read(_path(ctx, scan_law)), out, release)
    summary_path.write_text(json.dumps(summary, indent=1))
    print(summary, flush=True)
    return summary
