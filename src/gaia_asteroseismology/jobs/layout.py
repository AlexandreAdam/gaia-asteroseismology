"""Where a run's files live, here and on the cluster (design M5d, D2–D3).

Here (the laptop; ``data/`` is not committed: a run is regenerated from its study):

    data/runs/<run>/run.json        the run file
    data/runs/<run>/record.json     the run record (code id, bundles, receipts, fetches)
    data/runs/<run>/summary/        the fetched summary
    data/snapshots/<code id>/       code snapshots, built once

On the machine, relative to autoslurm's roots (so no absolute path appears in our code):

    project_root/gaia-seismo/code/<code id>/      the code snapshot (jobs run in its src/)
    project_root/gaia-seismo/runs/<run>/run.json  the run file
    results_root/gaia-seismo/<run>/<stage>/       stage outputs (large; they stay)
    results_root/gaia-seismo/<run>/summary/       what comes back

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``REMOTE``          —           the project's prefix under autoslurm's roots
``code_id``         —           the snapshot's id (``tasks.provenance``)
==================  ==========  ===============================================================

Reference: design/M5d_compute.md, D2 and D3; docs/cluster_workflow_pattern.md, "Data".
"""
from __future__ import annotations

from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[3]
LOCAL_RUNS = REPO / "data" / "runs"
LOCAL_SNAPSHOTS = REPO / "data" / "snapshots"
REMOTE = PurePosixPath("gaia-seismo")
SUMMARY_STAGE = "summary"


def local_run_dir(run: str, root=None) -> Path:
    return Path(root or LOCAL_RUNS) / run


def remote_code(code_id: str) -> PurePosixPath:
    """Project-relative directory of a code snapshot."""
    return REMOTE / "code" / code_id.replace("+", "_")


def remote_run_file(run: str) -> PurePosixPath:
    """Project-relative path of a run file."""
    return REMOTE / "runs" / run / "run.json"


def remote_output_root(run: str) -> PurePosixPath:
    """Results-relative directory of a run's outputs."""
    return REMOTE / run
