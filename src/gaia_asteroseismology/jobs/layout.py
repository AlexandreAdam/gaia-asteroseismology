"""Where a run's files live, here and on the cluster (design M5d, D2–D3).

Here (the laptop; ``data/`` is not committed: a run is regenerated from its study):

    data/runs/<run>/run.json        the run file
    data/runs/<run>/record.json     the run record (code id, bundles, receipts, fetches)
    data/runs/<run>/summary/        the fetched summary

On the machine, relative to autoslurm's results root (so no absolute path appears in our code):

    results_root/gaia-seismo/<run>/<stage>/       stage outputs (large; they stay)
    results_root/gaia-seismo/<run>/summary/       what comes back

Nothing else goes there: the code is the package installed in the machine's environment (a checkout under
autoslurm's ``software_root``, installed by Alexandre), and the run travels inside the bundle's job scripts.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``REMOTE``          —           the project's prefix under autoslurm's results root
``SOFTWARE_PROJECT`` —          the checkout under autoslurm's software root that jobs run
==================  ==========  ===============================================================

Reference: design/M5d_compute.md, D2 and D3; docs/cluster_workflow_pattern.md, "Data".
"""
from __future__ import annotations

from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[3]
LOCAL_RUNS = REPO / "data" / "runs"
REMOTE = PurePosixPath("gaia-seismo")
SOFTWARE_PROJECT = "gaia-asteroseismology"         # the one checkout, relative to autoslurm's software_root
SUMMARY_STAGE = "summary"


def local_run_dir(run: str, root=None) -> Path:
    return Path(root or LOCAL_RUNS) / run


def remote_output_root(run: str) -> PurePosixPath:
    """Results-relative directory of a run's outputs."""
    return REMOTE / run
