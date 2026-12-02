"""
Study 105: DR3-system Gaia photometry for every pre-cut DR4 star, and the stars DR3 did not have (``tasks.new_sources``;
runbook D0; decided 2026-12-02).

**Why.** The thermometer's G, BP, RP are DR3's, joined by the DR3 id to study 50's list. The sample is now chosen in DR4
(study 102), so two kinds of pre-cut star have no row there: **B**, a DR3 match outside the list (DR4 moved them into
the cuts), and **C**, no DR3 probable match (new in DR4, or a DR3 source split). Without this run the thermometer gives
them no temperature (status 3). 2MASS needs nothing new: ``infrared-match`` matches DR4's own positions.

  dr3-photometry  ``dr3-photometry``: B's DR3 mean magnitudes from the DR3 mirror (``GAIA_DR3_SOURCE``, its gaia_source
                  table: ESA's bulk files over pixel ranges or DR4's cell layout), the files holding B's stars only,
                  four columns. 64 genx tasks, 1 CPU, 8 GB, 2 hours.
  neighbours      ``dr3-neighbours``: C's every DR3 neighbour within 2″ (not only the probable match), task i over the
                  extract's task-i cells. 256 genx tasks, 1 CPU, 4 GB, 30 minutes.
  bridge          ``photometry-bridge``: ``photometry.npz`` (every pre-cut star's G, BP, RP in DR3's system with
                  errors and origin: the list, DR3 read, or bridged from DR4 by the offset fitted on the stars with
                  both, by G and BP − RP), ``bridge.npz``, ``new_sources.npz`` (C: split or new), ``summary.json``.
                  1 genx task, 1 CPU, 16 GB, 30 minutes.

3 jobs, 321 tasks; worst case 64 × 2 + 256 × 0.5 + 0.5 ≈ 257 CPU-hours, expected a few (DR3's files are read once each,
by one task). On ceph: 64 + 256 small files and their summaries, four files of the bridge (a few hundred MB at most).
Reads ``dr4-mirror-v0``'s ``merge/precut.npz`` and ``extract/`` (the run after its merge); the campaign (study 83)
reads ``dr4-new-sources-v0/bridge/photometry.npz`` in its thermometer.

Usage (Alexandre, after ``dr4-mirror-v0``'s merge):

    GAIA_DR4_MIRROR=/mnt/home/gaia/ceph/dr4 gaia-seismo-jobs plan studies/105_new_sources.py --machine rusty
    gaia-seismo-jobs submit dr4-new-sources-v0 --context --resources
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from gaia_asteroseismology.tasks import Run, Stage  # noqa: E402

NAME = "dr4-new-sources-v0"
MIRROR_RUN = "dr4-mirror-v0"                                    # study 102's extraction
LIST_FILE = "december-list-refine-v0/summary/list.npz"         # study 50's DR3 list (the thermometer's photometry)
DR3_SOURCE = "/mnt/home/gaia/ceph/dr3/csv/GaiaSource"          # the DR3 mirror's gaia_source: ESA's 3386 ECSV files
DR3_TASKS = 64
EXTRACT_TASKS = 256                                            # study 102's: the neighbours' tasks follow its cells


def genx(mem: str, time: str) -> dict:
    return {"partition": "genx", "cpus_per_task": 1, "mem": mem, "time": time,
            "environment": {"OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}}


def _mirror_paths(env) -> dict:
    spec = importlib.util.spec_from_file_location("s102", Path(__file__).parent / "102_dr4_mirror.py")
    s102 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s102)
    return s102.mirror_paths({**env, "GAIA_DR4_MIRROR_WITHOUT": "astrophysical_parameters,scan_law"})


def run(local: bool = False, env=None, dr3_source: str = "") -> Run:
    """The run (module docstring). ``local``: two tasks a stage, no resources (the tests); ``dr3_source`` the tests'."""
    env = os.environ if env is None else env
    paths = _mirror_paths(env)
    dr3 = dr3_source or env.get("GAIA_DR3_SOURCE", DR3_SOURCE)
    n_dr3, n_cells = (2, 2) if local else (DR3_TASKS, int(env.get("GAIA_DR4_MIRROR_TASKS", EXTRACT_TASKS)))
    res = (lambda r: {}) if local else (lambda r: r)
    precut = f"{MIRROR_RUN}/merge/precut.npz"
    return Run(NAME, (
        Stage("dr3-photometry", "dr3-photometry", {"sources": precut, "list_file": LIST_FILE, "dr3_source": dr3},
              count=n_dr3, resources=res(genx("8G", "02:00:00"))),
        Stage("neighbours", "dr3-neighbours", {"gaia_source": paths["gaia_source"],
                                               "neighbourhood": paths["neighbourhood"],
                                               "from_stage": f"{MIRROR_RUN}/extract"},
              count=n_cells, resources=res(genx("4G", "00:30:00"))),
        Stage("bridge", "photometry-bridge", {"sources": precut, "list_file": LIST_FILE, "dr3_stage": "dr3-photometry",
                                              "dr3_count": n_dr3, "neighbours_stage": "neighbours",
                                              "neighbours_count": n_cells},
              resources=res(genx("16G", "00:30:00")), depends_on=("dr3-photometry", "neighbours")),
    ), description="Study 105: DR3-system photometry for every pre-cut DR4 star (read, or bridged for the new "
                   "sources) and the new sources' DR3 neighbours")


if __name__ == "__main__":
    print(__doc__)
