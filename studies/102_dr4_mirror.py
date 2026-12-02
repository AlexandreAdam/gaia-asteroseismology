"""
Study 102: DR4's sample from the Gaia mirror on rusty, every step a Slurm job (runbook D0; decided 2026-12-01: the
whole DR4 mirror is on rusty, so nothing is downloaded; it replaces study 81's archive queries and study 82's DataLink
fetch).

The mirror's paths are given when the run is planned, from the environment of the machine that plans it:
``GAIA_DR4_MIRROR`` the mirror's root (absolute), its tables under it as ``gaia_source/``, ``astrophysical_parameters/``,
``dr3_neighbourhood/``, ``epoch_photometry/`` and ``commanded_scan_law/`` unless ``GAIA_DR4_MIRROR_GAIA_SOURCE``,
``…_ASTROPHYSICAL_PARAMETERS``, ``…_NEIGHBOURHOOD``, ``…_EPOCHS``, ``…_SCAN_LAW`` give another (absolute) path. Each file
of a table covers a range of HEALPix pixels named in the file name, as Gaia's bulk download is
(``observations.gaia_mirror``); ``GAIA_DR4_MIRROR_LEVEL`` is that level (8 by default, DR3's).

**First, the check** (``GAIA_DR4_MIRROR_STEP=check``; run ``dr4-mirror-check-v0``, one genx task, minutes): the first
file of each table read, its columns checked against what the extraction needs (``mirror-check``), ``check.json`` with
each table's file count, first and last names, rows and size of a file, and every column, to size the run and adapt the
reader if the layout is not the bulk download's.

**Then the run ``dr4-mirror-v0``** (``tasks.dr4_mirror``):

   ===========  ================  ==============================================================================
   stage        task              what it does
   ===========  ================  ==============================================================================
   extract      mirror-extract    ``EXTRACT_TASKS`` tasks, each gaia_source's files i, i + N, …: study 50's query
                                  cuts and the DR4 pre-cut in DR4 itself (SFD's A₀ from ``dust_maps``, zero point
                                  ``ZERO_POINT``), the quiet stars thinned to ``QUIET_SHARE``, their astrophysical
                                  parameters and DR3 counterparts, their epochs from the files over the same pixels
   merge        mirror-merge      ``sources.npz``, ``precut.npz``, ``quiet_sources.npz``, the counts
   scan-law     mirror-scan-law   the commanded scan law, one sample in 10 minutes, ``scan_law.npz``
   ===========  ================  ==============================================================================

3 jobs (≤ 50), ``EXTRACT_TASKS`` + 2 array tasks (≤ 500 submitted). Every task ``genx``, one core: reading and
filtering files is one core's work, and ceph serves large sequential reads well. At most 50 run at once (genx's
per-user limit), so the extract runs in about ⌈N / 50⌉ waves. **Sizes are provisional** until the check: per task
16 GB and 6 hours (the extract), 64 GB and 2 hours (the merge: ~5 × 10⁶ rows of the list after the query cuts),
16 GB and 1 hour (the scan law); worst case ~1550 CPU-hours (``EXTRACT_TASKS`` × 6 h). After the check, a file's
size and rows give the read rate to resize them.

**On ceph** (under the project folder, ``dr4-mirror-v0/``): ``extract/`` holds per task ``rows_<i>.npz`` (tens of MB),
``list/batch_<i>.npz`` and ``quiet/batch_<i>.npz`` (the epochs: ~45 GB for 10⁶ pre-cut stars and ~14 GB for 3 × 10⁵
quiet ones in all, about 180 and 55 MB a batch) and ``summary_<i>.json``: 4 × 256 files over three directories;
``merge/`` four files (~2 GB); ``scan-law/`` one. The mirror is only read; each task lists each table's directory once.

**What the campaign reads** (study 83): ``dr4-mirror-v0/merge/precut.npz`` (the sources: DR4's rows with the
astrophysical parameters, ``dr3_source_id`` for the thermometer's DR3 photometry, ``a0_sfd``, ``m_g_bright``),
``…/merge/quiet_sources.npz``, ``…/scan-law/scan_law.npz``, and the raw batches ``…/extract/list`` and ``…/extract/quiet``
(``batch_<i>.npz``, ``EXTRACT_TASKS`` of each, read by ``epochs-to-clean``).

Usage (Alexandre, on rusty; ``GAIA_SEISMO_ROOT`` the project folder on ceph):

    export GAIA_DR4_MIRROR=/path/to/the/dr4/mirror
    GAIA_DR4_MIRROR_STEP=check gaia-seismo-jobs plan studies/102_dr4_mirror.py --machine rusty
    gaia-seismo-jobs submit dr4-mirror-check-v0 --context --resources
    gaia-seismo-jobs plan studies/102_dr4_mirror.py --machine rusty                 # after the check is read
    gaia-seismo-jobs submit dr4-mirror-v0 --context --resources

**The tables locked on 2026-12-02** (the astrophysical parameters and the commanded scan law, unreadable to us on the
mirror): the extraction runs with ``GAIA_DR4_MIRROR_WITHOUT=astrophysical_parameters,scan_law`` (their columns NaN, no
scan-law stage); once readable, the late step (``GAIA_DR4_MIRROR_STEP=late``, run ``dr4-mirror-late-v0``, ``late``):
``ap`` (256 genx tasks, 8 GB, 2 hours: extract task i's pre-cut stars, the same cells of ApXp, ApRvs and ApChem),
``ap-merge`` (32 GB, 1 hour: ``ap-merge/precut.npz``, the pre-cut file with them filled, which study 83 reads) and
``scan-law``; a table still locked is left out again with ``GAIA_DR4_MIRROR_WITHOUT``.

    GAIA_DR4_MIRROR_STEP=late gaia-seismo-jobs plan studies/102_dr4_mirror.py --machine rusty
    gaia-seismo-jobs submit dr4-mirror-late-v0 --context --resources
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from gaia_asteroseismology.tasks import Run, Stage  # noqa: E402

NAME = "dr4-mirror-v0"
CHECK_NAME = "dr4-mirror-check-v0"
SLIM_AP_NAME = "dr4-mirror-slim-ap-v0"   # the late file's parameter columns for the HR diagram (STEP=slim-ap), to fetch
SLIM_AP_COLUMNS = ("source_id", "phot_g_mean_mag", "teff_gspphot", "logg_gspphot", "lum_flame", "mh_gspphot",
                   "mh_gspspec", "dr3_match", "g_change_dr3")
SLIM_THERMO_NAME = "dr4-thermometer-slim-v0"   # the thermometer's columns but the covariances (STEP=slim-thermo)
SLIM_THERMO_COLUMNS = ("source_id", "ell", "tau", "feh", "feh_measured", "feh_source", "teff", "teff_sd", "a0", "chi2",
                       "n_bands", "status")
THERMOMETER = "dr4-thermometer-v1/thermo-summary/thermometer.npz"   # study 83's, no GSP-Phot (its own slim stage)
SLIM_NAME = "dr4-mirror-slim-v0"   # the pre-cut's columns for the figures (GAIA_DR4_MIRROR_STEP=slim), to fetch
QUIET_NAME = "dr4-mirror-quiet-v0"  # the quiet stars again at QUIET_SHARE_RERUN, their epochs only (2026-12-02)
QUIET_SHARE_RERUN = 0.09            # ~3.1e5 of DR4's 3.43e6 quiet candidates (0.06 gave 206 601); a superset of 0.06's
LATE_NAME = "dr4-mirror-late-v0"
NEW_SOURCES = "dr4-new-sources-v0/bridge"   # study 105's: the DR3 identity by position and the change of mean G   # the tables locked on 2026-12-02 (astrophysical parameters, scan law), read later
EXTRACT_TASKS = 256
ZERO_POINT = "0.0"            # mas, stated (register C2), as study 82's
QUIET_SHARE = 0.06            # of the quiet candidates (tasks.dr4_mirror.QUIET_SHARE): ~3 × 10⁵ at DR3's count
LIST_FILE = "december-list-refine-v0/summary/list.npz"   # study 50's DR3 list: the thermometer's DR3 photometry
# the Flatiron mirror's folders (ESA's DR4 bulk layout, surveyed 2026-12-02): GaiaSource/ is not readable to us, so the
# sources are its All-source tables joined (tasks.dr4_mirror.DR4_ALIASES); several tables a role, comma-separated
TABLES = {"gaia_source": "All-source/AllSourceAstrometry,All-source/AllSourcePhotometry,All-source/AllSourceFlags",
          "astrophysical_parameters": "Astrophysical_parameters/ApXp,Astrophysical_parameters/ApRvs,"
                                      "Astrophysical_parameters/ApChem",
          "neighbourhood": "Cross_match/Dr3Neighbourhood", "epochs": "Photometry/EpochPhotometry",
          "scan_law": "Auxiliary/CommandedScanLaw"}


# tables the extraction can go without (GAIA_DR4_MIRROR_WITHOUT, 2026-12-02: unreadable to us on the mirror): the
# astrophysical parameters' columns are then NaN, the scan law's stage left out; both are added when readable
OPTIONAL = {"astrophysical_parameters", "scan_law"}


def genx(mem: str, time: str) -> dict:
    return {"partition": "genx", "cpus_per_task": 1, "mem": mem, "time": time,
            "environment": {"OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}}


RES = {"check": genx("16G", "01:00:00"), "extract": genx("16G", "06:00:00"), "merge": genx("64G", "02:00:00"),
       "scan": genx("16G", "01:00:00"), "ap": genx("8G", "02:00:00"), "ap-merge": genx("32G", "01:00:00"),
       "slim": genx("16G", "00:20:00")}


def mirror_paths(env=None) -> dict:
    """The tables' directories (module docstring), from the environment; raises without ``GAIA_DR4_MIRROR``."""
    env = os.environ if env is None else env
    root = env.get("GAIA_DR4_MIRROR", "")
    out = {}
    without = {t.strip() for t in env.get("GAIA_DR4_MIRROR_WITHOUT", "").split(",") if t.strip()}
    if without - OPTIONAL:
        raise ValueError(f"GAIA_DR4_MIRROR_WITHOUT: only {sorted(OPTIONAL)} can be left out, not {sorted(without - OPTIONAL)}")
    for key, sub in TABLES.items():
        if key in without:                            # left out (unreadable on the mirror): joined later
            out[key] = ""
            continue
        given = env.get(f"GAIA_DR4_MIRROR_{key.upper()}", "")
        if not given and not root:
            raise ValueError("GAIA_DR4_MIRROR (the mirror's root) is not set: the run needs the mirror's paths")
        parts = [p.strip() for p in (given or ",".join(str(Path(root) / x) for x in sub.split(","))).split(",")]
        for path in parts:
            if not Path(path).is_absolute():
                raise ValueError(f"{path}: the mirror's paths must be absolute (the cluster's)")
        out[key] = ",".join(parts)
    return out


def run(local: bool = False, env=None) -> Run:
    """The check (``GAIA_DR4_MIRROR_STEP=check``) or the extraction (module docstring); ``local``: the tests' run."""
    env = os.environ if env is None else env
    paths = mirror_paths(env)
    res = (lambda name: {}) if local else (lambda name: RES[name])
    if env.get("GAIA_DR4_MIRROR_STEP", "") == "slim":       # the figures' columns of the merge's files (~150 MB)
        return Run(SLIM_NAME, (Stage("slim", "mirror-slim", {"source": f"{NAME}/merge/precut.npz"},
                                     resources=res("slim")),),
                   description="Study 102: the pre-cut's columns for the D0 figures, to fetch")
    if env.get("GAIA_DR4_MIRROR_STEP", "") == "slim-thermo":   # the thermometer's file without the covariances
        return Run(SLIM_THERMO_NAME, (Stage("slim", "mirror-slim", {"source": env.get("DR4_THERMOMETER", THERMOMETER),
                                                                    "columns": ",".join(SLIM_THERMO_COLUMNS),
                                                                    "name": "thermometer.npz"},
                                            resources=res("slim")),),
                   description="Study 102: the thermometer's columns (no covariances) for the book, to fetch")
    if env.get("GAIA_DR4_MIRROR_STEP", "") == "slim-ap":    # DR4's parameters of the pre-cut stars (~80 MB)
        return Run(SLIM_AP_NAME, (Stage("slim", "mirror-slim", {"source": f"{LATE_NAME}/ap-merge/precut.npz",
                                                                "columns": ",".join(SLIM_AP_COLUMNS)},
                                        resources=res("slim")),),
                   description="Study 102: the pre-cut stars' DR4 parameters for the HR diagram, to fetch")
    if env.get("GAIA_DR4_MIRROR_STEP", "") == "check":
        return Run(CHECK_NAME, (Stage("check", "mirror-check", paths, resources=res("check")),),
                   description="Study 102: the Gaia DR4 mirror's tables checked before the extraction")
    level = int(env.get("GAIA_DR4_MIRROR_LEVEL", "8"))
    tasks = int(env.get("GAIA_DR4_MIRROR_TASKS", EXTRACT_TASKS))
    if env.get("GAIA_DR4_MIRROR_STEP", "") == "late":
        return late(paths, tasks, res)
    extract = {k: v for k, v in paths.items() if k != "scan_law"}
    extract.update({"map_dir": "dust_maps", "zero_point": ZERO_POINT, "quiet_share": QUIET_SHARE, "level": level})
    if env.get("GAIA_DR4_MIRROR_STEP", "") == "quiet":      # the quiet stars only, at the rerun's share
        quiet = {**extract, "astrophysical_parameters": "", "quiet_share": QUIET_SHARE_RERUN, "quiet_only": True}
        return Run(QUIET_NAME, (
            Stage("extract", "mirror-extract", quiet, count=tasks, resources=res("extract")),
            Stage("merge", "mirror-merge", {"from_stage": "extract", "from_count": tasks}, resources=res("merge"),
                  depends_on=("extract",)),
        ), description=f"Study 102: the quiet stars again at {QUIET_SHARE_RERUN} of the candidates, their epochs only")
    stages = [Stage("extract", "mirror-extract", extract, count=tasks, resources=res("extract")),
              Stage("merge", "mirror-merge", {"from_stage": "extract", "from_count": tasks,
                                              **({} if local else {"list_file": LIST_FILE})},
                    resources=res("merge"), depends_on=("extract",))]
    if paths["scan_law"]:
        stages.append(Stage("scan-law", "mirror-scan-law", {"scan_law": paths["scan_law"]}, resources=res("scan")))
    return Run(NAME, tuple(stages),
               description="Study 102: DR4's sample from the Gaia mirror (the cuts, the stars' rows and epochs, the scan law)")


def late(paths: dict, tasks: int, res) -> Run:
    """The tables left out of ``dr4-mirror-v0`` (``GAIA_DR4_MIRROR_WITHOUT``) once readable (``GAIA_DR4_MIRROR_STEP=late``,
    run ``dr4-mirror-late-v0``): ``ap`` (task i: extract task i's pre-cut stars, the same cells of the astrophysical
    parameters' tables; as many tasks as the extract, ``GAIA_DR4_MIRROR_TASKS`` the same), ``ap-merge`` (the pre-cut file
    with them filled: ``dr4-mirror-late-v0/ap-merge/precut.npz``, what the campaign reads) and ``scan-law``. A table
    still left out leaves out its stages."""
    stages = []
    if paths["astrophysical_parameters"]:
        stages += [Stage("ap", "mirror-ap", {"gaia_source": paths["gaia_source"],
                                             "astrophysical_parameters": paths["astrophysical_parameters"],
                                             "from_stage": f"{NAME}/extract"}, count=tasks, resources=res("ap")),
                   Stage("ap-merge", "mirror-ap-merge", {"from_stage": "ap", "from_count": tasks,
                                                         "precut": f"{NAME}/merge/precut.npz",
                                                         "new_sources": NEW_SOURCES},
                         resources=res("ap-merge"), depends_on=("ap",))]
    if paths["scan_law"]:
        stages.append(Stage("scan-law", "mirror-scan-law", {"scan_law": paths["scan_law"]}, resources=res("scan")))
    if not stages:
        raise ValueError("the late step with both tables left out has nothing to do")
    return Run(LATE_NAME, tuple(stages), description="Study 102: the astrophysical parameters and the scan law, read "
                                                     "after the extraction (locked on the mirror on 2026-12-02)")


if __name__ == "__main__":
    print(__doc__)
