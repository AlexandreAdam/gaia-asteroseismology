"""
Study 111: DR4's own classification of the stars study 108 found not quiet (the eclipsing-binary candidates of study 110
among them): their rows in DR4's variability, non-single-star and alert tables, read on the mirror (2026-12-03).

The quiet sample was cut at RUWE < 1.4, so the clear astrometric binaries are out; what is left (eclipses, outbursts,
blends) is what DR4's other tables may already know: its variability classification and eclipsing-binary models, its
orbits (astrometric, spectroscopic, eclipsing), its science alerts.

   =======  ==================  ===============================================================================
   stage    task                what it does
   =======  ==================  ===============================================================================
   match    mirror-match        ``MATCH_TASKS`` tasks, each a share of the cells that hold the catalogue's stars
                                (pyia's table: no listing), in each table only the files holding some (every column)
   merge    mirror-match-merge  one ``<table>.npz`` per table, ``summary.json`` (rows and stars per table)
   =======  ==================  ===============================================================================

Inputs: ``IDS`` (study 108's 8 775 source_ids, ``data/catalogue_match_ids.npz``, copied to the project's folder on
ceph by Alexandre), and ``TABLES``, the mirror's table directories (absolute; their names from the mirror's listing).
CPU on genx, one core each. Each task takes its share of the DR4 cells that hold the catalogue's stars (pyia's table
of cells, 2026-12-03: no listing) and, in each table, opens only the files whose source_id range holds some (a
bisection on the files' footers), not every file of every cell; each cell it reads is listed once.

Usage (Alexandre; on the laptop, offline):

    gaia-seismo-jobs plan studies/111_dr4_catalogue_match.py --machine rusty
    gaia-seismo-jobs submit dr4-catalogue-match-v0 --context --resources

Then fetch ``dr4-catalogue-match-v0/merge/`` (small) and read with ``python studies/111_dr4_catalogue_match.py --read``.

Reference: the lab notebook (notes/lab_notebook), Chapter A71, "The quiet stars that are not quiet"; the DR4 runbook.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_support as support  # noqa: E402

NAME = "dr4-catalogue-match-v0"
MIRROR = "/mnt/home/gaia/ceph/dr4"
IDS = "catalogue-match/catalogue_match_ids.npz"        # under the project's folder on ceph
TABLES = (              # the mirror's tables (listed 2026-12-03); the classifiers' features and epoch flags left out
    "Variability/VariSummary", "Variability/VariClassifierResult", "Variability/VariEclipsingBinary",
    "Variability/VariMicrolensing", "Variability/VariFlaringStar", "Variability/VariRotationModulation",
    "Variability/VariShortTimescale", "Variability/VariPlanetaryTransit", "Variability/VariLongPeriodVariable",
    "Variability/VariYso", "Variability/VariCompactCompanion",
    "Non-single_stars/NssTwoBodyOrbit", "Non-single_stars/NssMultiplicity", "Non-single_stars/NssAccelerationAstro",
    "Non-single_stars/NssNonLinearSpectro", "Non-single_stars/NssResolvedPair", "Non-single_stars/OpticalPair",
    "Science_Alerts/ScienceAlerts", "Science_Alerts/AlertsMixedinSourceids",
    "All-source/AllSourceFlags",      # DR4's phot_variable_flag/score/best_class, non_single_star, sea_env_flag
)                                     # (added 2026-12-03, Alexandre; 1 788 cells of ~45 MB)
MATCH_TASKS = 16
RES = {"match": {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "02:00:00"},
       "merge": {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "00:20:00"}}


def run(local: bool = False):
    from gaia_asteroseismology.tasks import Run, Stage
    if not TABLES:
        raise ValueError("study 111: TABLES is empty; fill it from the mirror's listing of Variability, "
                         "Non-single_stars and Science_Alerts")
    res = (lambda name: {}) if local else (lambda name: RES[name])
    tables = ",".join(f"{MIRROR}/{t}" for t in TABLES)
    return Run(NAME, (
        Stage("match", "mirror-match", {"ids": IDS, "tables": tables}, count=MATCH_TASKS, resources=res("match")),
        Stage("merge", "mirror-match-merge", {"from_stage": "match", "from_count": MATCH_TASKS},
              resources=res("merge"), depends_on=("match",)),
    ), description="Study 111: the non-quiet stars in DR4's variability, binary and alert tables")


def read(root=support.DATA / "runs" / NAME / "merge"):
    """Each table's matches against study 110's eclipsing-binary candidates and study 108's kinds."""
    summary = json.loads((root / "summary.json").read_text())
    with np.load(support.DATA / "dr4_quiet_outliers.npz") as f:
        kinds = dict(zip(f["source_id"].tolist(), f["kind"].tolist(), strict=True))
    eb = set()
    path = support.DATA / "eb_candidates" / "eb_candidates.npz"
    if path.exists():
        with np.load(path) as f:
            eb = set(f["source_id"].tolist())
    for name in summary:
        with np.load(root / f"{name}.npz") as f:
            sid = set(f["source_id"].tolist())
        by_kind = {}
        for s in sid:
            by_kind[kinds.get(s, "?")] = by_kind.get(kinds.get(s, "?"), 0) + 1
        print(f"{name}: {len(sid)} stars ({summary[name]['rows']} rows); eclipsing candidates among them "
              f"{len(sid & eb)} of {len(eb)}; by kind {by_kind}")
    return summary


if __name__ == "__main__":
    if "--read" in sys.argv[1:]:
        read()
