"""
Study 120: DR4's radial velocities and binary tables for the eclipse candidates, read on the mirror (2026-12-03).

#51 is an F-type main-sequence star (DR3's parallax, GSP-Phot, FLAME; study 113) eclipsed every 9.2196 d by a companion
TESS puts at about 0.3 R☉ (study 116): an M dwarf, which would swing the F star's radial velocity by

    K₁ = (2π G M☉ / P)^⅓ M₂ / (M₁ + M₂)^⅔ ≈ 22 km/s        (circular, edge-on; masses in M☉)

every orbit. DR3 gives no velocity scatter at its G_RVS (12.3, above DR3's limit of 12). DR4's own tables say more:
its source table's radial velocity and scatter, its non-single-star solutions (an SB1 orbit would give K₁ and the mass
function f(M) = P K₁³ / 2πG = (M₂ sin i)³ / (M₁ + M₂)², with sin i ≈ 1 for an eclipsing binary, hence M₂), its flags,
its eclipsing-binary and variability tables, and its epoch radial velocities where the mirror holds them
(``EPOCH_RV``). The same for every shortlisted candidate (#15's DR3 velocity varied by 45 km/s), HS Cet and #362
(ASAS-SN's detached eclipsing binary): 36 source_ids (``stars``) named in the bundle itself.

   =======  ==================  ===============================================================================
   stage    task                what it does
   =======  ==================  ===============================================================================
   match    mirror-match        ``MATCH_TASKS`` tasks, each a share of the DR4 cells holding the stars (pyia's
                                table: no listing); in each table only the files holding some (every column)
   merge    mirror-match-merge  one ``<table>.npz`` per table, ``summary.json`` (rows and stars per table)
   =======  ==================  ===============================================================================

CPU on genx, one core each (study 111's task and tables; 36 stars in 35 of DR4's 1 788 cells, ~one file a cell
and table). Writes ~1 MB on ceph (``MATCH_TASKS`` shards, one merged file a table).

Usage (Alexandre; on the laptop, offline):

    gaia-seismo-jobs plan studies/120_eb_dr4_rv.py --machine rusty
    gaia-seismo-jobs submit dr4-eb-rv-v0 --context --resources

Then fetch ``dr4-eb-rv-v0/merge/`` (small) and read with ``python studies/120_eb_dr4_rv.py --read``.

Reference: the lab notebook (notes/lab_notebook), Chapter A72, "The eclipse candidates"; the DR4 book's section "The
eclipse candidates".
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_support as support  # noqa: E402

_spec = importlib.util.spec_from_file_location("eb_known", Path(__file__).resolve().parent / "113_eb_known.py")
known = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(known)

NAME = "dr4-eb-rv-v0"
MIRROR = "/mnt/home/gaia/ceph/dr4"
EPOCH_RV = ""           # the mirror's epoch radial-velocity table, relative to MIRROR: from Alexandre's listing
TABLES = (              # the mirror's tables (study 111's listing, 2026-12-03; GaiaSource seen the same day)
    "GaiaSource",                                       # DR4's radial velocity, its scatter, the RVS transits
    "All-source/AllSourceFlags",                        # non_single_star, phot_variable_flag, sea_env_flag
    "Non-single_stars/NssTwoBodyOrbit", "Non-single_stars/NssMultiplicity", "Non-single_stars/NssNonLinearSpectro",
    "Variability/VariSummary", "Variability/VariClassifierResult", "Variability/VariEclipsingBinary",
)
MATCH_TASKS = 4
RES = {"match": {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "01:00:00"},
       "merge": {"partition": "genx", "cpus_per_task": 1, "mem": "4G", "time": "00:15:00"}}
ASASSN_EA = 736661662350315648                          # #362: ASAS-SN's EA, P = 11.21 d (study 113)


def stars() -> np.ndarray:
    """The shortlist (study 113), the eclipsing binaries (HS Cet, #15, #51, #4) and #362, as DR4 source_ids."""
    c = known.candidates()
    pick, _ = known.shortlist(c)
    return np.unique(np.r_[c["source_id"][pick], np.asarray(known.ECLIPSING, np.int64), ASASSN_EA]).astype(np.int64)


def tables() -> tuple[str, ...]:
    return (*TABLES, EPOCH_RV) if EPOCH_RV else TABLES


def run(local: bool = False):
    from gaia_asteroseismology.tasks import Run, Stage
    res = (lambda name: {}) if local else (lambda name: RES[name])
    ids = ",".join(str(x) for x in stars())
    paths = ",".join(f"{MIRROR}/{t}" for t in tables())
    return Run(NAME, (
        Stage("match", "mirror-match", {"source_ids": ids, "tables": paths}, count=MATCH_TASKS, resources=res("match")),
        Stage("merge", "mirror-match-merge", {"from_stage": "match", "from_count": MATCH_TASKS},
              resources=res("merge"), depends_on=("match",)),
    ), description="Study 120: DR4's radial velocities and binary tables for the eclipse candidates")


RV_WORDS = ("radial_velocity", "rv_")                   # GaiaSource's velocity columns, by name


def read(root=support.DATA / "runs" / NAME / "merge") -> dict:
    """Each table's rows for the named binaries; GaiaSource's velocity columns for each eclipsing binary."""
    summary = json.loads((root / "summary.json").read_text())
    c = known.candidates()
    rank = dict(zip(c["source_id"].tolist(), c["rank"].tolist(), strict=True))
    out = {}
    for name in summary:
        with np.load(root / f"{name}.npz", allow_pickle=False) as f:
            out[name] = {k: f[k] for k in f.files}
        sid = out[name].get("source_id", np.zeros(0, np.int64))
        named = sorted(rank.get(int(s), -1) for s in np.unique(sid) if int(s) in (*known.ECLIPSING, ASASSN_EA))
        print(f"{name}: {summary[name]['rows']} rows, {summary[name]['stars']} stars; named: {named}")
    src = out.get("GaiaSource", {})
    for sid in (*known.ECLIPSING, ASASSN_EA):
        at = np.flatnonzero(src.get("source_id", np.zeros(0, np.int64)) == sid)
        cols = {k: src[k][at[0]] for k in src if at.size and any(w in k for w in RV_WORDS)}
        print(f"#{rank.get(sid, '?')} GaiaSource:", cols if at.size else "no row")
    return out


if __name__ == "__main__":
    if "--read" in sys.argv[1:]:
        read()
