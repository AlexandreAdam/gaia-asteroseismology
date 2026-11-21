"""
Study 42, the cross-match: study 41's DR3 giant sample matched to study 42's bright AllWISE catalogue (lab notebook A34).

Study 42 staged the bright AllWISE sources (with their 2MASS J, H, K_s) on ceph, in 96 blocks
(``infrared-catalogue-v0/allwise/``). Here every star of the DR3 sample (``dr3-rehearsal/sample.npz`` beside the runs,
copied from the laptop's ``data/dr3_rehearsal/``: 120 593 giants, the whole sky) takes the nearest AllWISE source
within 1.5″ at AllWISE's epoch (``observations.infrared.crossmatch``), with its bands. The whole-sky sample needs
every block in memory at once, too much for a login node (killed, 2026-11-21): hence a job.

  summary   one task (``infrared-match``): 1 CPU, 32 GB, 1 h. Reads the 96 blocks and the sample; writes
            summary/match.npz (per star: the match's index, separation, sources within the radius, and the
            AllWISE columns prefixed ``wise_``; ~30 MB), which ``fetch`` brings back.

Usage:

    gaia-seismo-jobs plan studies/42_infrared_match_dr3.py --machine <profile>
    gaia-seismo-jobs submit infrared-match-dr3-v0 --context --resources
"""
from __future__ import annotations

from gaia_asteroseismology.tasks import Run, Stage

NAME = "infrared-match-dr3-v0"
CATALOGUE_RUN = "infrared-catalogue-v0"
GAIA_FILE = "dr3-rehearsal/sample.npz"           # under the project's folder of the results root, beside the runs
N_BLOCKS = 96
CPU = {"cpus_per_task": 1, "mem": "32G", "time": "01:00:00"}


def run(local: bool = False) -> Run:
    opts = {"gaia_file": GAIA_FILE, "catalogue_run": CATALOGUE_RUN, "catalogue_stage": "allwise",
            "n_blocks": 3 if local else N_BLOCKS}
    return Run(NAME, (Stage("summary", "infrared-match", opts, resources={} if local else CPU),),
               description="Study 42: the DR3 sample matched to the bright AllWISE catalogue")


if __name__ == "__main__":
    print(__doc__)
