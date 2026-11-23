"""
Study 49: each DR3 rehearsal giant's prior on A₀ from the dust maps, on rusty (T1.7; lab notebook A34, A43).

The prior (``stars.dust_prior``, A43) reads four maps that live on rusty's ceph, not on the laptop, so it runs there.
Its first star list is the DR3 rehearsal sample (``dr3-rehearsal/sample.npz`` beside the runs: 120 593 giants, the whole
sky, study 41), the stand-in for December 2's list: it measures how long the prior takes per star, checks it end to end
on real positions and parallaxes, and gives the priors that the thermometer's checks on DR3's sample (A34) need.

  prior    four tasks (``dust-prior``): each takes every fourth star; 1 CPU, 32 GB (the maps in memory: Bayestar19's
           samples and Edenhofer's mean and error twice, integrated and not), 2 h. The maps from ``dust_maps/`` beside
           the runs (Bayestar19, Edenhofer 2024, Marshall 2006, SFD in dustmaps' layout); the parallax corrected by
           Lindegren et al. 2021's mean zero point (−0.017 mas) until the per-star correction is wired. Writes
           prior/prior_<i>.npz (~1 MB each).
  summary  one task (``dust-prior-summary``): the shards into summary/dust_prior.npz (sorted by source_id, ~5 MB) and
           summary/summary.json (stars, median prior and width per region): fetched.

Needs on rusty: ``dustmaps`` in the environment (``pip install --no-deps dustmaps==1.0.14``, after checking that
astropy, h5py, healpy, tqdm and progressbar2 import) and the maps under the project's folder
(``mv ~/ceph/dust_maps ~/ceph/gaia-seismo/dust_maps``).

Usage (Alexandre submits; plan on the machine that submits):

    gaia-seismo-jobs plan studies/49_dust_prior_dr3.py --machine <profile>
    gaia-seismo-jobs submit dust-prior-dr3-v0 --context --resources
    gaia-seismo-jobs fetch dust-prior-dr3-v0
"""
from __future__ import annotations

from gaia_asteroseismology.tasks import Run, Stage

NAME = "dust-prior-dr3-v1"            # v0 (2026-11-23): southern stars off the plane NaN (Edenhofer read past its last bin)
STAR_FILE = "dr3-rehearsal/sample.npz"
MAP_DIR = "dust_maps"
ZERO_POINT = "-0.017"                    # mas, Lindegren et al. 2021's mean for DR3 (always stated: a string)
SHARDS = 4
CPU = {"cpus_per_task": 1, "mem": "32G", "time": "02:00:00"}
SUMMARY = {"cpus_per_task": 1, "mem": "8G", "time": "00:15:00"}


def run(local: bool = False) -> Run:
    opts = {"star_file": STAR_FILE, "map_dir": MAP_DIR, "zero_point": ZERO_POINT}
    stages = (Stage("prior", "dust-prior", opts, count=1 if local else SHARDS, resources={} if local else CPU),
              Stage("summary", "dust-prior-summary", {"from_stage": "prior", "from_count": 1 if local else SHARDS},
                    resources={} if local else SUMMARY, depends_on=("prior",)))
    return Run(NAME, stages, description="Study 49: each DR3 rehearsal giant's prior on A0 from the dust maps")


def figures(summary_dir, write_numbers: bool = False):
    import json
    from pathlib import Path
    summary = json.loads((Path(summary_dir) / "summary.json").read_text())
    print(json.dumps(summary, indent=1))
    return summary
