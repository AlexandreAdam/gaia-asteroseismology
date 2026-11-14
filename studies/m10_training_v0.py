"""
M10.3 v0: the first training sets of the amortized pipeline, simulated on the cluster's CPU nodes.

The networks of lab notebook A18 learn from simulated stars with known parameters. These are the first two sets,
drawn before the population-synthesis prior and the hyperprior exist (M10.1b, kept for later): each star's context
(sky position, G, L, T_eff, Gaia DR4 epochs at that position, the noise model, and the default preset's blends,
drift, outliers and unusable rows) comes from the self-challenge's generative model, and its signal from the nested
template's broad training prior (``simulation.template_prior.TemplatePrior``), independent of the star for now.
The run:

  one-mode   10⁶ stars on the slice s = 0 (one mode of any coherence), for experiment 1 of A18: the flow on one
             shape, against the grid; 100 array tasks of 10⁴ stars
  template   10⁶ stars over the whole template (s uniform on [0, 1]), for experiment 2; 100 array tasks of 10⁴ stars

Each task writes a clean-layout ``lightcurves.h5`` and a ``params.h5`` (θ and context) in ``shard_<i>/`` on ceph:
400 files, about 10 GB in all (4.7 kB per star, measured: ~225 rows a star). Nothing comes back by ``fetch``: the training reads the shards where they are (M10.4).

Usage (Alexandre submits):

    gaia-seismo-jobs plan studies/m10_training_v0.py --machine <profile>
    gaia-seismo-jobs submit m10-training-v0 --context --resources
    gaia-seismo-jobs status m10-training-v0

``run(local=True)`` is the same graph with 2 shards of 5 stars, for tests on the laptop.
"""
from gaia_asteroseismology.tasks import Run, Stage

NAME = "m10-training-v0"
N_SHARDS, N_PER_SHARD, SEED = 100, 10_000, 2026

# One core each: a star takes ~4 ms to draw and write (measured), so 10⁴ stars take under a minute; 15 min is the cap.
CPU = {"cpus_per_task": 1, "mem": "8G", "time": "00:15:00"}


def run(local: bool = False) -> Run:
    cpu = {} if local else CPU
    count, n_stars = (2, 5) if local else (N_SHARDS, N_PER_SHARD)
    common = {"n_stars": n_stars, "preset": "default"}
    return Run(NAME, (
        Stage("one-mode", "training-set", {**common, "seed": SEED, "one_mode": True}, count=count, resources=cpu),
        Stage("template", "training-set", {**common, "seed": SEED + 1}, count=count, resources=cpu),
    ), description="M10.3 v0: training sets of the nested template, one-mode slice and whole template")


def figures(summary_dir):
    """Nothing comes back: the training reads the shards on the cluster."""
    print("m10-training-v0 writes training shards on the cluster; there is no summary to draw.")
