"""
Study 95: three variants of production's network, trained alongside it (lab notebook A54, "Does the network need a
different architecture?").

Study 89 and A54's draws figure showed production's network (study 62: seven parameters, the posterior under the
training prior) failing in two ways: on faint stars its draws spread over the whole prior while the population looks at
a narrow window, and on bright stars its draws are wider than the likelihood's peak. Three variants answer it, each with
study 62's architecture, optimizer and checkpointing (so any can be trained on: ``train-more`` stages, ``--init-from``):

  two-d         the head infers only (x, log Δν) = (log ν_c, log c Δν_SR): ``train-posterior --parameters xd``. The
                population needs nothing else; a smaller target, to be sharper, the rest left to the likelihood (the
                grid's integration, or kernels in the other coordinates).
  pop-two-d     the same, conditioned on a population density in (x, log Δν) (``--population``): its centre and widths
                enter the encoder's context, and training draws them around each star's truth (widths log-uniform,
                0.02–0.2 dex in x and 0.01–0.1 dex in log Δν; ``posterior.draw_population``), so the network learns the
                star's posterior under that population: the guidance learnt, not applied.
  pop-seven-d   production's seven parameters, conditioned on the population as pop-two-d.

All three read study 62's library and validation set (``template-head-lsp-gband-v0``, on ceph: the same training lune,
the template with its LSP, G only, T1's domain).

  <variant>  3 tasks, one per variant (``train-posterior --template --lsp --g-only``, 10⁶ steps, checkpoints every 10⁵,
             post-hoc snapshots every 2.5 × 10⁴, study 62's sizes): 1 A100 80 GB, 13 CPUs (12 loader workers), 24 GB, 48 h,
             stopping itself at 47 h with a checkpoint (``--partial-ok``); a ``resubmit`` continues one that did not end.

Expected about 18 hours each (study 62's 4 × 10⁶ steps took about 72; the 2-D heads are cheaper), three at once: about
55 A100-hours and 700 CPU-hours (the loaders); worst case 144 A100-hours. On ceph: per variant 10 checkpoints and 40
snapshots of ~23 MB (~1.2 GB) and its exported ``model_00.eqx``.

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/95_network_variants.py --machine rusty
    gaia-seismo-jobs submit network-variants-v0 --context --resources
"""
from __future__ import annotations

NAME = "network-variants-v0"
SOURCE = "template-head-lsp-gband-v0"                   # study 62's library and validation set
STEPS, CHECKPOINT_EVERY, SNAPSHOT_EVERY = 1_000_000, 100_000, 25_000
MODEL = {"template": True, "lsp": True, "g_only": True}
TRAIN = {**MODEL, "source_run": SOURCE, "library_stage": "library", "validation_stage": "validation-lsp",
         "steps": STEPS, "checkpoint_every": CHECKPOINT_EVERY, "snapshot_every": SNAPSHOT_EVERY, "domain": "t1",
         "max_minutes": 2820.0, "partial_ok": True}
VARIANTS = {"two-d": {"parameters": "xd"}, "pop-two-d": {"parameters": "xd", "population": True},
            "pop-seven-d": {"population": True}}
TRAIN_GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 13, "mem": "24G",
             "time": "48:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


def run():
    from gaia_asteroseismology.tasks import Run, Stage
    return Run(NAME, tuple(Stage(name, "train-posterior", {**TRAIN, **opts}, resources=TRAIN_GPU)
                           for name, opts in VARIANTS.items()),
               description="Study 95: production's network as a 2-D head and conditioned on the population (2-D, 7-D)")
