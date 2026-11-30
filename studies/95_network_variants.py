"""
Study 95: three variants of production's network, trained alongside it (lab notebook A54, "Does the network need a
different architecture?").

Study 89 and A54's draws figure showed production's network (study 62: the posterior under the training prior)
failing in two ways: on faint stars its draws spread over the whole prior while the population looks at a narrow
window, and on bright stars its draws are wider than the likelihood's peak. Study 90 (A54, Figure bp06) then showed that
neither longer training nor a finer integration helps: the methods' bias and effective sample are flat from 5 × 10⁵
to 4 × 10⁶ steps; the validation loss per noise level is at the ε loss's floor at low noise from the start (no
structure there to learn) and still learning, slowly, at the alias comb's scale.

Every variant here therefore carries two changes from study 62 (2026-11-30):
  * **the periodogram's peaks** (``--periodogram 8``): the 8 highest peaks of each star's Lomb–Scargle periodogram,
    computed in the network from the rows the likelihood sees, in the encoder's context and straight to the head as
    Fourier features of log ν at scales from 10⁻³ to 1 dex (a student's suggestion: conditioning the head on the
    periodogram improved results dramatically; the comb handed to the network instead of inferred);
  * **the focused noise schedule** (``--time-sampling focused``): the training's noise levels drawn mostly where the
    posteriors have structure (λ ~ N(1.5, 3²) truncated, a fifth still uniform), 8 % of draws above λ = 7 instead of
    28 %, the sampler's range unchanged.
Each with study 62's architecture otherwise, its optimizer and checkpointing (so any can be trained on: ``train-more``
stages, ``--init-from``):

  seven-d       production's parameters with only the two changes: the direct comparison with study 62.
  two-d         the head infers only (x, log Δν) = (log ν_c, log c Δν_SR): ``--parameters xd``. The population needs
                nothing else; a smaller target, to be sharper, the rest left to the likelihood (the grid's
                integration, or kernels in the other coordinates).
  pop-two-d     the same, conditioned on a population density in (x, log Δν) (``--population``): its centre and widths
                enter the encoder's context, and training draws them around each star's truth (widths log-uniform,
                0.02–0.2 dex in x and 0.01–0.1 dex in log Δν; ``posterior.draw_population``), so the network learns the
                star's posterior under that population: the guidance learnt, not applied.
  pop-seven-d   production's parameters, conditioned on the population as pop-two-d.

All three read study 62's library and validation set (``template-head-lsp-gband-v0``, on ceph: the same training lune,
the template with its LSP, G only, T1's domain).

  <variant>  4 stages, one task each (``train-posterior --template --lsp --g-only``, 5 × 10⁵ steps, checkpoints every 5 × 10⁴,
             post-hoc snapshots every 1.25 × 10⁴, study 62's sizes): 1 A100 80 GB, 13 CPUs (12 loader workers), 24 GB, 24 h,
             stopping itself at 23 h with a checkpoint (``--partial-ok``); a ``resubmit`` continues one that did not end.

Expected about 12 hours each (study 62's 4 × 10⁶ steps took about 72; the periodogram adds an estimated 10–30 % a
step: three type-1 NUFFTs a star on the GPU, about 5 times faster than the direct sums on a CPU; the 2-D heads are
cheaper), four at once: about 50 A100-hours
and 650 CPU-hours (the loaders); worst case 96 A100-hours (the 24-hour limit). 5 × 10⁵ steps (your call, 2026-11-30):
study 90 found production's network as good at 5 × 10⁵ as at 4 × 10⁶ for the law; the checkpoints let any variant be
trained further. On ceph: per variant 10 checkpoints and 40 snapshots of ~25 MB (~1.3 GB) and its exported
``model_00.eqx``.

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/95_network_variants.py --machine rusty
    gaia-seismo-jobs submit network-variants-v0 --context --resources
"""
from __future__ import annotations

NAME = "network-variants-v0"
SOURCE = "template-head-lsp-gband-v0"                   # study 62's library and validation set
STEPS, CHECKPOINT_EVERY, SNAPSHOT_EVERY = 500_000, 50_000, 12_500
MODEL = {"template": True, "lsp": True, "g_only": True}
TRAIN = {**MODEL, "source_run": SOURCE, "library_stage": "library", "validation_stage": "validation-lsp",
         "steps": STEPS, "checkpoint_every": CHECKPOINT_EVERY, "snapshot_every": SNAPSHOT_EVERY, "domain": "t1",
         "max_minutes": 1380.0, "partial_ok": True, "periodogram": 8, "time_sampling": "focused"}
VARIANTS = {"seven-d": {}, "two-d": {"parameters": "xd"}, "pop-two-d": {"parameters": "xd", "population": True},
            "pop-seven-d": {"population": True}}
TRAIN_GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 13, "mem": "24G",
             "time": "24:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


def run():
    from gaia_asteroseismology.tasks import Run, Stage
    return Run(NAME, tuple(Stage(name, "train-posterior", {**TRAIN, **opts}, resources=TRAIN_GPU)
                           for name, opts in VARIANTS.items()),
               description="Study 95: production's network with the periodogram's peaks and a focused noise "
                                       "schedule; as a 2-D head; conditioned on the population (2-D, 7-D)")
