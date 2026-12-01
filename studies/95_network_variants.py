"""
Study 95: four variants of production's network (lab notebook A54, "Does the network need a different architecture?",
"What study 95 trains").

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
  * **less training below the likelihood's structure**, in two versions:
      v1 (``network-variants-v1``, training since 2026-11-30): the "focused" noise sampling (``--time-sampling
      focused``), λ ~ N(1.5, 3²) truncated to the range, a fifth still uniform: 8 % of draws above λ = 7 instead of
      28 %. Kept running (your call) and judged on its results, though a non-uniform draw risks under-training its
      tails (the high-noise start of every trajectory, the low-noise end).
      v2 (``network-variants-v2``, planned, the fallback if v1's networks are poor): study 62's uniform sampling in λ,
      the diffusion's smallest noise raised from 10⁻⁵ to 1.2 × 10⁻⁴ of the prior's width (``--sigma-zero``), so λ runs
      from −4.9 to 9.0 instead of 11.5: 15 % of the draws above λ = 7. The path is the same straight one, only its end
      moved, and the sampler stops at the same end; a bright star's narrowest peak is about ten times wider than the
      residual noise. It reads v1's library and validation set.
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

**The v2 stream** (since v1 of this study, 2026-11-30; v0, on study 62's stream, cancelled before it trained): every variant
trains on ``calibrated_v2`` (PLAN T1.19 (b)), the inputs DR4 will give and the rehearsal v1 already gives: each star's
own jitter (10⁻⁴–3 × 10⁻³), its fitted value (to 20 %) folded into the errors as the per-star stage does; each row's
error scattered by 25 % and each star's error curve scaled by 0.5–2; each star's own outlier rate (10⁻³–3 × 10⁻²:
heavy-tailed spikes, mis-calibrated transits, another source's flux); the bad epochs' rows kept; each star's blend from
the physical prior. Not yet in it: the LSP prior's lower edge scaling with ν_max (A61's decision, after December 2:
the 300-day edge stays, the capture flag lists the stars at it), and the blend prior's star counts are provisional
(register row F5). So v1 drew its own validation set on the same stream, and v2 reads it (``SOURCE``):

  library      ``epoch-library``, study 62's (10⁵ positions, the same seed: the same sky and the same lunes). genx,
               1 CPU, 8 GB, 30 min.
  validation   10 tasks (``training-set --preset calibrated_v2 --lsp --g-only``): 10⁴ validation-lune stars each.
               genx, 1 CPU, 8 GB, 30 min.

  <variant>  4 stages, one task each (``train-posterior --template --lsp --g-only``, 5 × 10⁵ steps, checkpoints every 5 × 10⁴,
             post-hoc snapshots every 1.25 × 10⁴, study 62's sizes): 1 A100 80 GB, 13 CPUs (12 loader workers), 24 GB, 24 h,
             stopping itself at 23 h with a checkpoint (``--partial-ok``); a ``resubmit`` continues one that did not end.

Expected about 12 hours each (study 62's 4 × 10⁶ steps took about 72; the periodogram adds an estimated 10–30 % a
step: three type-1 NUFFTs a star on the GPU, about 5 times faster than the direct sums on a CPU; the 2-D heads are
cheaper), four at once: about 50 A100-hours
and 650 CPU-hours (the loaders); worst case 96 A100-hours (the 24-hour limit). 5 × 10⁵ steps (your call, 2026-11-30):
study 90 found production's network as good at 5 × 10⁵ as at 4 × 10⁶ for the law; the checkpoints let any variant be
trained further. On ceph: per variant 10 checkpoints and 40 snapshots of ~25 MB (~1.3 GB) and its exported
``model_00.eqx``; the library (~100 MB) and the validation set (10 shards, ~400 MB).

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/95_network_variants.py --machine rusty
    gaia-seismo-jobs submit network-variants-v2 --context --resources
"""
from __future__ import annotations

NAME = "network-variants-v2"            # the fallback (module docstring): v1, the "focused" noise sampling, is training
                                        # (submitted from this file at 4125195); v0 (study 62's stream) was cancelled
SOURCE = "network-variants-v1"                          # v1's library and v2 validation set, already on ceph
N_POSITIONS, N_SHARDS, N_PER_SHARD, SEED = 100_000, 10, 10_000, 2026        # study 62's
PRESET = "calibrated_v2"
SIGMA_ZERO = 1.2e-4             # the diffusion's smallest noise: λ up to 9.0 (study 62: 10⁻⁵, λ up to 11.5)
STEPS, CHECKPOINT_EVERY, SNAPSHOT_EVERY = 500_000, 50_000, 12_500
MODEL = {"template": True, "lsp": True, "g_only": True}
MODEL_SET = {"lsp": True, "g_only": True}               # training-set's options (the template is its default)
TRAIN = {**MODEL, "source_run": SOURCE, "library_stage": "library", "validation_stage": "validation", "preset": PRESET,
         "steps": STEPS, "checkpoint_every": CHECKPOINT_EVERY, "snapshot_every": SNAPSHOT_EVERY, "domain": "t1",
         "max_minutes": 1380.0, "partial_ok": True, "periodogram": 8, "sigma_zero": SIGMA_ZERO}
VARIANTS = {"seven-d": {}, "two-d": {"parameters": "xd"}, "pop-two-d": {"parameters": "xd", "population": True},
            "pop-seven-d": {"population": True}}
TRAIN_GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 13, "mem": "24G",
             "time": "24:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


GENX = {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "00:30:00"}


def run():
    from gaia_asteroseismology.tasks import Run, Stage
    own = SOURCE == NAME                       # the data drawn in this run, or read from the run that drew them
    data = (Stage("library", "epoch-library", {"n_positions": N_POSITIONS, "seed": SEED}, resources=GENX),
            Stage("validation", "training-set", {"n_stars": N_PER_SHARD, "seed": SEED + 101, "split": "validation",
                                                 "library_stage": "library", "preset": PRESET, **MODEL_SET},
                  count=N_SHARDS, resources=GENX, depends_on=("library",))) if own else ()
    return Run(NAME, data + tuple(Stage(name, "train-posterior", {**TRAIN, **opts}, resources=TRAIN_GPU,
                                        depends_on=("library", "validation") if own else ())
                                  for name, opts in VARIANTS.items()),
               description="Study 95: production's network with the periodogram's peaks and the noise range ending "
                                       "where the likelihood's structure does; as a 2-D head; conditioned on the "
                                       "population (2-D, 7-D)")
