"""
Study 119: the network retrained for DR4, both networks, unguided and population-conditioned (PLAN T1.22 (e); the model
book's "The network's configuration"; the DR4 runbook's "The network for DR4").

On DR4's bright pilot (study 118) study 62's network flagged 94 % of 855 stars: its proposals missed the likelihood by
1–2 dex in σ_L and Q, and DR4's bright stars have posteriors three times narrower in ν_max than the rehearsal's faint
ones. The causes this run removes (decided 2026-12-03):

* **The star's context**: the network read G, BP−RP, L and T_eff, which carry no information on θ in training (the
  training prior holds no scaling relation) and lie off its range on DR4 (L 100–1 300 L☉ against 290–26 000), and the
  sky position, which adds nothing the rows' Δt and ψ do not give. Now ``--context rows``: the star token reads the
  number of rows alone. The band flags, constant in a G-only network, leave the tokens (``--no-band-flags``).
* **The noise**: the v2 stream's rows had errors near 2.3 ppt (the simulator's DR3 error curve, 1.84 ppt, times 0.5–2,
  with the jitter); DR4's giants carry 0.5 ppt reported and 0.7 ppt jitter, ~0.9 ppt together. The v3 stream
  (``calibrated_v3``) scales the curve by 0.15–1.2: median 1.3 ppt, 5th percentile 0.47.
* **The scan-angle signal**: every star also gets the instrument's ψ harmonics, τ from the quiet stars' scale mixture
  (study 109: 0, 0.3, 1, 3, 10 ppt at 0.703, 0.229, 0.061, 0.005, 0.002), beside its physical blend.

Kept from study 95 v1, the variants study 99 judged best (``pop-seven-d``: the law's bias below the gold references'
floor, ~3× production's effective draws): the periodogram's 8 peaks, the "focused" noise sampling, σ₀ = 10⁻⁵, study 62's
architecture (encoder 128 × 4, head 512 × 4), its optimizer, T1's domain, the template with its LSP on G rows, the LSP
prior's ranges unchanged (σ_L 10⁻⁴–0.5, P_L 300–2 000 d, Q_L 1–30: the σ_L gap read as the S/N's).

Stages:
  library      ``epoch-library``, study 62's (10⁵ positions, the same seed: the same sky and lunes). genx, 1 CPU, 8 GB,
               30 min. Writes library/ (~100 MB).
  validation   10 tasks (``training-set --preset calibrated_v3 --lsp --g-only``): 10⁴ validation-lune stars each.
               genx, 1 CPU, 8 GB, 30 min. Writes validation/shard_<i> (~40 MB each).
  unguided     ``train-posterior``, the 7-D network under the training prior (study 62's role: the proposal of NPE-IS).
  conditioned  the same, conditioned on a population in (x, log Δν) (``--population``; study 95's ``pop-seven-d``: the
               guided arm and the EM loop, study 115).
  Each training: 5 × 10⁵ steps, checkpoints every 5 × 10⁴, post-hoc snapshots every 1.25 × 10⁴; 1 A100 80 GB, 25 CPUs
  (24 loader workers), 48 GB, 24 h, stopping itself at 23 h with a checkpoint (``--partial-ok``); a ``resubmit`` or a
  ``train-more`` stage continues one, ``export-head`` reads any checkpoint. Each writes 10 checkpoints and 40 snapshots of
  ~25 MB (~1.3 GB) and its ``model_00.eqx``.

Expected: v1's trainings took 10.7 h with 12 workers, waiting 45 % of it for batches; 24 workers should keep up, about 6 h
each, both at once: ~12 A100-hours and ~300 CPU-hours; worst case 48 A100-hours and 1 200 CPU-hours (the 24 h limit).
The v3 stream costs a little more a star than v2 (one more component); the wait share in each checkpoint's record says
whether 24 workers suffice. On ceph: ~3 GB in all, ~120 files.

Next (T1.22 (e)): the networks checked on a rehearsal of bright stars before DR4, then the network's pilot again.

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/119_network_dr4.py --machine rusty
    gaia-seismo-jobs submit network-dr4-v0 --context --resources
"""
from __future__ import annotations

NAME = "network-dr4-v0"
N_POSITIONS, N_SHARDS, N_PER_SHARD, SEED = 100_000, 10, 10_000, 2026        # study 62's
PRESET = "calibrated_v3"
STEPS, CHECKPOINT_EVERY, SNAPSHOT_EVERY = 500_000, 50_000, 12_500
N_WORKERS = 24
MODEL_SET = {"lsp": True, "g_only": True}                    # training-set's options (the template is its default)
NETWORK = {"template": True, "lsp": True, "g_only": True,    # the model book's "The network's configuration"
           "periodogram": 8, "time_sampling": "focused", "sigma_zero": 1e-5, "context": "rows", "no_band_flags": True}
TRAIN = {**NETWORK, "library_stage": "library", "validation_stage": "validation", "preset": PRESET, "steps": STEPS,
         "checkpoint_every": CHECKPOINT_EVERY, "snapshot_every": SNAPSHOT_EVERY, "domain": "t1",
         "max_minutes": 1380.0, "partial_ok": True, "n_workers": N_WORKERS}
NETWORKS = {"unguided": {}, "conditioned": {"population": True}}
GENX = {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "00:30:00"}
TRAIN_GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": N_WORKERS + 1, "mem": "48G",
             "time": "24:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
TINY = {"steps": 8, "checkpoint_every": 4, "snapshot_every": 4, "batch": 4, "n_workers": 0, "head_width": 16,
        "head_blocks": 1, "encoder_width": 16, "encoder_depth": 1, "encoder_heads": 2, "summary": 8, "warmup": 2,
        "validation_batches": 1, "max_minutes": 0.0}


def run(local: bool = False):
    from gaia_asteroseismology.tasks import Run, Stage
    res = (lambda r: {}) if local else (lambda r: r)
    n_positions, count, n_stars = (200, 1, 8) if local else (N_POSITIONS, N_SHARDS, N_PER_SHARD)
    data = (Stage("library", "epoch-library", {"n_positions": n_positions, "seed": SEED}, resources=res(GENX)),
            Stage("validation", "training-set", {"n_stars": n_stars, "seed": SEED + 101, "split": "validation",
                                                 "library_stage": "library", "preset": PRESET, **MODEL_SET},
                  count=count, resources=res(GENX), depends_on=("library",)))
    train = {**TRAIN, **(TINY if local else {})}
    return Run(NAME, data + tuple(Stage(name, "train-posterior", {**train, **opts}, resources=res(TRAIN_GPU),
                                        depends_on=("library", "validation"))
                                  for name, opts in NETWORKS.items()),
               description="Study 119: both networks retrained for DR4: the context the row count alone, the v3 "
                           "stream (DR4's noise, the instrument's ψ floor), the periodogram's peaks")


def figures(summary_dir, write_numbers: bool = False):
    """Nothing yet: the networks are judged on the bright rehearsal and the network's pilot (T1.22 (e))."""
    print("network-dr4-v0 trains both networks on the cluster; the bright rehearsal and the pilot measure them.")
