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
* **The frequency range**: T1's domain reaches log L 2.0 since 2026-12-02, so DR4's candidates have scaling ν_max to
  ~16 µHz at their 99th percentile (24–38 % above 5.8 µHz for 1.0–1.5 M☉; measured S/N 1.4–2.2 there, 74–96 % above
  1: weak, not empty). The prior's core of ν_c stopped at 5.8 µHz (periods from 2 d) and the periodogram at 0.6 d⁻¹
  (6.9 µHz). Now the prior ``t1-dr4`` (``--prior``; ``stars.seismic_prior``, T1's one definition, which the per-star
  stage's interim prior also reads): ν_c's core from periods of 0.5 d (to 2 d⁻¹, 23 µHz) and the periodogram to 2.4 d⁻¹
  (28 µHz) in 8192 points, the same step (``--periodogram-max``, ``--periodogram-n``).
* **The LSP's edge** (A61's decision): under OGLE's sequence-D scaling, 38 % of DR4's candidates would have LSPs
  shorter than the old 300-day edge, where the oscillation term takes them five to seven times more often. In
  ``t1-dr4`` the LSP's core runs from 30 d and its period must be at least ten oscillation cycles,
  P_L ≥ clip(10/ν_c, 30, 1000 d); the stage applies the same edge, normalized at each ν_c (NPE-IS must run with
  ``star-stage --prior t1-dr4``).

Kept from study 95 v1, the variants study 99 judged best (``pop-seven-d``: the law's bias below the gold references'
floor, ~3× production's effective draws): the periodogram's 8 peaks, the "focused" noise sampling, σ₀ = 10⁻⁵, study 62's
architecture (encoder 128 × 4, head 512 × 4), its optimizer, T1's domain, the template with its LSP on G rows, the LSP's
σ_L and Q_L ranges (10⁻⁴–0.5, 1–30: the σ_L gap read as the S/N's; its period's range is t1-dr4's, above).

Stages:
  library      ``epoch-library``, study 62's (10⁵ positions, the same seed: the same sky and lunes). genx, 1 CPU, 8 GB,
               30 min. Writes library/ (~100 MB).
  validation   10 tasks (``training-set --preset calibrated_v3 --lsp --g-only``): 10⁴ validation-lune stars each.
               genx, 1 CPU, 8 GB, 30 min. Writes validation/shard_<i> (~40 MB each).
  unguided     ``train-posterior``, the 7-D network under the training prior (study 62's role: the proposal of NPE-IS).
  conditioned  the same, conditioned on a population in (x, log Δν) (``--population``; study 95's ``pop-seven-d``: the
               guided arm and the EM loop, study 115).
  Each training: 5 × 10⁵ steps, checkpoints every 5 × 10⁴, post-hoc snapshots every 1.25 × 10⁴; 1 A100 80 GB, 33 CPUs
  (32 loader workers), 64 GB, 24 h, stopping itself at 23 h with a checkpoint (``--partial-ok``); a ``resubmit`` or a
  ``train-more`` stage continues one, ``export-head`` reads any checkpoint. Each writes 10 checkpoints and 40 snapshots of
  ~25 MB (~1.3 GB) and its ``model_00.eqx``.

**The loaders.** v1's trainings took 10.7 h with 12 workers, waiting 45 % of it: the step wants ~6 100 stars a second and a
worker built ~280 (3.6 ms a star on rusty). The 8192-point periodogram adds ~0.6 ms a star (laptop, 2026-12-03: 0.91 ms
against 0.30, beside 2.5 ms to draw a v3 star), ~18 % fewer stars a worker, ~230 a second: about 27 workers keep up, 32
with A26's quarter's margin.

Expected about 6 h a training, both at once: ~12 A100-hours and ~400 CPU-hours; worst case 48 A100-hours and 1 584
CPU-hours (the 24 h limit). The wait share in each checkpoint's record says whether 32 workers suffice. On ceph: ~3 GB in
all, ~120 files.

Next (T1.22 (e)): the networks checked on a rehearsal of bright stars before DR4, then the network's pilot again.

**v1, one network for both** (``NETWORK_DR4_RUN=v1``, ``network-dr4-v1``; 2026-12-04, Alexandre: "we should have
trained the conditional network with dropout, then we wouldn't need both networks"). v0's validation was still falling
at 5 × 10⁵ steps (by ~0.005 a 5 × 10⁴), its two lowest noise levels flat. v1 trains the conditioned network alone, 15 %
of its training stars given the null population (``--population-null 0.15``: widths of 30 dex, flat over the prior, so
the target is the unconditioned posterior; ``posterior``'s module docstring): run with ``star-stage --null-population`` it
is the unguided network, with ``--population`` the conditioned one. 10⁶ steps (v0's rate, 7.6 steps a second: ~37 h)
as two chained stages under the 24 h limit (``one-a``, then ``one-b`` continuing it, ``--model-stage``), each 1 A100,
33 CPUs, 64 GB; v0's library and validation set reused (``--source-run network-dr4-v0``: the same stars, the same
prior), so v1's two modes are scored against v0's two networks on identical validation stars (the validation records
each mode's loss apart). 2 jobs, worst 48 A100-hours and 1 584 CPU-hours, expected ~37 A100-hours; ~2.6 GB on ceph.

**v2, the noise widened and drawn log-normal** (``NETWORK_DR4_RUN=v2``, ``network-dr4-v2``; PLAN T1.30 (e);
Alexandre, 2026-12-06: "stars in the bulge will be redder and likely noisier ... at least one last retraining", the draws
"not uniform over the noise range, rather something like a log normal"). v1's recipe (the conditioned network, 15 %
null populations, 10⁶ steps as ``one-a`` then ``one-b``) on the v4 stream (``calibrated_v4``): each star's jitter
log-normal, median 0.8 ppt, σ_ln 0.9, its error curve times a log-normal factor, median 0.30, σ_ln 0.35, both truncated
to 0.1–30 ppt; a white noise of 0.41–6.6 ppt from the 1st to the 99th percentile (99.9th 13 ppt; v3: 0.34–3.7, 99th
3.2), against the giants' 99.9th percentile of 6.8 ppt (11.6 for BP − RP > 3.2). Its own validation set, drawn under
v4 (v0's has v3's noise), from a library rebuilt with v0's seed (the same positions and lunes; ``source_run`` names one
run for both). Stages: ``library`` (genx, 30 min), ``validation`` (10 genx tasks, 30 min), ``one-a`` and ``one-b`` as
v1's (1 A100 80 GB, 33 CPUs, 64 GB, 24 h each). 4 jobs, 13 tasks; worst 48 A100-hours and 1 590 CPU-hours, expected
~37 A100-hours (v1's rate); ~3 GB on ceph (library ~100 MB, validation ~400 MB, checkpoints and snapshots ~2.6 GB).

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/119_network_dr4.py --machine rusty
    gaia-seismo-jobs submit network-dr4-v0 --context --resources
    NETWORK_DR4_RUN=v1 gaia-seismo-jobs plan studies/119_network_dr4.py --machine rusty    # one network, dropout
    gaia-seismo-jobs submit network-dr4-v1 --context --resources
    NETWORK_DR4_RUN=v2 gaia-seismo-jobs plan studies/119_network_dr4.py --machine rusty    # v4 stream, log-normal
    gaia-seismo-jobs submit network-dr4-v2 --context --resources
"""
from __future__ import annotations

NAME = "network-dr4-v0"
N_POSITIONS, N_SHARDS, N_PER_SHARD, SEED = 100_000, 10, 10_000, 2026        # study 62's
PRESET = "calibrated_v3"
STEPS, CHECKPOINT_EVERY, SNAPSHOT_EVERY = 500_000, 50_000, 12_500
N_WORKERS = 32           # the 8192-point periodogram costs a worker ~18 % of its stars (module docstring, "The loaders")
PRIOR = "t1-dr4"          # ``stars.seismic_prior``: ν_c's core to 2 d⁻¹, the LSP's edge tied to ν_c (module docstring)
MODEL_SET = {"lsp": True, "g_only": True, "prior": PRIOR}   # training-set's (the template is its default)
NETWORK = {"template": True, "lsp": True, "g_only": True,    # the model book's "The network's configuration"
           "periodogram": 8, "periodogram_max": 2.4, "periodogram_n": 8192, "time_sampling": "focused",
           "sigma_zero": 1e-5, "context": "rows", "no_band_flags": True, "prior": PRIOR}
TRAIN = {**NETWORK, "library_stage": "library", "validation_stage": "validation", "preset": PRESET, "steps": STEPS,
         "checkpoint_every": CHECKPOINT_EVERY, "snapshot_every": SNAPSHOT_EVERY, "domain": "t1",
         "max_minutes": 1380.0, "partial_ok": True, "n_workers": N_WORKERS}
NETWORKS = {"unguided": {}, "conditioned": {"population": True}}
GENX = {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "00:30:00"}
TRAIN_GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": N_WORKERS + 1, "mem": "64G",
             "time": "24:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
TINY = {"steps": 8, "checkpoint_every": 4, "snapshot_every": 4, "batch": 4, "n_workers": 0, "head_width": 16,
        "head_blocks": 1, "encoder_width": 16, "encoder_depth": 1, "encoder_heads": 2, "summary": 8, "warmup": 2,
        "validation_batches": 1, "max_minutes": 0.0}


NAME_V1 = "network-dr4-v1"
STEPS_V1 = 1_000_000
POPULATION_NULL = 0.15          # the share of training stars given the null population (v1: one network for both)


def run_v1(local: bool = False):
    """v1 (module docstring): the conditioned network with the null population, 10⁶ steps in two chained stages, v0's
    library and validation set."""
    from gaia_asteroseismology.tasks import Run, Stage
    res = (lambda r: {}) if local else (lambda r: r)
    train = {**TRAIN, **(TINY if local else {}), "population": True, "population_null": POPULATION_NULL,
             "source_run": NAME, "steps": 8 if local else STEPS_V1}
    return Run(NAME_V1, (
        Stage("one-a", "train-posterior", train, resources=res(TRAIN_GPU)),
        Stage("one-b", "train-posterior", {**train, "model_stage": "one-a"}, resources=res(TRAIN_GPU),
              depends_on=("one-a",)),
    ), description="Study 119 v1: one network for DR4, conditioned on a population with 15 % null populations (the "
                   "unguided network too), 10^6 steps in two stages, v0's library and validation")


NAME_V2 = "network-dr4-v2"
PRESET_V2 = "calibrated_v4"     # the jitter and error factor log-normal, truncated to 0.1–30 ppt (PLAN T1.30 (e))


def run_v2(local: bool = False):
    """v2 (module docstring): v1's recipe on the v4 stream, with its own library (v0's seed) and v4 validation set."""
    from gaia_asteroseismology.tasks import Run, Stage
    res = (lambda r: {}) if local else (lambda r: r)
    n_positions, count, n_stars = (200, 1, 8) if local else (N_POSITIONS, N_SHARDS, N_PER_SHARD)
    data = (Stage("library", "epoch-library", {"n_positions": n_positions, "seed": SEED}, resources=res(GENX)),
            Stage("validation", "training-set", {"n_stars": n_stars, "seed": SEED + 101, "split": "validation",
                                                 "library_stage": "library", "preset": PRESET_V2, **MODEL_SET},
                  count=count, resources=res(GENX), depends_on=("library",)))
    train = {**TRAIN, **(TINY if local else {}), "preset": PRESET_V2, "population": True,
             "population_null": POPULATION_NULL, "steps": 8 if local else STEPS_V1}
    return Run(NAME_V2, data + (
        Stage("one-a", "train-posterior", train, resources=res(TRAIN_GPU), depends_on=("library", "validation")),
        Stage("one-b", "train-posterior", {**train, "model_stage": "one-a"}, resources=res(TRAIN_GPU),
              depends_on=("one-a",)),
    ), description="Study 119 v2: v1's network (conditioned, 15 % null populations, 10^6 steps in two stages) on the "
                   "v4 stream: the jitter and error factor log-normal, truncated to 0.1-30 ppt; its own v4 validation")


def run(local: bool = False):
    import os
    if os.environ.get("NETWORK_DR4_RUN") == "v1":
        return run_v1(local)
    if os.environ.get("NETWORK_DR4_RUN") == "v2":
        return run_v2(local)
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
