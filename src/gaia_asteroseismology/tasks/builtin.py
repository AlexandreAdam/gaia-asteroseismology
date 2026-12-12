"""The package's tasks, registered by name (design M5d, D1).

* ``echo --payload P --fail-once 1,3``: writes ``{index, count, payload}`` to ``<index>.json``; the smallest
  task, for tests and smoke runs. ``--fail-once`` lists indices that fail on their first attempt (a transient
  failure, for tests of resubmission).
* ``gather --from-stage S --from-count N``: reads every ``<index>.json`` of stage S and writes their list to
  ``gathered.json``; fails naming the indices that are missing (the shape every reducer follows).
* ``environment-report`` (``diagnostics``): what JAX sees, and device–CPU agreement (E0).
* the pipeline's tasks (``pipeline``): ``self-challenge-set``, ``pipeline-shard``, ``pipeline-merge``,
  ``pipeline-summary``.
* ``profile-evidences``, ``profile-summary`` (``profiling``): seconds, compile and memory of the batched step (E2).
* ``grid-refine``, ``grid-summary`` (``grid_refinement``): the adaptive grid against a reference on simulated T1
  stars (study 45).
* ``gold-reference``, ``gold-summary`` (``gold_reference``): the gold sample, reference terms by nested sampling
  (study 70).
* ``production-is`` (``production_arms``): production's route on the gold sample, importance sampling with the one
  model's G-band head (studies 62, 85).
* ``likelihood-profile`` (``likelihood_profile``): where the pointwise likelihood's time goes on a GPU (study 92).
* ``dust-prior``, ``dust-prior-summary`` (``dust_prior``): each star's prior on A₀ from the dust maps (T1.7).
* ``misspecification-grid``, ``misspecification-summary`` (``misspecification``): an unmodelled LSP or a wrong jitter on
  Gaia's sampling, exactly (studies 52, 53).
* ``template-injection``, ``template-injection-summary`` (``template_injection``): real and richer stars at DR4's
  epochs fitted with one mode and with the template (study 77).
* ``lsp-injection``, ``lsp-injection-summary`` (``lsp_injection``): Kepler, richer and OGLE stars with LSPs at DR4's
  epochs, the template fitted with and without the LSP (study 78).
* ``injection-coverage`` (``injection_coverage``): the grid's exact posterior on study 77's injections, the truth's
  highest-density rank (study 93).
* ``star-list-refine`` (``star_list``): the December 2 list refined on the cluster (study 50).
* ``dr4-list``, ``pilot-select`` (``dr4_campaign``): the list's DR4 identities and pre-cut, the stage's S/N-stratified
  pilot (T1.18).
* ``mirror-check``, ``mirror-extract``, ``mirror-merge``, ``mirror-scan-law`` (``dr4_mirror``): DR4's sample from the
  Gaia mirror on rusty: the cuts in DR4, the stars' rows and raw epochs, the scan law (runbook D0; study 102).
* ``mirror-ap``, ``mirror-ap-merge`` (``dr4_mirror``): the astrophysical parameters read after the extraction.
* ``dr3-photometry``, ``dr3-neighbours``, ``photometry-bridge`` (``new_sources``): DR3-system G, BP, RP for every
  pre-cut star (read from DR3, or bridged from DR4 for the new sources) and the new sources' DR3 neighbours (study 105).
* ``epochs-to-clean`` (``epoch_files``): DR4's raw epoch batches (DataLink's zips or the mirror's ``.npz``) into the
  stage's clean files, all three bands (T1.14a).
* ``instrument-fit`` (``instrument``): the jitter j(Ω, G, colour) and outlier rate fitted on the quiet stars (T1.16);
  ``quiet-epochs``, the quiet stars' clean files into its input.
* ``thermometer``, ``thermometer-summary`` (``thermometer``): each star's (ℓ, τ, [Fe/H]) and covariance (T1.14c).
* ``dip-flags``, ``dip-flags-summary`` (``dimmings``): one-sided dimming flagged on every T1 candidate (study 125).
* ``short-lag``, ``short-lag-summary`` (``short_lag``): T1's giants' own white noise from their short-lag pairs, by G
  and colour (study 124).
* ``rehearsal-survey``, ``population-fit`` (``rehearsal``): the full rehearsal's survey and population fit (study 66).
* ``star-stage``, ``star-merge`` (``star_stage``): T1's per-star stage, a shard of stars to their stored likelihoods
  (T1.14b).
* ``star-checks``, ``star-checks-merge`` (``star_checks``): the per-star stage's posterior predictive checks of
  each star's light curve (T1.15 (f)).
* ``metallicity-validation`` (``metallicity``): a metallicity catalogue against APOGEE and GALAH on the list (study 61).
* ``evaluator-benchmark``, ``benchmark-summary`` (``evaluator_benchmark``): a cell's cost on GPU and CPU by batch size
  and node count (study 47).
* ``epoch-library``, ``training-set`` (``training``): the epoch library and the stored held-out sets of the amortized
  pipeline (M10.3).
* ``transit-flags``, ``transit-flags-merge`` (``transit_flags``): DR4's per-transit flags against the large-error
  epochs, over the quiet stars' raw batches (study 124).
* ``slow-excess``, ``slow-excess-merge`` (``slow_excess``): the excess beyond the reported errors by lag, over the
  pre-cut giants' raw batches, by G, colour and luminosity: the slow term from the low-luminosity giants (study 124).
* ``noise-v3-quiet``, ``noise-v3-giant-pairs``, ``noise-v3-giants`` (``noise_v3``): the noise model's v3 parts (a
  weeks term, a drift, the G ≈ 11 term) from evolved quiet stars and from giants below 120 L☉ (study 124's refit v3).
* ``numax-profile`` (``numax_profile``): one star's likelihood along ν_max under two noises, with and without an
  LSP, and its twin's at the catalogue's ν_max (study 132).
* ``shared-colour-table``, ``shared-colour-giants`` (``shared_colour``): the calibration term shared by all stars and
  linear in colour, from the quiet stars, and the giants' response to it (study 133).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``ctx``             —           the task's context (``registry.TaskContext``)
``int_list``        —           a comma-separated option as integers (``"1,3"`` → ``[1, 3]``)
==================  ==========  ===============================================================

Reference: design/M5d_compute.md, D1; docs/cluster_workflow_pattern.md, "Three layers".
"""
from __future__ import annotations

import json

from .registry import task
from .runner import missing_indices


def write_json(path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def int_list(value: str) -> list[int]:
    return [int(x) for x in value.split(",") if x.strip()]


@task("echo")
def echo(ctx, payload: str = "", fail_once: str = ""):
    """Write {index, count, payload} to <index>.json (tests and smoke runs)."""
    if ctx.index in int_list(fail_once):
        flag = ctx.output_dir / f"failed_once_{ctx.index}"
        if not flag.exists():
            flag.write_text("")
            raise RuntimeError(f"index {ctx.index} fails on its first attempt (fail_once)")
    write_json(ctx.output_dir / f"{ctx.index}.json", {"index": ctx.index, "count": ctx.count, "payload": payload})
    return {"index": ctx.index}


@task("gather")
def gather(ctx, from_stage: str = "", from_count: int = 0):
    """Gather every <index>.json of --from-stage into gathered.json; fail on missing indices."""
    if not from_stage or from_count < 1:
        raise ValueError("gather needs --from-stage and --from-count")
    missing = missing_indices(ctx.output_root, from_stage, from_count)
    if missing:
        raise RuntimeError(f"stage {from_stage}: indices {missing} are not done")
    items = [json.loads((ctx.stage_dir(from_stage) / f"{i}.json").read_text()) for i in range(from_count)]
    write_json(ctx.output_dir / "gathered.json", items)
    return {"n": len(items)}


from . import (  # noqa: E402,F401  (registers their tasks)
    calibration,
    detected_weights,
    diagnostics,
    dimming,
    dr4_campaign,
    dr4_mirror,
    dust_prior,
    epoch_files,
    evaluator_benchmark,
    gold_reference,
    grid_refinement,
    head_probe,
    infrared,
    injection_coverage,
    instrument,
    likelihood_profile,
    lsp_injection,
    metallicity,
    misspecification,
    new_sources,
    noise_scale,
    noise_v3,
    numax_profile,
    pipeline,
    posterior_check,
    posterior_training,
    prior_shape,
    production_arms,
    profiling,
    quiet_noise,
    rehearsal,
    scaling,
    shared_colour,
    short_lag,
    slow_excess,
    star_checks,
    star_list,
    star_stage,
    template_injection,
    thermometer,
    training,
    transit_flags,
)
