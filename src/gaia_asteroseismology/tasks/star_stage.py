"""The per-star stage as tasks: a shard of stars from an exchange file to their stored likelihoods (T1.14b; PLAN T1.14).

* ``star-stage --lightcurves F --instrument I``: index i of a stage of N takes its slice of the light-curve file F (a
  clean-layout file, simulated DR4 or real, read by ``observations.hdf5_files``; a relative path is under the
  project's folder of the results root). With ``--splits S``, F is a directory of ``epochs-to-clean``'s files: index i
  takes split i mod S of ``clean_<k>.h5``, k = ⌊i/S⌋, so N = S × the number of batches; a batch without a clean file
  (no listed star with epochs: its ``summary_<k>.json`` says so) gives an empty task. The task applies each star's instrument from I (``instrument-fit``'s
  ``instrument.npz``: ``InstrumentFit.instrument_for``, by its source_id, G and BP − RP), and writes each star's stored
  likelihood (``star_inference.star_stage.analyse``, the method ``--method``) to ``shard_<i>.h5``, star by star: a
  resubmitted task skips the stars its shard already holds. On real Gaia epochs (a file recording its
  ``gaia_release``) it refuses to run without an instrument file (design/dr4_assumptions.md F1) unless
  ``--allow-neutral-instrument``. ``--max-minutes`` bounds each star's grid; ``--task-minutes`` the task: it starts a
  star only if the budget left covers the longest star it has done (``stop_before``), and otherwise stops between
  stars and fails, so that ``resubmit`` continues the shard; a star cut by Slurm's limit would be lost and redone
  (2026-11-26: the rehearsal's stars took 23–45 minutes, not the 25 planned, and tasks were killed mid-star). The shard
  records the common windows its light curves' clean-up dropped and those its instrument's epochs had
  (``common_windows``, ``instrument_windows``; ``stage_windows``, T1.28 R5).
* ``--noise-table D --noise-drift R`` (2026-12-11; PLAN T1.35 (2) (c)): **the one noise model** in every star's
  likelihood, both methods: θ of the star's G bin from the per-star fit's stage directories D (comma separated, later
  bins replacing earlier: ``star_inference.noise_table``), around the drift of R, refused unless it is the one θ was
  fitted around; ``--noise-drift none`` on a survey simulated under the table (the drift is θ's own, no curve to
  remove). Without it, the stage's noise is I's alone.
* ``star-stage --method npe-is --head H`` (audit F5, PLAN T1.19 (d)): NPE-IS, the NPE route, on the same slice and
  instrument. H is the one model's G-band head (template plus LSP, a portable ``model.eqx``: study 62's), loaded once a
  task. Stars go in batches of ``--batch``: each star's tokens are its G rows as the likelihood sees them
  (``stage_tokens``: the drift removed, σ_k the instrument's whole noise, ``InstrumentModel.noise_variance``^½, ψ from the reader's
  join, refused without it), the context's L and T_eff from the thermometer (``--thermometer``, its
  ``thermometer.npz``: L = 10^ℓ, T_eff = 10^τ; required on real Gaia epochs, whose catalogue values are not the ones the
  head was trained on); the head draws ``--head-draws`` samples a star for the whole batch in one call; each star then
  takes ``--is-draws`` K draws of the proposal q (``importance_terms.head_proposal``: the head's kernels mixed with the
  box's uniform density) weighted against the exact likelihood with the LSP (``CellEvaluator(lsp_model=True)``),

      w_k = L(z_k) π(z_k) / q(z_k),    Ẑ = (1/K) Σ_k w_k,    z = (x, u, log₁₀ Q, s, log₁₀ σ_L, log₁₀ ν_L, log₁₀ Q_L),

  π uniform in Q, s and the LSP's box (the stage's interim prior; none in x, u, where the population density goes). All
  K draws are stored with log L, log q and log π (``star_stage.StarResult.draws``): any population model's term is a
  reweighting of them, and a changed nuisance prior or proposal too. A star whose PSIS k̂ exceeds ``--k-hat-max`` is
  ``flagged``: the population fit leaves it out, for the grid's fallback. k̂ alone misses a proposal that misses a mode
  (study 87: a faint star 12.5σ off with k̂ 0.12 at K = 1024, right at 16 384), so K is to be set by gold-v3's scoring.
* ``star-stage --fallback-from F`` (audit F5 part 2): a **rung of the fallback ladder**. Its stars are those the merged
  stage file F left to retry (``star_stage.fallback_work``: status ``flagged`` or ``failed``, or, re-applying
  ``--k-hat-max``, a star with draws whose stored k̂ exceeds it), sorted by source_id, index i of N taking slice i of
  that list; each is read from the file and row its row records (``lightcurve_file``, ``lightcurve_row``: the name of
  ``--lightcurves`` when a file, or of a file in it when a directory of clean files) and runs by ``--method`` as any
  star. Its row carries ``rung``, one more than the row it retries (0 for the first pass), and a rung's NPE-IS seeds
  fold the rung in, so its draws are fresh. Rung 1 is NPE-IS again with ``--is-draws 16384`` (study 87: a bright star
  flagged at 4096 draws, k̂ 0.87, matched its reference at 16 384, k̂ 0.46, in 12 A100-seconds); rung 2, an
  alias-seeded proposal or the corrector T, waits for gold-v3's scoring (lab notebook A51, A53, A62).
* ``--blend-prior`` (audit F6): ``physical`` gives each star's scan-angle harmonics its own blend prior,
  a scale mixture of a few scales from its luminosity, temperature, G and galactic latitude
  (``star_stage.blend_mixture``, ``simulation.blend_prior``: from the thermometer's ℓ and τ where given, else the
  catalogue's), and stores the mixture in the row (``blend_w*``, ``blend_tau*``) and each node's offset with every cell
  and draw (``blend_delta``), so that another blend prior is a reweighting, at 2–3.5 times the cost of an evaluation
  (lab notebook A68); ``fixed``, the default until that is decided, keeps the single scale of before
  (τ = max(0.03, 0.3 A_IPD)), the likelihood the rehearsal and the gold sample were run with. Gaia's image diagnostic A_IPD, where the source has it, is stored (``ipd_harmonic``).
* ``star-stage --method npe-is --head H --population P`` (2026-12-03; PLAN T1.15 (c′)): H **population-conditioned**
  (study 95's ``--population`` networks, ``pop-seven-d``): each star's population, a Gaussian in (x, log₁₀ Δν) with
  centre m and widths s, goes into the head's context (``posterior.with_population``), so its draws target the star's
  posterior under that population, p(θ | D, m, S) ∝ L π N(θ_xd; m, S). P is ``population-centres``' file (per star m_x,
  m_d [log₁₀ d⁻¹], s_x, s_d [dex]: a fitted law's prediction for the star); the widths are clipped to the range the head
  trained on (``POPULATION_WIDTHS``). The importance weights are unchanged, L π / q with q the head's kernels: exact
  whatever population the head was given, a wrong one costing efficiency, not bias; the stored draws feed the
  population fit as any NPE-IS draws. Each star's (m, s) are in its row (``pop_m_x`` … ``pop_s_d``). The flag judges
  the weights against the target the head was given, k̂ and ESS of w_k N(θ_xd,k; m, S)
  (``importance_terms.population_density``), not of w_k: q is narrow by design (s_d ≈ 0.03 dex, against the data's
  0.5), so w ∝ L π / q ∝ 1 / N is heavy-tailed whatever the draws' quality (2026-12-08: em-dr4-v1's round 1, every
  star flagged on k̂ of w, median 1.49, two thirds below 0.7 on k̂ of w N, median 0.57). The population fit's
  integrand is w p(θ | Λ) with p near the population given, so this is the k̂ that bears on it: exact at the given
  centre, approximate as the fitted law moves. ``k_hat_star`` and ``is_ess_star`` keep the diagnostics of w alone. A conditioned head
  without ``--population``, or ``--population`` with another head, is refused; a star without a centre fails alone.
* ``star-merge --from-stage S --from-count N``: the N shards into ``stars.h5`` (``star_stage.merge``), what T1.8 reads;
  every index must be done, and a done index with no shard file (no star) is skipped. Shards of both methods merge
  into one file. With ``--over-stage B`` (a rung): laid over stage B's ``stars.h5`` (``star_stage.overlay``), each star
  the rung holds taking the rung's row unless the rung failed it, so that the next rung, or the population fit, reads
  one file.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``lightcurves``     —           the light-curve file of the stars (with ``splits``: the directory of clean files)
``splits``          S           tasks per clean file (0: one file, sliced over the stage)
``instrument``      —           the fitted instrument (``instrument.npz``)
``max_minutes``     —           a star's grid's time budget
``task_minutes``    —           the task's time budget (0: none)
``n_q``, ``n_s``    —           the grid's nodes in log Q and in s (``GridPriors``)
``is_draws``        K           NPE-IS's draws a star
``blend_prior``     —           "physical": each star's blend mixture (F6); "fixed" (default): the single scale
``w_k``             w_k         a draw's importance weight
``k_hat``           k̂           PSIS's tail shape of the weights (of w N when conditioned): the flag
``k_hat_star``      —           k̂ of w alone, against the star's posterior under the interim prior
``fallback_from``   —           a rung's stage file: the merged stars it retries
``rung``            —           the ladder's rung a star's row came from (0: the first pass)
``population``      —           a conditioned head's per-star populations (``population-centres``' file)
``m``, ``s``        m, s        a star's population: centre in (x, log₁₀ Δν) [log₁₀ d⁻¹], widths [dex]
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B11, "The per-star stage"; PLAN T1.14b, T1.19 (d).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .pipeline import refuse_neutral_on_real_data, refuse_no_window, star_slice
from .registry import task


def stop_before(elapsed: float, durations, budget: float) -> bool:
    """Whether a task with ``budget`` seconds (0: none), ``elapsed`` already spent and its stars' ``durations`` so far
    should stop before its next star: when the longest star it has done would no longer fit."""
    if budget <= 0:
        return False
    return elapsed + (max(durations) if len(durations) else 0.0) > budget


class ShardIncomplete(RuntimeError):
    """The task's time ran out between stars: the shard so far is saved; the task fails so that it is resubmitted."""


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


def clean_file_split(directory: Path, index: int, splits: int) -> tuple[Path | None, int]:
    """(``clean_<k>.h5``, its split) for index i: k = ⌊i/S⌋, split i mod S; None for a batch whose summary records no
    clean file (``epoch_files.clean_file_of``, which raises if ``epochs-to-clean`` is not done for that batch)."""
    from .epoch_files import clean_file_of
    k, part = divmod(index, splits)
    return clean_file_of(directory, k), part


TASK_METHODS = ("grid", "npe-is")                  # the grid (``star_stage.analyse``) and NPE-IS (``npe_is_stars``)
K_HAT_MAX = 0.7                                     # PSIS's threshold: above it the weights are not trusted


def one_noise_model(ctx, noise_table: str, noise_drift: str):
    """(the table, the drift curve) of the one noise model for ``star-stage --noise-table --noise-drift``, or None
    without a table; the drift must be the one the table's θ was fitted around, or ``none`` (a simulated survey)."""
    if not noise_table:
        if noise_drift:
            raise ValueError("--noise-drift without --noise-table")
        return None
    from ..star_inference.instrument_fit import InstrumentFit
    from ..star_inference.noise_table import NoiseTable
    if not noise_drift:
        raise ValueError("--noise-table needs --noise-drift: the drift curve its θ was fitted around (or none)")
    table = NoiseTable.from_runs([_path(ctx, d) for d in noise_table.split(",") if d.strip()])
    if noise_drift == "none":                  # a survey simulated under the table: its drift is θ's, none to remove
        return table, None
    table.check_drift(noise_drift)
    curve = InstrumentFit.from_npz(_path(ctx, noise_drift)).drift_curve()
    if curve is None:
        raise ValueError(f"{noise_drift} has no drift")
    return table, curve


def with_noise(inst, G: float, noise, colour: float | None = None):
    """``inst`` with the one noise model at G's bin and the star's BP − RP ``colour`` (``one_noise_model``'s pair),
    or unchanged without one."""
    if noise is None:
        return inst
    import dataclasses
    table, curve = noise
    return dataclasses.replace(inst, noise_theta=table.for_star(G, colour), drift=curve)


def stage_tokens(lc, src, inst, thermometer: dict | None = None):
    """The head's tokens for one star (audit F5): its G rows as the likelihood sees them (``stream.tokens`` with the
    star's instrument: the drift removed, σ its whole noise), ψ from the reader's join (refused without it), the
    context's L and T_eff from the thermometer's ℓ, τ when given (``thermometer``: source_id → (ℓ, τ))."""
    import dataclasses

    from ..amortized.stream import PARAMS, tokens
    from ..star_inference.evidence_pipeline import centred_rows
    g = lc.in_bands(("G",))
    if centred_rows(g)[5] is None:
        raise ValueError(f"star {src.source_id}: no scan angles ψ; the head reads them (audit F2)")
    if thermometer is not None:
        if int(src.source_id) not in thermometer:
            raise ValueError(f"star {src.source_id}: no thermometer row for the head's context")
        ell, tau = thermometer[int(src.source_id)]
        src = dataclasses.replace(src, L=float(10**ell), Teff=float(10**tau))
    return tokens(g, src, np.full(len(PARAMS), np.nan), instrument=inst)


BLEND_PRIORS = ("physical", "fixed")


def star_blend(src, thermometer=None, blend_prior: str = "fixed"):
    """The star's blend mixture for ``star_data`` (audit F6): with ``physical``, from the thermometer's ℓ and τ where
    given (else the catalogue's L and T_eff), G and the position (``star_stage.blend_mixture``); with ``fixed``, None
    (the blend columns' single scale, as before F6)."""
    from ..star_inference import star_stage as ss
    if blend_prior not in BLEND_PRIORS:
        raise ValueError(f"--blend-prior {blend_prior!r}: one of {BLEND_PRIORS}")
    if blend_prior == "fixed":
        return None
    if thermometer is not None and int(src.source_id) in thermometer:
        ell, tau = thermometer[int(src.source_id)]
        log_l, teff = ell, 10 ** tau
    else:
        log_l = np.log10(src.L) if np.isfinite(src.L) and src.L > 0 else np.nan
        teff = src.Teff
    return ss.blend_mixture(log_l, teff, src.G, src.ra, src.dec)


def read_population(path) -> tuple[dict, dict]:
    """A conditioned head's populations (``population-centres``' ``centres.npz``: source_id, m_x, m_d [log₁₀ d⁻¹], s_x,
    s_d [dex]) as source_id → (m_x, m_d, s_x, s_d), the widths clipped to the range the head trained on
    (``posterior.POPULATION_WIDTHS``: a wider population costs the importance weights efficiency, never bias); and the
    counts clipped."""
    from ..amortized.posterior import POPULATION_WIDTHS
    with np.load(path) as f:
        sid = np.asarray(f["source_id"], np.int64)
        cols = [np.asarray(f[k], float) for k in ("m_x", "m_d", "s_x", "s_d")]
    counts = {}
    for j, (lo, hi), name in ((2, POPULATION_WIDTHS[0], "s_x"), (3, POPULATION_WIDTHS[1], "s_d")):
        counts[f"{name}_below"] = int(np.sum(cols[j] < lo))
        counts[f"{name}_above"] = int(np.sum(cols[j] > hi))
        cols[j] = np.clip(cols[j], lo, hi)
    ok = np.all(np.isfinite(np.stack(cols)), axis=0)
    counts["not_finite"] = int(np.sum(~ok))
    return {int(s): tuple(float(c[i]) for c in cols) for i, s in enumerate(sid) if ok[i]}, counts


class NullPopulations(dict):
    """Every star's population the null one (``posterior.null_population``): a conditioned head trained with the null
    population, run unguided (``--null-population``)."""

    def __contains__(self, sid) -> bool:
        return True

    def __getitem__(self, sid):
        from ..amortized.encoder import POPULATION_CENTRES
        from ..amortized.posterior import NULL_WIDTH
        return (POPULATION_CENTRES[0], POPULATION_CENTRES[1], NULL_WIDTH, NULL_WIDTH)

    def __len__(self) -> int:
        return 0


def conditioned(model) -> bool:
    """Whether a head is population-conditioned (study 95's ``--population``)."""
    encoder = getattr(model, "encoder", None)
    return bool(encoder is not None and getattr(getattr(encoder, "config", None), "population", False))


def npe_is_stars(model, unit, *, fitted, priors, box, key, is_draws: int, head_draws: int, head_steps: int,
                 k_hat_max: float, seed: int, chunk: int, thermometer=None, rungs=None,
                 blend_prior: str = "fixed", population: dict | None = None, noise=None) -> list:
    """A batch of stars through NPE-IS (module docstring): each star's instrument, likelihood and tokens; the head's
    draws for all of them in one call; for each, ``is_draws`` draws of the proposal (``head_proposal``: the head's
    kernels mixed with the box's uniform density) weighted against the exact likelihood with the LSP, all kept.
    ``rungs`` (the ladder's rung of each star, 0 by default) enter each star's seed, so that a rung draws afresh.
    ``population`` (a population-conditioned head: source_id → (m_x, m_d, s_x, s_d), ``read_population``) is each
    star's population in the head's context; a star without one fails alone. ``noise``: ``one_noise_model``'s.
    Returns a ``StarResult`` per star of ``unit`` (pairs of light curve and source), in order."""
    from ..amortized import importance_terms as it
    from ..amortized.stream import pack
    from ..star_inference import star_stage as ss
    from ..star_inference.evidence_pipeline import star_data
    from ..star_inference.grid_evaluator import CellEvaluator
    from ..star_inference.instrument_model import likelihood_instrument
    from .production_arms import HEAD_NAMES, z_of_draws
    base = likelihood_instrument()
    rungs = [0] * len(unit) if rungs is None else list(rungs)
    results, ready = [None] * len(unit), []
    for j, (lc, src) in enumerate(unit):
        sid, inst = int(src.source_id), None
        try:
            inst = with_noise(fitted.instrument_for(sid, src.G, src.bp_rp, base) if fitted is not None else base,
                              src.G, noise, src.bp_rp)
            star = star_data(lc, src, instrument=inst, bands=("G",), blend=star_blend(src, thermometer, blend_prior))
            if len(star.y) < ss.MIN_ROWS:
                results[j] = ss.StarResult(sid, "short", {"seconds": 0.0})
                continue
            if population is not None and sid not in population:
                raise ValueError("no population centre for the conditioned head (--population)")
            ready.append((j, sid, star, stage_tokens(lc, src, inst, thermometer), inst, rungs[j]))
        except Exception as error:                     # noqa: BLE001  (one star's failure must not stop the shard)
            print(f"star {sid}: failed, {error!r:.200}", flush=True)
            results[j] = _failed(sid, inst)
    if not ready:
        return results
    t0 = time.time()
    batch = pack([r[3] for r in ready])
    pops = None
    if population is not None:                         # the conditioned head: each star's population in its context
        from ..amortized.posterior import with_population
        pops = np.array([population[r[1]] for r in ready], float)
        batch = with_population(batch, pops)
    d = model.sample(batch, key, head_draws, steps=head_steps, method="heun")
    d = {n: np.asarray(d[n]) for n in HEAD_NAMES}
    head_seconds = (time.time() - t0) / len(ready)
    for b, (j, sid, star, _, inst, rung) in enumerate(ready):
        t_star = time.time()
        try:
            z_head = z_of_draws({n: d[n][b] for n in HEAD_NAMES})
            if len(z_head) < 2:
                raise ValueError(f"{len(z_head)} finite head draws")
            ev = CellEvaluator(star, priors, chunk=chunk, lsp_model=True)
            rng = np.random.default_rng([seed, sid, rung] if rung else [seed, sid])
            pop = [it.population_density(*pops[b])] if pops is not None else []
            r = it.estimate(ev, it.head_proposal(z_head, box), box, is_draws, pop, rng, keep=True)
            # the flag judges the weights against the target the head was given: L π N(θ_xd; m, S) when conditioned
            k_hat, ess = (float(r.k_hat_population[0]), float(r.ess_population[0])) if pop else (r.k_hat, r.ess)
            draws = {"z": r.draws["z"], "log_l": r.draws["log_l"], "log_q": r.draws["log_q"],
                     "log_pi": r.draws["log_pi"], "a_hat": r.draws["a_hat"], "a_sd": r.draws["a_sd"]}
            if ss.BLEND_DELTA in r.draws:
                draws[ss.BLEND_DELTA] = r.draws[ss.BLEND_DELTA]
            row = {"log_z": r.log_z, "k_hat": k_hat, "is_ess": ess, "k_hat_star": r.k_hat, "is_ess_star": r.ess,
                   "head_seconds": head_seconds,
                   "seconds": time.time() - t_star + head_seconds, "jitter": float(inst.jitter),
                   "eps": float(inst.outlier_rate), **ss.draw_summaries(draws)}
            if pops is not None:
                row.update(dict(zip(ss.POPULATION_ROW, (float(v) for v in pops[b]), strict=True)))
            if star.blend is not None:
                row.update(ss.blend_row(np.exp(star.blend.log_weights), np.sqrt(star.blend.variance)))
            status = "ok" if k_hat <= k_hat_max else "flagged"            # NaN k̂ is flagged too
            print(f"star {sid}: log Z {r.log_z:.2f}, ESS {ess:.0f}, k̂ {k_hat:.2f}, {row['seconds']:.1f} s"
                  + (" (flagged)" if status == "flagged" else ""), flush=True)
            results[j] = ss.StarResult(sid, status, row, draws=draws)
        except Exception as error:                     # noqa: BLE001
            print(f"star {sid}: failed, {error!r:.200}", flush=True)
            results[j] = _failed(sid, inst)
    return results


def lightcurve_file(path: Path, name: str) -> Path:
    """A star's light-curve file from its recorded name: ``path`` itself (``--lightcurves`` a file, which must be that
    one) or the file of that name in ``path`` (a directory of clean files)."""
    if path.is_dir():
        f = path / name
        if not f.exists():
            raise FileNotFoundError(f"{f}: the light-curve file a star to retry was recorded in")
        return f
    if path.name != name:
        raise ValueError(f"a star to retry was read from {name}, not {path.name}: pass its file or their directory")
    return path


def stage_windows(files, fitted) -> dict:
    """The common windows' versions a stage reads (T1.28 R5), for its attrs: ``common_windows``, what the light-curve
    files' clean-up dropped (one version; ``not-dr4`` for simulated files), and ``instrument_windows``, what the epochs
    of its instrument fit had dropped (``unrecorded`` for a file from before R5; ``none`` without an instrument)."""
    from ..observations.common_dimming import one_version
    from ..observations.hdf5_files import common_windows_of
    per_file: dict[str, int] = {}
    for f in files:
        w = common_windows_of(f)
        per_file[w] = per_file.get(w, 0) + 1
    return {"common_windows": one_version(per_file, "star-stage's light-curve files"),
            "instrument_windows": "none" if fitted is None else fitted.windows()}


def fallback_stars(path: Path, work: dict, stars: slice) -> list:
    """The stars ``stars`` of a rung's work list (``star_stage.fallback_work``), each read from its recorded file and
    row: (light curve, source, provenance) with the rung its row will carry, one more than the row it retries."""
    from ..observations.hdf5_files import read_lightcurves
    out = []
    for sid, name, row, rung in zip(work["source_id"][stars], work["lightcurve_file"][stars],
                                    work["lightcurve_row"][stars], work["rung"][stars], strict=True):
        lcf = read_lightcurves(lightcurve_file(path, name), stars=slice(int(row), int(row) + 1))
        src = lcf.sources[0]
        if int(src.source_id) != int(sid):
            raise ValueError(f"row {row} of {name} holds star {src.source_id}, not {sid}: the file has changed")
        out.append((lcf.lightcurves[0], src, {"lightcurve_file": str(name), "lightcurve_row": int(row),
                                              "rung": int(rung) + 1}))
    return out


def _failed(sid: int, inst):
    from ..star_inference import star_stage as ss
    return ss.StarResult(sid, "failed", {"jitter": float(inst.jitter) if inst is not None else np.nan,
                                         "eps": float(inst.outlier_rate) if inst is not None else np.nan})


def head_prior(header: dict) -> str:
    """The ``stars.seismic_prior`` version a portable head was trained under, from its header's training settings (a
    training without ``--prior`` drew from ``TemplatePrior()``'s defaults, ``t1-v1``'s); raises if none are recorded."""
    params = header.get("script_params")
    if not params:
        raise ValueError("the head's file records no training settings: its prior is unknown")
    return str(params.get("prior") or "t1-v1")


def load_head(path: Path, prior: str | None = None):
    """The one model's G-band head (a portable ``model.eqx``), refused if it does not infer the template plus LSP, or,
    given ``prior``, if it was trained under another prior version (its proposals and the stage's box would differ)."""
    from ..amortized.checkpoints import load_portable
    from .production_arms import HEAD_NAMES
    model, header = load_portable(path)
    missing = [n for n in HEAD_NAMES if n not in model.space.names]
    if missing:
        raise ValueError(f"{path} infers {model.space.names}, not the one model's (missing {missing})")
    if prior is not None and head_prior(header) != prior:
        raise ValueError(f"{path} was trained under prior {head_prior(header)!r}, the stage runs {prior!r}: pass "
                         f"--prior {head_prior(header)} (or the head trained under {prior!r})")
    return model


@task("star-stage")
def star_stage(ctx, lightcurves: str = "", instrument: str = "", method: str = "grid", no_lsp: bool = False,
               lsp_points: int = 256, lsp_bands: int = 8, lsp_merge: float = 1.0, max_cells: int = 20_000, max_minutes: float = 10.0, task_minutes: float = 0.0,
               chunk: int = 16384, allow_neutral_instrument: bool = False, n_q: int = 9, n_s: int = 7,
               splits: int = 0, head: str = "", thermometer: str = "", batch: int = 64, head_draws: int = 512,
               head_steps: int = 32, is_draws: int = 4096, k_hat_max: float = K_HAT_MAX, seed: int = 0,
               fallback_from: str = "", blend_prior: str = "fixed", population: str = "", prior: str = "",
               star_minutes: float = 0.0, null_population: bool = False, allow_no_window: bool = False,
               noise_table: str = "", noise_drift: str = ""):
    """The stage of the module docstring for this index's slice of stars. ``prior``: the interim prior's version, required
    (``stars.seismic_prior``: its x, u and Q supports and its LSP prior, the edge tied to ν_c included), which a
    network's NPE-IS must share with its training (``train-posterior --prior``). ``star_minutes`` > 0: the grid's
    budget for a whole star (``star_stage.analyse``'s ``star_seconds``), beside ``max_minutes``' per grid. DR4 files
    must carry each row's AF window field (the fainter window's offset is a likelihood column), unless
    ``allow_no_window`` (``pipeline.refuse_no_window``). ``noise_table`` (the per-star fit's stage directories, comma
    separated, ``star_inference.noise_table``) gives each star the one noise model at its G bin's θ, around the drift
    ``noise_drift`` (an ``instrument.npz``: the curve θ was fitted around, checked)."""
    from ..observations.hdf5_files import read_lightcurves
    from ..star_inference import star_stage as ss
    from ..star_inference.evidence_pipeline import star_data
    from ..star_inference.grid_evaluator import GridPriors
    from ..star_inference.instrument_fit import InstrumentFit
    from .pipeline import n_stars_in
    if not lightcurves:
        raise ValueError("star-stage needs --lightcurves")
    if method not in TASK_METHODS:
        raise ValueError(f"method {method!r}: one of {TASK_METHODS}")
    if blend_prior not in BLEND_PRIORS:
        raise ValueError(f"--blend-prior {blend_prior!r}: one of {BLEND_PRIORS}")
    npe = method == "npe-is"
    if npe and not head:
        raise ValueError("star-stage --method npe-is needs --head: the one model's G-band head")
    if npe and no_lsp:
        raise ValueError("NPE-IS runs the one model, the LSP in every star: --no-lsp does not apply")
    path = _path(ctx, lightcurves)
    if splits < 0:
        raise ValueError("--splits must be ≥ 0")
    empty = {"stars": 0, "new": 0, "skipped_done": 0, "seconds": 0.0, "lightcurves": None}
    work = None
    if fallback_from:                                  # a rung of the ladder: the stars a stage file left to retry
        if splits:
            raise ValueError("--fallback-from takes its stars from the stage file: --splits does not apply")
        work = ss.fallback_work(ss.read(_path(ctx, fallback_from)), k_hat_max)
        stars = star_slice(ctx.index, ctx.count, len(work["source_id"]))
        files = sorted({lightcurve_file(path, n) for n in work["lightcurve_file"][stars]})
        if not files:
            return empty
    elif splits:
        path, part = clean_file_split(path, ctx.index, splits)
        if path is None:
            return empty
        stars = star_slice(part, splits, n_stars_in(path))
        files = [path]
    else:
        stars = star_slice(ctx.index, ctx.count, n_stars_in(path))
        files = [path]
    for f in files:
        refuse_no_window(f, allow_no_window)
    if instrument:
        fitted = InstrumentFit.from_npz(_path(ctx, instrument))
    else:
        for f in files:
            refuse_neutral_on_real_data(f, allow_neutral_instrument)
        fitted = None
    noise = one_noise_model(ctx, noise_table, noise_drift)
    thermo = None
    if thermometer:
        with np.load(_path(ctx, thermometer)) as f:
            thermo = {int(s): (float(e), float(t)) for s, e, t in zip(f["source_id"], f["ell"], f["tau"], strict=True)}
    elif npe:
        for f in files:
            refuse_catalogue_context(f)
    if work is not None:
        pairs = fallback_stars(path, work, stars)
    else:
        lcf = read_lightcurves(path, stars=stars)
        pairs = [(lc, src, {"lightcurve_file": path.name, "lightcurve_row": stars.start + j, "rung": 0})
                 for j, (lc, src) in enumerate(zip(lcf.lightcurves, lcf.sources, strict=True))]
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    out = ctx.output_dir / f"shard_{ctx.index:04d}.h5"
    have = ss.done(out)
    attrs = {"method": method, "lsp": not no_lsp, "lightcurves": str(lightcurves), "instrument": str(instrument),
             "first_star": stars.start, "lightcurve_file": path.name, "fallback_from": str(fallback_from),
             "blend_prior": blend_prior, "noise_table": str(noise_table), "noise_drift": str(noise_drift),
             **stage_windows(files, fitted)}
    from ..star_inference.instrument_model import likelihood_instrument
    from ..star_inference.lsp_marginal import LSPPrior
    from ..stars.seismic_prior import seismic_prior
    sp = seismic_prior(prior)
    attrs["prior"] = sp.name
    priors = GridPriors.from_seismic(sp, n_q=n_q, n_s=n_s)
    if npe:
        import jax

        from ..amortized import importance_terms as it
        model = load_head(_path(ctx, head), prior=sp.name)
        if population and null_population:
            raise ValueError("--population and --null-population: one or the other")
        if conditioned(model) and not (population or null_population):
            raise ValueError(f"{head} is population-conditioned: give --population (``population-centres``' file), or "
                             f"--null-population if it was trained with the null population (study 119 v1)")
        if (population or null_population) and not conditioned(model):
            raise ValueError(f"--population or --null-population given, but {head} is not population-conditioned")
        if null_population and not getattr(model.encoder.config, "population_null", 0.0):
            raise ValueError(f"{head} never saw the null population in training: --null-population would be off its "
                             f"training distribution")
        pops, clipped = read_population(_path(ctx, population)) if population else (None, {})
        if null_population:                             # every star the null population: the unguided draws
            pops = NullPopulations()
        if population:
            print(f"population: {len(pops)} stars' centres from {population}; widths clipped {clipped}", flush=True)
        lsp_prior = LSPPrior.from_seismic(sp)
        box = it.Box.of(sp.stage_x, sp.stage_u, priors.q_range, lsp_prior.box(), lsp_edge=lsp_prior)
        attrs.update({"head": str(head), "thermometer": str(thermometer), "is_draws": is_draws,
                      "head_draws": head_draws, "head_steps": head_steps, "k_hat_max": k_hat_max, "seed": seed,
                      "box_lo": box.lo, "box_hi": box.hi, "population": str(population)})
    todo = [(lc, src, prov) for lc, src, prov in pairs if int(src.source_id) not in have]
    units = [todo[i:i + batch] for i in range(0, len(todo), batch)] if npe else [[x] for x in todo]
    t0, n_new, statuses, durations = time.time(), 0, {}, []
    base = likelihood_instrument()
    for u, unit in enumerate(units):
        if stop_before(time.time() - t0, durations, 60 * task_minutes):
            raise ShardIncomplete(f"time budget reached after {n_new} new stars (the longest "
                                  f"{'batch' if npe else 'star'}, {max(durations, default=0) / 60:.0f} min, would "
                                  f"not fit); shard saved in {out}: resubmit")
        t_unit = time.time()
        if npe:
            key = jax.random.fold_in(jax.random.PRNGKey(seed), stars.start + len(have) + u)
            rung = unit[0][2]["rung"]
            if rung:                                   # a rung's draws fresh, not its base's again
                key = jax.random.fold_in(key, 1_000_003 * rung)
            results = npe_is_stars(model, [(lc, src) for lc, src, _ in unit], fitted=fitted, priors=priors, box=box,
                                   key=key, is_draws=is_draws, head_draws=head_draws, head_steps=head_steps,
                                   k_hat_max=k_hat_max, seed=seed, chunk=chunk, thermometer=thermo,
                                   rungs=[prov["rung"] for _, _, prov in unit], blend_prior=blend_prior,
                                   population=pops, noise=noise)
        else:
            (lc, src, _), = unit
            sid, inst = int(src.source_id), None
            try:                                       # the instrument too: a star it cannot serve fails alone (D3)
                inst = with_noise(fitted.instrument_for(sid, src.G, src.bp_rp, base) if fitted is not None else base,
                                  src.G, noise, src.bp_rp)
                star = star_data(lc, src, instrument=inst, bands=("G",), blend=star_blend(src, thermo, blend_prior))
                results = [ss.analyse(star, sid, method=method, priors=priors, lsp=not no_lsp, lsp_points=lsp_points,
                                      lsp_bands=lsp_bands, lsp_merge=lsp_merge, max_cells=max_cells,
                                      max_seconds=60 * max_minutes if max_minutes > 0 else None, chunk=chunk,
                                      log=lambda m: print(m, flush=True), prior=sp,
                                      star_seconds=60 * star_minutes if star_minutes > 0 else None)]
            except Exception as error:                 # noqa: BLE001  (one star's failure must not stop the shard)
                print(f"star {sid}: failed, {error!r:.200}", flush=True)
                results = [_failed(sid, inst)]
        for (_, src, prov), result in zip(unit, results, strict=True):
            ipd = src.extra.get("ipd_gof_harmonic_amplitude", np.nan) if src.extra else np.nan
            ss.append(out, result, {"G": float(src.G), "bp_rp": float(src.bp_rp),
                                    "ipd_harmonic": float(ipd) if ipd is not None else np.nan, **prov}, attrs)
            statuses[result.status] = statuses.get(result.status, 0) + 1
            n_new += 1
        durations.append(time.time() - t_unit)
    return {"stars": len(pairs), "new": n_new, "skipped_done": len(have), **statuses,
            "seconds": time.time() - t0}


def refuse_catalogue_context(path):
    """Raise if ``path`` holds real Gaia epochs and NPE-IS would give the head the catalogue's L and T_eff (FLAME,
    GSP-Phot: often missing among the coolest giants) rather than the thermometer's, on which T1's luminosities rest
    and which the head's context was drawn like (audit F5): pass ``--thermometer``."""
    import h5py
    with h5py.File(path, "r") as f:
        release = f.attrs.get("gaia_release")
    if release is not None:
        raise ValueError(f"{path} holds real Gaia epochs: NPE-IS needs --thermometer (the head's L and T_eff)")


@task("star-merge")
def star_merge(ctx, from_stage: str = "stars", from_count: int = 0, over_stage: str = ""):
    """The shards of ``from_stage`` into ``stars.h5`` (module docstring); with ``over_stage``, laid over that stage's
    ``stars.h5`` (a rung of the ladder over the stage it retried)."""
    from ..star_inference import star_stage as ss
    from .runner import missing_indices
    if from_count < 1:
        raise ValueError("star-merge needs --from-count ≥ 1")
    missing = missing_indices(ctx.output_root, from_stage, from_count)
    if missing:
        raise RuntimeError(f"stage {from_stage}: shards {missing} are not done")
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    shards = [ctx.stage_dir(from_stage) / f"shard_{i:04d}.h5" for i in range(from_count)]
    shards = [p for p in shards if p.exists()]                                     # done, no star: no shard
    if over_stage:
        base = ctx.stage_dir(over_stage) / "stars.h5"
        if not base.exists():
            raise FileNotFoundError(f"{base}: --over-stage needs that stage's merged file")
        n = ss.overlay(shards, base, ctx.output_dir / "stars.h5")
    else:
        n = ss.merge(shards, ctx.output_dir / "stars.h5")
    stage = ss.read(ctx.output_dir / "stars.h5")
    status = np.char.decode(stage["stars"]["status"].astype("S8"))
    rung = stage["stars"].get("rung", np.zeros(n, np.int64))
    return {"stars": n, **{s: int(np.sum(status == s)) for s in np.unique(status)},
            "rungs": {str(r): int(np.sum(rung == r)) for r in np.unique(rung)}}
