"""The gold sample: reference terms by nested sampling for an S/N-stratified set of simulated T1 stars, kept apart as the
standard every method is scored against, and grown by new runs, never recomputed (study 70; lab notebook A54).

* ``gold-reference``: index i takes star i of the stratified selection (``grid_refinement.select_stratified`` with
  ``stratum_counts``: the first stars of each stratum are the same whatever the counts, so studies 55 and 59's 60 stars
  are the first 12 of each stratum) and computes its terms on the grid of population densities around its truth
  (``grid_refinement.population_densities``) by ``runs`` independent nested-sampling runs (``nested_reference``):

      log I(Λ) = log mean_r I_r(Λ),      its error from the runs' spread and each run's volume-shrinkage spread.

  Writes ``star_<i>.npz``: the terms, each run's terms, evidence, dead points (z, log L, posterior log weights: other
  population densities can be computed from them later), and the star's selection (seed, draws, stratum, position).
  Each run is saved as it finishes (``star_<i>_run<r>.npz``), so a task stopped by its time limit and run again does
  only the runs it lacks. ``reuse_run``: an earlier run of the same study whose ``star_<i>.npz`` for this stage, if
  present and made with the same selection and settings, is copied instead of recomputed (gold-v1 keeps gold-v0's
  finished stars).
* ``gold-summary --from-stage S --from-count N``: every ``star_<i>.npz`` into ``gold.npz`` (terms and their errors per
  star; each run's dead points) and ``gold.json`` (one row per star): the gold sample, fetched.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``terms``           log I(Λ)    the star's term for each population density, the runs combined
``terms_runs``      log I_r(Λ)  each run's terms, (runs, M)
``terms_sd``        —           each run's spread over the simulated volume shrinkages, (runs, M) [nat]
``runs``            —           independent nested-sampling runs per star
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A54, "The gold sample".
"""
from __future__ import annotations

import json
import time

import numpy as np

from .grid_refinement import WIDTH_D, WIDTH_X, X_RANGE, population_densities, select_stratified
from .registry import task

GOLD_STRATA = "0,0.1,0.3,1,3,1e9"
GOLD_COUNTS = "20,20,24,32,32"            # bright-weighted: where the network misses and the methods fail (2026-11-26)


@task("gold-reference")
def gold_reference(ctx, strata: str = GOLD_STRATA, stratum_counts: str = GOLD_COUNTS, n_draw: int = 6000,
                   seed: int = 55, offsets_x: str = "-0.3,-0.2,-0.1,-0.05,0,0.05,0.1,0.2,0.3",
                   offsets_d: str = "-0.04,0,0.04", n_q: int = 9, n_s: int = 7, refits: int = 1, chunk: int = 16384,
                   runs: int = 2, n_live: int = 1000, delete: float = 0.5, inner_steps: int = 20, alpha: float = 0.1,
                   max_iterations: int = 5000, x_range: str = "", reuse_run: str = ""):
    """Star ``ctx.index`` of the stratified selection to its gold reference terms (module docstring): ``runs``
    nested-sampling runs of ``n_live`` live points, ``delete`` of them replaced per step by ``inner_steps`` slice moves,
    the prior the population densities' mixture with ``alpha`` of the box (``nested_reference``); the likelihood the
    grid's pointwise one (``CellEvaluator``, ``refits`` outlier refits; ``n_q``, ``n_s`` unused by it, kept so that the
    evaluator matches the arms'). ``x_range``: "lo,hi" of x ("" for the studies' own). ``reuse_run``: an earlier run's
    name whose finished star, made with the same selection and settings, is copied (module docstring)."""
    import jax

    from ..amortized import importance_terms as it
    from ..amortized.nested_reference import nested_terms
    from ..star_inference.grid_evaluator import CellEvaluator, GridPriors
    from ..star_inference.star_stage import U_RANGE
    from ..stars.solar_like import large_separation
    counts = tuple(int(v) for v in stratum_counts.split(","))
    snr, theta, star, stratum, _ = select_stratified(ctx.index, [float(v) for v in strata.split(",")], counts, n_draw,
                                                     seed)
    j = ctx.index - int(np.sum(counts[:stratum]))
    ox = [float(v) for v in offsets_x.split(",")]
    od = [float(v) for v in offsets_d.split(",")]
    dens = population_densities(theta, ox, od)
    x_true, d_true = float(np.log10(theta[1])), float(np.log10(theta[4] * large_separation(theta[1])))
    centres = np.array([[x_true + a, d_true + b] for a, b, _ in dens])
    priors = GridPriors(n_q=n_q, n_s=n_s, refits=refits)
    xr = tuple(float(v) for v in x_range.split(",")) if x_range else X_RANGE
    box = it.Box.of(xr, U_RANGE, priors.q_range)
    ev = CellEvaluator(star, priors, chunk=chunk)
    print(f"star {ctx.index} (stratum {stratum}, position {j}): S/N {snr:.2f}, {len(star.y)} rows, "
          f"device {jax.devices()[0]}", flush=True)
    settings = {"n_live": n_live, "delete": delete, "inner_steps": inner_steps, "alpha": alpha}
    same = {"seed": seed, "n_draw": n_draw, "strata": strata, "stratum_counts": stratum_counts, "settings": settings,
            "offsets": [[a, b] for a, b, _ in dens], "refits": refits, "x_range": list(xr)}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    final = ctx.output_dir / f"star_{ctx.index:03d}.npz"
    if reuse_run:
        old_file = ctx.output_dir.parent.parent / reuse_run / ctx.output_dir.name / final.name
        reused = _reuse(old_file, final, ctx.index, same, runs)
        if reused is not None:
            print(f"star {ctx.index}: copied from {reuse_run} (runs differ by at most {reused['spread_max']:.3f} nat)",
                  flush=True)
            return reused
    t0 = time.time()
    out, per_run = {}, []
    for r in range(runs):
        part = ctx.output_dir / f"star_{ctx.index:03d}_run{r}.npz"
        if part.exists():                                 # done before a time limit stopped the task
            with np.load(part) as z:
                saved = {k: z[k] for k in z.files if k != "meta"}
                run_meta = json.loads(str(z["meta"]))
            if run_meta["same"] == json.loads(json.dumps(same)):
                out.update({f"run{r}/{k}": v for k, v in saved.items()})
                per_run.append(run_meta["run"])
                print(f"run {r}: kept from an earlier attempt, log Z_env {run_meta['run']['log_z_env']:.2f}", flush=True)
                continue
        res = nested_terms(ev, box, [lp for *_, lp in dens], centres, np.array([WIDTH_X, WIDTH_D]),
                           jax.random.PRNGKey(1000 * ctx.index + r), np.random.default_rng(1000 * ctx.index + r),
                           n_live=n_live, delete=delete, inner_steps=inner_steps, alpha=alpha,
                           max_iterations=max_iterations)
        out[f"run{r}/terms"], out[f"run{r}/terms_sd"] = res.terms, res.terms_sd
        out[f"run{r}/z"], out[f"run{r}/log_l"], out[f"run{r}/log_w"] = res.z, res.log_l, res.log_w
        per_run.append({"log_z_env": res.log_z_env, "log_z_env_sd": res.log_z_env_sd, "log_c": res.log_c,
                        "evaluations": res.n_evaluations, "iterations": res.iterations, "converged": res.converged,
                        "ess": res.ess, "seconds": res.seconds})
        tmp = ctx.output_dir / f"star_{ctx.index:03d}_run{r}.tmp.npz"
        np.savez(tmp, **{k.split("/", 1)[1]: v for k, v in out.items() if k.startswith(f"run{r}/")},
                 meta=np.array(json.dumps({"same": same, "run": per_run[-1]}, default=float)))
        tmp.replace(part)
        print(f"run {r}: log Z_env {res.log_z_env:.2f} ± {res.log_z_env_sd:.2f}, {res.iterations} iterations, "
              f"{res.n_evaluations} likelihoods, ESS {res.ess:.0f}, converged {res.converged}, {res.seconds:.0f} s",
              flush=True)
    runs_terms = np.array([out[f"run{r}/terms"] for r in range(runs)])
    out["terms"] = np.logaddexp.reduce(runs_terms, axis=0) - np.log(runs)
    out["terms_runs"] = runs_terms
    spread = float(np.max(np.std(runs_terms, axis=0, ddof=1))) if runs > 1 else float("nan")
    meta = {"index": ctx.index, "stratum": stratum, "position": j, "snr": snr, "theta": theta.tolist(),
            "seed": seed, "n_draw": n_draw, "strata": strata, "stratum_counts": stratum_counts,
            "rows": int(len(star.y)), "offsets": [[a, b] for a, b, _ in dens], "x_range": xr, "u_range": U_RANGE,
            "q_range": list(priors.q_range), "refits": refits, "runs": per_run, "spread_max": spread,
            "settings": settings,
            "device": str(jax.devices()[0]), "seconds": time.time() - t0}
    tmp = ctx.output_dir / f"star_{ctx.index:03d}.tmp.npz"
    np.savez(tmp, **out, meta=np.array(json.dumps(meta, default=float)))
    tmp.replace(final)
    print(f"star {ctx.index}: runs differ by at most {spread:.3f} nat, {meta['seconds']:.0f} s", flush=True)
    return {"star": ctx.index, "stratum": stratum, "snr": snr, "spread_max": spread,
            "converged": all(p["converged"] for p in per_run)}


def _reuse(old_file, final, index: int, same: dict, runs: int) -> dict | None:
    """Copy an earlier run's finished star to ``final`` if it was made with the same selection and settings (``same``)
    and as many runs; returns the task's summary row, or None (missing, or different: computed afresh)."""
    import shutil
    if not old_file.exists():
        return None
    with np.load(old_file) as z:
        meta = json.loads(str(z["meta"]))
    keys = ("seed", "n_draw", "strata", "stratum_counts", "settings", "offsets", "refits")
    if meta.get("index") != index or len(meta.get("runs", [])) != runs or any(
            json.loads(json.dumps(meta.get(k))) != json.loads(json.dumps(same[k])) for k in keys):
        return None
    if list(meta.get("x_range", [])) != list(same["x_range"]):
        return None
    tmp = final.with_suffix(".tmp.npz")
    shutil.copyfile(old_file, tmp)
    tmp.replace(final)
    return {"star": index, "stratum": meta["stratum"], "snr": meta["snr"], "spread_max": meta["spread_max"],
            "converged": all(p["converged"] for p in meta["runs"]), "reused": True}


@task("gold-summary")
def gold_summary(ctx, from_stage: str = "reference", from_count: int = 0):
    """Every ``star_<i>.npz`` of ``from_stage`` into ``gold.npz`` and ``gold.json`` (module docstring)."""
    if from_count < 1:
        raise ValueError("gold-summary needs --from-count")
    files = [ctx.stage_dir(from_stage) / f"star_{i:03d}.npz" for i in range(from_count)]
    missing = [i for i, f in enumerate(files) if not f.exists()]
    if missing:
        raise RuntimeError(f"stage {from_stage}: stars {missing} are missing")
    arrays, rows = {}, []
    for i, f in enumerate(files):
        with np.load(f) as z:
            rows.append(json.loads(str(z["meta"])))
            for k in z.files:
                if k != "meta":
                    arrays[f"{i}/{k}"] = z[k]
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ctx.output_dir / "gold.npz", **arrays)
    (ctx.output_dir / "gold.json").write_text(json.dumps(rows, indent=1))
    return {"stars": len(rows), "converged": sum(all(p["converged"] for p in r["runs"]) for r in rows)}
