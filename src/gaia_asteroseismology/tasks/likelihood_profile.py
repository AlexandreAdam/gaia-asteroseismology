"""Where the pointwise likelihood's time goes, on one GPU, without and with the LSP (study 92).

Nested sampling for the gold sample spends ≈ 10⁶ likelihood calls a run and runs at ≈ 335 calls a second on an A100
(gold-v2's 168 runs), and the grid's batched path at ≈ 1 400 (study 47: 44 ms a 63-point cell at batch 16 384): one
call is ≈ 0.7 ms of an A100 at best. A call is not one Gaussian likelihood: the amplitude is integrated by Laplace
(``newton_steps`` Newton steps, each g′ and g″ by nested forward derivatives) and, for a star with outliers, the
outlier EM re-run at Â ``refits`` times: ≈ (refits + 1) × (4 × newton_steps + 5) evaluations of the Gaussian
likelihood. This task measures each factor.

* ``likelihood-profile``: one star of a gold selection (``select_stratified``, as ``gold-reference``). Rows of θ are
  drawn around the star's truth (±``jitter`` dex in ν_c, Γ, c and the LSP's three, ±``jitter`` in s), the region where
  a run spends its late iterations. For the model without the LSP (θ's first four columns) and with it (all seven),
  each arm is the pointwise function ``CellEvaluator.point_function`` vmapped (nested sampling's path) and jitted:

      baseline   the reference's settings (newton_steps 6, refits 1), at batch 64, 512 (one NS step's deleted points)
                 and ``batch`` (the grid's);
      newton3    3 Newton steps;            newton0   none (the Laplace at the prior's centre: the floor);
      refits0    the EM once, not re-run;   no_em     the outlier EM off (the Gaussian likelihood);
      float32    the baseline's arrays and θ in single precision;

  the variants at ``batch``. Each arm: compilation (the first call), then the best of ``repeats`` calls on the same
  rows (``block_until_ready``), µs a call; the compiled program's size (HLO lines, fusions, while loops, custom calls:
  the kernel count behind the latency); and its log L against the baseline's on the same rows (the largest |Δ| and
  the spread of Δ about its mean: the constant part cancels in a population fit, the spread does not). Then the
  nested sampler itself (``nested_runs``, the reference's settings) for ``ns_iterations`` steps, with 1 run and with
  several stepped together (``ns_batches``: one batch of every run's replaced points a step), each step timed: the
  first includes the compilation, the others give calls a second against the number of runs. ``profile_<index>.json`` is rewritten after each arm; no arm starts after
  ``max_minutes``.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``us_per_call``     —           GPU microseconds per likelihood call, the best repeat
``delta_max``       —           max |log L_arm − log L_baseline| over the rows [nat]
``delta_spread``    —           standard deviation of that difference about its mean [nat]
``hlo``             —           compiled program: lines, fusions, while loops, custom calls
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A54, "The gold sample" (v3: the LSP references' cost).
"""
from __future__ import annotations

import json
import re
import time

import numpy as np

from .registry import task

ARMS = (("baseline", {}), ("newton3", {"newton_steps": 3}), ("newton0", {"newton_steps": 0}),
        ("refits0", {"refits": 0}), ("no_em", {"outliers": False}), ("float32", {"float32": True}))


def theta_rows(tok_theta, n: int, jitter: float, seed: int, lsp: bool) -> np.ndarray:
    """``n`` rows of θ = (ν_c, Γ, s, c[, σ_L, ν_L, Q_L]) around the truth (module docstring)."""
    t = np.asarray(tok_theta, float)
    rng = np.random.default_rng(seed)
    cols = [1, 2, 3, 4] + ([7, 8, 9] if lsp else [])
    out = np.empty((n, len(cols)))
    for j, c in enumerate(cols):
        if c == 3:                                                    # s, the shape, on [0, 1]
            out[:, j] = np.clip(t[c] + rng.uniform(-jitter, jitter, n), 0.0, 1.0)
        else:
            out[:, j] = t[c] * 10 ** rng.uniform(-jitter, jitter, n)
    if lsp:
        out[:, 6] = np.maximum(out[:, 6], 1.0)                       # Q_L ≥ 1, the prior's floor
    return out


def hlo_counts(compiled) -> dict:
    """The compiled program's size: lines, fusions, while loops, custom calls (cuSOLVER and cuBLAS kernels)."""
    try:
        text = compiled.as_text()
    except Exception:                                                 # noqa: BLE001  (backend without text)
        return {}
    return {"lines": text.count("\n"), "fusions": len(re.findall(r"\bfusion\(", text)) + text.count(" fusion("),
            "whiles": len(re.findall(r"\bwhile\(", text)), "custom_calls": len(re.findall(r"custom-call\(", text))}


@task("likelihood-profile")
def likelihood_profile(ctx, strata: str = "0,0.1,0.3,1,3,1e9", stratum_counts: str = "", epoch_strata: str = "",
                       n_draw: int = 6000, seed: int = 55, lsp: bool = False, batch: int = 16384, repeats: int = 3,
                       jitter: float = 0.1, ns_iterations: int = 3, ns_live: int = 1000, ns_batches: str = "1",
                       models: str = "template,lsp",
                       arms: str = ",".join(a for a, _ in ARMS), max_minutes: float = 50.0, prior: str = ""):
    """Time the pointwise likelihood of star ``ctx.index`` by arm and batch size, then a few nested-sampling steps
    (module docstring). ``lsp``: the star from the pool drawn with an LSP (as
    ``gold-reference --lsp``). ``models``: "template" (θ's four columns), "lsp" (seven), or both. ``ns_live``: the sampler's live
    points (the reference's 1 000; fewer for a local check). ``ns_batches``: "1,4,8": for each, that many runs stepped
    together (``nested_runs``) for ``ns_iterations`` steps, each step timed (the first includes the compilation).
    ``arms`` "": the sampler alone."""
    import jax
    import jax.numpy as jnp

    from ..amortized import importance_terms as it
    from ..amortized.nested_reference import nested_runs
    from ..star_inference import grid_evaluator as ge
    from ..star_inference.lsp_marginal import LSPPrior
    from ..star_inference.star_stage import U_RANGE
    from ..stars.seismic_prior import seismic_prior
    from ..stars.solar_like import large_separation
    from .grid_refinement import WIDTH_D, WIDTH_X, population_densities, select_stratified
    t_start = time.monotonic()
    counts = tuple(int(v) for v in stratum_counts.split(","))
    edges = [float(v) for v in strata.split(",")]
    epochs = [float(v) for v in epoch_strata.split(",")] if epoch_strata.strip() else None
    sp = seismic_prior(prior)
    snr, theta, star, stratum, tok = select_stratified(ctx.index, edges, counts, n_draw, seed, epochs, lsp, prior=prior)
    device = jax.devices()[0]
    out = {"index": ctx.index, "stratum": stratum, "snr": float(snr), "rows": int(len(star.y)),
           "outliers": bool(star.has_outliers), "theta": np.asarray(tok.theta, float).tolist(), "device": str(device),
           "batch": batch, "jitter": jitter, "arms": [], "ns": []}
    print(f"star {ctx.index} (stratum {stratum}): S/N {snr:.2f}, {len(star.y)} rows, outliers {star.has_outliers}, "
          f"device {device}", flush=True)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)

    def save():
        tmp = ctx.output_dir / f"profile_{ctx.index:03d}.tmp.json"          # one file a task: the array shares the
        tmp.write_text(json.dumps(out, indent=1))                            # stage's folder (v0 overwrote one file)
        tmp.replace(ctx.output_dir / f"profile_{ctx.index:03d}.json")

    def late():
        return time.monotonic() - t_start > 60 * max_minutes

    wanted = set(arms.split(",")) - {""}
    for model in models.split(","):
        with_lsp = model == "lsp"
        rows = theta_rows(tok.theta, batch, jitter, seed + ctx.index, with_lsp)
        reference = None
        plan = [("baseline", {}, b) for b in sorted({64, 512, batch}) if "baseline" in wanted]
        plan += [(n, o, batch) for n, o in ARMS if n != "baseline" and n in wanted]
        for name, opts, b in plan:
            if late():
                print(f"budget spent: {model} {name} at {b} not run", flush=True)
                continue
            if name == "no_em" and not star.has_outliers:
                continue                                              # the same program as the baseline
            priors = ge.GridPriors.from_seismic(sp, newton_steps=opts.get("newton_steps", 6), refits=opts.get("refits", 1))
            ev = ge.CellEvaluator(star, priors, lsp_model=with_lsp)
            if "outliers" in opts:
                ev.outliers = opts["outliers"]
            if opts.get("float32"):
                ev.arrays = jax.tree.map(lambda v: v.astype(jnp.float32) if jnp.issubdtype(v.dtype, jnp.floating)
                                         else v, ev.arrays)
            dtype = jnp.float32 if opts.get("float32") else jnp.float64
            th = jnp.asarray(rows[:b], dtype)
            f = jax.jit(jax.vmap(ev.point_function()))
            t0 = time.monotonic()
            try:
                compiled = f.lower(th).compile()
                ll = np.asarray(compiled(th).block_until_ready(), float)
            except Exception as e:                                    # noqa: BLE001  (an arm that fails is a result)
                out["arms"].append({"model": model, "arm": name, "batch": b, "error": repr(e)[:400]})
                print(f"{model} {name} at {b}: {e!r}"[:300], flush=True)
                save()
                continue
            first = time.monotonic() - t0
            best = np.inf
            for _ in range(repeats):
                t1 = time.monotonic()
                compiled(th).block_until_ready()
                best = min(best, time.monotonic() - t1)
            arm = {"model": model, "arm": name, "batch": b, "seconds_first": first, "seconds": best,
                   "us_per_call": 1e6 * best / b, "calls_per_second": b / best, "out_dtype": str(compiled(th).dtype),
                   "finite": float(np.isfinite(ll).mean()), "hlo": hlo_counts(compiled)}
            if name == "baseline" and b == batch:
                reference = ll
            if reference is not None and b == batch and name != "baseline":
                d = (ll - reference)[np.isfinite(ll) & np.isfinite(reference)]
                arm["delta_max"] = float(np.max(np.abs(d))) if d.size else None
                arm["delta_spread"] = float(np.std(d)) if d.size else None
            out["arms"].append(arm)
            print(f"{model} {name} at {b}: compile+first {first:.0f} s, {arm['us_per_call']:.1f} µs a call "
                  f"({arm['calls_per_second']:.0f}/s)"
                  + (f", Δ max {arm['delta_max']:.2e}, spread {arm['delta_spread']:.2e}" if "delta_max" in arm and
                     arm["delta_max"] is not None else ""), flush=True)
            save()

        if ns_iterations > 0 and not late():                          # the sampler itself, the reference's settings
            ev = ge.CellEvaluator(star, ge.GridPriors.from_seismic(sp), lsp_model=with_lsp)
            dens = population_densities(theta, [0.0], [0.0])
            x_true = float(np.log10(theta[1]))
            d_true = float(np.log10(theta[4] * large_separation(theta[1])))
            box = it.Box.of(sp.core_x, U_RANGE, tuple(sp.q_core))
            for n_runs in (int(v) for v in ns_batches.split(",")):     # runs stepped together: one batch a step
                if late():
                    print(f"budget spent: {model} NS with {n_runs} runs not run", flush=True)
                    continue
                res = nested_runs(ev, box, [lp for *_, lp in dens], np.array([[x_true, d_true]]),
                                  np.array([WIDTH_X, WIDTH_D]),
                                  [jax.random.PRNGKey(1000 * ctx.index + r) for r in range(n_runs)],
                                  [np.random.default_rng(1000 * ctx.index + r) for r in range(n_runs)],
                                  n_live=ns_live, max_iterations=ns_iterations,
                                  lsp_box=LSPPrior.from_seismic(sp).box() if with_lsp else None)
                secs = list(res[0].step_seconds)
                calls = [int(sum(r.step_calls[i] for r in res)) for i in range(len(secs))]
                steady = (sum(calls[1:]) / sum(secs[1:])) if len(secs) > 1 else None
                out["ns"].append({"model": model, "runs": n_runs, "step_seconds": secs, "step_calls": calls,
                                  "calls_per_second": steady})
                print(f"{model} NS, {n_runs} runs together: first step {secs[0]:.0f} s (compile), then "
                      + ", ".join(f"{s:.0f} s / {c} calls" for s, c in zip(secs[1:], calls[1:], strict=True))
                      + (f": {steady:.0f} calls/s" if steady else ""), flush=True)
                save()
    base = [a for a in out["arms"] if a.get("arm") == "baseline" and a.get("batch") == batch]
    return {"arms": len(out["arms"]), "us_per_call": {a["model"]: round(a["us_per_call"], 1) for a in base}}
