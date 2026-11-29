"""Production's route on the gold sample: importance sampling with the head of T1's one model, the template plus an LSP
on the G band (study 62), scored against the gold references (lab notebook A54, "v3"; design
T1_production_rehearsal_and_dr4_first_look.md, H3, H3a).

* ``production-is``: index i takes star i of a gold selection (``grid_refinement.select_stratified``, the same options
  as ``gold-reference``: ``lsp`` for the stars with an LSP, ``indices`` for a subset), gives the head the star's G rows
  (``g_rows``: the head reads G only), draws ``head_draws`` samples of (ν_c, Γ, s, c, σ_L, ν_L, Q_L), and for each K of
  ``is_draws`` estimates the star's terms on the gold reference's population densities by importance sampling in seven
  dimensions,

      Î(Λ) = (1/K) Σ_k L(z_k) π(z_k) p_Λ(x_k, u_k) / q(z_k),
      z = (log₁₀ ν_c, log₁₀ n, log₁₀ Q, s, log₁₀ σ_L, log₁₀ ν_L, log₁₀ Q_L),

  q the head's kernels in z mixed with the box's uniform density (``importance_terms.head_proposal``), π uniform in q,
  s and the LSP's box (the per-star stage's interim prior), L the grid's pointwise likelihood with the LSP
  (``CellEvaluator(lsp_model=True)``): the quantity ``gold-reference --lsp`` integrates by nested sampling, so their
  difference is the route's error. A star without an LSP (gold-v2, v3 (a)) has the same model: its negligible LSP's
  integral shifts every term by one constant, which the scoring's centring removes. Each arm ``is<K>`` stores its terms,
  standard errors, ESS, k̂ and seconds (the head's draws included; every compiled shape warmed up first). Writes
  ``star_<i>.npz``.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``z``               z           the seven coordinates above, (K, 7)
``terms``           log Î(Λ)    the star's term for each population density
``se``              —           its standard error from the draws [nat]
``k_hat``           k̂           Pareto-smoothed importance sampling's tail shape: the route's flag
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A54, "The gold sample", section "v3".
"""
from __future__ import annotations

import json
import time

import numpy as np

from .grid_refinement import WIDTH_D, WIDTH_X, X_RANGE, population_densities, select_stratified
from .registry import task

HEAD_NAMES = ("frequency", "linewidth", "shape", "dnu_factor", "lsp_sigma", "lsp_frequency", "lsp_quality")


def g_rows(token):
    """The star's tokens on its G rows alone, as the G-band head was trained (``G_ONLY`` stars): the rows whose band is
    G, times from the first of them, the context's row count theirs."""
    from ..amortized.stream import VALUE_FEATURES, StarTokens
    keep = token.values[:, VALUE_FEATURES.index("band_G")] > 0.5
    if not keep.any():
        raise ValueError(f"star {token.source_id} has no G rows")
    dt = token.dt[keep]
    context = np.array(token.context, float)
    context[-1] = int(keep.sum())                                    # CONTEXT's last entry: n_rows
    return StarTokens(token.source_id, dt - dt.min(), token.values[keep], context, token.theta)


def z_of_draws(draws) -> np.ndarray:
    """The head's draws (physical: ν_c, Γ [d⁻¹], s, c, σ_L, ν_L [d⁻¹], Q_L) in z, (K, 7); non-finite rows dropped."""
    from ..amortized import importance_terms as it
    z4 = it.z_of_theta(*(draws[n] for n in HEAD_NAMES[:4]))
    z = np.concatenate([z4, np.log10(np.stack([draws[n] for n in HEAD_NAMES[4:]], axis=-1))], axis=-1)
    return z[np.all(np.isfinite(z), axis=1)]


@task("production-is")
def production_is(ctx, head: str = "", strata: str = "0,0.1,0.3,1,3,1e9", stratum_counts: str = "",
                  epoch_strata: str = "", n_draw: int = 6000, seed: int = 55, lsp: bool = False, indices: str = "",
                  offsets_x: str = "-0.3,-0.2,-0.1,-0.05,0,0.05,0.1,0.2,0.3", offsets_d: str = "-0.04,0,0.04",
                  head_draws: int = 512, head_steps: int = 32, is_draws: str = "1024,4096,16384", n_q: int = 9,
                  n_s: int = 7, refits: int = 1, chunk: int = 16384, x_range: str = "", arm_seed: int = 0):
    """Star ``ctx.index`` of the gold selection (or ``indices[ctx.index]``) through production's route (module
    docstring). ``head``: the one model's G-band head (``train-posterior --template --lsp --g-only``, a portable
    ``model.eqx``; relative to the project's results folder). The selection's options and ``offsets_*``, ``refits``,
    ``x_range`` must be the gold references' so the terms compare."""
    import dataclasses
    from pathlib import Path

    import jax

    from ..amortized import importance_terms as it
    from ..amortized.checkpoints import load_portable
    from ..amortized.stream import pack
    from ..star_inference.grid_evaluator import BATCH_LADDER, CellEvaluator, GridPriors
    from ..star_inference.lsp_marginal import LSPPrior
    from ..star_inference.star_stage import U_RANGE
    if indices:
        ctx = dataclasses.replace(ctx, index=int(indices.split(",")[ctx.index]))
    if not head:
        raise ValueError("production-is needs --head: the one model's G-band head")
    edges = [float(v) for v in strata.split(",")]
    counts = tuple(int(v) for v in stratum_counts.split(",")) if stratum_counts.strip() else 12
    epochs = [float(v) for v in epoch_strata.split(",")] if epoch_strata.strip() else None
    snr, theta, star, stratum, token = select_stratified(ctx.index, edges, counts, n_draw, seed, epochs, lsp)
    path = Path(head) if Path(head).is_absolute() else Path(ctx.output_root).parent / head
    model, _ = load_portable(path)
    missing = [n for n in HEAD_NAMES if n not in model.space.names]
    if missing:
        raise ValueError(f"{path} infers {model.space.names}, not the one model's (missing {missing})")
    batch = pack([g_rows(token)])
    dens = population_densities(theta, [float(v) for v in offsets_x.split(",")],
                                [float(v) for v in offsets_d.split(",")])
    densities = [lp for *_, lp in dens]
    priors = GridPriors(n_q=n_q, n_s=n_s, refits=refits)
    xr = tuple(float(v) for v in x_range.split(",")) if x_range else X_RANGE
    box = it.Box.of(xr, U_RANGE, priors.q_range, LSPPrior().box())
    ev = CellEvaluator(star, priors, chunk=chunk, lsp_model=True)
    ks = [int(v) for v in is_draws.split(",") if v.strip()]
    print(f"star {ctx.index} (stratum {stratum}){' with its LSP' if lsp else ''}: S/N {snr:.2f}, {len(star.y)} G rows, "
          f"device {jax.devices()[0]}", flush=True)

    def draws_of():
        d = model.sample(batch, jax.random.PRNGKey(arm_seed + ctx.index), head_draws, steps=head_steps, method="heun")
        return z_of_draws({n: np.asarray(d[n])[0] for n in HEAD_NAMES})

    z_head = draws_of()                                              # warm-up: the sampler and each likelihood batch
    for size in sorted({next((b for b in BATCH_LADDER if b >= k), k) for k in ks}):
        ev.likelihoods(it.theta_of_z(it.head_proposal(z_head, box).sample(size, np.random.default_rng(0))))
    t0 = time.time()
    z_head = draws_of()
    head_seconds = time.time() - t0
    print(f"head: {len(z_head)} finite draws of {head_draws} in {head_seconds:.1f} s", flush=True)
    rng = np.random.default_rng(arm_seed + 7919 * ctx.index)
    out, rows = {"head/z": z_head}, {}
    for k in ks:
        t0 = time.time()
        r = it.estimate(ev, it.head_proposal(z_head, box), box, k, densities, rng)
        name = f"is{k}"
        out[f"{name}/terms"], out[f"{name}/se"], out[f"{name}/ess_population"] = r.terms, r.se, r.ess_population
        rows[name] = {"seconds": time.time() - t0 + head_seconds, "head_seconds": head_seconds,
                      "evaluations": r.n_evaluations, "ess": r.ess, "k_hat": r.k_hat, "log_z": r.log_z,
                      "se_max": float(np.max(r.se))}
        print(f"{name}: log Z {r.log_z:.2f}, ESS {r.ess:.0f}, k̂ {r.k_hat:.2f}, se ≤ {np.max(r.se):.3f} nat, "
              f"{rows[name]['seconds']:.1f} s", flush=True)
    meta = {"index": ctx.index, "stratum": stratum, "snr": snr, "theta": theta.tolist(), "rows": int(len(star.y)),
            "lsp": bool(lsp), "head": str(head), "head_draws": head_draws, "head_steps": head_steps,
            "offsets": [[a, b] for a, b, _ in dens], "widths": [WIDTH_X, WIDTH_D], "x_range": list(xr),
            "device": str(jax.devices()[0]), "arms": rows}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    final = ctx.output_dir / f"star_{ctx.index:03d}.npz"
    tmp = final.with_suffix(".tmp.npz")
    np.savez(tmp, **out, meta=np.array(json.dumps(meta, default=float)))
    tmp.replace(final)
    return {"star": ctx.index, "stratum": stratum, "snr": snr,
            **{f"{n}_k_hat": v["k_hat"] for n, v in rows.items()}, **{f"{n}_seconds": v["seconds"] for n, v in rows.items()}}
