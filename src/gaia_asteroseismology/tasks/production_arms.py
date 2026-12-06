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
  standard errors, ESS, k̂ and seconds (the head's draws included; every compiled shape warmed up first); the largest
  arm also keeps its draws (z, log L, log q, log π: design §2b, so that any population model's term is computed later
  without the star, log Î = log mean exp(log L + log π − log q + log p_Λ)). Writes ``star_<i>.npz``.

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

from ..stars.seismic_prior import seismic_prior
from .grid_refinement import (
    FLOW_ARMS,
    FLOW_BATCH,
    WIDTH_D,
    WIDTH_X,
    population_densities,
    population_gaussian,
    project_path,
    select_stratified,
)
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


def smc_terms(model, encoding, ev, box, theta, densities, pop_pilot: str, n: int, steps: int, n_checkpoints: int,
              mh_moves: int, fit_steps: int, key):
    """The ``smc<N>`` arm (``production_is``' docstring): the star's terms on every density from one twisted-SMC run."""
    from types import SimpleNamespace

    import jax
    import jax.numpy as jnp

    from ..amortized import guided_flow as gf
    from ..amortized.importance import psis
    from .grid_refinement import population_gaussian
    pilot = [float(v) for v in pop_pilot.split(",")]
    mean, cov = population_gaussian(theta, *pilot)
    pilot_density = population_densities(theta, pilot[:1], pilot[1:])[0][2]
    sde = model.head.sde
    k_fit, k_run = jax.random.split(key)
    un, _ = gf.sample_with_density(model.head, encoding, gf.NoGuidance(), k_fit, 1024, fit_steps)
    un = np.asarray(un, float)
    aux = gf.aux_conditional(model.space, un, lsp=True)
    fit = gf.fit_mixture(un[np.all(np.isfinite(un), axis=1)], sde, model.space.names, n_components=3, inflate=1.2)
    log_lpi = gf.phi_log_target(model.space, ev.point_function(), box.lo, box.hi,
                                -float(np.sum(np.log(np.asarray(box.hi[2:]) - np.asarray(box.lo[2:])))), aux, lsp=True)

    def log_tilt(phi):
        z, _ = gf.z_of_phi(model.space, jnp.asarray(phi, jnp.float64), lsp=True)
        return pilot_density(z[0], z[1]).astype(gf.F32)
    levels, betas = gf.checkpoints(steps, n_checkpoints, 0.3, sde)
    guide = gf.guidance("tmpd", model.space, sde, mean, cov)
    x, lw, log_z, n_res, acc = gf.smc(model.head, encoding, guide, log_tilt, k_run, n, steps, log_lpi=log_lpi,
                                      log_net=fit.log_pt, levels=levels, betas=betas, mh_moves=mh_moves)
    x, lw, log_z = np.asarray(x, float), np.asarray(lw, float), float(log_z)
    z = np.asarray(jax.vmap(lambda p: gf.z_of_phi(model.space, p, lsp=True)[0])(jnp.asarray(x)), float)
    ok = np.isfinite(lw) & np.all(np.isfinite(z), axis=1)
    base = pilot_density(z[:, 0], z[:, 1])
    terms, se, ess_pop = [], [], []
    for dens in densities:
        v = np.where(ok, lw + dens(z[:, 0], z[:, 1]) - base, -np.inf)
        top = np.max(v)
        a = np.exp(v - top) / np.sum(np.exp(v - top))
        terms.append(float(log_z + top + np.log(np.sum(np.exp(v - top)))))
        ess_pop.append(float(1.0 / np.sum(a**2)))
        se.append(float(np.sqrt(np.sum(a**2))))
    w = np.exp(lw[ok] - lw[ok].max())
    return SimpleNamespace(terms=np.array(terms), se=np.array(se), ess_population=np.array(ess_pop),
                           ess=float(w.sum() ** 2 / np.sum(w**2)), k_hat=float(psis(lw[ok])[1]), log_z=log_z,
                           n_evaluations=int(n * len(levels) * (1 + mh_moves) + n), resamplings=int(n_res),
                           acceptance=float(acc))


@task("production-is")
def production_is(ctx, head: str = "", strata: str = "0,0.1,0.3,1,3,1e9", stratum_counts: str = "",
                  epoch_strata: str = "", n_draw: int = 6000, seed: int = 55, lsp: bool = False, indices: str = "",
                  offsets_x: str = "-0.3,-0.2,-0.1,-0.05,0,0.05,0.1,0.2,0.3", offsets_d: str = "-0.04,0,0.04",
                  head_draws: int = 512, head_steps: int = 32, is_draws: str = "1024,4096,16384", n_q: int = 9,
                  n_s: int = 7, refits: int = 1, chunk: int = 16384, x_range: str = "", arm_seed: int = 0,
                  flow_draws: str = "", flow_forms: str = "none,tmpd", temper_particles: int = 0,
                  hybrid_cells: str = "", hybrid_draws: int = 16384, smc_particles: str = "", smc_steps: int = 256,
                  smc_checkpoints: int = 8, smc_mh: int = 2,
                  temper_seed: int = FLOW_BATCH, pop_pilot: str = "0,0", flow_steps: int = 0, kernel_head: str = "",
                  donors: str = "", donor_kind: str = "", prior: str = ""):
    """Star ``ctx.index`` of the gold selection (or ``indices[ctx.index]``) through production's route (module
    docstring). ``head``: the one model's G-band head (``train-posterior --template --lsp --g-only``, a portable
    ``model.eqx``; relative to the project's results folder). The selection's options and ``offsets_*``, ``refits``,
    ``x_range`` must be the gold references' so the terms compare. The population-specific arms (design §2b: rerun for
    each population model), as ``grid-refine``'s for study 59's head (A53): ``flow_draws``, for each K and each guidance
    of ``flow_forms`` an arm (``flow<K>`` unguided, ``tmpd<K>`` Tweedie-guided, ...), the guided probability-flow ODE's
    draws with their exact densities carried to the seven z coordinates (``guided_flow.to_z(lsp=True)``) as the
    proposal, integrated in ``flow_steps`` steps (0: ``head_steps``); the form ``mix`` (arm ``mix<K>``, A54's defensive
    mixture): K/2 draws of each of the unguided and the Tweedie-guided flow, every draw weighted by the mixture's
    density ½ q_unguided + ½ q_guided, its own flow's from the forward map and the other's at the draw
    (``guided_flow.log_density``), so that each flow covers where the other is thin; ``temper_particles``, the corrector T (``temper<N>``): ``temper_seed`` Tweedie-guided draws seed N
    particles tempered to the pilot population's posterior (``pop_pilot``, offsets from the truth) and reweighted to every
    density (``importance_terms.tempered_terms``). ``hybrid_cells``: for each C, an arm ``hybrid<C>`` (A51's network-seeded
    grid): an adaptive grid of at most C cells over (x, u), seeded by the head's densest draws and refined on the
    likelihood without the LSP (a proposal only), its cells drawn in proportion to their mass and the other five
    coordinates from the head's kernels and the box, ``hybrid_draws`` draws importance-weighted with the LSP's
    likelihood: the network finds the region, the grid resolves the aliases within it. ``smc_particles``: for each N, an
    arm ``smc<N>`` (A53's S4): twisted SMC on the network's reverse chain, ``smc_steps`` steps, guided to the pilot
    population, with Metropolis–Hastings moves under the star's exact likelihood at ``smc_checkpoints`` levels below
    noise 0.3 (``smc_mh`` moves each, the network's density replaced by a mixture fitted to its unguided draws): the
    likelihood moves the particles into the structure the network does not resolve. Its terms on the 27 densities are
    the pilot's Ẑ times the particles' weighted ratio of each density to the pilot's; their se from the weights alone
    (one run: the SMC's own variance is not in it). A population-conditioned network (study 95's ``--population``)
    is given the pilot population (``pop_pilot``'s centre, the densities' widths) in its context, so its own draws
    target the star's posterior under it (the guidance learnt): its unguided flow and kernels only. A 2-D head (study
    95's ``--parameters xd``: (frequency, dnu_factor) only; A67) needs ``kernel_head``, a 7-D head whose kernels give the
    other five coordinates: each flow arm is then the hybrid's construction with the flow in place of the grid, the box's
    uniform (a tenth) or the flow's (x, u) (``guided_flow.FlowPair``, its density at any point by the reverse ODE) times
    the kernels' other five mixed half with their box (``mix``: the two flows' pairs half and half); its ``head/z`` and
    ``is<K>`` arms are the kernel head's. ``donors``, ``donor_kind``: the out-of-distribution gold sample's stars (study
    104; ``gold-reference``'s options)."""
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
    donors = project_path(ctx, donors)
    sp = seismic_prior(prior)
    snr, theta, star, stratum, token = select_stratified(ctx.index, edges, counts, n_draw, seed, epochs, lsp, donors,
                                                         donor_kind, prior=prior)
    path = Path(head) if Path(head).is_absolute() else Path(ctx.output_root).parent / head
    model, _ = load_portable(path)
    two_d = tuple(model.space.names) == ("frequency", "dnu_factor")
    kernels = model
    if two_d:                                         # a 2-D head (docstring): the other five from a 7-D head's kernels
        if not kernel_head:
            raise ValueError(f"{path} infers only (frequency, dnu_factor): give --kernel-head, a 7-D head")
        if temper_particles or smc_particles.strip() or hybrid_cells.strip():
            raise ValueError("a 2-D head runs the flow arms (and the kernel head's is<K>) only")
        kpath = Path(kernel_head) if Path(kernel_head).is_absolute() else Path(ctx.output_root).parent / kernel_head
        kernels, _ = load_portable(kpath)
    missing = [n for n in HEAD_NAMES if n not in kernels.space.names]
    if missing:
        raise ValueError(f"{path} infers {kernels.space.names}, not the one model's (missing {missing})")
    batch = pack([g_rows(token)])
    kernel_batch = batch                              # the kernel head is never conditioned on the population
    encoder = getattr(model, "encoder", None)          # a stand-in head (tests) has none
    conditioned = bool(encoder is not None and getattr(encoder.config, "population", False))
    if conditioned:                                   # study 95's population-conditioned networks: the pilot population
        from ..amortized.posterior import with_population
        centre, _ = population_gaussian(theta, *[float(v) for v in pop_pilot.split(",")])
        batch = with_population(batch, np.array([[centre[0], centre[1], WIDTH_X, WIDTH_D]]))
        guided = {f.strip() for f in flow_forms.split(",") if f.strip()} - {"none"}
        if (flow_draws.strip() and guided) or temper_particles or smc_particles.strip():
            raise ValueError(f"{path}: a population-conditioned network already targets the population; guiding it "
                             f"({sorted(guided)}, temper, smc) would count the population twice: flow_forms 'none'")
    dens = population_densities(theta, [float(v) for v in offsets_x.split(",")],
                                [float(v) for v in offsets_d.split(",")])
    densities = [lp for *_, lp in dens]
    priors = GridPriors.from_seismic(sp, n_q=n_q, n_s=n_s, refits=refits)
    xr = tuple(float(v) for v in x_range.split(",")) if x_range else sp.core_x
    box = it.Box.of(xr, U_RANGE, priors.q_range, LSPPrior.from_seismic(sp).box())
    ev = CellEvaluator(star, priors, chunk=chunk, lsp_model=True)
    ks = [int(v) for v in is_draws.split(",") if v.strip()]
    print(f"star {ctx.index} (stratum {stratum}){' with its LSP' if lsp else ''}: S/N {snr:.2f}, {len(star.y)} G rows, "
          f"device {jax.devices()[0]}", flush=True)

    def draws_of():
        d = (kernels.sample(kernel_batch, jax.random.PRNGKey(arm_seed + ctx.index), head_draws, steps=head_steps,
                            method="heun") if two_d else
             model.sample(batch, jax.random.PRNGKey(arm_seed + ctx.index), head_draws, steps=head_steps,
                          method="heun"))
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
    flow_ks = [int(v) for v in flow_draws.split(",") if v.strip()]
    forms = [f.strip() for f in flow_forms.split(",") if f.strip()] if flow_ks else []
    if forms or temper_particles or smc_particles.strip():  # the guided flow on the one model's head (seven z coordinates)
        from ..amortized import guided_flow as gf
        from ..amortized import population_guidance as pg
        encoding = model.encoder.encode(batch)[0]
        pilot = [float(v) for v in pop_pilot.split(",")]
        mean, cov = population_gaussian(theta, *pilot)
        pairs = pg.phi_pair_of_z(model.space, z_head)
        steps_flow = flow_steps or head_steps
        guide_forms = (set(forms) - {"mix"}) | ({"tmpd"} if temper_particles else set()) | \
            ({"none", "tmpd"} if "mix" in forms else set())
        guides = {f: gf.guidance(f, model.space, model.head.sde, mean, cov, post_pairs=pairs) for f in guide_forms}

        def flow_phi_of(guide, k, key):
            phis, lqs = [], []
            for b in range(0, k, FLOW_BATCH):
                n = min(FLOW_BATCH, k - b)
                ph, lq = gf.sample_with_density(model.head, encoding, guide, jax.random.fold_in(key, b), n, steps_flow)
                phis.append(np.asarray(ph))
                lqs.append(np.asarray(lq))
            return np.concatenate(phis), np.concatenate(lqs)

        def density_at(guide, phi):
            return np.concatenate([np.asarray(gf.log_density(model.head, encoding, guide, phi[b:b + FLOW_BATCH],
                                                             steps_flow)) for b in range(0, len(phi), FLOW_BATCH)])

        def flow_draws_of(guide, k, key):
            return gf.to_z(model.space, *flow_phi_of(guide, k, key), lsp=True)

        def mixture_draws_of(k, key):                  # the defensive mixture (docstring)
            pu, lu = flow_phi_of(guides["none"], k // 2, jax.random.fold_in(key, 1))
            pg_, lg = flow_phi_of(guides["tmpd"], k - k // 2, jax.random.fold_in(key, 2))
            lu_at_g, lg_at_u = density_at(guides["none"], pg_), density_at(guides["tmpd"], pu)
            phi = np.concatenate([pu, pg_])
            lq = np.concatenate([np.logaddexp(lu, lg_at_u), np.logaddexp(lu_at_g, lg)]) - np.log(2.0)
            return gf.to_z(model.space, phi, lq, lsp=True)
        def pair_proposal(f):                          # a 2-D head's flow arm (docstring)
            def pair(g):
                return gf.FlowPair(model.head, model.space, encoding, guides[g], steps_flow, FLOW_BATCH)
            q_xu = it.Mixture([pair("none"), pair("tmpd")], [0.5, 0.5]) if f == "mix" else pair(f)
            rest = it.Mixture([it.Uniform(it.Box(box.lo[2:], box.hi[2:])), it.Kernels.on(z_head[:, 2:], 1.5)],
                              [0.5, 0.5])
            return it.Mixture([it.Uniform(box), it.Product([q_xu, rest], [2, len(box.lo) - 2])], [0.1, 0.9])
        seed_ks = flow_ks + ([temper_seed] if temper_particles else [])
        if two_d:                                     # FlowPair compiles only full batches
            seed_ks = [FLOW_BATCH]
        shapes = {min(FLOW_BATCH, k) for k in seed_ks} | {k % FLOW_BATCH for k in seed_ks if k % FLOW_BATCH}
        if "mix" in forms and not two_d:
            halves = [k // 2 for k in flow_ks] + [k - k // 2 for k in flow_ks]
            shapes |= {min(FLOW_BATCH, k) for k in halves} | {k % FLOW_BATCH for k in halves if k % FLOW_BATCH}
        for f in guides:                                   # warm-up: each guidance's compiled shapes
            for n in sorted(shapes):
                ph, _ = gf.sample_with_density(model.head, encoding, guides[f], jax.random.PRNGKey(0), n, steps_flow)
                if two_d or ("mix" in forms and f in ("none", "tmpd")):
                    gf.log_density(model.head, encoding, guides[f], ph, steps_flow)

    def record(name, r, seconds, extra=None):
        out[f"{name}/terms"], out[f"{name}/se"], out[f"{name}/ess_population"] = r.terms, r.se, r.ess_population
        if getattr(r, "k_hat_population", None) is not None:      # k̂ under each density (the guided arms' target)
            out[f"{name}/k_hat_population"] = r.k_hat_population
        rows[name] = {"seconds": seconds, "head_seconds": head_seconds if name.startswith("is") else 0.0,
                      "evaluations": r.n_evaluations, "ess": getattr(r, "ess", float("nan")),
                      "k_hat": getattr(r, "k_hat", float("nan")), "log_z": r.log_z, "se_max": float(np.max(r.se)),
                      **(extra or {})}
        print(f"{name}: log Z {r.log_z:.2f}, ESS {rows[name]['ess']:.0f}, k̂ {rows[name]['k_hat']:.2f}, "
              f"se ≤ {np.max(r.se):.3f} nat, {seconds:.1f} s", flush=True)
    for k in ks:
        t0 = time.time()
        r = it.estimate(ev, it.head_proposal(z_head, box), box, k, densities, rng, keep=(k == max(ks)))
        name = f"is{k}"
        if r.draws is not None:                                     # the largest arm's draws: any population later
            out.update({f"{name}/draws/{key}": np.asarray(v, np.float32 if key == "z" else float)
                        for key, v in r.draws.items()})
        record(name, r, time.time() - t0 + head_seconds)
    for f in forms:
        for k in flow_ks:
            t0 = time.time()
            key = jax.random.PRNGKey(arm_seed + 7 + ctx.index)
            if two_d:
                r = it.estimate(ev, pair_proposal(f), box, k, densities, rng)
            else:
                zf, lqz = mixture_draws_of(k, key) if f == "mix" else flow_draws_of(guides[f], k, key)
                r = it.estimate_from_draws(ev, zf, lqz, box, densities)
            record(f"{FLOW_ARMS[f]}{k}", r, time.time() - t0)
    for c in (int(v) for v in hybrid_cells.split(",") if v.strip()):     # the network places a small grid (A51)
        from ..star_inference import adaptive_grid as ag
        t0 = time.time()
        grid = ag.refine(CellEvaluator(star, priors, chunk=chunk), xr, U_RANGE, seeds=it.head_seeds(z_head),
                         seed_resolution=1.0 / float(np.ptp(star.t)), max_cells=c)
        r = it.estimate(ev, it.hybrid_proposal(grid, z_head, box), box, hybrid_draws, densities, rng)
        record(f"hybrid{c}", r, time.time() - t0 + head_seconds, {"cells": int(grid.n_cells)})
    for n_smc in (int(v) for v in smc_particles.split(",") if v.strip()):
        t0 = time.time()
        r = smc_terms(model, encoding, ev, box, theta, densities, pop_pilot, n_smc, smc_steps, smc_checkpoints, smc_mh,
                      head_steps, jax.random.PRNGKey(arm_seed + 13 + ctx.index))
        record(f"smc{n_smc}", r, time.time() - t0, {"resamplings": r.resamplings, "acceptance": r.acceptance})
    if temper_particles:
        t0 = time.time()
        zf, lqz = flow_draws_of(guides["tmpd"], temper_seed, jax.random.PRNGKey(arm_seed + 11 + ctx.index))
        pilot_density = population_densities(theta, pilot[:1], pilot[1:])[0][2]
        r = it.tempered_terms(ev, zf, lqz, box, densities, pilot_density, rng, n=temper_particles)
        record(f"temper{temper_particles}", r, time.time() - t0,
               {"stages": r.stages, "acceptance": r.acceptance, "seed_draws": temper_seed})
    meta = {"index": ctx.index, "stratum": stratum, "snr": snr, "theta": theta.tolist(), "rows": int(len(star.y)),
            "lsp": bool(lsp), "head": str(head), "head_draws": head_draws, "head_steps": head_steps,
            "flow_steps": (flow_steps or head_steps) if flow_ks else None, "population_conditioned": conditioned,
            "two_d": two_d, "kernel_head": str(kernel_head) if two_d else None,
            "offsets": [[a, b] for a, b, _ in dens], "widths": [WIDTH_X, WIDTH_D], "x_range": list(xr),
            "device": str(jax.devices()[0]), "arms": rows}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    final = ctx.output_dir / f"star_{ctx.index:03d}.npz"
    tmp = final.with_suffix(".tmp.npz")
    np.savez(tmp, **out, meta=np.array(json.dumps(meta, default=float)))
    tmp.replace(final)
    return {"star": ctx.index, "stratum": stratum, "snr": snr,
            **{f"{n}_k_hat": v["k_hat"] for n, v in rows.items()}, **{f"{n}_seconds": v["seconds"] for n, v in rows.items()}}
