"""Why the detected stars' importance weights collapse, as tasks (study 35; lab notebook A29).

* ``detected-weights``: index k diagnoses detected star k. The candidates are ``n_candidates`` stars of the stream's
  validation split, drawn as study 32 drew them (the calibrated preset, the one-mode slice, the box prior, every star
  at the fixed colour its models were trained with), from an epoch library built in the task (``n_positions``, a fixed
  seed, so every index sees the same candidates); the detected ones (A/σ̃ > 1) inside T1's domain are ordered by
  signal-to-noise and spread over ``n_stars`` slots, and index k takes slot k. With the posterior model of
  ``<source run>/<model stage>/model_<i>.eqx``:

  - the head's ``n_head`` draws and their density (RK4, ``steps``), the exact log posterior at them, the density error
    (the spread of log q − log p̃) and the importance efficiency;
  - the exact posterior, by an affine-invariant ensemble sampler (``ensemble``) in the head's coordinates φ, its target
    log p(x | θ) + log π(θ) − log |∂φ/∂θ|, the walkers started in a small ball around its mode (Nelder-Mead from the
    head's best draw: started from the head's draws, a chain does not shrink to a far narrower posterior);
  - Δ = max log p(x | θ) − log p(x | θ_true) over the chain (2Δ ≈ χ²₅ with the right likelihood); the truth's rank in
    the exact posterior for A, ν_c, Γ; the head's offset in exact widths and its width over the exact width; the exact
    widths in φ. Writes ``star_<k>.npz``.

* ``checkpoint-weights`` (study 39): the same stars against every checkpoint of one training run
  (``<source run>/<model stage>/model_<i>/``, ``checkpoints``) under every solver of ``solvers`` ("method:steps",
  the first the reference, e.g. RK4 at 512 steps). The exact chain is run once per star (``n_steps``, longer than
  study 35's) and thinned to its autocorrelation time τ for PQMass (``validation.distribution_tests``); for each
  checkpoint and solver, the head's draws from the same noise, compared with the exact sample as above, PQMass's χ²
  and p-value, and the solver's own error against the reference's paired draws. Keeps the head's draws, the thinned
  chain and the truth in φ, for MIRA over stars.

* ``detected-weights-summary``: every ``star_<k>.npz`` into ``stars.npz``: what is fetched (with ``copy``, one more
  file of the run beside it, e.g. a training's validation history).

The ensemble sampler (Goodman & Weare 2010; the stretch move): the walkers are split in two halves; each walker of one
half moves along the line to a random walker Y of the other, X' = Y + z (X − Y), z with density ∝ 1/√z on [1/a, a], and
is accepted with probability min(1, z^{d−1} p(X')/p(X)).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``n_walkers``       —           the ensemble's walkers
``n_steps``         —           the ensemble's steps (``n_burn`` of them discarded)
``a``               a           the stretch move's scale (2)
``delta``           Δ           the likelihood's best over its value at the truth
``solvers``         —           "method:steps" pairs, the first the reference (``checkpoint-weights``)
``tau``             τ           the exact chain's integrated autocorrelation time, in steps
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A29, "Study 35"; the model and the code (notes/model),
Chapter B10, "Two routes to exact samples".
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..star_inference.instrument_model import OUTLIER_FLOOR
from .registry import task

CHECKED = ("amplitude", "frequency", "linewidth")


def ensemble(log_prob, start, n_steps: int, rng, a: float = 2.0):
    """The affine-invariant stretch move (module docstring). ``log_prob`` maps (m, d) walkers to (m,) log densities and
    (m,) blobs. Returns the chain (n_steps, W, d), its blobs (n_steps, W) and the acceptance rate."""
    x = np.array(start, float)
    w, d = x.shape
    lp, blob = log_prob(x)
    chain, blobs, accepted = np.empty((n_steps, w, d)), np.empty((n_steps, w)), 0
    halves = (np.arange(w // 2), np.arange(w // 2, w))
    for step in range(n_steps):
        for k in (0, 1):
            move, other = halves[k], halves[1 - k]
            z = ((a - 1.0) * rng.random(move.size) + 1.0) ** 2 / a
            y = x[rng.choice(other, move.size)]
            prop = y + z[:, None] * (x[move] - y)
            lp_prop, blob_prop = log_prob(prop)
            log_accept = (d - 1) * np.log(z) + lp_prop - lp[move]
            ok = np.log(rng.random(move.size)) < log_accept
            x[move[ok]], lp[move[ok]], blob[move[ok]] = prop[ok], lp_prop[ok], blob_prop[ok]
            accepted += int(ok.sum())
        chain[step], blobs[step] = x, blob
    return chain, blobs, accepted / (n_steps * w)


def detected_stars(n_stars: int, n_candidates: int, seed: int, n_positions: int, split_seed: int = 2026,
                   floor: float = OUTLIER_FLOOR, edges: str = "box", fixed_colour: bool = True, *, prior: str):
    """The ``n_stars`` detected stars (A/σ̃ > 1) inside T1's domain, spread over signal-to-noise (module docstring):
    their tokens, the exact likelihood's ``StarData``, A/σ̃, and the prior they were drawn from. ``edges`` and
    ``fixed_colour`` must be those the head was trained with: study 32's "box" and the fixed colour (the default), or
    the stream's since 2026-11-17, "soft" and the colour from T_eff."""
    from ..amortized.domain import T1_BOX as T1  # the simulated box (2026-12-02)
    from ..amortized.domain import in_domain, observables
    from ..amortized.stream import challenge_config, draw_stars, stream_rng
    from ..simulation.epoch_library import build_epoch_library
    from ..simulation.template_prior import TemplatePrior
    from ..star_inference.evidence_pipeline import star_data
    from ..star_inference.instrument_model import likelihood_instrument
    library = build_epoch_library(n_positions, np.random.default_rng(seed), split_seed=split_seed)
    from ..stars.seismic_prior import seismic_prior
    prior = TemplatePrior.from_seismic(seismic_prior(prior), shape_range=(0.0, 0.0), edges=edges)   # ``prior``: the version
    tokens, lcf, _ = draw_stars(n_candidates, stream_rng(seed, "validation", 0), library=library, split="validation",
                                prior=prior, overrides={"colour": "fixed"} if fixed_colour else None)
    snr = np.array([t.theta[0] / np.median(t.values[:, 1]) for t in tokens])
    det = np.flatnonzero((snr > 1) & in_domain(observables(tokens), T1))
    pick = det[np.argsort(snr[det])][np.linspace(0, det.size - 1, min(n_stars, det.size)).astype(int)]
    inst = likelihood_instrument(challenge_config(1).outlier_rate, floor)
    data = [star_data(lcf.lightcurves[k], lcf.sources[k], instrument=inst) for k in pick]
    return [tokens[k] for k in pick], data, snr[pick], prior


def posterior_functions(space, sd, prior, teff):
    """The exact posterior of one star: in θ (its log likelihood and log prior), θ from φ, and the target in φ,
    log p(x | θ) + log π(θ) − log |∂φ/∂θ| with the log likelihood as blob (module docstring)."""
    import jax.numpy as jnp

    from ..amortized import exact

    def log_post_theta(theta):
        ll = np.asarray(exact.log_likelihood([sd], theta[None]))[0]
        lp = np.asarray(exact.log_prior(theta, teff, space.names, prior))
        return ll, lp

    def theta_of(phi):
        out = space.inverse(jnp.asarray(phi), jnp.full(phi.shape[0], teff))
        return exact.assemble({k: np.asarray(v) for k, v in out.items()})

    def target(phi):
        theta = theta_of(np.atleast_2d(phi))
        ll, lp = log_post_theta(theta)
        jac = np.asarray(space.log_jacobian(theta))
        lpost = np.where(np.isfinite(lp) & np.isfinite(ll), ll + lp - jac, -np.inf)
        return lpost, np.where(np.isfinite(ll), ll, -np.inf)

    return log_post_theta, theta_of, target


def head_draws(model, tok, key, n_head: int, steps: int, method: str = "rk4"):
    """The head's draws θ (n, len(PARAMS)), their φ, log q and the exact log p̃ at them (−∞ outside the prior)."""
    import jax.numpy as jnp

    from ..amortized import exact
    from ..amortized.stream import pack
    batch = pack([tok])
    teff = float(tok.context[3])
    draws = {k: np.asarray(v)[0] for k, v in model.sample(batch, key, n_head, steps=steps, method=method).items()}
    theta = exact.assemble(draws)
    log_q = np.asarray(model.log_prob(batch, theta[None], steps=steps, method=method))[0]
    phi = np.asarray(model.space.forward(theta, jnp.full(n_head, teff)))
    return theta, phi, log_q


def compare(phi_h, log_p, log_q, sample, idx) -> dict:
    """The head's draws against the exact posterior's sample: offset and width ratio in the checked coordinates,
    the density error and the importance efficiency (module docstring)."""
    from ..amortized.importance import efficiency
    ok = np.isfinite(log_p)
    sd_e = sample.std(0)
    return {"offset": (phi_h[ok].mean(0)[idx] - sample.mean(0)[idx]) / sd_e[idx],
            "width_ratio": phi_h[ok].std(0)[idx] / sd_e[idx],
            "density_error": float(np.std((log_q - log_p)[ok])),
            "efficiency": float(efficiency(np.where(ok, log_p - log_q, -np.inf)))}


def exact_chain(target, best, rng, n_walkers: int, n_steps: int, dim: int):
    """The exact posterior by the ensemble, started in a small ball around its mode, found by Nelder-Mead from
    ``best`` (module docstring). Returns the chain (n_steps, W, d), its blobs and the acceptance rate."""
    from scipy.optimize import minimize
    fit = minimize(lambda p: -target(p)[0][0], best, method="Nelder-Mead",
                   options={"maxiter": 800, "xatol": 1e-7, "fatol": 1e-4})
    start = fit.x[None] + 1e-4 * rng.standard_normal((n_walkers, dim))
    return ensemble(target, start, n_steps, rng)


def diagnose(model, tok, sd, prior, key, rng, n_head: int = 256, n_walkers: int = 32, n_steps: int = 400,
             n_burn: int = 150, steps: int = 128, keep_samples: int = 0) -> dict:
    """One detected star's diagnosis (module docstring); with ``keep_samples`` > 0, also the head's draws, that many
    of the exact chain's draws (thinned), and the truth, in the head's coordinates φ and in θ (the space's names, in
    order), and each head draw's log weight log p̃ − log q."""
    import jax.numpy as jnp

    from ..amortized import exact
    from ..amortized.stream import PARAMS
    space = model.space
    teff = float(tok.context[3])
    log_post_theta, theta_of, target = posterior_functions(space, sd, prior, teff)
    theta_h, phi_h, log_q = head_draws(model, tok, key, n_head, steps)
    ll_h, lp_h = log_post_theta(theta_h)
    log_p = np.where(np.isfinite(lp_h), ll_h + lp_h, -np.inf)
    ok = np.isfinite(log_p)
    best = phi_h[np.flatnonzero(ok)[np.argmax(log_p[ok])]]
    chain, blobs, acceptance = exact_chain(target, best, rng, n_walkers, n_steps, space.dim)
    sample, ll_chain = chain[n_burn:].reshape(-1, space.dim), blobs[n_burn:].ravel()
    truth = np.asarray(tok.theta, float)[None]
    ll_true = float(np.asarray(exact.log_likelihood([sd], truth[None]))[0, 0])
    phi_true = np.asarray(space.forward(truth, jnp.full(1, teff)))[0]
    idx = [space.names.index(n) for n in CHECKED]
    kept = {}
    if keep_samples > 0:
        thin = sample[np.linspace(0, len(sample) - 1, min(keep_samples, len(sample))).astype(int)]
        cols = [PARAMS.index(n) for n in space.names]
        kept = {"head_phi": phi_h, "chain_phi": thin, "true_phi": phi_true, "head_theta": theta_h[:, cols],
                "chain_theta": theta_of(thin)[:, cols], "true_theta": truth[0, cols],
                "log_weight": np.where(ok, log_p - log_q, -np.inf)}
    return {**kept, "rank": np.mean(sample[:, idx] < phi_true[idx], 0),
            "delta": float(max(np.max(ll_chain), np.max(ll_h[ok]) if ok.any() else -np.inf) - ll_true),
            **compare(phi_h, log_p, log_q, sample, idx), "width": sample.std(0)[idx],
            "acceptance": float(acceptance),
            "truth": np.array([truth[0, PARAMS.index(p)] for p in CHECKED])}


@task("detected-weights")
def detected_weights(ctx, source_run: str = "input-ablation-v0", model_stage: str = "raw", model_index: int = 0,
                     n_stars: int = 24, n_candidates: int = 1500, n_positions: int = 2000, seed: int = 35,
                     n_head: int = 256, n_walkers: int = 32, n_steps: int = 400, n_burn: int = 150, steps: int = 128,
                     model_file: str = "", keep_samples: int = 0, prior: str = ""):
    """Diagnose detected star ``index`` (module docstring)."""
    import jax

    from ..amortized.checkpoints import load_portable
    path = model_file or str(ctx.output_root.parent / source_run / model_stage / f"model_{model_index:02d}.eqx")
    model, _ = load_portable(path)
    tokens, data, snr, prior = detected_stars(n_stars, n_candidates, seed, n_positions, prior=prior)
    out = ctx.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if ctx.index >= len(tokens):
        np.savez(out / f"star_{ctx.index:02d}.npz", missing=True)
        return {"star": ctx.index, "missing": True, "detected": len(tokens)}
    r = diagnose(model, tokens[ctx.index], data[ctx.index], prior, jax.random.PRNGKey(seed + ctx.index),
                 np.random.default_rng(seed + ctx.index), n_head, n_walkers, n_steps, n_burn, steps, keep_samples)
    r.update(snr=float(snr[ctx.index]), rows=int(tokens[ctx.index].values.shape[0]))
    np.savez(out / f"star_{ctx.index:02d}.npz", **{k: np.asarray(v) for k, v in r.items()})
    return {"star": ctx.index, "snr": r["snr"], "delta": r["delta"], "efficiency": r["efficiency"],
            "acceptance": r["acceptance"]}


def parse_solvers(text: str) -> list[tuple[str, int]]:
    """"rk4:512,heun:32" → [("rk4", 512), ("heun", 32)]."""
    out = []
    for item in text.split(","):
        method, steps = item.strip().split(":")
        out.append((method, int(steps)))
    return out


def checkpoint_diagnose(models, tok, sd, prior, key, rng, solvers, n_head: int = 256, n_walkers: int = 32,
                        n_steps: int = 1000, n_burn: int = 200, n_refs: int = 32) -> dict:
    """One detected star against every checkpoint and solver (study 39; module docstring): the exact chain once,
    started from the last model's draws under the first solver (the reference); then for each model and solver the
    head's draws (the same noise for every solver), their comparison with the exact sample, PQMass against the chain
    thinned to its autocorrelation time, and the solver's own error against the reference's paired draws (the
    median over draws of max_i |Δφ_i| / σ_i, σ the exact widths, and the spread of Δ log q)."""
    import jax.numpy as jnp

    from ..amortized import exact
    from ..validation.distribution_tests import autocorrelation_time, pqmass
    space = models[-1].space
    teff = float(tok.context[3])
    log_post_theta, _, target = posterior_functions(space, sd, prior, teff)
    method, steps = solvers[0]
    theta_h, phi_h, _ = head_draws(models[-1], tok, key, n_head, steps, method)
    ll_h, lp_h = log_post_theta(theta_h)
    log_p = np.where(np.isfinite(lp_h), ll_h + lp_h, -np.inf)
    ok = np.isfinite(log_p)
    best = phi_h[np.flatnonzero(ok)[np.argmax(log_p[ok])]]
    chain, blobs, acceptance = exact_chain(target, best, rng, n_walkers, n_steps, space.dim)
    tau = autocorrelation_time(chain[n_burn:])
    sample = chain[n_burn:].reshape(-1, space.dim)
    independent = chain[n_burn::max(1, int(np.ceil(tau)))].reshape(-1, space.dim)
    sd_e = sample.std(0)
    truth = np.asarray(tok.theta, float)[None]
    ll_true = float(np.asarray(exact.log_likelihood([sd], truth[None]))[0, 0])
    phi_true = np.asarray(space.forward(truth, jnp.full(1, teff)))[0]
    idx = [space.names.index(n) for n in CHECKED]
    n_c, n_s = len(models), len(solvers)
    out = {k: np.full((n_c, n_s) + shape, np.nan) for k, shape in
           (("offset", (3,)), ("width_ratio", (3,)), ("density_error", ()), ("efficiency", ()), ("pqm_chi2", ()),
            ("pqm_p", ()), ("path_error", ()), ("logq_error", ()), ("head_phi", (n_head, space.dim)))}
    for c, model in enumerate(models):
        ref = None
        for j, (method, steps) in enumerate(solvers):
            theta, phi, log_q = head_draws(model, tok, key, n_head, steps, method)
            ll, lp = log_post_theta(theta)
            lpost = np.where(np.isfinite(lp), ll + lp, -np.inf)
            good = np.isfinite(lpost)
            for name, value in compare(phi, lpost, log_q, sample, idx).items():
                out[name][c, j] = value
            out["pqm_chi2"][c, j], out["pqm_p"][c, j] = pqmass(phi[good], independent, n_refs=n_refs, rng=rng)
            out["head_phi"][c, j] = phi
            if ref is None:
                ref = (phi, log_q)
            out["path_error"][c, j] = float(np.median(np.max(np.abs(phi - ref[0]) / sd_e, axis=1)))
            out["logq_error"][c, j] = float(np.std(log_q - ref[1]))
    return {**out, "chain_phi": independent, "true_phi": phi_true, "tau": tau, "acceptance": float(acceptance),
            "width": sd_e[idx], "rank": np.mean(sample[:, idx] < phi_true[idx], 0),
            "delta": float(np.max(blobs[n_burn:]) - ll_true)}


@task("checkpoint-weights")
def checkpoint_weights(ctx, source_run: str = "input-ablation-v0", model_stage: str = "raw", model_index: int = 0,
                       checkpoints: str = "1,2,3,4,5", solvers: str = "rk4:512,rk4:128,heun:32", n_stars: int = 24,
                       n_candidates: int = 1500, n_positions: int = 2000, seed: int = 35, n_head: int = 256,
                       n_walkers: int = 32, n_steps: int = 1000, n_burn: int = 200, n_refs: int = 32,
                       model_dir: str = "", at_steps: str = "", edges: str = "box", colour_from_teff: bool = False,
                       prior: str = ""):
    """Detected star ``index`` against every checkpoint of one training run, under every solver (study 39; module
    docstring). The stars are study 35's (same seeds), drawn as the head was trained (``edges``, ``colour_from_teff``);
    the first solver is the reference. ``at_steps`` picks the checkpoints by training step instead of by number (a
    checkpoint taken when a job's time ran out shifts the numbers)."""
    import jax

    from ..amortized import checkpoints as ck
    path = model_dir or str(ctx.output_root.parent / source_run / model_stage / f"model_{model_index:02d}")
    if at_steps:
        by_step = {step: n for n, step, _ in ck.checkpoints(path)}
        numbers = [by_step[int(step)] for step in at_steps.split(",")]
    else:
        numbers = [int(n) for n in checkpoints.split(",")]
    loaded = [ck.load_model(path, n) for n in numbers]
    models, steps = [m for m, _, _ in loaded], np.array([s for _, _, s in loaded])
    tokens, data, snr, prior = detected_stars(n_stars, n_candidates, seed, n_positions, edges=edges, prior=prior,
                                              fixed_colour=not colour_from_teff)
    out = ctx.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if ctx.index >= len(tokens):
        np.savez(out / f"star_{ctx.index:02d}.npz", missing=True)
        return {"star": ctx.index, "missing": True, "detected": len(tokens)}
    r = checkpoint_diagnose(models, tokens[ctx.index], data[ctx.index], prior, jax.random.PRNGKey(seed + ctx.index),
                            np.random.default_rng(seed + ctx.index), parse_solvers(solvers), n_head, n_walkers,
                            n_steps, n_burn, n_refs)
    r.update(snr=float(snr[ctx.index]), rows=int(tokens[ctx.index].values.shape[0]), steps=steps,
             solvers=np.array(solvers.split(",")))
    np.savez(out / f"star_{ctx.index:02d}.npz", **{k: np.asarray(v) for k, v in r.items()})
    return {"star": ctx.index, "snr": r["snr"], "delta": r["delta"], "tau": r["tau"],
            "efficiency": r["efficiency"][:, 0].tolist()}


@task("detected-weights-summary")
def detected_weights_summary(ctx, stars_stage: str = "stars", n_stars: int = 24, copy: str = ""):
    """Every ``star_<k>.npz`` into ``stars.npz`` (module docstring); ``copy``, a file of this run (a path from its
    root, e.g. a training's ``train/model_00/validation.json``), copied beside it, so that it is fetched too."""
    import shutil
    arrays, missing = {}, []
    for k in range(n_stars):
        f = ctx.stage_dir(stars_stage) / f"star_{k:02d}.npz"
        if not f.exists():
            missing.append(k)
            continue
        with np.load(f) as z:
            if "missing" in z.files:
                continue
            arrays.update({f"{k}/{name}": z[name] for name in z.files})
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ctx.output_dir / "stars.npz", **arrays)
    if copy:
        shutil.copy(ctx.output_root / copy, ctx.output_dir / Path(copy).name)
    (ctx.output_dir / "grid.json").write_text(json.dumps({"n_stars": n_stars, "missing": missing}))
    return {"stars": len({k.split("/")[0] for k in arrays}), "missing": missing}
