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

* ``detected-weights-summary``: every ``star_<k>.npz`` into ``stars.npz``: what is fetched.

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
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A29, "Study 35"; the model and the code (notes/model),
Chapter B10, "Two routes to exact samples".
"""
from __future__ import annotations

import json

import numpy as np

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
                   floor: float = 0.1):
    """The ``n_stars`` detected stars (A/σ̃ > 1) inside T1's domain, spread over signal-to-noise (module docstring):
    their tokens, the exact likelihood's ``StarData``, A/σ̃, and the prior they were drawn from."""
    from ..amortized.domain import T1, in_domain, observables
    from ..amortized.exact import OUTLIER_DOF
    from ..amortized.stream import challenge_config, draw_stars, stream_rng
    from ..simulation.epoch_library import build_epoch_library
    from ..simulation.template_prior import TemplatePrior
    from ..star_inference.evidence_pipeline import star_data
    from ..star_inference.instrument_model import InstrumentModel
    library = build_epoch_library(n_positions, np.random.default_rng(seed), split_seed=split_seed)
    prior = TemplatePrior(shape_range=(0.0, 0.0), edges="box")
    tokens, lcf, _ = draw_stars(n_candidates, stream_rng(seed, "validation", 0), library=library, split="validation",
                                prior=prior, overrides={"colour": "fixed"})
    snr = np.array([t.theta[0] / np.median(t.values[:, 1]) for t in tokens])
    det = np.flatnonzero((snr > 1) & in_domain(observables(tokens), T1))
    pick = det[np.argsort(snr[det])][np.linspace(0, det.size - 1, min(n_stars, det.size)).astype(int)]
    inst = InstrumentModel(outlier_rate=challenge_config(1).outlier_rate, outlier_floor=floor,
                           outlier_dof=OUTLIER_DOF)
    data = [star_data(lcf.lightcurves[k], lcf.sources[k], instrument=inst) for k in pick]
    return [tokens[k] for k in pick], data, snr[pick], prior


def diagnose(model, tok, sd, prior, key, rng, n_head: int = 256, n_walkers: int = 32, n_steps: int = 400,
             n_burn: int = 150, steps: int = 128, keep_samples: int = 0) -> dict:
    """One detected star's diagnosis (module docstring); with ``keep_samples`` > 0, also the head's draws, that many
    of the exact chain's draws (thinned), and the truth, in the head's coordinates φ and in θ (the space's names, in
    order), and each head draw's log weight log p̃ − log q."""
    import jax.numpy as jnp
    from scipy.optimize import minimize

    from ..amortized import exact
    from ..amortized.importance import efficiency
    from ..amortized.stream import PARAMS, pack
    space = model.space
    batch = pack([tok])
    teff = float(tok.context[3])
    draws = {k: np.asarray(v)[0] for k, v in model.sample(batch, key, n_head, steps=steps, method="rk4").items()}
    theta_h = exact.assemble(draws)
    log_q = np.asarray(model.log_prob(batch, theta_h[None], steps=steps, method="rk4"))[0]

    def log_post_theta(theta):
        ll = np.asarray(exact.log_likelihood([sd], theta[None]))[0]
        lp = np.asarray(exact.log_prior(theta, teff, space.names, prior))
        return ll, lp

    ll_h, lp_h = log_post_theta(theta_h)
    log_p = np.where(np.isfinite(lp_h), ll_h + lp_h, -np.inf)
    ok = np.isfinite(log_p)

    def theta_of(phi):
        out = space.inverse(jnp.asarray(phi), jnp.full(phi.shape[0], teff))
        return exact.assemble({k: np.asarray(v) for k, v in out.items()})

    def target(phi):
        theta = theta_of(np.atleast_2d(phi))
        ll, lp = log_post_theta(theta)
        jac = np.asarray(space.log_jacobian(theta))
        lpost = np.where(np.isfinite(lp) & np.isfinite(ll), ll + lp - jac, -np.inf)
        return lpost, np.where(np.isfinite(ll), ll, -np.inf)

    phi_h = np.asarray(space.forward(theta_h, jnp.full(n_head, teff)))
    best = phi_h[np.flatnonzero(ok)[np.argmax(log_p[ok])]]
    fit = minimize(lambda p: -target(p)[0][0], best, method="Nelder-Mead",
                   options={"maxiter": 800, "xatol": 1e-7, "fatol": 1e-4})
    start = fit.x[None] + 1e-4 * rng.standard_normal((n_walkers, space.dim))
    chain, blobs, acceptance = ensemble(target, start, n_steps, rng)
    sample, ll_chain = chain[n_burn:].reshape(-1, space.dim), blobs[n_burn:].ravel()
    truth = np.asarray(tok.theta, float)[None]
    ll_true = float(np.asarray(exact.log_likelihood([sd], truth[None]))[0, 0])
    phi_true = np.asarray(space.forward(truth, jnp.full(1, teff)))[0]
    idx = [space.names.index(n) for n in CHECKED]
    sd_e = sample.std(0)
    kept = {}
    if keep_samples > 0:
        thin = sample[np.linspace(0, len(sample) - 1, min(keep_samples, len(sample))).astype(int)]
        cols = [PARAMS.index(n) for n in space.names]
        kept = {"head_phi": phi_h, "chain_phi": thin, "true_phi": phi_true, "head_theta": theta_h[:, cols],
                "chain_theta": theta_of(thin)[:, cols], "true_theta": truth[0, cols],
                "log_weight": np.where(ok, log_p - log_q, -np.inf)}
    return {**kept, "rank": np.mean(sample[:, idx] < phi_true[idx], 0),
            "delta": float(max(np.max(ll_chain), np.max(ll_h[ok]) if ok.any() else -np.inf) - ll_true),
            "offset": (phi_h[ok].mean(0)[idx] - sample.mean(0)[idx]) / sd_e[idx],
            "width_ratio": phi_h[ok].std(0)[idx] / sd_e[idx], "width": sd_e[idx],
            "density_error": float(np.std((log_q - log_p)[ok])),
            "efficiency": float(efficiency(np.where(ok, log_p - log_q, -np.inf))),
            "acceptance": float(acceptance),
            "truth": np.array([truth[0, PARAMS.index(p)] for p in CHECKED])}


@task("detected-weights")
def detected_weights(ctx, source_run: str = "input-ablation-v0", model_stage: str = "raw", model_index: int = 0,
                     n_stars: int = 24, n_candidates: int = 1500, n_positions: int = 2000, seed: int = 35,
                     n_head: int = 256, n_walkers: int = 32, n_steps: int = 400, n_burn: int = 150, steps: int = 128,
                     model_file: str = "", keep_samples: int = 0):
    """Diagnose detected star ``index`` (module docstring)."""
    import jax

    from ..amortized.checkpoints import load_portable
    path = model_file or str(ctx.output_root.parent / source_run / model_stage / f"model_{model_index:02d}.eqx")
    model, _ = load_portable(path)
    tokens, data, snr, prior = detected_stars(n_stars, n_candidates, seed, n_positions)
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


@task("detected-weights-summary")
def detected_weights_summary(ctx, stars_stage: str = "stars", n_stars: int = 24):
    """Every ``star_<k>.npz`` into ``stars.npz`` (module docstring)."""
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
    (ctx.output_dir / "grid.json").write_text(json.dumps({"n_stars": n_stars, "missing": missing}))
    return {"stars": len({k.split("/")[0] for k in arrays}), "missing": missing}
