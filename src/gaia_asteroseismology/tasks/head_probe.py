"""How good a trained head is on the stars that matter, as tasks (study 39 v2; lab notebook A32).

**The probe stars.** ``n_candidates`` stars of the stream's validation split drawn as the head is trained (the soft
prior, the colour from T_eff, the calibrated preset, the one-mode slice), from an epoch library built in the task
(``n_positions``, a fixed seed: every task and run sees the same stars); of those inside T1's domain with a signal
A/σ̃ ≥ ``snr_min`` (σ̃ the median row error), ``n_probe`` spread log-uniformly over A/σ̃ (``loguniform_pick``: for
targets evenly spaced in log A/σ̃, the nearest star not yet taken). The first ``n_chain`` are chosen the same way first,
so they span the range too: they also get the exact posterior. Faint stars are left out on purpose: their posterior is
the prior, the head matches it easily, and their efficiency says nothing about the stars the measurement is for.

* ``exact-chains`` (CPU): index k < ``n_chain`` runs the exact posterior of probe star k once, the ensemble on the exact
  likelihood (``detected_weights.exact_chain``, Cauchy outliers) started at its mode found by Nelder-Mead from the
  truth (no head is needed: the chains serve every run), thinned to the autocorrelation time. Writes
  ``chain_<k>.npz``: the thinned draws in the head's coordinates, the truth, the likelihood's test Δ, τ.
* the **probe during training**: ``train-posterior --probe-run R`` measures the model at every checkpoint on the
  ``n_chain`` stars of run R's chains (``measure`` with the cheap solver): efficiency, density error, width ratio,
  PQMass; into ``validation.json`` beside the losses.
* ``probe-head`` (GPU): index i of the product ``at_steps`` × ``sigma_rels`` evaluates one model on all ``n_probe``
  stars under every solver of ``solvers``: the checkpoint at that step (σ_rel = 0) or the post-hoc average of that
  width at that step (``amortized.posthoc.synthesize``, from the two tracked widths' snapshots; its profile error is
  kept; widths beyond what the snapshots represent are evaluated too, flagged by it). Writes ``probe_<i>.npz``.
* ``probe-summary``: every ``probe_<i>.npz`` of ``stages`` into ``probes.npz``, with the chains (``chains_stage``),
  and a training's ``validation.json`` (``copy``) beside it: what is fetched.

``measure`` returns per star the importance efficiency, PSIS's k̂ and the density error (no chain needed: the exact
posterior at the head's draws suffices), and where a chain is given the offset, the width ratio, PQMass's χ²
(``validation.distribution_tests``) and the **coverage** of the main mode, the share of the head's draws whose exact
density is within ``COVERAGE_NATS`` of the chain's peak; and the head's draws and the truths, for MIRA over stars.
Three outcomes per star (``outcomes``): **not covered** (coverage below 1 %: the head misses the main mode, the failure
importance sampling cannot fix: the exact tier), **covered but costly** (k̂ > 0.7 or efficiency below 5 %: importance
sampling corrects it at a price, e.g. an over-weighted alias or a head too broad), and **good**. Distance measures
(PQMass, the width ratio) penalize what importance sampling absorbs; coverage and k̂ say whether it works.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``snr_min``         —           the smallest A/σ̃ of a probe star (3)
``n_probe``         —           probe stars (200)
``n_chain``         —           of those, the ones with an exact chain (50)
``sigma_rels``      σ_rel       post-hoc averages' relative widths (0: the checkpoint itself)
``solvers``         —           "method:steps" pairs; the draws of every solver from the same noise
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A32, "How the network trains"; the model and the code
(notes/model), Chapter B10, "Two routes to exact samples".
"""
from __future__ import annotations

import json

import numpy as np

from ..star_inference.instrument_model import OUTLIER_FLOOR
from .detected_weights import (
    CHECKED,
    compare,
    exact_chain,
    head_draws,
    parse_solvers,
    posterior_functions,
)
from .registry import task

SNR_MIN, N_PROBE, N_CHAIN, N_CANDIDATES, N_POSITIONS, SEED = 3.0, 200, 50, 3000, 2000, 39
COVERAGE_NATS = 10.0      # a head draw "covers" the main mode if its exact density is within this of the peak
COVERAGE_MIN = 0.01       # below this share of draws (fewer than ~3 of 256), the main mode is not covered
KHAT_MAX = 0.7            # PSIS: above, the weights' tail is too heavy for importance sampling to be trusted
EFFICIENCY_CHEAP = 0.05   # below, importance sampling works but costs (the tail of the efficiency)


def outcomes(efficiency, khat, coverage) -> dict:
    """The share of stars in each outcome: not covered (where a chain says so: coverage below ``COVERAGE_MIN``, the
    failure importance sampling cannot fix), covered but costly (k̂ above ``KHAT_MAX`` or efficiency below
    ``EFFICIENCY_CHEAP``), and good; over the stars with a measured efficiency, coverage counted only where known."""
    eff, k, cov = (np.asarray(x, float) for x in (efficiency, khat, coverage))
    known = np.isfinite(eff)
    uncovered = known & np.isfinite(cov) & (cov < COVERAGE_MIN)
    costly = known & ~uncovered & ((k > KHAT_MAX) | (eff < EFFICIENCY_CHEAP))
    n = max(int(known.sum()), 1)
    return {"uncovered": float(uncovered.sum() / n), "costly": float(costly.sum() / n),
            "good": float((known & ~uncovered & ~costly).sum() / n)}


def loguniform_pick(snr, candidates, k: int) -> np.ndarray:
    """``k`` of ``candidates`` (indices into ``snr``) spread log-uniformly in snr: for targets evenly spaced in log snr
    over the candidates' range, the nearest candidate not yet taken."""
    candidates = np.asarray(candidates)
    k = min(k, candidates.size)
    if k == 0:
        return np.zeros(0, int)
    targets = np.geomspace(snr[candidates].min(), snr[candidates].max(), k)
    free, out = list(candidates), []
    for t in targets:
        j = int(np.argmin([abs(np.log(snr[c] / t)) for c in free]))
        out.append(free.pop(j))
    return np.array(out, dtype=int)


def probe_stars(n_probe: int = N_PROBE, n_chain: int = N_CHAIN, snr_min: float = SNR_MIN,
                n_candidates: int = N_CANDIDATES, n_positions: int = N_POSITIONS, seed: int = SEED,
                split_seed: int = 2026, floor: float = OUTLIER_FLOOR, *, prior: str):
    """The probe stars (module docstring), drawn from the one-mode slice of version ``prior``'s training prior: tokens, the exact likelihood's ``StarData``, A/σ̃ and the prior, the first
    ``n_chain`` those that get chains."""
    from ..amortized.domain import T1_BOX as T1  # the simulated box (2026-12-02)
    from ..amortized.domain import in_domain, observables
    from ..amortized.stream import challenge_config, draw_stars, stream_rng
    from ..simulation.epoch_library import build_epoch_library
    from ..simulation.template_prior import TemplatePrior
    from ..star_inference.evidence_pipeline import star_data
    from ..star_inference.instrument_model import likelihood_instrument
    library = build_epoch_library(n_positions, np.random.default_rng(seed), split_seed=split_seed)
    from ..stars.seismic_prior import seismic_prior
    prior = TemplatePrior.from_seismic(seismic_prior(prior), shape_range=(0.0, 0.0))
    tokens, lcf, _ = draw_stars(n_candidates, stream_rng(seed, "validation", 0), library=library, split="validation",
                                prior=prior)
    snr = np.array([t.theta[0] / np.median(t.values[:, 1]) for t in tokens])
    ok = np.flatnonzero((snr >= snr_min) & in_domain(observables(tokens), T1))
    first = loguniform_pick(snr, ok, n_chain)
    rest = loguniform_pick(snr, np.setdiff1d(ok, first), n_probe - first.size)
    pick = np.concatenate([first, rest])
    inst = likelihood_instrument(challenge_config(1).outlier_rate, floor)
    data = [star_data(lcf.lightcurves[k], lcf.sources[k], instrument=inst) for k in pick]
    return [tokens[k] for k in pick], data, snr[pick], prior


def chain_of(space, tok, sd, prior, rng, n_walkers: int = 32, n_steps: int = 1000, n_burn: int = 200) -> dict:
    """One probe star's exact posterior (module docstring), thinned to its autocorrelation time."""
    import jax.numpy as jnp

    from ..amortized import exact
    from ..validation.distribution_tests import autocorrelation_time
    teff = float(tok.context[3])
    _, _, target = posterior_functions(space, sd, prior, teff)
    truth = np.asarray(tok.theta, float)[None]
    phi_true = np.asarray(space.forward(truth, jnp.full(1, teff)))[0]
    chain, blobs, acceptance = exact_chain(target, phi_true, rng, n_walkers, n_steps, space.dim)
    tau = autocorrelation_time(chain[n_burn:])
    thin = chain[n_burn::max(1, int(np.ceil(tau)))].reshape(-1, space.dim)
    ll_true = float(np.asarray(exact.log_likelihood([sd], truth[None]))[0, 0])
    idx = [space.names.index(n) for n in CHECKED]
    lp_thin, _ = target(thin)
    return {"chain_phi": thin, "true_phi": phi_true, "tau": tau, "acceptance": float(acceptance),
            "delta": float(np.max(blobs[n_burn:]) - ll_true), "width": thin.std(0)[idx],
            "log_p_max": float(np.max(lp_thin))}


def measure(model, stars, chains, key, method: str = "heun", steps: int = 32, n_head: int = 256,
            n_refs: int = 32, rng=None) -> dict:
    """The model on ``stars`` = (tokens, data, prior) (module docstring); ``chains[k]`` a star's chain or None.
    Per star arrays (NaN where a measure needs a chain that is missing), and the draws and truths in φ."""
    import jax
    import jax.numpy as jnp

    from ..amortized.importance import efficiency, psis
    from ..validation.distribution_tests import pqmass
    rng = np.random.default_rng(0) if rng is None else rng
    tokens, data, prior = stars
    space = model.space
    idx = [space.names.index(n) for n in CHECKED]
    n = len(tokens)
    out = {"efficiency": np.full(n, np.nan), "density_error": np.full(n, np.nan), "pqm_chi2": np.full(n, np.nan),
           "khat": np.full(n, np.nan), "coverage": np.full(n, np.nan),
           "offset": np.full((n, 3), np.nan), "width_ratio": np.full((n, 3), np.nan),
           "head_phi": np.full((n, n_head, space.dim), np.nan), "true_phi": np.full((n, space.dim), np.nan)}
    for k, (tok, sd) in enumerate(zip(tokens, data, strict=True)):
        teff = float(tok.context[3])
        log_post_theta, _, _ = posterior_functions(space, sd, prior, teff)
        theta, phi, log_q = head_draws(model, tok, jax.random.fold_in(key, k), n_head, steps, method)
        ll, lp = log_post_theta(theta)
        log_p = np.where(np.isfinite(lp), ll + lp, -np.inf)
        ok = np.isfinite(log_p)
        log_w = np.where(ok, log_p - log_q, -np.inf)
        out["efficiency"][k] = efficiency(log_w)
        out["khat"][k] = psis(log_w)[1]
        out["density_error"][k] = float(np.std((log_q - log_p)[ok])) if ok.sum() > 1 else np.nan
        out["head_phi"][k] = phi
        out["true_phi"][k] = np.asarray(space.forward(np.asarray(tok.theta, float)[None], jnp.full(1, teff)))[0]
        c = chains[k] if chains is not None and k < len(chains) else None
        if c is not None and "log_p_max" in c:                 # the exact density in φ, the chain's own target
            log_p_phi = log_p - np.asarray(space.log_jacobian(theta))
            out["coverage"][k] = float(np.mean(log_p_phi >= float(c["log_p_max"]) - COVERAGE_NATS))
        if c is not None and ok.sum() > n_refs + 2:
            cmp = compare(phi, log_p, log_q, c["chain_phi"], idx)
            out["offset"][k], out["width_ratio"][k] = cmp["offset"], cmp["width_ratio"]
            out["pqm_chi2"][k] = pqmass(phi[ok], c["chain_phi"], n_refs=n_refs, rng=rng)[0]
    return out


def load_chains(directory, n_chain: int) -> list:
    """``chain_<k>.npz`` of a chains stage, None where missing."""
    from pathlib import Path
    out = []
    for k in range(n_chain):
        f = Path(directory) / f"chain_{k:02d}.npz"
        out.append({name: v for name, v in np.load(f).items()} if f.exists() else None)
    return out


def summarize(m: dict) -> dict:
    """Medians and the tail's share, for the training's record (JSON-ready)."""
    eff = m["efficiency"][np.isfinite(m["efficiency"])]
    k, cov = m["khat"], m["coverage"]
    outcome = outcomes(m["efficiency"], k, cov)
    return {"efficiency_median": float(np.median(eff)), "tail_below_005": float(np.mean(eff < 0.05)),
            "khat_median": float(np.nanmedian(k)), "share_khat_above": float(np.mean(k[np.isfinite(eff)] > KHAT_MAX)),
            "coverage_median": float(np.nanmedian(cov)) if np.isfinite(cov).any() else float("nan"),
            "share_good": outcome["good"], "share_costly": outcome["costly"], "share_uncovered": outcome["uncovered"],
            "khat": [float(x) for x in k], "coverage": [float(x) for x in cov],
            "density_error_median": float(np.nanmedian(m["density_error"])),
            "width_ratio_median": float(np.nanmedian(np.nanmedian(m["width_ratio"], axis=1))),
            "pqm_chi2_median": float(np.nanmedian(m["pqm_chi2"])),
            "efficiency": [float(x) for x in m["efficiency"]], "density_error": [float(x) for x in m["density_error"]]}


@task("exact-chains")
def exact_chains(ctx, n_probe: int = N_PROBE, n_chain: int = N_CHAIN, snr_min: float = SNR_MIN,
                 n_candidates: int = N_CANDIDATES, n_positions: int = N_POSITIONS, seed: int = SEED,
                 n_walkers: int = 32, n_steps: int = 1000, n_burn: int = 200, prior: str = ""):
    """Probe star ``index``'s exact chain (module docstring); ``prior``: the seismic prior's version, required."""
    from ..amortized.parameters import ONE_MODE, ParameterSpace
    prior_name = prior
    tokens, data, snr, prior = probe_stars(n_probe, n_chain, snr_min, n_candidates, n_positions, seed, prior=prior_name)
    space = ParameterSpace.from_prior(ONE_MODE, prior)
    out = chain_of(space, tokens[ctx.index], data[ctx.index], prior, np.random.default_rng(seed + ctx.index),
                   n_walkers, n_steps, n_burn)
    out["snr"] = float(snr[ctx.index])
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    settings = {"n_probe": n_probe, "n_chain": n_chain, "snr_min": snr_min, "n_candidates": n_candidates,
                "n_positions": n_positions, "seed": seed, "prior": prior_name}
    (ctx.output_dir / "probe.json").write_text(json.dumps(settings))       # the stars, for the training's probe
    np.savez(ctx.output_dir / f"chain_{ctx.index:02d}.npz", **{k: np.asarray(v) for k, v in out.items()})
    return {"star": ctx.index, "snr": out["snr"], "tau": out["tau"], "delta": out["delta"],
            "draws": int(len(out["chain_phi"]))}


@task("probe-head")
def probe_head(ctx, source_run: str = "", model_stage: str = "train", model_index: int = 0, at_steps: str = "",
               sigma_rels: str = "0", solvers: str = "rk4:512,heun:32", chains_run: str = "",
               chains_stage: str = "chains", n_probe: int = N_PROBE, n_chain: int = N_CHAIN,
               snr_min: float = SNR_MIN, n_candidates: int = N_CANDIDATES, n_positions: int = N_POSITIONS,
               seed: int = SEED, n_head: int = 256, prior: str = ""):
    """Model ``index`` of at_steps × sigma_rels on every probe star under every solver (module docstring)."""
    import jax

    from ..amortized import checkpoints as ck
    from ..amortized.posthoc import synthesize
    steps_list = [int(s) for s in at_steps.split(",")]
    sigmas = [float(s) for s in sigma_rels.split(",")]
    step, sigma = steps_list[ctx.index // len(sigmas)], sigmas[ctx.index % len(sigmas)]
    path = ctx.output_root.parent / (source_run or ctx.output_root.name) / model_stage / f"model_{model_index:02d}"
    info = {}
    if sigma > 0:
        model, info = synthesize(path, sigma, step, check=False)    # a width the snapshots cannot represent is
                                                                  # kept, its profile error recorded
    else:
        by_step = {s: n for n, s, _ in ck.checkpoints(path)}
        model, _, _ = ck.load_model(path, by_step[step])
    tokens, data, snr, prior = probe_stars(n_probe, n_chain, snr_min, n_candidates, n_positions, seed, prior=prior)
    chains = load_chains(ctx.output_root.parent / (chains_run or ctx.output_root.name) / chains_stage, n_chain)
    out = {"snr": snr, "step": step, "sigma_rel": sigma, "solvers": np.array(solvers.split(",")),
           "profile_error": info.get("profile_error", 0.0)}
    for j, (method, n_steps) in enumerate(parse_solvers(solvers)):
        m = measure(model, (tokens, data, prior), chains, jax.random.PRNGKey(seed), method, n_steps, n_head,
                    rng=np.random.default_rng(seed))
        out.update({f"{j}/{k}": v for k, v in m.items() if k != "true_phi"})
        out["true_phi"] = m["true_phi"]
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ctx.output_dir / f"probe_{ctx.index:02d}.npz", **{k: np.asarray(v) for k, v in out.items()})
    eff = out["0/efficiency"]
    return {"step": step, "sigma_rel": sigma, "profile_error": out["profile_error"],
            "efficiency_median": float(np.nanmedian(eff)), "tail_below_005": float(np.nanmean(eff < 0.05))}


def probe_during_training(chains_dir):
    """The function ``train-posterior`` calls at each checkpoint (module docstring): the chained probe stars, drawn
    once with the chains stage's settings (its ``probe.json``), measured with Heun at 32 steps; returns a JSON-ready
    summary."""
    from pathlib import Path

    import jax
    settings = json.loads((Path(chains_dir) / "probe.json").read_text())
    n_chain, seed = settings["n_chain"], settings["seed"]
    settings.setdefault("prior", "t1-v1")            # chains made before 2026-12-05 recorded none: they drew t1-v1's
    tokens, data, snr, prior = probe_stars(**{**settings, "n_probe": n_chain})
    chains = load_chains(chains_dir, n_chain)

    def probe(model):
        m = measure(model, (tokens, data, prior), chains, jax.random.PRNGKey(seed), rng=np.random.default_rng(seed))
        return summarize(m)

    return probe


@task("probe-summary")
def probe_summary(ctx, stages: str = "reference,ema", counts: str = "3,8", copy: str = "", chains_stage: str = "",
                  n_chain: int = N_CHAIN):
    """Every stage's ``probe_<i>.npz`` into ``probes.npz`` (keys ``<stage>/<i>/<name>``), the chains of
    ``chains_stage`` with them (keys ``chains/<k>/<name>``), and ``copy`` beside it."""
    import shutil
    from pathlib import Path
    arrays, missing = {}, []
    for stage, count in zip(stages.split(","), (int(c) for c in counts.split(",")), strict=True):
        for i in range(count):
            f = ctx.stage_dir(stage) / f"probe_{i:02d}.npz"
            if not f.exists():
                missing.append(f"{stage}/{i}")
                continue
            with np.load(f) as z:
                arrays.update({f"{stage}/{i}/{k}": z[k] for k in z.files})
    if chains_stage:
        for k, c in enumerate(load_chains(ctx.stage_dir(chains_stage), n_chain)):
            if c is not None:
                arrays.update({f"chains/{k}/{name}": v for name, v in c.items()})
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ctx.output_dir / "probes.npz", **arrays)
    if copy:
        shutil.copy(ctx.output_root / copy, ctx.output_dir / Path(copy).name)
    return {"probes": len({k.rsplit("/", 1)[0] for k in arrays}), "missing": missing}
