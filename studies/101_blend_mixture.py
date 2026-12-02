"""
Study 101: each star's blend prior in the likelihood (audit F6; lab notebook A68).

Until F6 every star's scan-angle harmonics (the blend columns, twelve for a G-only star) had one prior scale,
τ = max(0.03, 0.3 A_IPD): a companion carrying ~30 % of the light, for every star. F6 replaces it by the star's own
physical prior (``simulation.blend_prior``) as a scale mixture of a few scales τ_m with weights w_m (no blend first),
evaluated in closed form per node (``marginal_likelihood.marginal_nodes``), each node with its own outlier EM
(``star_likelihood``). This study checks, on simulated G-only T1 stars (the v2
stream's preset, its blends drawn from the same physical prior, and a set with forced strong blends):

  A. **One outlier fit or one per node.** The mixture's log L as built, each node with its own outlier EM,
     log Σ_m w_m L_m, against one shared outlier fit (every node at the (γ, κ) of the widest node's EM, M times cheaper),
     at each star's truth and three draws off it in ν_c (−0.15, −0.05, +0.05 dex): the shared fit's error.
  B. **The gain.** The likelihood along ν_c (41 points over ±0.3 dex, the other parameters at the truth, uniform in
     log ν_c) with the single scale and with the mixture, on the informative stars (posterior sd below 0.05 dex with
     the single scale: elsewhere the mode and the pull mean little): the posterior mean's pull (mean − truth)/sd, its
     mean, sd, median |pull| and share above 3, the share of modes more than 0.05 dex off, the posterior's width under
     the mixture against the single scale's; and the log L at the truth on every unblended star (the Occam factor of
     the twelve columns); on the unblended stars of the v2 preset and on the forced strong blends. Per-star arrays in
     ``data/blend_mixture_<set>.npz``.
  C. **The cost**: seconds per evaluation with and without the mixture (laptop CPU, after compilation).

Numbers ``bmx…``, figure bv01. Laptop, minutes.

Usage:

    python studies/101_blend_mixture.py [--stars 300] [--strong 120]
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

GRID_DEX = 0.3
N_GRID = 41
OFFSETS = (0.0, -0.15, -0.05, 0.05)            # dex in ν_c, the points of part A
OFF_DEX = 0.05                                  # a mode farther than this from the truth: "off"
INFORMATIVE_DEX = 0.05                          # a star whose ν_c posterior (single scale) is narrower: informative


def survey(n: int, seed: int, strong: bool):
    """Simulated G-only T1 stars (v2 preset), read as the stage reads them: (StarData with the stage's instrument and
    its blend mixture, StarData without, θ, blended?)."""
    from gaia_asteroseismology.amortized.stream import (
        G_ONLY,
        challenge_config,
        stream_rng,
        theta_by_source,
    )
    from gaia_asteroseismology.observations.hdf5_files import lightcurves_from_exchange
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    from gaia_asteroseismology.star_inference import star_stage as ss
    from gaia_asteroseismology.star_inference.evidence_pipeline import star_data
    from gaia_asteroseismology.star_inference.instrument_model import InstrumentModel
    from gaia_asteroseismology.tasks.star_stage import star_blend
    from gaia_asteroseismology.validation.self_challenge import draw_challenge, exchange_attrs
    over = dict(G_ONLY)
    if strong:                                  # every star blended, 2–30 % of the light, where it modulates
        over.update(blend_prior=None, blend_fraction=1.0, blend_flux_ratio=(0.02, 0.3), blend_separation=(0.3, 1.0))
    cfg = challenge_config(n, prior=TemplatePrior(lsp=True), preset="calibrated_v2", overrides=over)
    ch = draw_challenge(cfg, stream_rng(seed, "validation", int(strong)))
    lcf = lightcurves_from_exchange(ch.sources, ch.rows, exchange_attrs())
    theta = theta_by_source(ch.truth)
    tr = {int(s): i for i, s in enumerate(ch.truth["source_id"])}
    out = []
    for lc, src in zip(lcf.lightcurves, lcf.sources, strict=True):
        i = tr[int(src.source_id)]
        inst = InstrumentModel(jitter=float(ch.truth["jitter_fit"][i]), outlier_rate=float(ch.truth["outlier_rate"][i]),
                               outlier_floor=ss.OUTLIER_FLOOR, outlier_dof=ss.OUTLIER_DOF)
        mixed = star_data(lc, src, instrument=inst, bands=("G",), blend=star_blend(src, blend_prior="physical"))
        if mixed.t.size < ss.MIN_ROWS or mixed.blend is None:
            continue
        out.append((mixed, dataclasses.replace(mixed, blend=None), theta[int(src.source_id)],
                    bool(ch.truth["blended"][i])))
    return out


def shared_and_own(stars, theta):
    """Part A: the mixture's log L as built (each node its own outlier EM) and with one shared outlier fit (every node at
    the (γ, κ) of the widest node's EM), (stars, draws) each, in one compiled call (as ``exact.log_likelihood``)."""
    import jax
    import jax.numpy as jnp

    from gaia_asteroseismology.amortized import exact
    from gaia_asteroseismology.amortized.stream import PARAMS
    from gaia_asteroseismology.star_inference.batched_evidence import batch_shapes, pack, stack
    from gaia_asteroseismology.star_inference.multiband import MultibandSolver
    from gaia_asteroseismology.star_inference.signal_models import sho_term
    from gaia_asteroseismology.star_inference.star_likelihood import BlendMixture, fit_arrays
    idx = {n: i for i, n in enumerate(PARAMS)}
    noise = stars[0].noise
    arrays = stack([pack(s, *batch_shapes(stars, 16)) for s in stars])

    def one(a, th):
        kernel = exact.MODEL.kernel((th[idx["frequency"]], th[idx["linewidth"]], th[idx["shape"]],
                                     th[idx["dnu_factor"]]), th[idx["amplitude"]])
        kernel = kernel + sho_term(th[idx["lsp_sigma"]], th[idx["lsp_frequency"]], th[idx["lsp_quality"]])
        ratio = jnp.stack([jnp.ones_like(th[0]), th[idx["ratio_bp"]], th[idx["ratio_rp"]]])

        def make(var):
            return MultibandSolver(kernel, None, a.band, jnp.sqrt(var), ratio, transit=a.transit, times=a.times,
                                   row_mask=a.row_mask, transit_mask=a.transit_mask)

        def fit(mix, gamma=None, kappa=None):
            return fit_arrays(make, a.y, a.base, a.sigma, a.out_var, a.rate, a.X, a.prior_var, gamma, noise,
                              outliers=True, mask=a.row_mask, out_dof=a.out_dof, kappa=kappa, blend=mix)
        mix = BlendMixture(a.blend_mask, a.blend_log_w, a.blend_var)
        wide = jnp.argmax(jnp.where(jnp.isfinite(a.blend_log_w), a.blend_var, -1.0))
        w_fit = fit(BlendMixture(a.blend_mask, jnp.zeros(1), a.blend_var[wide][None]))
        shared = fit(mix, w_fit.gamma[0], w_fit.kappa[0]).log_likelihood
        return fit(mix).log_likelihood, shared

    f = jax.jit(jax.vmap(lambda a, t: jax.lax.map(lambda x: one(a, x), t)))
    own, shared = f(arrays, jnp.asarray(theta))
    return np.asarray(own), np.asarray(shared)


def along_nu(stars, theta):
    """log L on the ν_c grid around each star's truth (part B): (stars, N_GRID)."""
    from gaia_asteroseismology.amortized import exact
    from gaia_asteroseismology.amortized.stream import PARAMS
    f = PARAMS.index("frequency")
    grid = np.linspace(-GRID_DEX, GRID_DEX, N_GRID)
    th = np.repeat(theta[:, None, :], N_GRID, axis=1)
    th[:, :, f] = theta[:, None, f] * 10 ** grid[None, :]
    return exact.log_likelihood(stars, th, chunk=N_GRID, lsp=True), grid


def posterior_summary(ll, grid):
    """Per star: the posterior's mean and sd in log ν_c relative to the truth (uniform prior on the grid) and its mode;
    a star whose likelihood is nowhere finite gets NaN (left out of the statistics)."""
    ll = np.where(np.isfinite(ll), ll, -np.inf)
    top = np.max(ll, axis=1, keepdims=True)
    w = np.exp(ll - np.where(np.isfinite(top), top, 0.0))
    w /= np.where(w.sum(axis=1, keepdims=True) > 0, w.sum(axis=1, keepdims=True), np.nan)
    mean = w @ grid
    sd = np.sqrt(np.maximum(w @ grid**2 - mean**2, 1e-12))
    return mean, sd, grid[np.argmax(ll, axis=1)]


def main():
    from study_support import DATA, FIGURES, apply_style, replace_numbers
    ap = argparse.ArgumentParser()
    ap.add_argument("--stars", type=int, default=300)
    ap.add_argument("--strong", type=int, default=120)
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()
    import jax
    jax.config.update("jax_enable_x64", True)
    from gaia_asteroseismology.amortized import exact
    from gaia_asteroseismology.amortized.stream import PARAMS
    f = PARAMS.index("frequency")
    sets = {"v2": survey(args.stars, args.seed, False), "strong": survey(args.strong, args.seed, True)}
    nums, res = {}, {}
    for name, rows in sets.items():
        mixed = [r[0] for r in rows]
        single = [r[1] for r in rows]
        theta = np.array([r[2] for r in rows])
        blended = np.array([r[3] for r in rows])
        # A: the approximation
        th = np.repeat(theta[:, None, :], len(OFFSETS), axis=1)
        th[:, :, f] *= 10 ** np.asarray(OFFSETS)[None, :]
        built = exact.log_likelihood(mixed, th, chunk=len(OFFSETS), lsp=True)
        own, shared = shared_and_own(mixed, th)
        assert np.allclose(own, built, atol=1e-6, equal_nan=True)                    # the same likelihood
        d = (shared - own)[np.isfinite(own) & np.isfinite(shared)]                   # a shared fit's error
        # B: along ν_c
        ll_s, grid = along_nu(single, theta)
        ll_m, _ = along_nu(mixed, theta)
        clean = ~blended if name == "v2" else np.ones(len(rows), bool)
        out = {}
        sd_single = posterior_summary(ll_s[clean], grid)[1]
        informative = sd_single < INFORMATIVE_DEX                  # stars whose ν_c the likelihood pins down
        for tag, ll in (("single", ll_s), ("mixture", ll_m)):
            mean, sd, mode = posterior_summary(ll[clean], grid)
            pull = mean / sd
            out[tag] = {"pull": pull, "off": np.abs(mode) > OFF_DEX, "at_truth": ll[clean, N_GRID // 2],
                        "pull_inf": pull[informative], "off_inf": (np.abs(mode) > OFF_DEX)[informative],
                        "sd_inf": sd[informative]}
        out["sd_ratio"] = out["mixture"]["sd_inf"] / out["single"]["sd_inf"]   # how much narrower the mixture's
        occam = out["mixture"]["at_truth"] - out["single"]["at_truth"]
        # C: cost (each first compiled on the same shapes)
        exact.log_likelihood(single[:32], th[:32], chunk=len(OFFSETS), lsp=True)
        exact.log_likelihood(mixed[:32], th[:32], chunk=len(OFFSETS), lsp=True)
        t0 = time.time()
        exact.log_likelihood(single[:32], th[:32], chunk=len(OFFSETS), lsp=True)
        t1 = time.time()
        exact.log_likelihood(mixed[:32], th[:32], chunk=len(OFFSETS), lsp=True)
        t2 = time.time()
        res[name] = {"d": d, "out": out, "occam": occam, "grid": grid, "n": int(clean.sum())}
        np.savez(DATA / f"blend_mixture_{name}.npz", shared_error=d, ll_single=ll_s, ll_mixture=ll_m, grid=grid,
                 clean=clean, informative=informative, theta=theta, blended=blended)
        p = "bmxV" if name == "v2" else "bmxS"
        nums.update({
            f"{p}Stars": str(len(rows)), f"{p}Clean": str(int(clean.sum())),
            f"{p}Blended": str(int(blended.sum())),
            f"{p}SharedMedian": f"{np.median(np.abs(d)):.2f}", f"{p}SharedNinety": f"{np.quantile(np.abs(d), 0.9):.1f}",
            f"{p}SharedWorst": f"{np.max(np.abs(d)):.0f}", f"{p}SharedOver": f"{100 * np.mean(np.abs(d) > 0.05):.0f}",
            f"{p}Informative": str(int(informative.sum())),
            f"{p}InfPullMeanSingle": f"{np.nanmean(out['single']['pull_inf']):+.2f}",
            f"{p}InfPullMeanMixture": f"{np.nanmean(out['mixture']['pull_inf']):+.2f}",
            f"{p}InfPullSdSingle": f"{np.nanstd(out['single']['pull_inf']):.2f}",
            f"{p}InfPullSdMixture": f"{np.nanstd(out['mixture']['pull_inf']):.2f}",
            f"{p}InfOffSingle": f"{100 * np.nanmean(out['single']['off_inf']):.1f}",
            f"{p}InfOffMixture": f"{100 * np.nanmean(out['mixture']['off_inf']):.1f}",
            f"{p}InfAbsPullMedianSingle": f"{np.nanmedian(np.abs(out['single']['pull_inf'])):.2f}",
            f"{p}InfAbsPullMedianMixture": f"{np.nanmedian(np.abs(out['mixture']['pull_inf'])):.2f}",
            f"{p}InfOverThreeSingle": f"{100 * np.nanmean(np.abs(out['single']['pull_inf']) > 3):.1f}",
            f"{p}InfOverThreeMixture": f"{100 * np.nanmean(np.abs(out['mixture']['pull_inf']) > 3):.1f}",
            f"{p}InfSdRatioMedian": f"{np.nanmedian(out['sd_ratio']):.2f}",
            f"{p}OccamMedian": f"{np.median(occam):.1f}",
            f"{p}SecondsSingle": f"{(t1 - t0) / (32 * len(OFFSETS)) * 1e3:.1f}",
            f"{p}SecondsMixture": f"{(t2 - t1) / (32 * len(OFFSETS)) * 1e3:.1f}",
        })
        print(name, {k: v for k, v in nums.items() if k.startswith(p)}, flush=True)
    replace_numbers("bmx", nums)

    import matplotlib.pyplot as plt
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    ax = axes[0]
    for name, c in (("v2", "C0"), ("strong", "C3")):
        d = np.sort(np.abs(res[name]["d"]))
        ax.plot(np.maximum(d, 1e-4), np.linspace(0, 1, d.size), color=c, label={"v2": "physical blends",
                                                                                   "strong": "strong blends"}[name])
    ax.axvline(0.05, color="0.4", ls="--")
    ax.set(xscale="log", xlabel=r"$|\Delta \log L|$ [nat]", ylabel="share of evaluations",
           title="A shared outlier fit's error")
    ax.legend(loc="lower right")
    bins = np.linspace(-4, 4, 33)
    for ax, name, title in ((axes[1], "v2", "Unblended, informative"), (axes[2], "strong", "Strong blends, informative")):
        for tag, c in (("single", "0.5"), ("mixture", "C0")):
            ax.hist(np.clip(res[name]["out"][tag]["pull_inf"], -4, 4), bins, histtype="step", color=c, lw=1.6,
                    label={"single": r"one scale, $\tau=0.03$", "mixture": "the star's mixture"}[tag])
        ax.axvline(0, color="0.4", ls=":")
        ax.set(xlabel=r"pull of $\log\nu_c$", ylabel="stars", title=title)
        ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "bv01_blend_mixture.pdf")
    print("figure bv01 written")


if __name__ == "__main__":
    main()
