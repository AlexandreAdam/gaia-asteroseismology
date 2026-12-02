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
     mean and sd (also over the bulk, |pull| < 5 under both), median |pull| and share above 3, the share of modes more
     than 0.05 dex off, the share of posteriors narrower than half the grid's step (unresolved: their pull is 0 by
     construction, the truth being a grid point), the stars whose mode the prior moves by more than 0.05 dex and the
     likelihood of the one it moves most; and the log L at the truth on every unblended star (the Occam factor of
     the twelve columns); on the unblended stars of the v2 preset and on the forced strong blends. Per-star arrays in
     ``data/blend_mixture_<set>.npz``.
  D. **The moved star, finely**: the star whose mode the mixture moves most, its log L on 25 points over ±0.012 dex
     around the mixture's mode, with the single scale, the mixture and each node alone: the largest step between
     neighbouring points (a smooth likelihood changes by little over 0.001 dex; a step is the outlier EM changing
     fixed point).
  C. **The cost**: seconds per evaluation with and without the mixture (laptop CPU, after compilation).

Numbers ``bmx…``, figure bv01. Laptop, about three hours (300 + 120 stars); ``--read`` redoes the numbers and the
figure from the saved arrays in seconds.

Usage:

    python studies/101_blend_mixture.py [--stars 300] [--strong 120] [--read]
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
BULK_PULL = 5.0                                 # pulls below this under both priors: the bulk, without the stray stars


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


FINE_DEX = 0.012                                # the moved star's fine scan: ± this around its mixture mode
N_FINE = 25


def moved_star(z):
    """The informative unblended star whose mode the mixture moves most (index among the clean stars), or None."""
    grid, clean, informative = z["grid"], z["clean"], z["informative"]
    mode_s = posterior_summary(z["ll_single"][clean], grid)[2][informative]
    mode_m = posterior_summary(z["ll_mixture"][clean], grid)[2][informative]
    moved = np.abs(mode_m - mode_s) > OFF_DEX
    if not moved.any():
        return None
    return int(np.flatnonzero(informative)[np.flatnonzero(moved)[np.argmax(np.abs(mode_m - mode_s)[moved])]])


def fine_scan(rows, z) -> dict:
    """Part D: the moved star's log L on a fine line in ν_c around its mixture mode (``N_FINE`` points over
    ±``FINE_DEX``), with the single scale, the mixture and each node alone (rows: single, mixture, node 0, 1, …)."""
    import dataclasses

    from gaia_asteroseismology.amortized import exact
    from gaia_asteroseismology.amortized.stream import PARAMS
    k = moved_star(z)
    if k is None:
        return {}
    clean_rows = [r for r, c in zip(rows, z["clean"], strict=True) if c]
    mixed, single, theta = clean_rows[k][:3]
    centre = z["grid"][int(np.argmax(z["ll_mixture"][z["clean"]][k]))]
    offs = np.linspace(centre - FINE_DEX, centre + FINE_DEX, N_FINE)
    th = np.repeat(theta[None, :], N_FINE, axis=0)
    th[:, PARAMS.index("frequency")] *= 10 ** offs
    lw = np.asarray(mixed.blend.log_weights)
    stars = [single, mixed]
    for m in np.flatnonzero(np.isfinite(lw)):
        one = np.full_like(lw, -np.inf)
        one[m] = 0.0
        stars.append(dataclasses.replace(mixed, blend=mixed.blend._replace(log_weights=one)))
    ll = exact.log_likelihood(stars, np.repeat(th[None], len(stars), axis=0), chunk=N_FINE, lsp=True)
    return {"fine_star": k, "fine_offsets": offs, "fine_ll": np.asarray(ll)}


def summarize(name: str, z) -> dict:
    """Parts A–C's statistics of one set from its saved arrays (``data/blend_mixture_<set>.npz``)."""
    grid, clean, informative = z["grid"], z["clean"], z["informative"]
    step = grid[1] - grid[0]
    out = {}
    for tag in ("single", "mixture"):
        ll = z[f"ll_{tag}"][clean]
        mean, sd, mode = posterior_summary(ll, grid)
        out[tag] = {"ll": ll, "pull": (mean / sd)[informative], "sd": sd[informative], "mode": mode[informative],
                    "at_truth": ll[:, N_GRID // 2]}
    s, m = out["single"], out["mixture"]
    moved = np.abs(m["mode"] - s["mode"]) > OFF_DEX                # informative stars whose mode the prior moves
    bulk = (np.abs(s["pull"]) < BULK_PULL) & (np.abs(m["pull"]) < BULK_PULL)
    occam = m["at_truth"] - s["at_truth"]
    p = "bmxV" if name == "v2" else "bmxS"
    d = z["shared_error"]
    nums = {
        f"{p}Stars": str(int(clean.size)), f"{p}Clean": str(int(clean.sum())), f"{p}Blended": str(int(z["blended"].sum())),
        f"{p}SharedMedian": f"{np.median(np.abs(d)):.2f}", f"{p}SharedNinety": f"{np.percentile(np.abs(d), 90):.1f}",
        f"{p}SharedWorst": f"{np.max(np.abs(d)):.0f}", f"{p}SharedOver": f"{100 * np.mean(np.abs(d) > 0.05):.0f}",
        f"{p}Informative": str(int(informative.sum())),
        f"{p}InfSdRatioMedian": f"{np.nanmedian(m['sd'] / s['sd']):.2f}",
        f"{p}ModeMoved": str(int(moved.sum())),
        f"{p}OccamMedian": f"{np.median(occam):.1f}", f"{p}OccamLow": f"{np.percentile(occam, 10):.1f}",
        f"{p}OccamHigh": f"{np.percentile(occam, 90):.1f}",
        f"{p}SecondsSingle": f"{float(z['seconds_single']) * 1e3:.1f}",
        f"{p}SecondsMixture": f"{float(z['seconds_mixture']) * 1e3:.1f}",
        f"{p}CostRatio": f"{float(z['seconds_mixture'] / z['seconds_single']):.1f}",
    }
    for tag, key in (("single", "Single"), ("mixture", "Mixture")):
        o = out[tag]
        nums.update({
            f"{p}InfPullMean{key}": f"{np.nanmean(o['pull']):+.2f}", f"{p}InfPullSd{key}": f"{np.nanstd(o['pull']):.2f}",
            f"{p}InfPullSdBulk{key}": f"{np.nanstd(o['pull'][bulk]):.2f}",
            f"{p}InfOff{key}": f"{100 * np.mean(np.abs(o['mode']) > OFF_DEX):.1f}",
            f"{p}InfAbsPullMedian{key}": f"{np.nanmedian(np.abs(o['pull'])):.2f}",
            f"{p}InfOverThree{key}": f"{100 * np.nanmean(np.abs(o['pull']) > 3):.1f}",
            f"{p}Unresolved{key}": f"{100 * np.mean(o['sd'] < step / 2):.0f}",
        })
    nums[f"{p}Bulk"] = str(int(bulk.sum()))
    star = moved_star(z)
    if star is not None:                                            # the star the mixture moves most
        lm = m["ll"][star]
        j = int(np.argmax(lm))
        nums.update({f"{p}MovedOffset": f"{grid[j]:+.2f}", f"{p}MovedAboveTruth": f"{lm[j] - lm[N_GRID // 2]:.1f}",
                     f"{p}MovedAboveNeighbours": f"{lm[j] - max(lm[max(j - 1, 0)], lm[min(j + 1, N_GRID - 1)]):.0f}"})
    if "fine_ll" in z.files:                                        # part D: the mixture's largest step on the fine line
        steps = np.abs(np.diff(z["fine_ll"][1]))
        nums.update({f"{p}FineJump": f"{steps.max():.0f}",
                     f"{p}FineStep": f"{z['fine_offsets'][1] - z['fine_offsets'][0]:.3f}",
                     f"{p}FineJumpSingle": f"{np.abs(np.diff(z['fine_ll'][0])).max():.1f}"})
    fine = {k: z[k] for k in ("fine_offsets", "fine_ll") if k in z.files}
    return {"nums": nums, "out": out, "occam": occam, "d": d, "grid": grid, "star": star, **fine}


def figure(res: dict, write: bool = True):
    """bv01: (a) the shared outlier fit's error, (b) the log L gain at the truth, (c) the star the mixture moves most."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    names = {"v2": "physical blends", "strong": "strong blends"}
    colour = {"v2": ps.COLOURS[0], "strong": ps.COLOURS[3]}
    with ps.style():
        fig, axes = plt.subplots(1, 3, figsize=(ps.WIDTH * 1.5, 3.3))
        ax = axes[0]
        for name, r in res.items():
            d = np.sort(np.abs(r["d"]))
            ax.plot(np.maximum(d, 1e-4), np.linspace(0, 1, d.size), color=colour[name], label=names[name])
        ax.axvline(0.05, color="0.4", ls="--")
        ax.set(xscale="log", xlabel="Error in log L [nat]", ylabel="Share of evaluations",
               title="One outlier fit for all nodes")
        ax.legend(loc="lower right")
        ax = axes[1]
        bins = np.linspace(-60, 60, 41)
        for name, r in res.items():
            ax.hist(np.clip(r["occam"], -60, 60), bins, histtype="step", color=colour[name], lw=1.8, density=True,
                    label=names[name])
        ax.axvline(0, color="0.4", ls=":")
        ax.set(xlabel="Gain in log L at the truth [nat]", ylabel="Density", title="Mixture against one scale")
        ax.legend(loc="upper left")
        ax = axes[2]
        r = res["v2"]
        if r["star"] is not None:
            for tag, c, label in (("single", "0.45", "one scale"), ("mixture", ps.COLOURS[0], "mixture")):
                ll = r["out"][tag]["ll"][r["star"]]
                ax.plot(r["grid"], ll - ll.max(), "o-", ms=3, color=c, label=label)
            if "fine_ll" in r:                                      # the fine line, on the coarse grid's scale
                top = r["out"]["mixture"]["ll"][r["star"]].max()
                ax.plot(r["fine_offsets"], r["fine_ll"][1] - top, ".", ms=4, color=ps.COLOURS[2],
                        label="mixture, fine")
            ax.axvline(0, color="0.4", ls=":")
            ax.set(xlim=(-0.15, 0.15), ylim=(-50, 5), xlabel=r"Offset in $\log\nu_c$ [dex]",
                   ylabel="log L, from its peak [nat]", title="The star the mixture moves")
            ax.legend(loc="lower center", fontsize=9)
        ps.save(fig, "bv01_blend_mixture.pdf", write=write)


def main():
    from study_support import DATA, replace_numbers
    ap = argparse.ArgumentParser()
    ap.add_argument("--stars", type=int, default=300)
    ap.add_argument("--strong", type=int, default=120)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--read", action="store_true", help="numbers and figure from the saved arrays only")
    ap.add_argument("--fine", action="store_true", help="only part D, added to the saved arrays (minutes)")
    args = ap.parse_args()
    if args.fine:
        add_fine(args)
    elif not args.read:
        compute(args)
    res = {name: summarize(name, np.load(DATA / f"blend_mixture_{name}.npz")) for name in ("v2", "strong")}
    nums = {k: v for r in res.values() for k, v in r["nums"].items()}
    for name, r in res.items():
        print(name, r["nums"], flush=True)
    replace_numbers("bmx", nums)
    figure(res)
    print("figure bv01 written")


def add_fine(args):
    """Part D alone on the saved v2 arrays (the stars redrawn from the same seed)."""
    import jax
    from study_support import DATA
    jax.config.update("jax_enable_x64", True)
    path = DATA / "blend_mixture_v2.npz"
    z = dict(np.load(path))
    z.update(fine_scan(survey(args.stars, args.seed, False), np.load(path)))
    np.savez(path, **z)


def compute(args):
    """Parts A–C on the two sets; per-star arrays and the cost into ``data/blend_mixture_<set>.npz``."""
    import jax
    from study_support import DATA
    jax.config.update("jax_enable_x64", True)
    from gaia_asteroseismology.amortized import exact
    from gaia_asteroseismology.amortized.stream import PARAMS
    f = PARAMS.index("frequency")
    sets = {"v2": survey(args.stars, args.seed, False), "strong": survey(args.strong, args.seed, True)}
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
        informative = posterior_summary(ll_s[clean], grid)[1] < INFORMATIVE_DEX    # ν_c pinned down (single scale)
        # C: cost (each first compiled on the same shapes)
        exact.log_likelihood(single[:32], th[:32], chunk=len(OFFSETS), lsp=True)
        exact.log_likelihood(mixed[:32], th[:32], chunk=len(OFFSETS), lsp=True)
        t0 = time.time()
        exact.log_likelihood(single[:32], th[:32], chunk=len(OFFSETS), lsp=True)
        t1 = time.time()
        exact.log_likelihood(mixed[:32], th[:32], chunk=len(OFFSETS), lsp=True)
        t2 = time.time()
        path = DATA / f"blend_mixture_{name}.npz"
        np.savez(path, shared_error=d, ll_single=ll_s, ll_mixture=ll_m, grid=grid,
                 clean=clean, informative=informative, theta=theta, blended=blended,
                 seconds_single=(t1 - t0) / (32 * len(OFFSETS)), seconds_mixture=(t2 - t1) / (32 * len(OFFSETS)))
        if name == "v2":                                            # D: the moved star's fine line
            z = dict(np.load(path))
            z.update(fine_scan(rows, np.load(path)))
            np.savez(path, **z)


if __name__ == "__main__":
    main()
