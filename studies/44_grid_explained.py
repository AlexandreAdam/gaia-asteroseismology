"""
Study 44: what the grid computes, from first principles, and where it fails (lab notebook A40).

The per-star term of the population fit is an integral of the likelihood against the population density; T1.12 computes
it on an adaptive grid in y = (log ν_c, log Δν), the nuisances (amplitude A, linewidth Γ, shape s) integrated in each cell
by Laplace and fixed nodes. This study illustrates each approximation, on toy likelihoods whose integrals are known and on
the real single-band likelihood of simulated T1 stars, and the first run's failures.

  toy        a narrow and a broad likelihood against a population density 0.05 dex wide: the midpoint rule's two errors
             against the step (the likelihood's resolution, and the population density's curvature, A13's rule); the
             adaptive grid round by round, and its cost against a uniform grid; a 2-D cell map.
  quadrature Gauss–Legendre against Gauss–Lobatto nodes in s (the missing s = 0); the likelihood in log Q for a weak and a
             bright star, with the nodes of 3, 9 and 17-point rules; the Laplace step in ln A against quadrature.
  outliers   the evaluator's outlier EM run at the amplitude prior's centre against the exact likelihood (EM at each
             point): the spikes that misled the first run.
  real       log L over (log ν_c, log n) at the true nuisances, for a weak (S/N ≈ 1) and a bright (S/N ≈ 32) star, with the
             coarse grid's nodes, the truth, and the first run's best cell.
  first run  ``--first-run``: the adaptive grid with the evaluator on eight stars from S/N 0.3 to 30 (hours on a laptop;
             writes data/grid_explained/first_run.json, read by the default run).

Figures al01–al07, numbers ``gx``. Usage:

    python studies/44_grid_explained.py              # figures and numbers (minutes)
    python studies/44_grid_explained.py --first-run  # the first run itself (hours)
"""
from __future__ import annotations

import json
import sys

import numpy as np
import study_support as support

OUT = support.DATA / "grid_explained"
OUT.mkdir(exist_ok=True)
BIG = {"font.size": 16, "axes.labelsize": 18, "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13,
       "axes.titlesize": 16}
W_POP = 0.05                                  # the population density's width [dex]
SQ2PI = np.sqrt(2 * np.pi)


# ------------------------------------------------------------------ the stars
def stars8():
    """The first run's eight stars: simulated T1 stars, G band only, spread in log S/N from 0.3 to 30."""
    from gaia_asteroseismology.amortized.domain import T1, in_domain, observables
    from gaia_asteroseismology.amortized.exact import OUTLIER_DOF
    from gaia_asteroseismology.amortized.stream import challenge_config, draw_stars, stream_rng
    from gaia_asteroseismology.simulation.epoch_library import build_epoch_library
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    from gaia_asteroseismology.star_inference.evidence_pipeline import star_data
    from gaia_asteroseismology.star_inference.instrument_model import InstrumentModel
    lib = build_epoch_library(300, np.random.default_rng(5), split_seed=2026)
    tokens, lcf, _ = draw_stars(400, stream_rng(5, "validation", 0), library=lib, split="validation",
                                prior=TemplatePrior())
    snr = np.array([t.theta[0] / np.median(t.values[:, 1]) for t in tokens])
    ok = np.flatnonzero(in_domain(observables(tokens), T1))
    pick = [ok[np.argmin(np.abs(np.log(snr[ok]) - np.log(t)))] for t in np.geomspace(0.3, 30, 8)]
    inst = InstrumentModel(outlier_rate=challenge_config(1).outlier_rate, outlier_floor=0.1, outlier_dof=OUTLIER_DOF)
    return [(float(snr[k]), np.asarray(tokens[k].theta, float),
             star_data(lcf.lightcurves[k], lcf.sources[k], instrument=inst, bands=("G",))) for k in pick]


def true_orders(theta):
    from gaia_asteroseismology.stars.solar_like import large_separation
    return theta[1] / (theta[4] * large_separation(theta[1]))


def exact_at(star, theta, **change):
    """The exact likelihood (outlier EM at each point) at θ (7,) with columns replaced by arrays: ``change`` maps a
    parameter name to values; ``frequency`` keeps Q and the orders n fixed."""
    from gaia_asteroseismology.amortized.exact import log_likelihood
    from gaia_asteroseismology.amortized.stream import PARAMS
    from gaia_asteroseismology.stars.solar_like import large_separation
    size = max(np.size(v) for v in change.values())
    th = np.tile(theta, (size, 1))
    q, n = theta[1] / theta[2], true_orders(theta)
    for name, v in change.items():
        th[:, PARAMS.index(name)] = v
        if name == "frequency":
            th[:, 2] = np.asarray(v) / q
            th[:, 4] = np.asarray(v) / n / large_separation(np.asarray(v))
    return log_likelihood([star], th[None])[0]


# ------------------------------------------------------------------ toy
def toy_likelihood(y):
    """A narrow peak (σ 3 × 10⁻⁴ dex, as study 35's narrow lines) beside a broad one (0.08 dex, 3 nats lower), in log ν."""
    return np.logaddexp(-0.5 * ((y + 1.20) / 3e-4) ** 2, -3.0 - 0.5 * ((y + 1.05) / 0.08) ** 2)


def toy_population(y, centre=-1.12):
    return -0.5 * ((y - centre) / W_POP) ** 2 - np.log(W_POP * SQ2PI)


def toy_truth(centre=-1.12):
    y = np.linspace(-2.0, 0.0, 2_000_001)
    return np.log(np.trapezoid(np.exp(toy_likelihood(y) + toy_population(y, centre)), y))


def midpoint_errors(steps, centre=-1.12):
    """For each step h: the midpoint rule's error in log ∫ L p (L and p at cell centres), and the error with exact cell
    masses but p at the centre (the population side alone)."""
    truth = toy_truth(centre)
    fine = np.linspace(-2.0, 0.0, 2_000_001)
    lf = np.exp(toy_likelihood(fine))
    out = []
    for h in steps:
        edges = np.arange(-2.0, 0.0 + h / 2, h)
        c = (edges[:-1] + edges[1:]) / 2
        mid = np.logaddexp.reduce(toy_likelihood(c) + np.log(h) + toy_population(c, centre))
        idx = np.clip(np.searchsorted(edges, fine) - 1, 0, c.size - 1)
        mass = np.bincount(idx, lf, minlength=c.size) * (fine[1] - fine[0])
        exact_mass = np.logaddexp.reduce(np.log(mass + 1e-300) + toy_population(c, centre))
        out.append((mid - truth, exact_mass - truth))
    return np.array(out)


def fig_toy(path):
    import matplotlib.pyplot as plt
    steps = np.geomspace(1e-4, 0.05, 30)
    err = midpoint_errors(steps)
    y = np.linspace(-1.5, -0.7, 4000)
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
        ax = axes[0]
        ax.plot(y, toy_likelihood(y), color="k", lw=2, label=r"$\log L(y)$")
        ax.plot(y, toy_population(y) - toy_population(-1.12), color="#2CA02C", lw=2, ls="--",
                label=r"$\log p(y\mid\Lambda)$ (rescaled)")
        ax.set(xlabel=r"$y=\log_{10}\nu_c$", ylabel="nats (0 at the peak)", ylim=(-12, 1), xlim=(-1.5, -0.7))
        ax.legend(loc="lower left", frameon=False)
        ax.set_title("a likelihood and a population density")
        ax = axes[1]
        yz = np.linspace(-1.2025, -1.1975, 2000)
        ax.plot(yz, np.exp(toy_likelihood(yz)), color="k", lw=2)
        h = 0.0008
        edges = np.arange(-1.2028, -1.1972, h)
        for lo in edges[:-1]:
            c = lo + h / 2
            ax.bar(c, np.exp(toy_likelihood(c)), width=h, color="#FF7F0E", alpha=0.35, edgecolor="#FF7F0E")
        ax.set(xlabel=r"$y$", ylabel=r"$L(y)$", xlim=(-1.2025, -1.1975))
        ax.set_title(r"midpoint cells, step $0.0008$: the peak's mass missed")
        ax = axes[2]
        ax.loglog(steps, np.abs(err[:, 0]) + 1e-12, "o-", color="#FF7F0E", lw=2, label="likelihood at cell centres")
        ax.loglog(steps, np.abs(err[:, 1]) + 1e-12, "s-", color="#1F77B4", lw=2, label="exact cell masses")
        ax.axvline(W_POP / 14, color="0.4", ls=":", lw=1.5)
        ax.text(W_POP / 14 * 1.1, 2e-6, "A13: $w/14$", fontsize=13, color="0.3")
        ax.axhline(1e-3, color="0.6", lw=1)
        ax.set(xlabel=r"step $h$ [dex]", ylabel=r"$|\Delta\log\int L\,p|$ [nat]", ylim=(1e-7, 30))
        ax.legend(loc="upper left", frameon=False)
        ax.set_title("the two errors against the step")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
    return err, steps


def fig_adaptive(path):
    """The adaptive grid on the toy, round by round; its cost against a uniform grid."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.star_inference import adaptive_grid as ag
    X, U = (-2.0, 0.0), (0.0, 1.0)

    def f(x, u):
        return toy_likelihood(x)

    truth = np.log(np.trapezoid(np.exp(toy_likelihood(np.linspace(-2, 0, 2_000_001))),
                                np.linspace(-2, 0, 2_000_001)))
    rounds = []
    for r in range(0, 12):
        g = ag.refine(f, X, U, max_rounds=r)
        rounds.append(g)
        if g.n_rounds < r:
            break
    final = rounds[-1]
    uni_h = np.geomspace(1e-4, 0.02, 25)
    uni = [(2.0 / h, abs(np.logaddexp.reduce(toy_likelihood(np.arange(-2 + h / 2, 0, h)) + np.log(h)) - truth))
           for h in uni_h]
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), gridspec_kw={"width_ratios": [1.6, 1]})
        ax = axes[0]
        for k, g in enumerate(rounds):
            sel = (g.x_hi > -1.32) & (g.x_lo < -0.95)
            for lo, hi in zip(g.x_lo[sel], g.x_hi[sel], strict=True):
                ax.plot([lo, hi], [k, k], "|-", color="#1F77B4", lw=1, ms=6)
        yy = np.linspace(-1.32, -0.95, 3000)
        ax2 = ax.twinx()
        ax2.plot(yy, np.exp(toy_likelihood(yy)), color="k", lw=1.5, alpha=0.6)
        ax2.set_yticks([])
        ax.set(xlabel=r"$y=\log_{10}\nu_c$", ylabel="round", xlim=(-1.32, -0.95))
        ax.set_title("cells after each round (the likelihood in grey)")
        ax = axes[1]
        ax.loglog([u[0] for u in uni], [u[1] + 1e-12 for u in uni], "o-", color="#FF7F0E", lw=2, label="uniform grid")
        errs = [abs(g.log_evidence - truth) + 1e-12 for g in rounds]
        ax.loglog([g.n_evaluations for g in rounds], errs, "s-", color="#1F77B4", lw=2, label="adaptive, by round")
        ax.axhline(1e-3, color="0.6", lw=1)
        ax.set(xlabel="likelihood evaluations", ylabel=r"$|\Delta\log Z|$ [nat]")
        ax.legend(frameon=False)
        ax.set_title("cost against error")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
    return final, truth, uni


def fig_cells_2d(path):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle

    from gaia_asteroseismology.star_inference import adaptive_grid as ag
    X, U = (-2.0, 0.0), (np.log10(1.2), np.log10(20.0))

    def f(x, u):                                           # a narrow peak and a broader, weaker one
        return np.logaddexp(-0.5 * ((x + 0.70) / 0.004) ** 2 - 0.5 * ((u - 0.61) / 0.04) ** 2,
                            -2.0 - 0.5 * ((x + 0.55) / 0.01) ** 2 - 0.5 * ((u - 0.40) / 0.08) ** 2)

    g = ag.refine(f, X, U)
    with plt.rc_context(BIG):
        fig, ax = plt.subplots(figsize=(9, 6.5))
        sel = (g.x_hi > -0.85) & (g.x_lo < -0.45)
        rel = g.log_mass[sel] - g.log_mass.max()
        patches = [Rectangle((a, b), c - a, d - b) for a, b, c, d in
                   zip(g.x_lo[sel], g.u_lo[sel], g.x_hi[sel], g.u_hi[sel], strict=True)]
        pc = PatchCollection(patches, cmap="viridis", edgecolor="w", linewidth=0.3)
        pc.set_array(np.maximum(rel, -25))
        ax.add_collection(pc)
        fig.colorbar(pc, ax=ax, label="log mass, relative to the largest [nat]")
        ax.set(xlim=(-0.85, -0.45), ylim=U, xlabel=r"$x=\log_{10}\nu_c$", ylabel=r"$u=\log_{10}n$, $n=\nu_c/\Delta\nu$")
        ax.set_title(f"a 2-D star: {g.n_cells} cells, {g.n_rounds} rounds")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
    return g


# ------------------------------------------------------------------ quadrature
def gauss_lobatto3():
    return np.array([0.0, 0.5, 1.0]), np.log(np.array([1, 4, 1]) / 6.0)


def fig_quadrature(stars, path):
    """s: Gauss–Legendre against Lobatto nodes on a bright star's L(s); log Q: weak and bright stars' L(log Q)."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.star_inference.grid_evaluator import gauss_legendre
    weak, bright = stars[2], stars[7]
    s = np.linspace(0, 1, 401)
    out = {}
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 3, figsize=(19, 5.2))
        ax = axes[0]
        for (snr, th, star), col, lab in ((weak, "#1F77B4", "weak"), (bright, "#D62728", "bright")):
            ls = exact_at(star, th, shape=s)
            dense = np.log(np.trapezoid(np.exp(ls - ls.max()), s)) + ls.max()
            ax.plot(s, ls - ls.max(), color=col, lw=2, label=f"{lab} (S/N {snr:.0f})")
            for name, (nodes, lw) in (("legendre", gauss_legendre(3, 0, 1)), ("lobatto", gauss_lobatto3())):
                v = exact_at(star, th, shape=nodes)
                out[f"{lab}_s_{name}"] = float(np.logaddexp.reduce(v + lw) - dense)
        nl, _ = gauss_legendre(3, 0, 1)
        nb, _ = gauss_lobatto3()
        for x in nl:
            ax.axvline(x, color="#FF7F0E", lw=2, ls="--")
        for x in nb:
            ax.axvline(x, color="#2CA02C", lw=2, ls=":")
        ax.plot([], [], color="#FF7F0E", ls="--", label="Gauss–Legendre nodes")
        ax.plot([], [], color="#2CA02C", ls=":", label="Gauss–Lobatto nodes")
        ax.set(xlabel=r"shape $s$", ylabel=r"$\log L$ (0 at the max) [nat]", ylim=(-30, 2))
        ax.legend(frameon=False, loc="lower left", fontsize=12)
        ax.set_title(r"in $s$ (the other parameters true)")
        lq = np.linspace(np.log10(0.5), 4.0, 801)
        for ax, (snr, th, star), lab in ((axes[1], weak, "weak"), (axes[2], bright, "bright")):
            v = exact_at(star, th, linewidth=th[1] / 10 ** lq)
            dense = np.log(np.trapezoid(np.exp(v - v.max()), lq) / np.ptp(lq)) + v.max()
            ax.plot(lq, v - v.max(), color="k", lw=2)
            ax.axvline(np.log10(th[1] / th[2]), color="#D62728", lw=1.5, ls="-", alpha=0.6)
            for n, col, y0 in ((3, "#FF7F0E", -2), (9, "#9467BD", -5), (17, "#2CA02C", -8)):
                nodes, lw = gauss_legendre(n, lq[0], lq[-1])
                vals = exact_at(star, th, linewidth=th[1] / 10 ** nodes)
                out[f"{lab}_q{n}"] = float(np.logaddexp.reduce(vals + lw) - dense)
                ax.plot(nodes, np.full(n, y0), "|", color=col, ms=14, mew=2.5, label=f"{n} nodes")
            ax.set(xlabel=r"$\log_{10}Q$", ylabel=r"$\log L$ (0 at the max) [nat]", ylim=(-40, 2))
            ax.set_title(f"in $\\log Q$: {lab} star (S/N {snr:.0f}); red: true $Q$")
            ax.legend(frameon=False, loc="lower left")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
    return out


def fig_laplace_and_outliers(stars, path):
    """The bright star: L(ln A) exact against Laplace's Gaussian; and along log Q near the first run's best cell, the
    evaluator (outlier EM at the prior's amplitude) against the exact likelihood maximised over A."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.star_inference.grid_evaluator import CellEvaluator, GridPriors
    from gaia_asteroseismology.stars.solar_like import large_separation
    snr, th, star = stars[7]
    lnA = np.linspace(np.log(th[0]) - 1.5, np.log(th[0]) + 1.5, 601)
    v = exact_at(star, th, amplitude=np.exp(lnA))
    i = np.argmax(v)
    curv = -(v[i + 1] - 2 * v[i] + v[i - 1]) / (lnA[1] - lnA[0]) ** 2
    gauss = v[i] - 0.5 * curv * (lnA - lnA[i]) ** 2
    dense = np.log(np.trapezoid(np.exp(v - v.max()), lnA)) + v.max()
    laplace = v[i] + 0.5 * np.log(2 * np.pi / curv)
    n = true_orders(th)
    x = -1.177
    nc = 10 ** x
    cc = (nc / n) / large_separation(nc)
    lq = np.linspace(1.2, 1.6, 81)
    ev = CellEvaluator(star, GridPriors(n_q=3, n_s=3))
    th4 = np.stack([np.full(lq.size, nc), nc / 10 ** lq, np.full(lq.size, 0.89), np.full(lq.size, cc)], 1)
    ll_ev, _, _ = ev.likelihoods(th4)
    lnA2 = np.linspace(np.log(0.003), np.log(0.5), 120)
    from gaia_asteroseismology.amortized.exact import log_likelihood
    T = np.zeros((lq.size * lnA2.size, 7))
    T[:, 5:] = 1.0
    T[:, 0] = np.tile(np.exp(lnA2), lq.size)
    T[:, 1] = nc
    T[:, 2] = np.repeat(nc / 10 ** lq, lnA2.size)
    T[:, 3] = 0.89
    T[:, 4] = cc
    exact_prof = log_likelihood([star], T[None])[0].reshape(lq.size, lnA2.size).max(1)
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
        ax = axes[0]
        ax.plot(lnA / np.log(10), v - v[i], color="k", lw=2, label="exact")
        ax.plot(lnA / np.log(10), gauss - v[i], color="#FF7F0E", lw=2, ls="--", label="Laplace's Gaussian")
        ax.set(xlabel=r"$\log_{10}A$", ylabel=r"$\log L$ (0 at the max) [nat]", ylim=(-15, 1))
        ax.legend(frameon=False)
        ax.set_title(f"in the amplitude: bright star (S/N {snr:.0f})")
        ax = axes[1]
        ax.plot(lq, ll_ev, "o-", color="#D62728", lw=1.5, ms=4, label="evaluator: outlier EM at the prior's $A$")
        ax.plot(lq, exact_prof, color="k", lw=2, label="exact: EM at each point, best $A$")
        ax.set(xlabel=r"$\log_{10}Q$", ylabel=r"$\log L$ [nat]")
        ax.legend(frameon=False, loc="center right", fontsize=12)
        ax.set_title(r"near the first run's best cell ($\log_{10}\nu_c=-1.18$)")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
    return {"laplace_error": float(laplace - dense), "spread_evaluator": float(np.ptp(ll_ev)),
            "spread_exact": float(np.ptp(exact_prof)), "exact_at_best": float(exact_prof.max()),
            "exact_at_truth": float(v.max())}


# ------------------------------------------------------------------ real maps
def fig_real(stars, first, path):
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.stars.solar_like import large_separation
    out = {}
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(2, 2, figsize=(17, 11), gridspec_kw={"height_ratios": [1.3, 1]})
        for col, idx, lab in ((0, 2, "weak"), (1, 7, "bright")):
            snr, th, star = stars[idx]
            n = true_orders(th)
            xs = np.linspace(-2.6, -0.4, 221)
            us = np.linspace(np.log10(1.2), np.log10(15), 60)
            XX, UU = np.meshgrid(xs, us, indexing="ij")
            from gaia_asteroseismology.amortized.exact import log_likelihood
            T = np.tile(th, (XX.size, 1))
            nu = 10 ** XX.ravel()
            T[:, 1] = nu
            T[:, 2] = nu / (th[1] / th[2])
            T[:, 4] = (nu / 10 ** UU.ravel()) / large_separation(nu)
            ll = log_likelihood([star], T[None])[0].reshape(XX.shape)
            ax = axes[0, col]
            im = ax.pcolormesh(xs, us, (ll - ll.max()).T, vmin=-30, vmax=0, cmap="magma", shading="auto")
            ax.plot(np.log10(th[1]), np.log10(n), "c*", ms=20, mec="k", label="truth")
            fb = first[idx]["log10_nu_best"]
            ax.axvline(fb, color="w", ls="--", lw=1.5, label="first run's best cell")
            fig.colorbar(im, ax=ax, label="nats below the maximum")
            ax.set(xlabel=r"$\log_{10}\nu_c$", ylabel=r"$\log_{10}n$")
            ax.set_title(f"{lab} star (S/N {snr:.1f}): $\\log L$ at the true $A$, $Q$, $s$")
            ax.legend(loc="lower left", frameon=True, fontsize=12)
            ax = axes[1, col]
            xl = np.linspace(-2.6, -0.4, 6001)
            line = exact_at(star, th, frequency=10 ** xl)
            ax.plot(xl, line - line.max(), color="k", lw=1.2)
            nodes = np.arange(-3.0, np.log10(0.5), 0.02) + 0.01
            nodes = nodes[(nodes > -2.6) & (nodes < -0.4)]
            nv = exact_at(star, th, frequency=10 ** nodes)
            ax.plot(nodes, nv - line.max(), "o", color="#FF7F0E", ms=4, label="coarse nodes (0.02 dex)")
            ax.axvline(np.log10(th[1]), color="c", lw=1.5)
            ax.set(xlabel=r"$\log_{10}\nu_c$", ylabel="nats below the maximum", ylim=(-40, 2))
            ax.legend(frameon=False, loc="lower left")
            ax.set_title("along $\\nu_c$ at the true orders")
            out[f"{lab}_peak_gap"] = float(line.max() - nv.max())
            peaks = [i for i in range(1, xl.size - 1) if line[i] > line[i - 1] and line[i] >= line[i + 1]]
            out[f"{lab}_within_five"] = int(np.sum(line[peaks] > line.max() - 5))
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
    return out


# ------------------------------------------------------------------ the first run
def first_run():
    import time

    from gaia_asteroseismology.star_inference import adaptive_grid as ag
    from gaia_asteroseismology.star_inference.grid_evaluator import CellEvaluator, GridPriors
    X, U = (-3.0, np.log10(0.5)), (np.log10(1.2), np.log10(15.0))
    rows = []
    for snr, th, star in stars8():
        ev = CellEvaluator(star, GridPriors(n_q=3, n_s=3))
        t0 = time.time()
        g = ag.refine(ev, X, U, seeds=ag.periodogram_seeds(star.t, star.y, X, n_seeds=5))
        i = np.argmax(g.log_mass)
        rows.append({"snr": snr, "rows": int(len(star.y)), "repr": g.representation, "cells": g.n_cells,
                     "evals": g.n_evaluations, "rounds": g.n_rounds, "cap": g.hit_cap, "floor": g.hit_floor,
                     "seconds": round(time.time() - t0, 1), "log10_nu_true": float(np.log10(th[1])),
                     "shape_true": float(th[3]), "log10_nu_best": float((g.x_lo[i] + g.x_hi[i]) / 2),
                     "log_z": g.log_evidence})
        print(json.dumps(rows[-1]), flush=True)
        json.dump(rows, open(OUT / "first_run.json", "w"), indent=1)


# ------------------------------------------------------------------ main
def main():
    support.apply_style()
    first = json.loads((OUT / "first_run.json").read_text())
    err, steps = fig_toy(support.FIGURES / "al01_toy_integral.pdf")
    final, truth, uni = fig_adaptive(support.FIGURES / "al02_adaptive_rounds.pdf")
    g2 = fig_cells_2d(support.FIGURES / "al03_cells_2d.pdf")
    stars = stars8()
    quad = fig_quadrature(stars, support.FIGURES / "al04_quadrature.pdf")
    lap = fig_laplace_and_outliers(stars, support.FIGURES / "al05_laplace_outliers.pdf")
    real = fig_real(stars, first, support.FIGURES / "al06_real_likelihoods.pdf")
    h_a13 = W_POP / 14
    i13 = np.argmin(np.abs(steps - h_a13))
    uni_match = min((u for u in uni if u[1] < abs(final.log_evidence - truth) * 1.5), key=lambda u: u[0])
    f = lambda v, d=2: f"{v:.{d}f}"                                       # noqa: E731
    numbers = {
        "gxStepAthirteen": f(h_a13, 4), "gxErrMidAtAthirteen": support.sci(abs(err[i13, 0]), 1),
        "gxErrMassAtAthirteen": support.sci(abs(err[i13, 1]), 1),
        "gxErrMidCoarse": f(abs(err[np.argmin(np.abs(steps - 0.02)), 0]), 1),
        "gxAdaptiveEvals": str(final.n_evaluations), "gxAdaptiveCells": str(final.n_cells),
        "gxAdaptiveErr": support.sci(abs(final.log_evidence - truth), 1),
        "gxUniformEvals": f"{int(uni_match[0]):,}".replace(",", "\\,"),
        "gxTwoDCells": str(g2.n_cells), "gxTwoDRounds": str(g2.n_rounds),
        "gxWeakSnr": f(stars[2][0], 1), "gxBrightSnr": f(stars[7][0], 0),
        "gxBrightQ": f"{stars[7][1][1] / stars[7][1][2]:.0f}", "gxWeakQ": f"{stars[2][1][1] / stars[2][1][2]:.0f}",
        "gxSLegendreBright": f(quad["bright_s_legendre"]), "gxSLobattoBright": f(quad["bright_s_lobatto"]),
        "gxSLegendreWeak": f(quad["weak_s_legendre"]), "gxSLobattoWeak": f(quad["weak_s_lobatto"]),
        "gxQThreeBright": f(quad["bright_q3"], 1), "gxQNineBright": f(quad["bright_q9"], 1),
        "gxQSeventeenBright": f(quad["bright_q17"], 1), "gxQThreeWeak": f(quad["weak_q3"]),
        "gxQNineWeak": f(quad["weak_q9"]), "gxQSeventeenWeak": f(quad["weak_q17"]),
        "gxLaplaceErr": f(lap["laplace_error"], 3), "gxSpreadEvaluator": f(lap["spread_evaluator"], 1),
        "gxSpreadExact": f(lap["spread_exact"], 1),
        "gxAliasGap": f(lap["exact_at_truth"] - lap["exact_at_best"], 1),
        "gxWeakPeakGap": f(real["weak_peak_gap"], 1), "gxBrightPeakGap": f(real["bright_peak_gap"], 1),
        "gxWeakWithinFive": str(real["weak_within_five"]), "gxBrightWithinFive": str(real["bright_within_five"]),
        "gxFirstTwoD": str(sum(r["repr"] == "2d" for r in first)), "gxFirstCap": str(sum(r["cap"] for r in first)),
        "gxFirstStars": str(len(first)),
        "gxFirstHoursMax": f(max(r["seconds"] for r in first) / 3600, 1),
        "gxFirstCellsMax": f"{max(r['cells'] for r in first):,}".replace(",", "\\,"),
    }
    support.replace_numbers("gx", numbers)
    print("\n".join(f"{k} = {v}" for k, v in numbers.items()))


if __name__ == "__main__":
    if "--first-run" in sys.argv[1:]:
        first_run()
    else:
        main()
