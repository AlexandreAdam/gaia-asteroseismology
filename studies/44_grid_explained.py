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
  fixes      ``--fixes``, after option 1 was chosen (2026-11-22): Gauss–Lobatto nodes in s on the eight stars; the
             evaluator's outlier EM re-run at the amplitude's estimate against the exact likelihood marginalised over
             ln A; the cost of a cell; the outlier EM's two-state cycle (the exact likelihood's spikes), the iteration
             before and after damping, and how often the iteration cap is still reached, and with what error.

  em cycle   ``--em-cycle``: the outlier EM's cycle in detail, at one point of the bright star: the Gaussian term and the
             swap's correction after each iteration, the rows flagged, the change the stopping rule reads; the exact
             likelihood along ln A before and after the fix; and the iterations to convergence on the eight stars with
             damping never, always, or once the change shrinks by less than a half or a tenth (the fix).

Figures al01–al08, numbers ``gx``, ``gf`` (the fixes) and ``gc`` (the EM's cycle). Usage:

    python studies/44_grid_explained.py              # figures and numbers (minutes)
    python studies/44_grid_explained.py --first-run  # the first run itself (hours)
    python studies/44_grid_explained.py --fixes      # option 1's checks (tens of minutes)
    python studies/44_grid_explained.py --em-cycle   # the EM's cycle and the damping rule (tens of minutes)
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
    from gaia_asteroseismology.amortized.domain import in_domain, observables
    from gaia_asteroseismology.amortized.stream import challenge_config, draw_stars, stream_rng
    from gaia_asteroseismology.simulation.epoch_library import build_epoch_library
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    from gaia_asteroseismology.star_inference.evidence_pipeline import star_data
    from gaia_asteroseismology.star_inference.instrument_model import likelihood_instrument
    from gaia_asteroseismology.stars.selection import T1
    lib = build_epoch_library(300, np.random.default_rng(5), split_seed=2026)
    tokens, lcf, _ = draw_stars(400, stream_rng(5, "validation", 0), library=lib, split="validation",
                                prior=TemplatePrior())
    snr = np.array([t.theta[0] / np.median(t.values[:, 1]) for t in tokens])
    ok = np.flatnonzero(in_domain(observables(tokens), T1))
    pick = [ok[np.argmin(np.abs(np.log(snr[ok]) - np.log(t)))] for t in np.geomspace(0.3, 30, 8)]
    inst = likelihood_instrument(challenge_config(1).outlier_rate)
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
    from gaia_asteroseismology.stars.seismic_prior import T1_V1
    X, U = T1_V1.core_x, T1_V1.stage_u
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


# ------------------------------------------------------------------ option 1: the fixes
def gauss_lobatto(n):
    from gaia_asteroseismology.star_inference.grid_evaluator import gauss_lobatto as gl
    return gl(n, 0.0, 1.0)


def lobatto_errors(stars, ns=(3, 5, 7, 9)):
    """Error of n-point Lobatto in s (the other parameters true) against dense quadrature, star by star."""
    s = np.linspace(0, 1, 801)
    out = np.zeros((len(stars), len(ns)))
    for i, (_, th, star) in enumerate(stars):
        ls = exact_at(star, th, shape=s)
        dense = np.log(np.trapezoid(np.exp(ls - ls.max()), s)) + ls.max()
        for j, n in enumerate(ns):
            x, lw = gauss_lobatto(n)
            out[i, j] = np.logaddexp.reduce(exact_at(star, th, shape=x) + lw) - dense
    return out


def exact_marginal(star, th, nc, cc, lqs, shape):
    """The exact likelihood (EM at each point) marginalised over ln A under the evaluator's interim prior, at
    (ν_c, Γ = ν_c/Q, s, c) for each log Q."""
    from gaia_asteroseismology.amortized.exact import log_likelihood
    from gaia_asteroseismology.star_inference.grid_evaluator import GridPriors
    pri = GridPriors()
    lnA = np.linspace(*pri.u_range, 4000)                      # flat in ln A over the prior's core (before 2026-12-05:
                                                               # a log-normal about 1 %, a decade either way)
    out = []
    for lq in lqs:
        T = np.zeros((lnA.size, 7))
        T[:, 5:] = th[5:]
        T[:, 0], T[:, 1], T[:, 2], T[:, 3], T[:, 4] = np.exp(lnA), nc, nc / 10 ** lq, shape, cc
        g = log_likelihood([star], T[None])[0] - np.log(pri.u_range[1] - pri.u_range[0])
        out.append(np.log(np.trapezoid(np.exp(g - g.max()), lnA)) + g.max())
    return np.array(out)


def refit_check(stars):
    """Along log Q at the truth (S/N 8 and 32) and at the first run's best cell (S/N 32): the evaluator without and
    with the EM re-run at Â, against the exact marginal."""
    from gaia_asteroseismology.star_inference.grid_evaluator import CellEvaluator, GridPriors
    from gaia_asteroseismology.stars.solar_like import large_separation
    rows = {}
    for name, idx, x in (("mid", 5, None), ("bright", 7, None), ("bright_cell", 7, -1.177)):
        snr, th, star = stars[idx]
        nc = th[1] if x is None else 10 ** x
        cc = (nc / true_orders(th)) / large_separation(nc)
        q0 = np.log10(th[1] / th[2])
        lqs = q0 + np.linspace(-0.3, 0.3, 13) if x is None else np.linspace(1.2, 1.6, 13)
        th4 = np.stack([np.full(lqs.size, nc), nc / 10 ** lqs, np.full(lqs.size, th[3]), np.full(lqs.size, cc)], 1)
        ex = exact_marginal(star, th, nc, cc, lqs, th[3])
        ev = {r: CellEvaluator(star, GridPriors(refits=r)).likelihoods(th4)[0] for r in (0, 1)}
        rows[name] = {"snr": snr, "lq": lqs, "exact": ex, "before": ev[0], "after": ev[1]}
    return rows


def cell_cost(star, th):
    import time

    from gaia_asteroseismology.star_inference.grid_evaluator import CellEvaluator, GridPriors
    x = np.log10(th[1]) + np.linspace(-0.05, 0.05, 64)
    u = np.full(64, np.log10(true_orders(th)))
    out = {}
    for name, pr in (("first", GridPriors(n_s=3, n_q=5, refits=0)), ("now", GridPriors())):
        ev = CellEvaluator(star, pr)
        ev(x, u)
        t0 = time.time()
        ev(x + 1e-4, u)
        out[name] = (time.time() - t0) / 64
    return out


def em_step(star, th, lq):
    """One undamped EM iteration at (ln A, γ, κ), the other parameters at the truth but log Q: the Gaussian step's log
    likelihood, the swap's correction (Eq. a37_emll's sum), the next (γ, κ); and the rows' variances and mask."""
    import jax
    import jax.numpy as jnp

    from gaia_asteroseismology.amortized.exact import MODEL
    from gaia_asteroseismology.star_inference import star_likelihood as SL
    from gaia_asteroseismology.star_inference.batched_evidence import pack, round_up, shape_of
    from gaia_asteroseismology.star_inference.marginal_likelihood import marginal_loglike
    from gaia_asteroseismology.star_inference.multiband import MultibandSolver
    from gaia_asteroseismology.stars.solar_like import large_separation
    n_, m_, p_ = shape_of(star)
    a = pack(star, round_up(n_, 16), round_up(m_, 16), max(p_, 1))
    nc = th[1]
    v = star.noise.variance(a.base, a.sigma, star.noise.jitter.values[0])
    dof = jnp.asarray(a.out_dof, float)
    c = (nc / true_orders(th)) / large_separation(nc)

    @jax.jit
    def step(ln_amplitude, g, k):
        kernel = MODEL.kernel((nc, nc / 10 ** lq, th[3], c), jnp.exp(ln_amplitude))
        u = 1.0 / ((1 - g) / v + g * k / (v + a.out_var))
        solver = MultibandSolver(kernel, None, a.band, jnp.sqrt(u), jnp.stack([1.0, th[5], th[6]]), transit=a.transit,
                                 times=a.times, row_mask=a.row_mask, transit_mask=a.transit_mask)
        res = marginal_loglike(solver, a.y, a.X, a.prior_var, diagonal=True)
        r, w = SL._loo(res, u, a.row_mask)
        lm, gn, kn = SL._mixture_terms(r, w, v, a.out_var, a.rate, dof, a.row_mask)
        corr = SL._msum(lm - SL._log_normal(r, w + jnp.where(a.row_mask, u, 1.0)), a.row_mask)
        return res.log_likelihood, corr, jnp.where(a.row_mask, gn, 0.0), jnp.where(a.row_mask, kn, 1.0)

    return step, v, np.asarray(a.row_mask)


def em_paths(star, th, ln_amplitude, lq, n_iter=40, step=None):
    """At one point, after each EM iteration, undamped (as before the fix) and with the fix's damping: the log
    likelihood returned (the Gaussian term plus the swap's correction), the two terms, the rows flagged (γ > ½), each
    row's γ, and the change max |Δγ|, |Δ(γκ)| that the stopping rule reads."""
    import jax.numpy as jnp

    from gaia_asteroseismology.star_inference import star_likelihood as SL
    step, v, mask = em_step(star, th, lq) if step is None else step

    def change(g0, k0, g1, k1):
        return float(jnp.maximum(jnp.max(jnp.abs(g1 - g0)), jnp.max(jnp.abs(g1 * k1 - g0 * k0))))

    paths = {}
    for damp in (False, True):
        g, k = jnp.zeros_like(v), jnp.ones_like(v)
        gp, corr, gn, kn = step(ln_amplitude, g, k)
        rec = {key: [] for key in ("ll", "gp", "corr", "flagged", "gamma", "change", "damped")}
        for it in range(1, n_iter + 1):
            now = change(g, k, gn, kn)
            rec["ll"].append(float(gp + corr))
            rec["gp"].append(float(gp))
            rec["corr"].append(float(corr))
            rec["gamma"].append(np.asarray(g)[mask])
            rec["flagged"].append(int((np.asarray(g)[mask] > 0.5).sum()))
            rec["change"].append(now)
            gp_next, corr_next, g2, k2 = step(ln_amplitude, gn, kn)
            half = damp and it >= SL.DAMP_AFTER and change(gn, kn, g2, k2) >= SL.STALL_RATIO * now
            rec["damped"].append(half)
            if half:
                gm = 0.5 * (gn + g2)
                gk = 0.5 * (gn * kn + g2 * k2)
                k2 = jnp.where(gm > 0, gk / jnp.where(gm > 0, gm, 1.0), k2)
                g2 = gm
            g, k, gn, kn, gp, corr = gn, kn, g2, k2, gp_next, corr_next
        paths["damped" if damp else "undamped"] = {key: np.array(val) for key, val in rec.items()}
    return paths


def em_scan(star, th, lq, lnas, step):
    """The exact likelihood along ln A, as before the fix (undamped, stopped at the cap of twenty: the value of the
    twentieth iteration) and now (``fit_arrays``)."""
    import jax
    import jax.numpy as jnp

    from gaia_asteroseismology.amortized import exact as E
    from gaia_asteroseismology.star_inference.batched_evidence import pack, round_up, shape_of
    from gaia_asteroseismology.star_inference.multiband import MultibandSolver
    from gaia_asteroseismology.star_inference.star_likelihood import fit_arrays
    from gaia_asteroseismology.stars.solar_like import large_separation
    step, v, _ = step
    before = []
    for lna in lnas:
        g, k = jnp.zeros_like(v), jnp.ones_like(v)
        for _ in range(20):
            gp, corr, g2, k2 = step(lna, g, k)
            if float(jnp.maximum(jnp.max(jnp.abs(g2 - g)), jnp.max(jnp.abs(g2 * k2 - g * k)))) < 1e-3:
                break
            g, k = g2, k2
        before.append(float(gp + corr))
    n_, m_, p_ = shape_of(star)
    a = pack(star, round_up(n_, 16), round_up(m_, 16), max(p_, 1))
    nc = th[1]
    c = (nc / true_orders(th)) / large_separation(nc)

    @jax.jit
    @jax.vmap
    def now(lna):
        kernel = E.MODEL.kernel((nc, nc / 10 ** lq, th[3], c), jnp.exp(lna))

        def make(var):
            return MultibandSolver(kernel, None, a.band, jnp.sqrt(var), jnp.stack([1.0, th[5], th[6]]),
                                   transit=a.transit, times=a.times, row_mask=a.row_mask, transit_mask=a.transit_mask)
        return fit_arrays(make, a.y, a.base, a.sigma, a.out_var, a.rate, a.X, a.prior_var, None, star.noise,
                          outliers=True, mask=a.row_mask, out_dof=a.out_dof).log_likelihood
    return np.array(before), np.asarray(now(jnp.asarray(lnas)))


def cap_rate(stars, n=400, seed=1):
    """Draws near each star's truth and over a broad box: how often the EM still reaches its cap (20), and the
    capped values' error against 300 iterations."""
    import jax
    import jax.numpy as jnp

    from gaia_asteroseismology.amortized import exact as E
    from gaia_asteroseismology.star_inference.batched_evidence import pack, round_up, shape_of
    from gaia_asteroseismology.star_inference.multiband import MultibandSolver
    from gaia_asteroseismology.star_inference.star_likelihood import fit_arrays
    rng = np.random.default_rng(seed)
    out = {k: {"capped": 0, "n": 0, "err": [], "below": []} for k in ("near", "broad")}
    for _, th, star in stars:
        n_, m_, p_ = shape_of(star)
        a = pack(star, round_up(n_, 16), round_up(m_, 16), max(p_, 1))

        def one(t, cap, a=a, star=star):
            kernel = E.MODEL.kernel((t[1], t[2], t[3], t[4]), t[0])
            ratio = jnp.stack([jnp.ones_like(t[0]), t[5], t[6]])

            def make(var):
                return MultibandSolver(kernel, None, a.band, jnp.sqrt(var), ratio, transit=a.transit, times=a.times,
                                       row_mask=a.row_mask, transit_mask=a.transit_mask)
            f = fit_arrays(make, a.y, a.base, a.sigma, a.out_var, a.rate, a.X, a.prior_var, None, star.noise,
                           outliers=True, mask=a.row_mask, out_dof=a.out_dof, max_iter=cap)
            return f.log_likelihood, f.iterations

        short, long = (jax.jit(jax.vmap(lambda t, c=c: one(t, c))) for c in (20, 300))
        for kind, o in out.items():
            T = np.tile(th, (n, 1))
            if kind == "near":
                T[:, 0] *= np.exp(rng.normal(0, 1, n))
                T[:, 1] *= np.exp(rng.normal(0, 0.02, n))
            else:
                T[:, 0] = np.exp(rng.uniform(np.log(1e-4), np.log(0.3), n))
                T[:, 1] = np.exp(rng.uniform(np.log(0.005), np.log(0.3), n))
            T[:, 2] = T[:, 1] / 10 ** rng.uniform(np.log10(0.5), 4, n)
            T[:, 3] = rng.uniform(0, 1, n)
            ll, it = (np.asarray(v) for v in short(jnp.asarray(T)))
            ll2, _ = (np.asarray(v) for v in long(jnp.asarray(T)))
            c = it >= 20
            o["capped"] += int(c.sum())
            o["n"] += n
            o["err"].extend(ll[c] - ll2[c])
            o["below"].extend(ll2[c] - ll2.max())
    return out


VARIANTS = {"never": np.inf, "always": 0.0, "half": 0.5, "fix": 0.9}     # STALL_RATIO: damp once the change shrinks less


def em_variants(stars, n=200, seed=1):
    """Iterations to convergence (cap 300) of the exact likelihood's EM at draws near each star's truth and over a broad
    box (as ``cap_rate``), for damping never (before the fix), always after eight iterations, once the change shrinks by
    less than half, and by less than a tenth (the fix)."""
    import jax
    import jax.numpy as jnp

    from gaia_asteroseismology.amortized import exact as E
    from gaia_asteroseismology.star_inference import star_likelihood as SL
    from gaia_asteroseismology.star_inference.batched_evidence import pack, round_up, shape_of
    from gaia_asteroseismology.star_inference.multiband import MultibandSolver
    from gaia_asteroseismology.star_inference.star_likelihood import fit_arrays
    rng = np.random.default_rng(seed)
    draws = []
    for _, th, _ in stars:
        both = {}
        for kind in ("near", "broad"):
            T = np.tile(th, (n, 1))
            if kind == "near":
                T[:, 0] *= np.exp(rng.normal(0, 1, n))
                T[:, 1] *= np.exp(rng.normal(0, 0.02, n))
            else:
                T[:, 0] = np.exp(rng.uniform(np.log(1e-4), np.log(0.3), n))
                T[:, 1] = np.exp(rng.uniform(np.log(0.005), np.log(0.3), n))
            T[:, 2] = T[:, 1] / 10 ** rng.uniform(np.log10(0.5), 4, n)
            T[:, 3] = rng.uniform(0, 1, n)
            both[kind] = T
        draws.append(both)
    out, saved = {}, SL.STALL_RATIO
    try:
        for name, ratio in VARIANTS.items():
            SL.STALL_RATIO = ratio                               # read when the EM is traced
            res = {"near": [], "broad": []}
            for (_, _, star), both in zip(stars, draws, strict=True):
                n_, m_, p_ = shape_of(star)
                a = pack(star, round_up(n_, 16), round_up(m_, 16), max(p_, 1))

                def one(t, a=a, star=star):
                    kernel = E.MODEL.kernel((t[1], t[2], t[3], t[4]), t[0])
                    ratio_b = jnp.stack([jnp.ones_like(t[0]), t[5], t[6]])

                    def make(var):
                        return MultibandSolver(kernel, None, a.band, jnp.sqrt(var), ratio_b, transit=a.transit,
                                               times=a.times, row_mask=a.row_mask, transit_mask=a.transit_mask)
                    return fit_arrays(make, a.y, a.base, a.sigma, a.out_var, a.rate, a.X, a.prior_var, None,
                                      star.noise, outliers=True, mask=a.row_mask, out_dof=a.out_dof,
                                      max_iter=300).iterations
                run = jax.jit(jax.vmap(one))
                for kind, T in both.items():
                    res[kind].extend(np.asarray(run(jnp.asarray(T))).tolist())
            out[name] = {k: np.array(v) for k, v in res.items()}
            print(name, {k: (np.median(v), np.mean(v > 20), np.mean(v >= 300)) for k, v in out[name].items()})
    finally:
        SL.STALL_RATIO = saved
    return out


def fig_em_cycle(paths, scan, path):
    import matplotlib.pyplot as plt
    und, dmp = paths["undamped"], paths["damped"]
    it = np.arange(1, und["ll"].size + 1)
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        ax = axes[0, 0]
        x = scan["lna"] / np.log(10)
        ax.plot(x, scan["before"], color="#D62728", lw=1.5, label="before")
        ax.plot(x, scan["now"], color="k", lw=2.5, label="after")
        ax.axvline(scan["true"] / np.log(10), color="0.5", ls="--", lw=2)
        ax.axvline(scan["at"] / np.log(10), color="#1F77B4", ls=":", lw=2)
        ax.set(xlabel=r"$\log_{10}A$", ylabel=r"$\log L$ [nat]", ylim=(-300, 550))
        ax.set_title("the exact likelihood along the amplitude")
        ax.legend(frameon=False, loc="upper left")
        ax = axes[0, 1]
        ax.plot(it, und["gp"], "o-", color="#1F77B4", lw=1.5, ms=4, label="Gaussian term")
        ax.plot(it, und["corr"], "s-", color="#FF7F0E", lw=1.5, ms=4, label="swap's correction")
        ax.plot(it, und["ll"], "-", color="#D62728", lw=2.5, label="sum (returned)")
        ax.axvline(20, color="0.5", ls=":", lw=2)
        ax.set(xlabel="EM iteration", ylabel="[nat]", ylim=(-1500, 2000))
        ax.set_title(r"undamped, at the dotted $A$: the two terms")
        ax.legend(frameon=False, loc="upper left", fontsize=12)
        ax = axes[1, 0]
        ax.plot(it, und["flagged"], "o-", color="#D62728", lw=1.5, ms=4, label="undamped")
        ax.plot(it, dmp["flagged"], "s-", color="k", lw=2, ms=4, label="damped when stalled")
        ax.set(xlabel="EM iteration", ylabel=r"rows with $\gamma_j>\frac12$")
        ax.set_title(f"of {und['gamma'].shape[1]} rows")
        ax.legend(frameon=False, loc="lower right")
        ax = axes[1, 1]
        ax.semilogy(it, und["change"], "o-", color="#D62728", lw=1.5, ms=4, label="undamped")
        ax.semilogy(it, np.maximum(dmp["change"], 1e-12), "s-", color="k", lw=2, ms=4, label="damped when stalled")
        ax.axhline(1e-3, color="0.5", ls=":", lw=2)
        ax.text(1, 1.4e-3, "tolerance", color="0.4")
        ax.set(xlabel="EM iteration", ylabel="change per iteration", ylim=(1e-6, 3))
        ax.set_title(r"max $|\Delta\gamma|$, $|\Delta(\gamma\kappa)|$")
        ax.legend(frameon=False, loc="lower left")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def em_cycle():
    """The cycle at one point of the bright star (its anatomy), the likelihood along ln A before and after, and the
    damping rule's variants on the eight stars."""
    support.apply_style()
    stars = stars8()
    snr, th, star = stars[7]
    lq = np.log10(th[1] / th[2]) + 0.3
    at = -5.75723077
    step = em_step(star, th, lq)
    paths = em_paths(star, th, at, lq, n_iter=40, step=step)
    lnas = np.sort(np.append(np.linspace(np.log(th[0]) - 6.0, np.log(th[0]) + 1.0, 350), at))
    before, now = em_scan(star, th, lq, lnas, step)
    scan = {"lna": lnas, "before": before, "now": now, "true": np.log(th[0]), "at": at}
    fig_em_cycle(paths, scan, support.FIGURES / "al08_em_cycle.pdf")
    cache = OUT / "em_variants.json"                                        # minutes: kept between runs
    if cache.exists():
        var = {k: {kk: np.array(vv) for kk, vv in d.items()} for k, d in json.loads(cache.read_text()).items()}
    else:
        var = em_variants(stars)
        cache.write_text(json.dumps({k: {kk: vv.tolist() for kk, vv in d.items()} for k, d in var.items()}))
    und, dmp = paths["undamped"], paths["damped"]
    g = und["gamma"]
    flips = np.abs(np.diff(g[19:22], axis=0)).min(axis=0) > 0.5            # rows that flip at both steps 20→21→22
    hi, lo = (19, 20) if und["ll"][19] > und["ll"][20] else (20, 19)
    conv = int(np.argmax(dmp["change"] < 1e-3)) + 1
    f = lambda v, d=0: f"{v:.{d}f}"                                       # noqa: E731
    spikes = before - now
    numbers = {
        "gcAmpRatio": f(th[0] / np.exp(at)), "gcRows": str(g.shape[1]),
        "gcFlaggedMin": str(int(und["flagged"][10:].min())), "gcFlaggedMax": str(int(und["flagged"][10:].max())),
        "gcFlips": str(int(flips.sum())),
        "gcGaussHigh": f(und["gp"][hi]), "gcCorrHigh": f(und["corr"][hi]), "gcSumHigh": f(und["ll"][hi]),
        "gcGaussLow": f(und["gp"][lo]), "gcCorrLow": f(und["corr"][lo]), "gcSumLow": f(und["ll"][lo]),
        "gcConverged": f(dmp["ll"][-1]), "gcDampedIters": str(conv),
        "gcFirstDamped": str(int(np.argmax(dmp["damped"])) + 1),
        "gcScanSpikes": str(int((spikes > 20).sum())), "gcScanSpikeMax": f(spikes.max()),
        "gcScanPoints": str(lnas.size),
    }
    for name in VARIANTS:
        for kind in ("near", "broad"):
            v = var[name][kind]
            tag = name.capitalize() + kind.capitalize()
            numbers[f"gcMedian{tag}"] = f(np.median(v))
            numbers[f"gcCapped{tag}"] = f(100 * np.mean(v > 20), 1)
            numbers[f"gcNever{tag}"] = f(100 * np.mean(v >= 300), 1)
    numbers["gcDraws"] = str(var["fix"]["near"].size)
    support.replace_numbers("gc", numbers)
    print("\n".join(f"{k} = {v}" for k, v in numbers.items()))


def fig_fixes(paths, refit, path):
    import matplotlib.pyplot as plt
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 3, figsize=(19, 5.2))
        ax = axes[0]
        it = np.arange(1, paths["undamped"]["ll"].size + 1)
        ax.plot(it, paths["undamped"]["ll"], "o-", color="#D62728", lw=1.5, ms=4, label="before: undamped")
        ax.plot(it, paths["damped"]["ll"], "s-", color="k", lw=2, ms=4, label="after: damped when stalled")
        ax.axvline(20, color="0.5", ls=":", lw=2)
        ax.text(20.5, 0.95, "cap", transform=ax.get_xaxis_transform(), color="0.4")
        ax.set(xlabel="EM iteration", ylabel=r"$\log L$ returned [nat]", ylim=(-300, 550))
        ax.set_title(r"outlier EM, $A$ thirty times too small")
        ax.legend(frameon=False, loc="upper left")
        for ax, key, title in ((axes[1], "mid", "S/N 8 star, at the truth"),
                               (axes[2], "bright_cell", "S/N 32 star, first run's best cell")):
            r = refit[key]
            ax.plot(r["lq"], r["exact"], color="k", lw=2.5, label="exact (EM at each point)")
            ax.plot(r["lq"], r["before"], "o--", color="#D62728", lw=1.5, ms=5, label="EM at the prior's $A$")
            ax.plot(r["lq"], r["after"], "s", color="#2CA02C", ms=6, label=r"EM re-run at $\hat A$")
            ax.set(xlabel=r"$\log_{10}Q$", ylabel=r"$\log L$ [nat]")
            ax.set_title(title)
            ax.legend(frameon=False, loc="lower left", fontsize=12)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def fixes():
    support.apply_style()
    stars = stars8()
    lob = lobatto_errors(stars)
    refit = refit_check(stars)
    cost = cell_cost(stars[7][2], stars[7][1])
    snr, th, star = stars[7]
    paths = em_paths(star, th, -5.75723077, np.log10(th[1] / th[2]) + 0.3)
    caps = cap_rate(stars)
    fig_fixes(paths, refit, support.FIGURES / "al07_fixes.pdf")
    f = lambda v, d=2: f"{v:.{d}f}"                                       # noqa: E731
    err = {k: np.abs(r["after"] - r["exact"]).max() for k, r in refit.items()}
    near, broad = caps["near"], caps["broad"]
    allerr = np.array(near["err"] + broad["err"])
    allbelow = np.array(near["below"] + broad["below"])
    numbers = {
        "gfLobattoThreeMax": f(np.abs(lob[:, 0]).max()), "gfLobattoFiveMax": f(np.abs(lob[:, 1]).max()),
        "gfLobattoSevenMax": f(np.abs(lob[:, 2]).max()), "gfLobattoNineMax": f(np.abs(lob[:, 3]).max(), 3),
        "gfMidSpreadBefore": f(np.ptp(refit["mid"]["before"]), 0), "gfMidSpreadAfter": f(np.ptp(refit["mid"]["after"])),
        "gfMidSpreadExact": f(np.ptp(refit["mid"]["exact"])), "gfMidErrAfter": f(err["mid"]),
        "gfBrightErrAfter": f(err["bright"]), "gfBrightCellErrAfter": f(err["bright_cell"]),
        "gfBrightCellSpreadBefore": f(np.ptp(refit["bright_cell"]["before"]), 0),
        "gfBrightCellSpreadExact": f(np.ptp(refit["bright_cell"]["exact"]), 1),
        "gfCostFirst": f(cost["first"] * 1e3, 0), "gfCostNow": f(cost["now"] * 1e3, 0),
        "gfCostRatio": f(cost["now"] / cost["first"], 1),
        "gfCycleSpikeMax": f(paths["undamped"]["ll"][5:].max(), 0),
        "gfCycleConverged": f(paths["damped"]["ll"][-1], 0),
        "gfCapNear": f(100 * near["capped"] / near["n"], 1), "gfCapBroad": f(100 * broad["capped"] / broad["n"], 1),
        "gfCapTooHighMax": f(allerr.max(), 1), "gfCapErrMax": f(np.abs(allerr).max(), 0),
        "gfCapWithinTwenty": str(int((allbelow > -20).sum())),
    }
    support.replace_numbers("gf", numbers)
    print("\n".join(f"{k} = {v}" for k, v in numbers.items()))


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
    elif "--fixes" in sys.argv[1:]:
        fixes()
    elif "--em-cycle" in sys.argv[1:]:
        em_cycle()

    else:
        main()
