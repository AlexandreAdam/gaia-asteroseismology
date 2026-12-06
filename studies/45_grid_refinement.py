"""
Study 45: the adaptive grid's refinement strategy, case by case (T1.12; lab notebook A41).

The grid (``star_inference.adaptive_grid``) decides where each star's likelihood is evaluated over y = (log ν_c, log n).
A40's fourth fix (reach and tolerance by each cell's share of the evidence) changed little: the cells went to broad 2-D
structure near the top, which a check of the coarse pass with the real evaluator showed the proxy likelihood had
exaggerated five to tenfold. The strategy was rebuilt (2026-11-22): columns decided one by one and carrying their
profile along u, convergence judged cell by cell by the kind of error, balance across cell edges, anisotropic cells,
seeds stopped at the frequency resolution, the cap spent on the heaviest cells, and the population density integrated
over each cell. This study checks it where the answer is known and then on simulated T1 stars with the real evaluator.

  toys     ``--toys`` (laptop, a minute): random 2-D Gaussian peaks (widths 3 × 10⁻⁴ to 10⁻² dex in log ν_c, 0.01 to
           0.1 in log n, seeded) and weak noisy likelihoods; for each, the grid's term log I(Λ) for population densities
           around the peak against the exact one: its constant offset (harmless: it cancels in the population fit) and
           its Λ-dependent part (what biases Λ, A40), and the cells, with and without the stop at the population's
           resolution. Figures ar01 (errors and cost), ar02 (one star's cells: what each rule does).
  coarse   ``--coarse`` (laptop, an hour): the coarse pass of four of A40's stars (S/N 0.3, 1.1, 2.1, 4.0) with the real
           evaluator and with the proxy (true amplitude and Q, s at 0, ½, 1); writes data/grid_refinement/coarse.npz.
           Figure ar03: the two maps side by side. (``--figures-local`` redraws ar01–ar03 from the saved data.)
  grid     the cluster run (``grid-refine``, one A100 task a star, 64 stars): A40's eight stars and 56 more from S/N
           0.05 to 30, each refined by the grid's defaults and by a far stricter reference (every column that matters
           refined in u, reach 25 nats, tol 0.25 nat, mass_tol 10⁻⁴, no resolution stop, up to 2 × 10⁵ cells or 90
           minutes); both grids' terms log I(Λ) on 27 population densities around the truth (offsets of −0.3 … 0.3 dex
           in log ν_c, −0.04, 0, 0.04 in log Δν). star_<i>.npz on ceph (a few MB each).
  summary  every star into grids.npz (the grids' cells in single precision, the references' bounds and masses) and
           summary.json (``grid-summary``): what is fetched (tens of MB).

Figures from the fetched summary: ar04 (cost against S/N), ar05 (the Λ-dependent error against S/N, the reference's
convergence), ar06 (log I against the population's centre for a few stars), ar_atlas_<i> (each of A40's stars and the
costliest and least accurate others: the coarse map, the final cells, the profiles along u, the rounds). Numbers
``grt…`` (toys) and ``grr…`` (the run).

Usage (Alexandre submits; first the profiling run, studies/45_grid_refinement_profile.py, then this one sized from it):

    gaia-seismo-jobs plan studies/45_grid_refinement.py --machine <profile>
    gaia-seismo-jobs submit grid-refinement-v0 --context --resources
    gaia-seismo-jobs fetch grid-refinement-v0
    gaia-seismo-jobs figures studies/45_grid_refinement.py

``run(local=True)``: one star, coarse nodes in the nuisances, small caps (tests).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage

NAME = "grid-refinement-v0"
N_STARS = 64
GRID = {"prior": "t1-v1", "n_stars": N_STARS, "max_cells": 20_000, "grid_minutes": 60.0, "reference_cells": 200_000,
        "reference_minutes": 90.0}
LOCAL = {"prior": "t1-v1", "stars": "6", "n_stars": N_STARS, "n_q": 1, "n_s": 2, "refits": 0, "max_cells": 3000, "reference_cells": 6000,
         "reference_minutes": 3.0}
# One star: the grid (≤ 2 × 10⁴ cells or 60 min) and the reference (≤ 90 min), budgets kept by prediction; the cell
# evaluator on one A100, one CPU.
GRID_GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "32G",
            "time": "03:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
SUMMARY = {"cpus_per_task": 1, "mem": "16G", "time": "00:30:00"}
BIG = {"font.size": 16, "axes.labelsize": 18, "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13,
       "axes.titlesize": 16}
OUT_NAME = "grid_refinement"


def mhz_shift():
    """log₁₀ of the factor from d⁻¹ to µHz: figures show log₁₀ ν_c in µHz (the code works in d⁻¹)."""
    from gaia_asteroseismology.conventions import per_day_to_microhertz
    return float(np.log10(per_day_to_microhertz(1.0)))


def run(local: bool = False, name: str = NAME, options: dict | None = None, count: int | None = None,
        resources: dict | None = None) -> Run:
    opts = dict(LOCAL if local else (options or GRID))
    n = 1 if local else (count or N_STARS)
    stages = (Stage("grid", "grid-refine", opts, count=n, resources={} if local else (resources or GRID_GPU)),
              Stage("summary", "grid-summary", {"from_stage": "grid", "from_count": n},
                    resources={} if local else SUMMARY, depends_on=("grid",)))
    return Run(name, stages, description="Study 45: the adaptive grid against a strict reference on simulated T1 "
                                         "stars, with the real evaluator")


def study_support():
    sys.path.insert(0, str(Path(__file__).parent))
    try:
        import study_support as support
    finally:
        sys.path.remove(str(Path(__file__).parent))
    return support


# ------------------------------------------------------------------ toys
def gauss(x, m, s):
    return -0.5 * ((x - m) / s) ** 2


X_TOY, U_TOY = (-2.0, 0.0), (float(np.log10(1.2)), float(np.log10(20.0)))
OFFSETS = (-0.1, -0.05, 0.0, 0.05, 0.1)


def toy_density(mx, d0, o):
    """A population density around the toy: 0.05 dex in x, 0.02 in log Δν = x − u, shifted by o (and o/2)."""
    norm = np.log(2 * np.pi * 0.05 * 0.02)
    return lambda x, u: gauss(x, mx + o, 0.05) + gauss(x - u, d0 + o / 2, 0.02) - norm


def exact_terms(ell, mx, mu, sx, su, d0):
    """log ∫ L p_o for each offset, by dense quadrature over ±8 widths."""
    xs = np.linspace(mx - 8 * sx, mx + 8 * sx, 801)
    us = np.linspace(mu - 8 * su, mu + 8 * su, 801)
    X, U = np.meshgrid(xs, us, indexing="ij")
    L = ell(X, U)
    out = []
    for o in OFFSETS:
        g = L + toy_density(mx, d0, o)(X, U)
        top = g.max()
        out.append(np.log(np.trapezoid(np.trapezoid(np.exp(g - top), us, axis=1), xs)) + top)
    return np.array(out)


def toys(n=40, seed=0):
    """Random seeded 2-D peaks: offset and Λ-dependent error of the grid's term, and cells, for the grid's defaults
    and without the resolution stop."""
    from gaia_asteroseismology.star_inference import adaptive_grid as ag
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        mx, mu = rng.uniform(-1.5, -0.5), rng.uniform(0.4, 0.9)
        sx, su = 10 ** rng.uniform(-3.5, -2), 10 ** rng.uniform(-2, -1)
        seed_x = mx + rng.normal(0, sx)

        def ell(x, u, mx=mx, mu=mu, sx=sx, su=su):
            return gauss(x, mx, sx) + gauss(u, mu, su)
        exact = exact_terms(ell, mx, mu, sx, su, mx - mu)
        row = {"sx": sx, "su": su}
        for name, kw in (("grid", {}), ("nostop", {"resolution": None})):
            g = ag.refine(ell, X_TOY, U_TOY, seeds=[seed_x], seed_resolution=1 / 2000, **kw)
            d = np.array([ag.integrate(g, toy_density(mx, mx - mu, o)) for o in OFFSETS]) - exact
            row[name] = {"offset": float(d.mean()), "spread": float(np.ptp(d)), "cells": g.n_cells, "cap": g.hit_cap,
                         "z_err": g.log_evidence - float(np.log(2 * np.pi * sx * su))}
        rows.append(row)
    return rows


def fig_toys(rows, path):
    import matplotlib.pyplot as plt
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
        for name, color, label in (("grid", "k", "the grid"), ("nostop", "#D62728", "no resolution stop")):
            sx = np.array([r["sx"] for r in rows])
            off = np.array([r[name]["offset"] for r in rows])
            spr = np.array([r[name]["spread"] for r in rows])
            cells = np.array([r[name]["cells"] for r in rows])
            axes[0].semilogx(sx, off, "o", color=color, ms=7, label=label, mfc="none" if name == "nostop" else color)
            axes[1].loglog(sx, np.maximum(spr, 1e-6), "o", color=color, ms=7, label=label,
                           mfc="none" if name == "nostop" else color)
            axes[2].semilogx(sx, cells, "o", color=color, ms=7, label=label, mfc="none" if name == "nostop" else color)
        axes[0].axhline(0, color="0.6", lw=1)
        axes[0].set(xlabel=r"peak width in $\log_{10}\nu_c$ [dex]", ylabel="constant offset [nat]",
                    title="harmless: cancels in the fit")
        axes[1].axhline(1e-3, color="0.5", ls=":", lw=2)
        axes[1].set(xlabel=r"peak width in $\log_{10}\nu_c$ [dex]", ylabel=r"$\Lambda$-dependent error [nat]",
                    title=r"what biases $\Lambda$")
        axes[2].set(xlabel=r"peak width in $\log_{10}\nu_c$ [dex]", ylabel="cells", title="cost")
        axes[1].legend(frameon=False, loc="lower right")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def fig_strategy(path):
    """One toy star's final cells, coloured by log L: a narrow peak in x near a column's edge, a ridge in u."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle

    from gaia_asteroseismology.star_inference import adaptive_grid as ag
    mx, sx, mu, su = -1.4214, 8e-4, 0.72, 0.05

    def ell(x, u):
        return gauss(x, mx, sx) + gauss(u, mu, su)
    g = ag.refine(ell, X_TOY, U_TOY, seeds=[mx], seed_resolution=1 / 2000)
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        for ax, (xlo, xhi), (ulo, uhi), title in ((axes[0], (-1.48, -1.36), U_TOY, "the columns around the peak"),
                                                    (axes[1], (mx - 0.006, mx + 0.006), (mu - 0.25, mu + 0.25),
                                                     "zoom: cells finer in $x$ than in $u$")):
            sel = (g.x_hi > xlo) & (g.x_lo < xhi) & (g.u_hi > ulo) & (g.u_lo < uhi)
            v = np.clip(g.log_like[sel] - g.log_like.max(), -25, 0)
            rects = [Rectangle((a, b), c - a, d - b) for a, b, c, d in
                     zip(g.x_lo[sel], g.u_lo[sel], g.x_hi[sel], g.u_hi[sel], strict=True)]
            pc = PatchCollection(rects, cmap="viridis", edgecolor="w", linewidth=0.3)
            pc.set_array(v)
            pc.set_clim(-25, 0)
            ax.add_collection(pc)
            ax.set(xlim=(xlo, xhi), ylim=(ulo, uhi), xlabel=r"$x$ [dex]", ylabel=r"$u=\log_{10}n$", title=title)
            ax.grid(False)
        fig.colorbar(pc, ax=axes, label=r"$\log L-\max$ [nat]")
        fig.savefig(path)
        plt.close(fig)
    return g


# ------------------------------------------------------------------ the coarse pass, real against proxy
class ProxyLikelihood:
    """log L(x, u) of one star at its true amplitude and Q, summed over three Lobatto nodes in s (0, ½, 1): the
    structure the refinement would meet if the nuisances were known, at a twentieth of a cell's cost. Batches padded to
    the evaluator's ladder, so that JAX compiles a few shapes."""

    def __init__(self, star, th):
        from gaia_asteroseismology.star_inference.grid_evaluator import gauss_lobatto
        self.star, self.th = star, th
        self.s, self.log_ws = gauss_lobatto(3, 0.0, 1.0)

    def __call__(self, x, u):
        from gaia_asteroseismology.amortized.exact import log_likelihood
        from gaia_asteroseismology.star_inference.grid_evaluator import BATCH_LADDER
        from gaia_asteroseismology.stars.solar_like import large_separation
        nu = 10 ** np.asarray(x, float)
        c = nu / 10 ** np.asarray(u, float) / large_separation(nu)
        m, ns = nu.size, self.s.size
        th = np.tile(self.th, (m * ns, 1))
        th[:, 1] = np.repeat(nu, ns)
        th[:, 2] = th[:, 1] / (self.th[1] / self.th[2])
        th[:, 3] = np.tile(self.s, m)
        th[:, 4] = np.repeat(c, ns)
        size = next((b for b in BATCH_LADDER if b >= th.shape[0]),
                    int(np.ceil(th.shape[0] / BATCH_LADDER[-1])) * BATCH_LADDER[-1])
        padded = np.concatenate([th, np.repeat(th[-1:], size - th.shape[0], axis=0)])
        ll = log_likelihood([self.star], padded[None], chunk=256)[0][:th.shape[0]].reshape(m, ns)
        return np.logaddexp.reduce(ll + self.log_ws[None, :], axis=1)


COARSE_STARS = (0, 2, 3, 4)


def coarse_check(support):
    """The coarse pass with the real evaluator and with the proxy, for A40's stars ``COARSE_STARS``."""
    import time

    from gaia_asteroseismology.star_inference import adaptive_grid as ag
    from gaia_asteroseismology.star_inference.grid_evaluator import CellEvaluator
    from gaia_asteroseismology.stars.seismic_prior import T1_V1
    from gaia_asteroseismology.tasks.grid_refinement import U_RANGE, select_star
    nx = int(np.ceil((T1_V1.core_x[1] - T1_V1.core_x[0]) / ag.COARSE_STEP - 1e-9))
    xe, ue = np.linspace(*T1_V1.core_x, nx + 1), np.linspace(*U_RANGE, ag.N_U + 1)
    XC, UC = np.meshgrid((xe[:-1] + xe[1:]) / 2, (ue[:-1] + ue[1:]) / 2, indexing="ij")
    path = support.DATA / OUT_NAME / "coarse.npz"
    path.parent.mkdir(exist_ok=True)
    out = dict(np.load(path)) if path.exists() else {}
    for k in COARSE_STARS:
        snr, th, star = select_star(k, 64, prior="t1-v1")
        out[f"snr_{k}"], out[f"theta_{k}"] = snr, th
        for name, f in (("proxy", ProxyLikelihood(star, th)), ("real", CellEvaluator(star))):
            if f"{name}_{k}" in out:
                continue
            t0 = time.time()
            ll = f(XC.ravel(), UC.ravel())
            out[f"{name}_{k}"] = (ll["log_like"] if isinstance(ll, dict) else ll).reshape(nx, ag.N_U)
            print(f"star {k} {name}: {time.time() - t0:.0f} s", flush=True)
            np.savez(path, **out)
    out["xc"], out["uc"] = (xe[:-1] + xe[1:]) / 2, (ue[:-1] + ue[1:]) / 2
    np.savez(path, **out)
    return out


def coarse_numbers(d):
    """Per star and map: the columns within 16 nats of the best, and their variation along u (median, max)."""
    from gaia_asteroseismology.star_inference import adaptive_grid as ag
    rows = {}
    for k in COARSE_STARS:
        for name in ("proxy", "real"):
            ll = d[f"{name}_{k}"]
            matters = ll.max(axis=1) > ll.max() - ag.KEEP
            ptp = np.ptp(ll[matters], axis=1)
            rows[(k, name)] = {"columns": int(matters.sum()), "median": float(np.median(ptp)), "max": float(ptp.max()),
                               "resolved": int((ptp >= ag.FLAT_TOL).sum())}
    return rows


def fig_coarse(d, path):
    """Each star's coarse map, the proxy above and the real evaluator below: log L − max over (log ν_c, log Δν)."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.star_inference import adaptive_grid as ag
    xc, uc = d["xc"] + mhz_shift(), d["uc"]
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(2, len(COARSE_STARS), figsize=(5.2 * len(COARSE_STARS), 9.5), sharex=True, sharey=True)
        for j, k in enumerate(COARSE_STARS):
            for i, name in enumerate(("proxy", "real")):
                ll = d[f"{name}_{k}"]
                ax = axes[i, j]
                im = ax.pcolormesh(xc, uc, np.clip(ll - ll.max(), -20, 0).T, cmap="viridis", vmin=-20, vmax=0,
                                   shading="nearest")
                resolved = (np.ptp(ll, axis=1) >= ag.FLAT_TOL) & (ll.max(axis=1) > ll.max() - ag.KEEP)
                ax.plot(xc[resolved], np.full(resolved.sum(), uc[-1] + 0.06), "|", color="#D62728", ms=10, mew=2)
                ax.axvline(np.log10(d[f"theta_{k}"][1]) + mhz_shift(), color="w", ls="--", lw=1.5)
                ax.grid(False)
                if i == 0:
                    ax.set_title(f"S/N {float(d[f'snr_{k}']):.1f}")
                if j == 0:
                    ax.set_ylabel(f"{'proxy' if i == 0 else 'real evaluator'}\n" + r"$u=\log_{10}n$")
                if i == 1:
                    ax.set_xlabel(r"$\log_{10}\nu_c$ [µHz]")
        fig.colorbar(im, ax=axes, label=r"$\log L-\max$ [nat]", shrink=0.8)
        fig.savefig(path)
        plt.close(fig)


# ------------------------------------------------------------------ the cluster run
def load(summary_dir):
    summary_dir = Path(summary_dir)
    rows = json.loads((summary_dir / "summary.json").read_text())
    z = np.load(summary_dir / "grids.npz")
    return rows, z


def cell_arrays(z, i, prefix):
    keys = ("x_lo", "x_hi", "u_lo", "u_hi", "log_mass")
    return {k: np.asarray(z[f"{i}/{prefix}/{k}"], float) for k in keys}


def errors(rows, z):
    """Per star: the grid's term against the reference's, its constant offset and Λ-dependent spread."""
    out = []
    for i, r in enumerate(rows):
        d = np.asarray(z[f"{i}/grid/terms"], float) - np.asarray(z[f"{i}/reference/terms"], float)
        out.append({"offset": float(d.mean()), "spread": float(np.ptp(d)),
                    "converged": not (r["reference"]["cap"] or r["reference"]["time"])})
    return out


def fig_cost(rows, path):
    import matplotlib.pyplot as plt
    snr = np.array([r["snr"] for r in rows])
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
        for key, color, label in (("grid", "k", "the grid"), ("reference", "0.6", "reference")):
            cells = np.array([r[key]["cells"] for r in rows])
            secs = np.array([r[key]["seconds"] for r in rows])
            two = np.array([r[key]["representation"] == "2d" for r in rows])
            for sel, marker, tag in ((~two, "o", "1-D"), (two, "s", "2-D")):
                axes[0].loglog(snr[sel], cells[sel], marker, color=color, ms=7, label=f"{label}, {tag}")
                axes[1].loglog(snr[sel], secs[sel] / 60, marker, color=color, ms=7)
        axes[0].set(xlabel="S/N", ylabel="cells")
        axes[1].set(xlabel="S/N", ylabel="minutes on one A100")
        axes[0].legend(frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def fig_accuracy(rows, err, path):
    import matplotlib.pyplot as plt
    snr = np.array([r["snr"] for r in rows])
    spread = np.array([e["spread"] for e in err])
    offset = np.array([e["offset"] for e in err])
    conv = np.array([e["converged"] for e in err])
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
        for sel, mfc, label in ((conv, "k", "reference converged"), (~conv, "none", "reference capped")):
            axes[0].loglog(snr[sel], np.maximum(spread[sel], 1e-6), "o", color="k", mfc=mfc, ms=7, label=label)
            axes[1].semilogx(snr[sel], offset[sel], "o", color="k", mfc=mfc, ms=7, label=label)
        axes[0].axhline(1e-3, color="0.5", ls=":", lw=2)
        axes[0].set(xlabel="S/N", ylabel=r"$\Lambda$-dependent error [nat]")
        axes[1].axhline(0, color="0.6", lw=1)
        axes[1].set(xlabel="S/N", ylabel="constant offset [nat]")
        axes[0].legend(frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def fig_terms(rows, z, picks, path):
    import matplotlib.pyplot as plt
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, len(picks), figsize=(5 * len(picks), 4.8), squeeze=False)
        for ax, i in zip(axes[0], picks, strict=True):
            off = np.array(rows[i]["offsets"])
            mid = np.isclose(off[:, 1], 0)
            for key, style, label in (("reference", "-", "reference"), ("grid", "o", "the grid")):
                t = np.asarray(z[f"{i}/{key}/terms"], float)[mid]
                ax.plot(off[mid, 0], t - t.max(), style, color="k", ms=7, lw=2, label=label)
            ax.set(xlabel=r"population centre $-\log_{10}\nu_c^{\rm true}$ [dex]", ylabel=r"$\log I$ [nat]",
                   title=f"S/N {rows[i]['snr']:.1f}")
        axes[0][0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def fig_atlas(rows, z, i, path):
    """One star: its coarse map (columns refined in u marked), its final cells, the profiles along u of its column
    cells near the best, and the rounds (cells and log Z) of the grid and the reference."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle
    r = rows[i]
    coarse = np.asarray(z[f"{i}/grid/coarse"], float)
    sh = mhz_shift()
    xe, ue = np.asarray(z[f"{i}/grid/x_edges"], float) + sh, np.asarray(z[f"{i}/grid/u_edges"], float)
    c = cell_arrays(z, i, "grid")
    c["x_lo"], c["x_hi"] = c["x_lo"] + sh, c["x_hi"] + sh
    ll = np.asarray(z[f"{i}/grid/log_like"], float)
    prof = np.asarray(z[f"{i}/grid/extra/u_profile"], float)
    x_true = np.log10(r["theta"][1]) + sh
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(2, 2, figsize=(15, 11))
        for a in axes.ravel()[:2]:
            a.grid(False)
        ax = axes[0, 0]
        im = ax.pcolormesh(xe, ue, np.clip(coarse - coarse.max(), -20, 0).T, cmap="viridis", vmin=-20, vmax=0)
        ax.axvline(x_true, color="w", ls="--", lw=1.5)
        ax.set(xlabel=r"$\log_{10}\nu_c$ [µHz]", ylabel=r"$u=\log_{10}n$", title="coarse pass")
        fig.colorbar(im, ax=ax, label=r"$\log L-\max$")
        ax = axes[0, 1]
        top = c["log_mass"] > c["log_mass"].max() - 16
        xlo, xhi = c["x_lo"][top].min(), c["x_hi"][top].max()
        sel = (c["x_hi"] > xlo) & (c["x_lo"] < xhi)
        rects = [Rectangle((a, b), cc - a, d - b) for a, b, cc, d in
                 zip(c["x_lo"][sel], c["u_lo"][sel], c["x_hi"][sel], c["u_hi"][sel], strict=True)]
        pc = PatchCollection(rects, cmap="viridis", edgecolor="w", linewidth=0.2)
        pc.set_array(np.clip(ll[sel] - ll.max(), -20, 0))
        pc.set_clim(-20, 0)
        ax.add_collection(pc)
        ax.axvline(x_true, color="k", ls="--", lw=1.5)
        ax.set(xlim=(xlo, xhi), ylim=(ue[0], ue[-1]), xlabel=r"$\log_{10}\nu_c$ [µHz]", ylabel=r"$u=\log_{10}n$",
               title=f"final cells ({r['grid']['cells']}, {r['grid']['representation']})")
        ax = axes[1, 0]
        col = np.all(np.isfinite(prof), axis=1) & top                  # column cells that matter
        uc = (ue[:-1] + ue[1:]) / 2
        if col.any():
            best = np.argsort(np.where(col, c["log_mass"], -np.inf))[::-1][:5]
            for b in best[col[best]]:
                ax.plot(uc, prof[b], "o-", lw=1.5, ms=5,
                        label=rf"$\log_{{10}}\nu_c$ = {(c['x_lo'][b] + c['x_hi'][b]) / 2:.3f}")
            ax.legend(frameon=False, fontsize=11)
        else:
            ax.text(0.5, 0.5, "every column that matters\nis refined in $u$", transform=ax.transAxes, ha="center")
        ax.set(xlabel=r"$u=\log_{10}n$", ylabel="profile $g_j$ [nat]", title="column cells that matter: along $u$")
        ax = axes[1, 1]
        for key, color in (("grid", "k"), ("reference", "0.6")):
            h = r[key]["history"]
            ax.semilogx([q["cells"] for q in h], [q["log_z"] - r["reference"]["log_z"] for q in h], "o-",
                        color=color, lw=2, ms=5, label=key)
        ax.axhline(0, color="0.6", lw=1)
        ax.set(xlabel="cells", ylabel=r"$\log Z-\log Z_{\rm ref}$ [nat]", title="round by round")
        ax.legend(frameon=False)
        fig.suptitle(f"star {r['star']}: S/N {r['snr']:.2f}, true " + r"$\log_{10}\nu_c$" + f" = {x_true:.3f} (µHz)")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def figures(summary_dir, write_numbers: bool = True):
    support = study_support()
    support.apply_style()
    rows, z = load(summary_dir)
    err = errors(rows, z)
    fig_cost(rows, support.FIGURES / "ar04_cost.pdf")
    fig_accuracy(rows, err, support.FIGURES / "ar05_accuracy.pdf")
    spread = np.array([e["spread"] for e in err])
    cells = np.array([r["grid"]["cells"] for r in rows])
    order_err, order_cells = np.argsort(-spread), np.argsort(-cells)
    picks = list(dict.fromkeys([int(order_err[0]), int(order_cells[0]), *[i for i in range(min(8, len(rows)))]]))
    fig_terms(rows, z, picks[:4], support.FIGURES / "ar06_terms.pdf")
    for i in picks:
        fig_atlas(rows, z, i, support.FIGURES / f"ar_atlas_{rows[i]['star']:02d}.pdf")
    if not write_numbers:
        return
    conv = np.array([e["converged"] for e in err])
    snr = np.array([r["snr"] for r in rows])
    two = np.array([r["grid"]["representation"] == "2d" for r in rows])
    secs = np.array([r["grid"]["seconds"] for r in rows])
    f = lambda v, d=0: f"{v:.{d}f}"                                       # noqa: E731
    numbers = {
        "grrStars": str(len(rows)), "grrTwoD": str(int(two.sum())),
        "grrCellsMedian": f(np.median(cells)), "grrCellsMax": f(cells.max()),
        "grrCapped": str(int(sum(r["grid"]["cap"] for r in rows))),
        "grrMinutesMedian": f(np.median(secs) / 60, 1), "grrMinutesMax": f(secs.max() / 60, 1),
        "grrRefConverged": str(int(conv.sum())),
        "grrSpreadMedian": support.sci(np.median(spread[conv]), 1) if conv.any() else "--",
        "grrSpreadMax": support.sci(spread[conv].max(), 1) if conv.any() else "--",
        "grrSpreadAbove": str(int((spread[conv] > 1e-3).sum())),
        "grrSnrLo": f(snr.min(), 2), "grrSnrHi": f(snr.max(), 1),
    }
    support.replace_numbers("grr", numbers)
    print("\n".join(f"{k} = {v}" for k, v in numbers.items()))


def local_figures(support, rerun_toys: bool = True):
    """The toys, the strategy picture and the coarse maps (laptop data; the toys kept in toys.json)."""
    support.apply_style()
    (support.DATA / OUT_NAME).mkdir(exist_ok=True)
    saved = support.DATA / OUT_NAME / "toys.json"
    if rerun_toys or not saved.exists():
        saved.write_text(json.dumps(toys(), indent=1))
    rows = json.loads(saved.read_text())
    fig_toys(rows, support.FIGURES / "ar01_toys.pdf")
    g = fig_strategy(support.FIGURES / "ar02_strategy.pdf")
    path = support.DATA / OUT_NAME / "coarse.npz"
    numbers = {}
    if path.exists():
        d = dict(np.load(path))
        if any(f"theta_{k}" not in d for k in COARSE_STARS):                # the stars' truth, if not saved
            from gaia_asteroseismology.tasks.grid_refinement import select_star
            for k in COARSE_STARS:
                d[f"snr_{k}"], d[f"theta_{k}"] = select_star(k, 64, prior="t1-v1")[:2]
            np.savez(path, **d)
        if all(f"real_{k}" in d for k in COARSE_STARS):
            fig_coarse(d, support.FIGURES / "ar03_coarse.pdf")
            words = {0: "A", 2: "B", 3: "C", 4: "D"}
            for (k, name), v in coarse_numbers(d).items():
                tag = words[k] + name.capitalize()
                numbers[f"grtCoarse{tag}Median"] = f"{v['median']:.2f}"
                numbers[f"grtCoarse{tag}Max"] = f"{v['max']:.1f}"
                numbers[f"grtCoarse{tag}Resolved"] = str(v["resolved"])
                numbers[f"grtCoarse{tag}Columns"] = str(v["columns"])
            for k in COARSE_STARS:
                numbers[f"grtCoarse{words[k]}Snr"] = f"{float(d[f'snr_{k}']):.1f}"
    f = lambda v, d=0: f"{v:.{d}f}"                                       # noqa: E731
    for name, word in (("grid", "Grid"), ("nostop", "Nostop")):
        off = np.array([r[name]["offset"] for r in rows])
        spr = np.array([r[name]["spread"] for r in rows])
        cells = np.array([r[name]["cells"] for r in rows])
        numbers[f"grt{word}OffsetMean"] = support.sci(off.mean(), 1)
        numbers[f"grt{word}SpreadMedian"] = support.sci(np.median(spr), 1)
        numbers[f"grt{word}SpreadMax"] = support.sci(spr.max(), 1)
        numbers[f"grt{word}CellsMedian"] = f(np.median(cells))
        numbers[f"grt{word}Capped"] = str(int(sum(r[name]["cap"] for r in rows)))
    numbers["grtToys"] = str(len(rows))
    numbers["grtStrategyCells"] = str(g.n_cells)
    support.replace_numbers("grt", numbers)
    print("\n".join(f"{k} = {v}" for k, v in numbers.items()))


if __name__ == "__main__":
    sup = study_support()
    if "--coarse" in sys.argv[1:]:
        coarse_check(sup)
    if "--toys" in sys.argv[1:] or "--figures-local" in sys.argv[1:] or "--coarse" in sys.argv[1:]:
        local_figures(sup, rerun_toys="--toys" in sys.argv[1:])
