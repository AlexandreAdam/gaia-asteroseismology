"""
Study 126: eclipses against each star's own model, on the grid pilot (PLAN T1.26 (c); ``star_inference.eclipse_test``;
lab notebook A77).

Study 125's flag compares each epoch with the neighbouring visits' median, which a large-amplitude variable's own swings
confuse. Here the comparison is with the star's own Gaussian process (Alexandre, 2026-12-04: "we have a model of the
varying star"): the grid's most probable cell with its Q, s and amplitude fitted on the G epochs (study 112's
``fit_nuisances``), the LSP's best point and the stage's jitter give the covariance C on the star's epochs, and each
visit is predicted from the others (``visit_residuals``). A model fitted with the dips in takes them as signal, so the
fit is repeated without the epochs that stand out (|z| > 2.5), up to five times, those epochs also left out of every
prediction. A dip is an epoch with z < −3. Then the periodic box with its veto (``eclipse_test``): the best period,
phase and duration whose box holds the most dips and no clearly normal epoch, against 99 shuffles of the residuals;
an eclipse if the box holds ≥ 3 dips at p ≤ 0.01.

Found (2026-12-04, the grid pilot's 293 fitted stars): 119 epochs below their model and 129 above (z beyond ±3);
11 stars with three or more dips, 17 with three or more rises; no periodic eclipse. A first version counted epochs and
shuffled them one by one, and passed four stars, two with every dip in a single visit; counting visits and shuffling
them whole, none passes. 2032512600523519104 dips by up to ~180 ppt in 14 epochs over several visits, with no period
from 10 to 1000 d: obscuration rather than an eclipse.

Outputs: ``data/eclipse_test/table.csv`` (every star: its dips and rises beyond 3, the box, p, the verdict),
``data/eclipse_test/png/`` (each star with ≥ 3 dips: its residuals in time and folded on the box's period), figure
``gpe01`` (the stars' dips against rises, the eclipses marked), numbers ``gpe``.

**The dusty star** (``dusty_star``, Alexandre, 2026-12-04: did the dust affect its fit?): its light curve with the dips
marked, and its G-band likelihood profile in ν_max (x on a grid, u at the best cell, Q, s and the amplitude by maximum
likelihood) with every epoch and without the dips; figure ``gpe02``, numbers ``gpd``. With the dips the profile rises
smoothly to the grid's top (29 µHz); without them it is bumpy from 22 µHz to the top (the sampling's aliases), its
highest point at ~26 µHz and the top within one unit of log-likelihood of it, and both fall by more than five units
below 20 µHz: the epochs outside the dips set ν_max, the dust only smooths the profile towards the prior's edge. A ~3 M☉ star at the thermometer's L and
T_eff (log L 2.41, 5 141 K, warmer than T1's band) has ν_max ≈ 24 µHz by the scaling relation.

Usage: ``python studies/126_eclipse_test.py [N]`` (N: the first N stars, to try); ``python studies/126_eclipse_test.py
dusty`` (the dusty star).
"""
from __future__ import annotations

import csv
import importlib
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("FIRST_LOOK_RUN", "dr4-grid-pilot-v0")
import plot_style as ps  # noqa: E402
import study_support as support  # noqa: E402

OUT = support.DATA / "eclipse_test"
WORKERS = 6
K = 3.0


def _s112():
    return importlib.import_module("112_bright_first_look")


ITERATIONS = 5
K_REFIT = 2.5       # epochs beyond this are left out of the model's refit (dips are still z < −K)


def star_residuals(stage, i, lc) -> dict:
    """The star's covariance at its best cell and its leave-one-visit-out residuals (module docstring), the model
    refitted without the epochs that stand out (|z| > ``K_REFIT`` = 2.5) until they stop changing (``ITERATIONS`` at
    most): a model fitted with the dips in takes them as signal, its amplitude grown until they look ordinary, and a
    threshold at 3 leaves the dips at −2.5σ in to keep it grown (2026-12-04, 2032512600523519104: 32 ppt at 3, …)."""
    from gaia_asteroseismology.star_inference.eclipse_test import visit_residuals
    s = _s112()
    d = s.grid_draws(stage, i, np.random.default_rng(0))
    jitter = float(stage["stars"]["jitter"][i])
    jit2 = (jitter if np.isfinite(jitter) else 0.0) ** 2
    g = lc["band"] == 0
    t, y, e = lc["t"][g], lc["y"][g], lc["e"][g]
    out = np.zeros(t.size, bool)
    for _ in range(ITERATIONS):
        keep = {k: (v[g][~out] if k != "band" else v[g][~out]) for k, v in lc.items()}
        fit = s.fit_nuisances(keep, *d["best"], d["lsp_best"], jitter)
        k_t, k_l = s.kernels(fit["z"], t)
        c = fit["amplitude"] ** 2 * s.lag_matrix(k_t, t, t) + s.lag_matrix(k_l, t, t) + np.diag(e**2 + jit2)
        z = visit_residuals(c, y, t, fit["mean"], exclude=out)
        new = np.abs(np.nan_to_num(z)) > K_REFIT
        if np.array_equal(new, out):
            break
        out = new
    return {"t": t, "y": y, "z": z, "amplitude": fit["amplitude"], "set_aside": int(out.sum())}


def _one(job):
    import star_plots as sp

    from gaia_asteroseismology.star_inference import star_stage as ss
    from gaia_asteroseismology.star_inference.eclipse_test import eclipse_test
    s = _s112()
    i, sid = job
    stage = ss.read(s.STARS)
    lc = sp.read_light_curve(s.PILOT / "pilot.h5", sid)
    r = star_residuals(stage, i, lc)
    z = r["z"]
    ok = np.isfinite(z)
    row = {"source_id": sid, "epochs": int(ok.sum()), "dips": int(np.sum(z[ok] < -K)), "rises": int(np.sum(z[ok] > K)),
           "amplitude_ppt": 1e3 * r["amplitude"],
           "deepest_z": float(np.nanmin(z)), "highest_z": float(np.nanmax(z))}
    if row["dips"] >= 3:
        e = eclipse_test(r["t"][ok], z[ok])
        row.update({k: e[k] for k in ("score", "period", "phase", "duration", "p", "eclipse")})
        figure(r, e, sid, OUT / "png" / f"{'eclipse' if e['eclipse'] else 'dips'}_{row['dips']}_{sid}.png")
    else:
        row.update({"score": row["dips"], "period": np.nan, "phase": np.nan, "duration": np.nan, "p": 1.0,
                    "eclipse": False})
    print(f"{sid}: {row['dips']} dips, {row['rises']} rises; box {row['score']} at P {row['period']:.1f} d, "
          f"p {row['p']:.3f}{', ECLIPSE' if row['eclipse'] else ''}", flush=True)
    return row


def figure(r, e, sid, path):
    """The residuals in time and folded on the box's period, the box shaded."""
    import matplotlib.pyplot as plt
    t, y, z = r["t"], r["y"], r["z"]
    with ps.style():
        fig, axs = plt.subplots(2, 1, figsize=(ps.WIDTH, 0.8 * ps.WIDTH))
        dip = z < -K
        axs[0].plot(ps.bjd(t), 1e3 * y, "o", ms=3, color="0.5")
        axs[0].plot(ps.bjd(t[dip]), 1e3 * y[dip], "o", ms=5, color=ps.COLOURS[3], label=r"dips ($z<-3$)")
        axs[0].set_xlabel(r"BJD$_{\rm TCB}-2\,450\,000$")
        axs[0].set_ylabel(r"$\Delta F/F$ [ppt]")
        axs[0].legend(frameon=False)
        axs[0].set_title(f"Gaia DR4 {sid}")
        if np.isfinite(e["period"]):
            ph = ((t / e["period"]) - e["phase"]) % 1.0
            axs[1].axvspan(0, e["duration"], color=ps.COLOURS[3], alpha=0.15, lw=0)
            axs[1].plot(ph, z, "o", ms=3, color="0.5")
            axs[1].plot(ph[dip], z[dip], "o", ms=5, color=ps.COLOURS[3])
            axs[1].set_xlabel(f"Phase at {e['period']:.1f} d (box {e['score']} dips, p {e['p']:.2f})")
        axs[1].axhline(-K, color="k", ls=":", lw=1)
        axs[1].set_ylabel("Residual from the star's model [$\\sigma$]")
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)


def summary_figure(rows, write: bool = True):
    import matplotlib.pyplot as plt
    d = np.array([r["dips"] for r in rows])
    u = np.array([r["rises"] for r in rows])
    ecl = np.array([bool(r["eclipse"]) for r in rows])
    rng = np.random.default_rng(1)
    jd, ju = d + rng.uniform(-0.25, 0.25, d.size), u + rng.uniform(-0.25, 0.25, u.size)
    with ps.style():
        fig, ax = plt.subplots(figsize=(0.7 * ps.WIDTH, 0.7 * ps.WIDTH))
        ax.plot(ju[~ecl], jd[~ecl], "o", ms=4, color="0.5", label="no eclipse")
        if ecl.any():
            ax.plot(ju[ecl], jd[ecl], "*", ms=12, color=ps.COLOURS[3], label="periodic eclipse")
        top = max(d.max(), u.max()) + 1
        ax.plot([0, top], [0, top], "k:", lw=1)
        ax.set_xlabel(r"Epochs above the model ($z>3$)")
        ax.set_ylabel(r"Epochs below the model ($z<-3$)")
        ax.legend(frameon=False)
        ps.save(fig, "gpe01_dips_rises.pdf", write)


def main(limit=None, write: bool = True):
    from multiprocessing import get_context

    from gaia_asteroseismology.star_inference import star_stage as ss
    s = _s112()
    st = ss.read(s.STARS)["stars"]
    jobs = [(i, int(sid)) for i, sid in enumerate(st["source_id"]) if int(st["cells_count"][i]) > 0][:limit]
    OUT.mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(WORKERS) as pool:
        rows = pool.map(_one, jobs, chunksize=1)
    with open(OUT / "table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    d = np.array([r["dips"] for r in rows])
    u = np.array([r["rises"] for r in rows])
    ecl = [r for r in rows if r["eclipse"]]
    nums = {"gpeStars": str(len(rows)), "gpeThreeDips": str(int((d >= 3).sum())),
            "gpeThreeRises": str(int((u >= 3).sum())), "gpeEclipses": str(len(ecl)),
            "gpeDips": str(int(d.sum())), "gpeRises": str(int(u.sum()))}
    print(nums)
    for r in ecl:
        print("eclipse:", r)
    summary_figure(rows, write)
    if write and limit is None:
        support.replace_numbers("gpe", nums)
    return rows


DUSTY = 2032512600523519104


def numax_profile(lc, d, jitter, keep, nu_grid):
    """The G-band log-likelihood against ν_max (µHz) on the epochs ``keep``: u and the LSP at the grid's best cell, Q, s
    and the amplitude by maximum likelihood (Q and s at the best cell, the amplitude at each ν_max)."""
    from scipy.optimize import minimize_scalar

    from gaia_asteroseismology.conventions import microhertz_to_per_day
    s = _s112()
    g = lc["band"] == 0
    part = {k: v[g][keep] for k, v in lc.items()}
    fit = s.fit_nuisances(part, *d["best"], d["lsp_best"], jitter)
    t, y, e = part["t"], part["y"] - part["y"].mean(), part["e"]
    noise = np.diag(e**2 + (jitter if np.isfinite(jitter) else 0.0) ** 2)
    out = []
    for nu in nu_grid:
        z = fit["z"].copy()
        z[0] = np.log10(microhertz_to_per_day(nu))
        k_t, k_l = s.kernels(z, t)
        kt, kl = s.lag_matrix(k_t, t, t), s.lag_matrix(k_l, t, t)

        def cost(log_a, kt=kt, kl=kl):
            c = np.exp(2 * log_a) * kt + kl + noise
            sign, logdet = np.linalg.slogdet(c)
            return 0.5 * (y @ np.linalg.solve(c, y) + logdet) if sign > 0 else np.inf

        out.append(-minimize_scalar(cost, bounds=(np.log(1e-4), np.log(0.3)), method="bounded").fun)
    return np.array(out)


def dusty_star(write: bool = True) -> dict:
    """The dusty star's light curve and ν_max profile with and without its dips (module docstring)."""
    import matplotlib.pyplot as plt
    import star_plots as sp

    from gaia_asteroseismology.conventions import per_day_to_microhertz
    from gaia_asteroseismology.star_inference import star_stage as ss
    s = _s112()
    stage = ss.read(s.STARS)
    st = stage["stars"]
    i = int(np.flatnonzero(np.asarray(st["source_id"]) == DUSTY)[0])
    lc = sp.read_light_curve(s.PILOT / "pilot.h5", DUSTY)
    r = star_residuals(stage, i, lc)
    dip = np.nan_to_num(r["z"]) < -K
    d = s.grid_draws(stage, i, np.random.default_rng(0))
    jitter = float(st["jitter"][i])
    top = float(per_day_to_microhertz(10 ** d["cells"]["x_hi"].max()))
    nu = np.linspace(10.0, top, 30)
    every = numax_profile(lc, d, jitter, np.ones(dip.size, bool), nu)
    clean = numax_profile(lc, d, jitter, ~dip, nu)
    q = [float(per_day_to_microhertz(10 ** float(st[f"numax_{k}"][i]))) for k in ("16", "50", "84")]   # stored: log₁₀ d⁻¹
    scaling = 3090.0 * 3.0 * (5141 / 5777) ** 3.5 / 10**2.41
    with ps.style():
        fig, axs = plt.subplots(1, 2, figsize=(ps.WIDTH, 0.5 * ps.WIDTH), gridspec_kw={"width_ratios": [1.3, 1]})
        axs[0].plot(ps.bjd(r["t"]), 1e3 * r["y"], "o", ms=3, color="0.5")
        axs[0].plot(ps.bjd(r["t"][dip]), 1e3 * r["y"][dip], "o", ms=5, color=ps.COLOURS[3], label="dips")
        axs[0].set_xlabel(r"BJD$_{\rm TCB}-2\,450\,000$")
        axs[0].set_ylabel(r"$\Delta F/F$ [ppt]")
        axs[0].legend(frameon=False)
        axs[1].axvspan(q[0], q[2], color="0.85", lw=0, label="grid 68\\,\\%")
        axs[1].plot(nu, every - every.max(), color=ps.COLOURS[3], label="all epochs")
        axs[1].plot(nu, clean - clean.max(), color=ps.COLOURS[0], label="dips removed")
        axs[1].axvline(scaling, color="k", ls=":", lw=1, label=r"scaling, 3\,M$_\odot$")
        axs[1].set_ylim(-12, 1)
        axs[1].set_xlabel(r"$\nu_{\max}$ [$\mu$Hz]")
        axs[1].set_ylabel(r"$\Delta\log L$")
        axs[1].legend(frameon=False, fontsize="small", loc="upper left")
        axs[0].set_title(f"Gaia DR4 {DUSTY}")
        fig.tight_layout()
        ps.save(fig, "gpe02_dusty_star.pdf", write)
    nums = {"gpdDips": str(int(dip.sum())), "gpdDeepest": f"{-1e3 * r['y'][dip].min():.0f}",
            "gpdNumax": f"{q[1]:.1f}", "gpdNumaxLo": f"{q[0]:.1f}", "gpdNumaxHi": f"{q[2]:.1f}",
            "gpdPeakAll": f"{nu[np.argmax(every)]:.1f}", "gpdPeakClean": f"{nu[np.argmax(clean)]:.1f}",
            "gpdTop": f"{top:.0f}", "gpdScaling": f"{scaling:.0f}",
            "gpdDropAtPeak": f"{clean.max() - clean[np.argmax(every)]:.1f}"}
    print(nums)
    if write:
        support.replace_numbers("gpd", nums)
    return nums


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "dusty":
        dusty_star()
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
