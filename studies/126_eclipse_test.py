"""
Study 126: eclipses against each star's own model, on the grid pilot (PLAN T1.26 (c); ``star_inference.eclipse_test``;
lab notebook A77).

Study 125's flag compares each epoch with the neighbouring visits' median, which a large-amplitude variable's own swings
confuse. Here the comparison is with the star's own Gaussian process (Alexandre, 2026-12-04: "we have a model of the
varying star"): the grid's most probable cell with its Q, s and amplitude fitted on the G epochs (study 112's
``fit_nuisances``), the LSP's best point and the stage's recorded instrument (``star_plots.with_noise``) give the covariance C on the star's epochs, and each
visit is predicted from the others (``visit_residuals``). A model fitted with the dimmings in takes them as signal, so the
fit is repeated without the epochs that stand out (|z| > 2.5), up to five times, those epochs also left out of every
prediction. A dimming is an epoch with z < −3. Then the periodic box with its veto (``eclipse_test``): the best period,
phase and duration whose box holds the most dimmings and no clearly normal epoch, against 99 shuffles of the residuals;
an eclipse if the box holds ≥ 3 dimmings at p ≤ 0.01.

Found (2026-12-04, the grid pilot's 293 fitted stars): 119 epochs below their model and 129 above (z beyond ±3);
11 stars with three or more dimmings, 17 with three or more rises; no periodic eclipse. A first version counted epochs and
shuffled them one by one, and passed four stars, two with every dimming in a single visit; counting visits and shuffling
them whole, none passes. 2032512600523519104 dims by up to ~180 ppt in 14 epochs over several visits, with no period
from 10 to 1000 d: first read as obscuration, it is a close double in Gaia's images (``scan_angle_dimming``, below).

Outputs: ``data/eclipse_test/table.csv`` (every star: its dimmings and rises beyond 3, the box, p, the verdict),
``data/eclipse_test/png/`` (each star with ≥ 3 dimmings: its residuals in time and folded on the box's period), figure
``gpe01`` (the stars' dimmings against rises, the eclipses marked), numbers ``gpe``.

**The dusty star** (``dusty_star``, Alexandre, 2026-12-04: did the dust affect its fit?): its light curve with the dimmings
marked, and its G-band likelihood profile in ν_max (x on a grid, u at the best cell, Q, s and the amplitude by maximum
likelihood) with every epoch and without the dimmings; figure ``gpe02``, numbers ``gpd``. With the dimmings the profile rises
smoothly to the grid's top (29 µHz); without them it is bumpy from 22 µHz to the top (the sampling's aliases), its
highest point at ~26 µHz and the top within one unit of log-likelihood of it, and both fall by more than five units
below 20 µHz: the epochs outside the dimmings set ν_max, the dust only smooths the profile towards the prior's edge. A ~3 M☉ star at the thermometer's L and
T_eff (log L 2.41, 5 141 K, warmer than T1's band) has ν_max ≈ 24 µHz by the scaling relation.

**The dusty star in detail** (``dusty_refit all|clean``, ``dusty_detail``; Alexandre, 2026-12-05: the light curve, the GP
fit and the likelihood in ν_max under both likelihoods, the corner plots): the grid run locally twice (run
``dusty-star-v0``, the pilot's options), with every epoch and without the 14 dimmed transits; gpe03–gpe05, numbers
``gpz``. The pipeline's outlier mixture (``mixture_fit``, the likelihood's EM in numpy) puts 12 of the 14 dimmings in its
outlier component and fits the same amplitude (15 ppt) as without them; the plain Gaussian takes them as signal (45 ppt).
The two posteriors agree (ν_max 27.0 and 27.2 µHz) and pile against the prior's top at 29 µHz; both grids stopped on
their time budget. The profile likelihoods, each grid's own best cell on a 0.1 µHz grid, are highest at the top in all
four cases: gpe02's peak at ~26 µHz came from holding Q, s and the LSP at the dimmed fit's best cell, with 0.66 µHz steps.
The dust does not set ν_max; the prior's top does.

**Not dust: a blend** (``scan_angle_dimming``, 2026-12-06; figure ``gpe06``, numbers ``gpb``): every dimming lasts one transit
(the other field's transit within 6 h is normal), 11 of 16 fall within 15° of scan angle ±90° (37 % of its transits;
p = 0.009), their reported errors are 7.8 × the star's median, and every transit carries DR4's colour-problem flag.
DR4 pairs it with a neighbour, finds two image peaks in 76 % of transits and gives it no BP − RP (study 129's labels).
2065007945079913728 does the same. The likelihood results above stand: the outlier mixture removes one-transit dimmings.

Usage: ``python studies/126_eclipse_test.py [N]`` (N: the first N stars, to try); ``python studies/126_eclipse_test.py
dusty`` (the dusty star); ``scan`` (its scan-angle dimmings); ``refit all|clean`` then ``detail`` (the dusty star in detail).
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
K_REFIT = 2.5       # epochs beyond this are left out of the model's refit (dimmings are still z < −K)


def star_residuals(stage, i, lc) -> dict:
    """The star's covariance at its best cell and its leave-one-visit-out residuals (module docstring), the model
    refitted without the epochs that stand out (|z| > ``K_REFIT`` = 2.5) until they stop changing (``ITERATIONS`` at
    most): a model fitted with the dimmings in takes them as signal, its amplitude grown until they look ordinary, and a
    threshold at 3 leaves the dimmings at −2.5σ in to keep it grown (2026-12-04, 2032512600523519104: 32 ppt at 3, …)."""
    import star_plots as sp

    from gaia_asteroseismology.star_inference.eclipse_test import visit_residuals
    s = _s112()
    d = s.grid_draws(stage, i, np.random.default_rng(0))
    st = stage["stars"]
    if "v" not in lc:                               # the noise from the stage's recorded instrument
        lc = sp.with_noise(lc, stage["attrs"], int(st["source_id"][i]), st["G"][i], st["bp_rp"][i])
    g = lc["band"] == 0
    t, y = lc["t"][g], lc["y"][g]
    out = np.zeros(t.size, bool)
    for _ in range(ITERATIONS):
        keep = {k: (v[g][~out] if k != "band" else v[g][~out]) for k, v in lc.items()}
        fit = s.fit_nuisances(keep, *d["best"], d["lsp_best"])
        k_t, k_l = s.kernels(fit["z"], t)
        c = fit["amplitude"] ** 2 * s.lag_matrix(k_t, t, t) + s.lag_matrix(k_l, t, t) + np.diag(lc["v"][g])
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
    print(f"{sid}: {row['dips']} dimmings, {row['rises']} rises; box {row['score']} at P {row['period']:.1f} d, "
          f"p {row['p']:.3f}{', ECLIPSE' if row['eclipse'] else ''}", flush=True)
    return row


def figure(r, e, sid, path):
    """The residuals in time and folded on the box's period, the box shaded."""
    import matplotlib.pyplot as plt
    t, y, z = r["t"], r["y"], r["z"]
    with ps.style():
        fig, axs = plt.subplots(2, 1, figsize=(ps.WIDTH, 0.8 * ps.WIDTH))
        dimming = z < -K
        axs[0].plot(ps.bjd(t), 1e3 * y, "o", ms=3, color="0.5")
        axs[0].plot(ps.bjd(t[dimming]), 1e3 * y[dimming], "o", ms=5, color=ps.COLOURS[3], label=r"dimmed epochs ($z<-3$)")
        axs[0].set_xlabel(r"BJD$_{\rm TCB}-2\,450\,000$")
        axs[0].set_ylabel(r"$\Delta F/F$ [ppt]")
        axs[0].legend(frameon=False)
        axs[0].set_title(f"Gaia DR4 {sid}")
        if np.isfinite(e["period"]):
            ph = ((t / e["period"]) - e["phase"]) % 1.0
            axs[1].axvspan(0, e["duration"], color=ps.COLOURS[3], alpha=0.15, lw=0)
            axs[1].plot(ph, z, "o", ms=3, color="0.5")
            axs[1].plot(ph[dimming], z[dimming], "o", ms=5, color=ps.COLOURS[3])
            axs[1].set_xlabel(f"Phase at {e['period']:.1f} d (box {e['score']} dimmings, p {e['p']:.2f})")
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
        ps.save(fig, "gpe01_dimming_rises.pdf", write)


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
DUSTY_LOG_L, DUSTY_TEFF = 2.41, 5141.0         # thermometer v5 (the DR4 book's dusty-star subsection)


def expected_numax(mass: float) -> float:
    """ν_max (µHz) by the scaling relation, ν_max,☉ M (T_eff/T_☉)^3.5 / L, at the dusty star's L and T_eff."""
    return 3090.0 * mass * (DUSTY_TEFF / 5777.0) ** 3.5 / 10 ** DUSTY_LOG_L


def numax_profile(lc, d, keep, nu_grid):
    """The G-band log-likelihood against ν_max (µHz) on the epochs ``keep``: u and the LSP at the grid's best cell, Q, s
    and the amplitude by maximum likelihood (Q and s at the best cell, the amplitude at each ν_max)."""
    from scipy.optimize import minimize_scalar

    from gaia_asteroseismology.conventions import microhertz_to_per_day
    s = _s112()
    g = lc["band"] == 0
    part = {k: v[g][keep] for k, v in lc.items()}
    fit = s.fit_nuisances(part, *d["best"], d["lsp_best"])
    t, y = part["t"], part["y"] - part["y"].mean()
    noise = np.diag(part["v"])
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


MEAN_PRIOR = 0.1 ** 2      # the G offset's prior variance (fractional flux²), marginalised as the likelihood's columns


def _log_t1(x, var):
    return -np.log(np.pi) - 0.5 * np.log(var) - np.log1p(x * x / var)


def mixture_fit(kt, kl, part, amplitude, outliers: bool = True, iters: int = 60, tol: float = 1e-4) -> dict:
    """The likelihood's outlier EM in numpy (``star_likelihood._fit_core``) on one star's G rows at one covariance:
    u_j from (γ_j, κ_j) by 1/u = (1−γ)/v + γκ/(v+o²); the leave-one-out residual r_j and its signal variance w_j;
    γ_j = ε t₁(r; w+v+o²) / [(1−ε) N(r; w+v) + ε t₁], κ_j = 2/(1 + r²/(w+v+o²)); the offset marginalised with prior
    variance ``MEAN_PRIOR``. Returns u, γ and the swapped log-likelihood (the Gaussian marginal at u plus
    Σ [log mixture − log N(r; w+u)]); ``outliers=False``: the plain Gaussian (u = v)."""
    y, v, o2, eps = part["y"], part["v"], part["o2"], part["eps"]
    s = amplitude ** 2 * kt + kl + MEAN_PRIOR
    g, k = np.zeros_like(v), np.ones_like(v)
    for _ in range(iters if outliers else 1):
        u = v if not outliers else 1.0 / ((1 - g) / v + g * k / (v + o2))
        ci = np.linalg.inv(s + np.diag(u))
        a, d = ci @ y, np.diag(ci)
        r, w = a / d, np.maximum(1.0 / d - u, 0.0)
        good = np.log1p(-eps) - 0.5 * (np.log(2 * np.pi * (w + v)) + r * r / (w + v))
        bad = np.log(eps) + _log_t1(r, w + v + o2)
        mix = np.logaddexp(good, bad)
        g_new, k_new = np.exp(bad - mix), 2.0 / (1.0 + r * r / (w + v + o2))
        done = np.max(np.abs(g_new - g)) < tol
        g, k = g_new, k_new
        if done or not outliers:
            break
    sign, logdet = np.linalg.slogdet(s + np.diag(u))
    gauss = -0.5 * (y @ a + logdet + y.size * np.log(2 * np.pi))
    if not outliers:
        return {"u": u, "gamma": np.zeros_like(v), "log_l": gauss, "r": r, "w": w}
    swap = gauss + np.sum(mix + 0.5 * (np.log(2 * np.pi * (w + u)) + r * r / (w + u)))
    return {"u": u, "gamma": g, "log_l": swap, "r": r, "w": w}


def numax_profiles(lc, z_best, keep, nu_grid) -> dict:
    """The G-band log-likelihood against ν_max (µHz) on the epochs ``keep``, under the plain Gaussian and under the
    likelihood's outlier mixture: the other parameters at ``z_best`` (a grid's best cell, Q and s fitted there), the
    amplitude by maximum likelihood at each ν_max (on a log grid, then refined)."""
    from gaia_asteroseismology.conventions import microhertz_to_per_day
    s = _s112()
    g = lc["band"] == 0
    part = {k: v[g][keep] for k, v in lc.items()}
    part["y"] = part["y"] - np.median(part["y"])
    t = part["t"]
    out = {"gauss": [], "mixture": []}
    for nu in nu_grid:
        z = z_best.copy()
        z[0] = np.log10(microhertz_to_per_day(nu))
        k_t, k_l = s.kernels(z, t)
        kt, kl = s.lag_matrix(k_t, t, t), s.lag_matrix(k_l, t, t)
        for name, mixed in (("gauss", False), ("mixture", True)):
            amps = np.geomspace(1e-3, 0.2, 18)
            ll = np.array([mixture_fit(kt, kl, part, a, mixed)["log_l"] for a in amps])
            j = int(np.argmax(ll))
            fine = np.geomspace(amps[max(j - 1, 0)], amps[min(j + 1, amps.size - 1)], 9)
            out[name].append(max(mixture_fit(kt, kl, part, a, mixed)["log_l"] for a in fine))
    return {k: np.array(v) for k, v in out.items()}


def mixture_predict(part, fit, t_star, outliers: bool = True) -> dict:
    """The signal's conditional mean and sd at ``t_star`` (study 112's ``predict``) with each row's noise the EM's
    effective variance u_j (``mixture_fit``), the amplitude refitted under that likelihood and the offset its weighted
    estimate; also γ and the amplitude."""
    s = _s112()
    t = part["t"]
    k_t, k_l = s.kernels(fit["z"], t)
    kt, kl = s.lag_matrix(k_t, t, t), s.lag_matrix(k_l, t, t)
    y0 = part["y"] - np.median(part["y"])
    py = {**part, "y": y0}
    amps = np.geomspace(1e-3, 0.2, 40)                 # the amplitude refitted under this likelihood
    amp = float(amps[int(np.argmax([mixture_fit(kt, kl, py, a, outliers)["log_l"] for a in amps]))])
    fit = {**fit, "amplitude": amp}
    em = mixture_fit(kt, kl, py, amp, outliers)
    c = amp ** 2 * kt + kl + np.diag(em["u"])
    ci1 = np.linalg.solve(c, np.ones_like(y0))
    m = float(ci1 @ y0 / ci1.sum()) + np.median(part["y"])
    p = s.predict({**part, "v": em["u"]}, {**fit, "mean": m}, t_star)
    return {**p, "offset": m, "gamma": em["gamma"], "amplitude": amp}


def dusty_star(write: bool = True) -> dict:
    """The dusty star's light curve and ν_max profile with and without its dimmings (module docstring)."""
    import matplotlib.pyplot as plt
    import star_plots as sp

    from gaia_asteroseismology.conventions import per_day_to_microhertz
    from gaia_asteroseismology.star_inference import star_stage as ss
    s = _s112()
    stage = ss.read(s.STARS)
    st = stage["stars"]
    i = int(np.flatnonzero(np.asarray(st["source_id"]) == DUSTY)[0])
    lc = sp.with_noise(sp.read_light_curve(s.PILOT / "pilot.h5", DUSTY), stage["attrs"], DUSTY, st["G"][i],
                       st["bp_rp"][i])
    r = star_residuals(stage, i, lc)
    dimming = np.nan_to_num(r["z"]) < -K
    d = s.grid_draws(stage, i, np.random.default_rng(0))
    top = float(per_day_to_microhertz(10 ** d["cells"]["x_hi"].max()))
    nu = np.linspace(10.0, top, 30)
    every = numax_profile(lc, d, np.ones(dimming.size, bool), nu)
    clean = numax_profile(lc, d, ~dimming, nu)
    q = [float(per_day_to_microhertz(10 ** float(st[f"numax_{k}"][i]))) for k in ("16", "50", "84")]   # stored: log₁₀ d⁻¹
    scaling = expected_numax(3.0)
    with ps.style():
        fig, axs = plt.subplots(1, 2, figsize=(ps.WIDTH, 0.5 * ps.WIDTH), gridspec_kw={"width_ratios": [1.3, 1]})
        axs[0].plot(ps.bjd(r["t"]), 1e3 * r["y"], "o", ms=3, color="0.5")
        axs[0].plot(ps.bjd(r["t"][dimming]), 1e3 * r["y"][dimming], "o", ms=5, color=ps.COLOURS[3], label="dimmed epochs")
        axs[0].set_xlabel(r"BJD$_{\rm TCB}-2\,450\,000$")
        axs[0].set_ylabel(r"$\Delta F/F$ [ppt]")
        axs[0].legend(frameon=False)
        axs[1].axvspan(q[0], q[2], color="0.85", lw=0, label="grid 68\\,\\%")
        axs[1].plot(nu, every - every.max(), color=ps.COLOURS[3], label="all epochs")
        axs[1].plot(nu, clean - clean.max(), color=ps.COLOURS[0], label="dimmings removed")
        axs[1].axvline(scaling, color="k", ls=":", lw=1, label=r"scaling, 3\,M$_\odot$")
        axs[1].set_ylim(-12, 1)
        axs[1].set_xlabel(r"$\nu_{\max}$ [$\mu$Hz]")
        axs[1].set_ylabel(r"$\Delta\log L$")
        axs[1].legend(frameon=False, fontsize="small", loc="upper left")
        axs[0].set_title(f"Gaia DR4 {DUSTY}")
        fig.tight_layout()
        ps.save(fig, "gpe02_dusty_star.pdf", write)
    nums = {"gpdDips": str(int(dimming.sum())), "gpdDeepest": f"{-1e3 * r['y'][dimming].min():.0f}",
            "gpdNumax": f"{q[1]:.1f}", "gpdNumaxLo": f"{q[0]:.1f}", "gpdNumaxHi": f"{q[2]:.1f}",
            "gpdPeakAll": f"{nu[np.argmax(every)]:.1f}", "gpdPeakClean": f"{nu[np.argmax(clean)]:.1f}",
            "gpdTop": f"{top:.0f}", "gpdScaling": f"{scaling:.0f}",
            "gpdDropAtPeak": f"{clean.max() - clean[np.argmax(every)]:.1f}"}
    print(nums)
    if write:
        support.replace_numbers("gpd", nums)
    return nums

DUSTY_RUN = "dusty-star-v0"                 # local: the dusty star's grid with and without its dimmings (2026-12-05)
DUSTY_STAGE = {"lsp_bands": 8, "max_minutes": 60.0, "star_minutes": 120.0, "task_minutes": 240.0, "method": "grid",
               "blend_prior": "fixed", "prior": "t1-dr4"}       # the grid pilot's stage, four times its budget


def _dimming_transits(stage, i, lc, pilot) -> np.ndarray:
    """The transit ids of the dusty star's G epochs below its model (z < −3), every band's row of those transits."""
    import h5py
    r = star_residuals(stage, i, lc)
    dimmed_t = r["t"][np.nan_to_num(r["z"]) < -K]
    with h5py.File(pilot) as h:
        src = h["sources/source_id"][()]
        k = int(np.flatnonzero(src == DUSTY)[0])
        s, n = int(h["sources/start"][k]), int(h["sources/count"][k])
        t, tid = h["lightcurves/time"][s:s + n], h["lightcurves/transit_id"][s:s + n]
    return np.unique(tid[np.isin(t, dimmed_t)])


def write_one_star(src_path, out_path, source_id: int, drop_transits=()):
    """A light-curve file with one star, the rows of ``drop_transits`` left out (same schema and attributes)."""
    import h5py
    with h5py.File(src_path) as h:
        src = h["sources/source_id"][()]
        k = int(np.flatnonzero(src == source_id)[0])
        s, n = int(h["sources/start"][k]), int(h["sources/count"][k])
        keep = ~np.isin(h["lightcurves/transit_id"][s:s + n], np.asarray(drop_transits, np.int64))
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(out_path, "w") as o:
            o.attrs.update(dict(h.attrs))
            for name in h["sources"]:
                v = h[f"sources/{name}"][k:k + 1]
                if name == "start":
                    v = np.zeros(1, np.int64)
                elif name == "count":
                    v = np.array([int(keep.sum())], np.int64)
                o[f"sources/{name}"] = v
            for name in h["lightcurves"]:
                o[f"lightcurves/{name}"] = h[f"lightcurves/{name}"][s:s + n][keep]
            for grp in ("cleaning", "cleaning_sources"):
                for name in h[grp]:
                    o[f"{grp}/{name}"] = h[f"{grp}/{name}"][()][:0]


def dusty_refit(which: str) -> dict:
    """The grid stage on the dusty star alone, with every epoch (``all``) or without its dimmed transits (``clean``),
    locally under ``data/runs/dusty-star-v0`` with the grid pilot's instrument and prior (``DUSTY_STAGE``)."""
    import star_plots as sp

    from gaia_asteroseismology.star_inference import star_stage as ss
    from gaia_asteroseismology.tasks.runner import execute
    s = _s112()
    root = support.DATA / "runs"
    pilot = s.PILOT / "pilot.h5"
    stage = ss.read(s.STARS)
    i = int(np.flatnonzero(np.asarray(stage["stars"]["source_id"]) == DUSTY)[0])
    drop = _dimming_transits(stage, i, sp.read_light_curve(pilot, DUSTY), pilot) if which == "clean" else ()
    lc_rel = f"{DUSTY_RUN}/lc/{which}.h5"
    write_one_star(pilot, root / lc_rel, DUSTY, drop)
    print(f"{which}: {len(drop)} transits dropped", flush=True)
    import dr4_inputs
    opts = {**DUSTY_STAGE, "lightcurves": lc_rel, "instrument": dr4_inputs.inputs_of("dr4-grid-pilot-v0")["instrument"]}
    return execute("star-stage", run=DUSTY_RUN, stage=which, index=0, count=1, output_root=root / DUSTY_RUN, options=opts,
                   force=True)



def dusty_detail(write: bool = True, reuse: bool = True) -> dict:
    """The dusty star in detail, from the two local grids (``dusty_refit``): gpe03, its light curve with the Gaussian
    process's prediction (mean and 1σ; each grid's best cell, the amplitude refitted under each likelihood) under the
    plain Gaussian with every epoch, under the likelihood's outlier mixture with every epoch (``mixture_predict``), and
    under the mixture without the dimmings, the whole span and two zooms on dimmed visits; gpe04, ν_max's marginal posterior
    from each grid's cells (the actual likelihood with its outlier mixture, times the prior) beside the profile
    likelihoods in ν_max under both likelihoods (``numax_profiles``); gpe05, the two posteriors' corner plot overlaid
    (ν_max, u, and the LSP's σ_L, ν_L, Q_L; Q, s and the amplitude are profiled inside each cell). Numbers ``gpz``."""
    import corner
    import matplotlib.pyplot as plt
    import star_plots as sp

    from gaia_asteroseismology.conventions import per_day_to_microhertz as uhz
    from gaia_asteroseismology.star_inference import star_stage as ss
    s = _s112()
    base = ss.read(s.STARS)
    i0 = int(np.flatnonzero(np.asarray(base["stars"]["source_id"]) == DUSTY)[0])
    bs = base["stars"]
    lc = sp.with_noise(sp.read_light_curve(s.PILOT / "pilot.h5", DUSTY), base["attrs"], DUSTY, bs["G"][i0],
                       bs["bp_rp"][i0])
    r = star_residuals(base, i0, lc)
    dimming = np.nan_to_num(r["z"]) < -K
    g = lc["band"] == 0
    runs = support.DATA / "runs" / DUSTY_RUN
    keeps = {"all": np.ones(dimming.size, bool), "clean": ~dimming}
    fits, draws, quant, top_nu = {}, {}, {}, 0.0
    rng = np.random.default_rng(0)
    for which, keep in keeps.items():
        st = ss.read(runs / which / "shard_0000.h5")
        d = s.grid_draws(st, 0, rng)
        part = {k: v[g][keep] for k, v in lc.items()}
        fits[which] = (part, s.fit_nuisances(part, *d["best"], d["lsp_best"]))
        nu = uhz(10 ** d["x"])
        draws[which] = np.column_stack([nu, d["u"], d["lsp"]])
        quant[which] = np.percentile(nu, [16, 50, 84])
        status = np.asarray(st["stars"]["status"])[0]
        quant[which + "_status"] = status.decode() if isinstance(status, bytes) else str(status)
        top_nu = max(top_nu, float(uhz(10 ** d["cells"]["x_hi"].max())))
    curves = {"gauss-all": ("all", False, ps.COLOURS[3], "Gaussian, every epoch"),
              "mix-all": ("all", True, ps.COLOURS[1], "with outliers, every epoch"),
              "mix-clean": ("clean", True, ps.COLOURS[0], "with outliers, no dimmings")}
    t, y = r["t"], r["y"]
    span = np.linspace(t.min() - 5, t.max() + 5, 3000)
    v = np.unique(np.round(t[dimming] / 2.0))                       # dimmed visits (2-day bins)
    zooms = [(2.0 * c - 40, 2.0 * c + 40) for c in v[:: max(1, len(v) // 2)][:2]]
    preds = {}
    for key, (which, mixed, _, _) in curves.items():
        part, fit = fits[which]
        preds[key] = {(lo, hi): mixture_predict(part, fit, np.linspace(lo, hi, 1500), mixed)
                      for lo, hi in [(span[0], span[-1])] + zooms}
    gamma = preds["mix-all"][(span[0], span[-1])]["gamma"]
    with ps.style():
        fig = plt.figure(figsize=(ps.WIDTH, 0.85 * ps.WIDTH))
        top = fig.add_subplot(2, 1, 1)
        bottom = [fig.add_subplot(2, 2, 3), fig.add_subplot(2, 2, 4)]
        for ax, (lo, hi) in [(top, (span[0], span[-1]))] + list(zip(bottom, zooms, strict=False)):
            tt = np.linspace(lo, hi, 1500)
            for key, (_, _, colour, label) in curves.items():
                p = preds[key][(lo, hi)]
                m = p["offset"] + p["mean"]
                ax.fill_between(ps.bjd(tt), 1e3 * (m - p["sd"]), 1e3 * (m + p["sd"]), color=colour, alpha=0.15, lw=0)
                ax.plot(ps.bjd(tt), 1e3 * m, color=colour, lw=1.3, label=label if ax is top else None)
            sel = (t >= lo) & (t <= hi)
            ax.plot(ps.bjd(t[sel & ~dimming]), 1e3 * y[sel & ~dimming], "o", ms=3, color="0.3")
            ax.plot(ps.bjd(t[sel & dimming]), 1e3 * y[sel & dimming], "o", ms=5, mfc="none", color="k",
                    label="dimmed epochs" if ax is top else None)
            ax.set_xlim(ps.bjd(lo), ps.bjd(hi))
            ax.set_xlabel(r"BJD$_{\rm TCB}-2\,450\,000$")
        top.set_ylabel(r"$\Delta F/F$ [ppt]")
        bottom[0].set_ylabel(r"$\Delta F/F$ [ppt]")
        top.legend(frameon=False, ncol=2, fontsize="small", loc="lower center", bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout()
        ps.save(fig, "gpe03_dusty_light_curve.pdf", write)

        nu_grid = np.round(np.arange(10.0, 29.05, 0.1), 2)
        cache = OUT / "dusty_profiles.npz"
        if reuse and cache.exists() and np.array_equal(np.load(cache)["nu"], nu_grid):
            z = np.load(cache)
            prof = {w: {n: z[f"{w}_{n}"] for n in ("gauss", "mixture")} for w in keeps}
        else:
            prof = {w: numax_profiles(lc, fits[w][1]["z"], keep, nu_grid) for w, keep in keeps.items()}
        colours = {"all": ps.COLOURS[3], "clean": ps.COLOURS[0]}
        labels = {"all": "every epoch", "clean": "without the dimmings"}
        expected = {m: expected_numax(m) for m in (2.0, 3.0, 4.0)}
        fig, axs = plt.subplots(1, 3, figsize=(ps.WIDTH, 0.42 * ps.WIDTH), sharex=True)
        bins = np.linspace(5, 30, 51)
        for which in ("all", "clean"):
            axs[0].hist(draws[which][:, 0], bins=bins, density=True, histtype="step", lw=2, color=colours[which],
                        label=labels[which])
            for name, ls in (("gauss", "-"), ("mixture", "--")):
                pl = prof[which][name]
                axs[1].plot(nu_grid, pl - pl.max(), color=colours[which], lw=1.5, ls=ls)
        for name, ls in (("gauss", "-"), ("mixture", "--")):     # what the dimmed epochs cost at each ν_max
            axs[2].plot(nu_grid, prof["all"][name] - prof["clean"][name], color="k", lw=1.5, ls=ls,
                        label="Gaussian" if name == "gauss" else "with outliers")
        for ax in axs:
            ax.axvspan(expected[2.0], min(expected[4.0], 30), color="0.85", lw=0, zorder=0)
            ax.axvline(expected[3.0], color="k", lw=1)
            ax.axvline(top_nu, color="0.5", lw=1, ls=":")
        axs[1].set_ylim(-12, 1)
        axs[0].set(xlabel=r"$\nu_{\max}$ [$\mu$Hz]", ylabel="Posterior density", title="Posterior")
        axs[1].set(xlabel=r"$\nu_{\max}$ [$\mu$Hz]", ylabel=r"$\ln L - \max\ln L$", title="Profile likelihood")
        axs[2].set(xlabel=r"$\nu_{\max}$ [$\mu$Hz]", ylabel=r"$\Delta\ln L$",
                   title="What the dimmings cost")
        axs[0].set_xlim(8, 31)
        axs[0].legend(frameon=False, fontsize="small", loc="upper left", bbox_to_anchor=(-0.02, 1.0))
        axs[2].legend(frameon=False, fontsize="small", loc="lower right")
        fig.tight_layout()
        ps.save(fig, "gpe04_dusty_numax_likelihood.pdf", write)

        names = [r"$\nu_{\max}$ [$\mu$Hz]", r"$u$", r"$\log_{10}\sigma_L$", r"$\log_{10}\nu_L$", r"$\log_{10}Q_L$"]
        fig = corner.corner(draws["all"], labels=names, color=colours["all"], bins=30, smooth=1.0,
                            truths=[expected[3.0], None, None, None, None], truth_color="k",
                            plot_datapoints=False, plot_density=False, levels=(0.39, 0.86), hist_kwargs={"density": True})
        corner.corner(draws["clean"], fig=fig, color=colours["clean"], bins=30, smooth=1.0, plot_datapoints=False,
                      plot_density=False, levels=(0.39, 0.86), hist_kwargs={"density": True})
        fig.legend(handles=[plt.Line2D([], [], color=colours[w], lw=2, label=labels[w]) for w in ("all", "clean")],
                   loc="upper right", frameon=False, fontsize=14)
        ps.save(fig, "gpe05_dusty_corner.pdf", write)

    def peaks(pl):                       # local maxima within 3 of the best, highest first
        i = [k for k in range(1, pl.size - 1) if pl[k] >= pl[k - 1] and pl[k] >= pl[k + 1] and pl[k] > pl.max() - 3]
        if pl[-1] > pl[-2] and pl[-1] > pl.max() - 3:
            i.append(pl.size - 1)
        return sorted(i, key=lambda k: -pl[k])

    nums = {"gpzAllLo": f"{quant['all'][0]:.1f}", "gpzAll": f"{quant['all'][1]:.1f}", "gpzAllHi": f"{quant['all'][2]:.1f}",
            "gpzCleanLo": f"{quant['clean'][0]:.1f}", "gpzClean": f"{quant['clean'][1]:.1f}",
            "gpzCleanHi": f"{quant['clean'][2]:.1f}", "gpzAllStatus": quant["all_status"],
            "gpzCleanStatus": quant["clean_status"], "gpzTop": f"{top_nu:.0f}",
            "gpzDipsDown": str(int(np.sum(gamma[dimming] > 0.5))), "gpzDips": str(int(dimming.sum())),
            "gpzOthersDown": str(int(np.sum(gamma[~dimming] > 0.5))),
            "gpzAmpGauss": f"{1e3 * preds['gauss-all'][(span[0], span[-1])]['amplitude']:.0f}",
            "gpzAmpMix": f"{1e3 * preds['mix-all'][(span[0], span[-1])]['amplitude']:.0f}",
            "gpzAmpClean": f"{1e3 * preds['mix-clean'][(span[0], span[-1])]['amplitude']:.0f}"}
    mid = (nu_grid >= 15) & (nu_grid <= nu_grid[-1])
    for name, tag in (("gauss", "Gauss"), ("mixture", "Mix")):
        cost = prof["all"][name] - prof["clean"][name]
        nums[f"gpzCost{tag}"] = f"{-np.median(cost[mid]):.0f}"
        nums[f"gpzCost{tag}Range"] = f"{np.ptp(cost[mid]):.1f}"
        nums[f"gpzCost{tag}Twelve"] = f"{-cost[np.argmin(np.abs(nu_grid - 12))]:.0f}"
    nums["gpzExpectedTwo"], nums["gpzExpected"], nums["gpzExpectedFour"] = (f"{expected[m]:.0f}" for m in (2.0, 3.0, 4.0))
    for which in ("all", "clean"):
        for name in ("gauss", "mixture"):
            pl = prof[which][name]
            pk = peaks(pl)
            tag = "gpzProf" + which.capitalize() + ("Gauss" if name == "gauss" else "Mix")
            nums[tag] = f"{nu_grid[pk[0]]:.1f}"
            nums[tag + "Second"] = f"{nu_grid[pk[1]]:.1f}" if len(pk) > 1 else "none"
            nums[tag + "SecondDrop"] = f"{pl[pk[0]] - pl[pk[1]]:.1f}" if len(pk) > 1 else "none"
            nums[tag + "AtTop"] = f"{pl.max() - pl[-1]:.1f}"
            nums[tag + "AtTwenty"] = f"{pl.max() - pl[np.argmin(np.abs(nu_grid - 20))]:.1f}"
    print(nums)
    if write:
        support.replace_numbers("gpz", nums)
        np.savez(OUT / "dusty_profiles.npz", nu=nu_grid, **{f"{w}_{n}": prof[w][n] for w in prof for n in prof[w]})
    return nums


SCAN_TWIN = 2065007945079913728                 # the second star whose dimmings follow the scan angle (2026-12-05)
NEAR_DEG = 15.0                                 # "near ψ = ±90°": within this many degrees


def scan_angle_dimming(write: bool = True) -> dict:
    """The dusty star's dimmings are an artefact of Gaia's images (2026-12-05): for it and ``SCAN_TWIN``, each G epoch
    against the star's median (ΔF/F), the dimmings (below −40 ppt), the scan angle ψ of each, its reported error against
    the star's median, and whether the other field's transit of the same visit (within 6 h) is normal. Binomial test:
    the dimmings' share within ``NEAR_DEG`` of ψ = ±90° against all its epochs'. Figure gpe06 (ΔF/F against ψ), numbers
    ``gpb``."""
    import h5py
    import matplotlib.pyplot as plt
    from scipy.stats import binomtest
    s = _s112()
    nums, data = {}, {}
    with h5py.File(s.PILOT / "pilot.h5") as h:
        r = h["lightcurves"]
        cols = {k: r[k][:] for k in ("source_id", "band", "time", "value", "error", "psi", "fov", "flag")}
    g = cols["band"] == 0
    for tag, sid in (("Dusty", DUSTY), ("Twin", SCAN_TWIN)):
        m = g & (cols["source_id"] == sid)
        o = np.argsort(cols["time"][m])
        t, v, e = cols["time"][m][o], cols["value"][m][o], cols["error"][m][o]
        psi, fl = np.degrees(cols["psi"][m][o]), cols["flag"][m][o]
        y, ee = v / np.median(v) - 1.0, e / v
        dimming = y < -0.04
        near = np.abs(np.mod(psi, 180.0) - 90.0) < NEAR_DEG
        mate_ok = 0
        for j in np.flatnonzero(dimming):
            other = (np.abs(t - t[j]) < 0.25) & ~dimming & (np.arange(t.size) != j)
            mate_ok += int(other.any())
        p = binomtest(int((dimming & near).sum()), int(dimming.sum()), float(near.mean()), alternative="greater").pvalue
        data[tag] = (psi, y, dimming)
        nums.update({f"gpb{tag}Epochs": str(t.size), f"gpb{tag}Dips": str(int(dimming.sum())),
                     f"gpb{tag}DipsNear": str(int((dimming & near).sum())), f"gpb{tag}NearShare": f"{100 * near.mean():.0f}",
                     f"gpb{tag}P": f"{p:.3f}", f"gpb{tag}ErrRatio": f"{np.median(ee[dimming]) / np.median(ee):.1f}",
                     f"gpb{tag}MateNormal": str(mate_ok),
                     f"gpb{tag}ColourFlagShare": f"{100 * np.mean((fl & 128) > 0):.0f}"})
    nums["gpbColourFlagStars"] = str(int(len(np.unique(cols["source_id"][g & ((cols["flag"] & 128) > 0)]))))
    nums["gpbPilotStars"] = str(int(len(np.unique(cols["source_id"][g]))))
    nums["gpbNearDeg"] = f"{NEAR_DEG:.0f}"
    with ps.style():
        fig, axs = plt.subplots(1, 2, figsize=(ps.WIDTH, 0.4 * ps.WIDTH), sharey=True)
        for ax, (tag, sid) in zip(axs, (("Dusty", DUSTY), ("Twin", SCAN_TWIN)), strict=True):
            psi, y, dimming = data[tag]
            for c in (-90.0, 90.0):
                ax.axvspan(c - NEAR_DEG, c + NEAR_DEG, color="0.9", lw=0, zorder=0)
            ax.plot(psi[~dimming], 1e3 * y[~dimming], "o", ms=3, color="0.4")
            ax.plot(psi[dimming], 1e3 * y[dimming], "o", ms=5, color=ps.COLOURS[3])
            ax.set(xlim=(-180, 180), xticks=(-180, -90, 0, 90, 180), xlabel=r"Scan angle $\psi$ [deg]",
                   title=f"Gaia DR4 {sid}")
        axs[0].set_ylabel(r"$\Delta F/F$ [ppt]")
        fig.tight_layout()
        ps.save(fig, "gpe06_scan_angle_dimming.pdf", write)
    print(nums)
    if write:
        support.replace_numbers("gpb", nums)
    return nums


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "dusty":
        dusty_star()
    elif len(sys.argv) > 1 and sys.argv[1] == "detail":
        dusty_detail()
    elif len(sys.argv) > 1 and sys.argv[1] == "scan":
        scan_angle_dimming()
    elif len(sys.argv) > 2 and sys.argv[1] == "refit":
        print(dusty_refit(sys.argv[2]))
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
