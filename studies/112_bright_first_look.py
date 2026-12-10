"""
Study 112: the bright pilot's first posteriors on DR4, star by star (2026-12-03): every star the grid has finished,
its G light curve with the Gaussian process's prediction, its periodogram with the model's, and its posterior's corner
plot, one PNG a star to scan.

The grid run (``dr4-bright-grid-v0``, study 83) stores, per star, cells over (x, u) = (log₁₀ ν_max, log₁₀ ν_max/Δν) [log₁₀
d⁻¹] with their posterior mass, and the LSP's weighted points (log₁₀ σ_L, log₁₀ ν_L, log₁₀ Q_L); the mode quality Q, the
mixing s and the amplitude A are integrated out per cell and not stored. So:

    draws        a cell drawn ∝ its mass, (x, u) uniform within it; the LSP drawn from its weights (independently)
    GP           at the most probable cell's centre and the LSP's best point: Q (6 nodes over the prior's [0.5, 10⁴],
                 log-spaced), s (4 nodes on [0, 1]) and A chosen by maximum likelihood on the star's own G epochs,
                 noise from the stage's recorded instrument (``star_plots.with_noise``); the prediction is the conditional mean and standard deviation of
                 the signal (template + LSP) given the G epochs:
                     m(t*) = K*ᵀ (K + N)⁻¹ y,     v(t*) = k(0) − diag(K*ᵀ (K + N)⁻¹ K*)
    expected     ν_max,exp = 3090 µHz × 1.2 (T_eff / 5772 K)^3.5 / (L / L☉), the pilot's (L, T_eff) (v1's thermometer),
                 1.2 M☉ assumed

An approximation for the eye, like ``star_plots``: one band, no band offsets, outliers or blend terms. The common-dimming
windows (``observations.common_dimming``) are shaded: this run kept their epochs.

Outputs: ``data/bright_first_look/png/NNN_<source_id>.png`` ordered by log₁₀(ν_max / ν_max,exp), lowest first, and
``data/bright_first_look/index.csv``. Reads the partial merge ``data/runs/dr4-bright-grid-v0/merge_partial/stars.h5``
and the pilot's ``pilot.h5`` and ``pilot.npz``.

Another grid run: ``FIRST_LOOK_RUN=<run>`` (2026-12-04: ``dr4-grid-pilot-v0``, its partly fetched ``stars/`` merged
into ``merge_partial/`` at each call, written to ``data/first_look_<run>/``).

Usage: ``python studies/112_bright_first_look.py [N]`` (N: only the first N stars, to try); for the grid pilot,
``FIRST_LOOK_RUN=dr4-grid-pilot-v0 python studies/112_bright_first_look.py --numbers`` writes its numbers ``gpf``
(``grid_pilot_numbers``).

Reference: the DR4 runbook (design/dr4_runbook.md), the bright grid's first look.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402
import study_support as support  # noqa: E402

RUN_NAME = os.environ.get("FIRST_LOOK_RUN", "dr4-bright-grid-v0")
RUN = support.DATA / "runs" / RUN_NAME
STARS = RUN / "merge_partial" / "stars.h5"
PILOT = RUN / "pilot"
OUT = support.DATA / ("bright_first_look" if RUN_NAME == "dr4-bright-grid-v0" else f"first_look_{RUN_NAME}")
N_DRAWS = 20000
Q_NODES = np.geomspace(0.5, 1e4, 6)
S_NODES = np.linspace(0.0, 1.0, 4)
WORKERS = 6
NUMAX_SUN, TEFF_SUN, MASS = 3090.0, 5772.0, 1.2


def uhz(log_per_day):
    from gaia_asteroseismology.conventions import per_day_to_microhertz
    return per_day_to_microhertz(10 ** np.asarray(log_per_day, float))


def expected_numax(lum, teff):
    return NUMAX_SUN * MASS * (np.asarray(teff) / TEFF_SUN) ** 3.5 / np.asarray(lum)


def grid_draws(stage, i, rng) -> dict:
    """Draws of one grid star from its cells (∝ mass, uniform within) and its LSP points (module docstring)."""
    from gaia_asteroseismology.star_inference import star_stage as ss
    c = ss.star_cells(stage, i)
    lm = c["log_mass"]
    p = np.exp(lm - np.max(lm))
    k = rng.choice(lm.size, N_DRAWS, p=p / p.sum())
    x = c["x_lo"][k] + (c["x_hi"][k] - c["x_lo"][k]) * rng.random(N_DRAWS)
    u = c["u_lo"][k] + (c["u_hi"][k] - c["u_lo"][k]) * rng.random(N_DRAWS)
    st = stage["stars"]
    s0, n = int(st["lsp_start"][i]), int(st["lsp_count"][i])
    lz = np.asarray(stage["lsp"]["z"][s0:s0 + n], float)
    lw = np.asarray(stage["lsp"]["log_weights"][s0:s0 + n], float)
    pw = np.exp(lw - np.max(lw))
    j = rng.choice(n, N_DRAWS, p=pw / pw.sum())
    best = int(np.argmax(lm))
    return {"x": x, "u": u, "lsp": lz[j],
            "best": ((c["x_lo"][best] + c["x_hi"][best]) / 2, (c["u_lo"][best] + c["u_hi"][best]) / 2),
            "lsp_best": lz[int(np.argmax(lw))], "cells": c}


def kernels(z, t):
    """The template's kernel (unit amplitude) and the LSP's on |t_i − t_j|, from z = (x, u, log₁₀ Q, s, LSP …)."""
    from gaia_asteroseismology.amortized.importance_terms import theta_of_z
    from gaia_asteroseismology.star_inference.signal_models import NestedTemplate, sho_term
    th = theta_of_z(np.asarray(z, float)[None])[0]
    return NestedTemplate().kernel(tuple(th[:4]), 1.0), sho_term(th[4], th[5], th[6])


def lag_matrix(kernel, a, b):
    from gaia_asteroseismology.star_inference.signal_models import kernel_values
    tau = np.abs(a[:, None] - b[None, :])
    return np.asarray(kernel_values(kernel, tau.ravel())).reshape(tau.shape)


def fit_nuisances(lc, x, u, lsp):
    """Q, s and A at the best cell by maximum likelihood on the G epochs (module docstring); the noise ``lc["v"]``
    (``star_plots.with_noise``)."""
    g = lc["band"] == 0
    t, y = lc["t"][g], lc["y"][g]
    yc = y - y.mean()
    noise = np.diag(lc["v"][g])
    best = (-np.inf, None, None)
    for q in Q_NODES:
        for s in S_NODES:
            z = np.array([x, u, np.log10(q), s, *lsp])
            k_t, k_l = kernels(z, t)
            kt, kl = lag_matrix(k_t, t, t), lag_matrix(k_l, t, t)

            def log_l(a, kt=kt, kl=kl):
                c = a**2 * kt + kl + noise
                sign, logdet = np.linalg.slogdet(c)
                return -0.5 * (yc @ np.linalg.solve(c, yc) + logdet) if sign > 0 else -np.inf

            grid = np.geomspace(1e-5, 0.3, 40)
            ll = np.array([log_l(a) for a in grid])
            j = int(np.argmax(ll))
            if ll[j] > best[0]:
                best = (ll[j], z, grid[j])
    ll, z, a0 = best
    fine = np.geomspace(a0 / 1.4, a0 * 1.4, 25)
    k_t, k_l = kernels(z, t)
    kt, kl = lag_matrix(k_t, t, t), lag_matrix(k_l, t, t)
    lls = []
    for a in fine:
        c = a**2 * kt + kl + noise
        sign, logdet = np.linalg.slogdet(c)
        lls.append(-0.5 * (yc @ np.linalg.solve(c, yc) + logdet) if sign > 0 else -np.inf)
    return {"z": z, "amplitude": float(fine[int(np.argmax(lls))]), "log_l": float(np.max(lls)), "mean": y.mean()}


def predict(lc, fit, t_star):
    """The signal's conditional mean and standard deviation at ``t_star``, and its parts' means, given the G epochs."""
    g = lc["band"] == 0
    t, y = lc["t"][g], lc["y"][g]
    k_t, k_l = kernels(fit["z"], t)
    a2 = fit["amplitude"] ** 2
    n = np.diag(lc["v"][g])
    c = a2 * lag_matrix(k_t, t, t) + lag_matrix(k_l, t, t) + n
    alpha = np.linalg.solve(c, y - fit["mean"])
    st, sl = a2 * lag_matrix(k_t, t_star, t), lag_matrix(k_l, t_star, t)
    ks = st + sl
    k0 = a2 * lag_matrix(k_t, np.zeros(1), np.zeros(1))[0, 0] + lag_matrix(k_l, np.zeros(1), np.zeros(1))[0, 0]
    v = k0 - np.einsum("ij,ji->i", ks, np.linalg.solve(c, ks.T))
    return {"mean": ks @ alpha, "sd": np.sqrt(np.clip(v, 0, None)), "template": st @ alpha, "lsp": sl @ alpha,
            "residual": (y - fit["mean"]) - (a2 * lag_matrix(k_t, t, t) + lag_matrix(k_l, t, t)) @ alpha}


def shade_windows(ax):
    from gaia_asteroseismology.observations.common_dimming import (
        DR4_COMMON_BRIGHT_WINDOWS,
        DR4_COMMON_DIMMING_WINDOWS,
    )
    for k, (lo, hi) in enumerate(DR4_COMMON_DIMMING_WINDOWS):
        ax.axvspan(lo, hi, color=ps.COLOURS[3], alpha=0.15, lw=0, label="Common dimming" if k == 0 else None)
    for lo, hi in DR4_COMMON_BRIGHT_WINDOWS:
        ax.axvspan(lo, hi, color=ps.COLOURS[2], alpha=0.15, lw=0, label="Common scatter")


def densest_window(t, width=60.0):
    s = np.sort(t)
    j = np.searchsorted(s, s + width)
    i = int(np.argmax(j - np.arange(s.size)))
    return s[i] - 2.0, s[i] + width + 2.0


def corner_axes(fig, spec, cols, labels, weights=None, truths=None):
    """A small corner plot of weighted draws in ``cols`` (each 1-D), drawn in ``spec`` (a gridspec cell)."""
    n = len(cols)
    sub = spec.subgridspec(n, n, hspace=0.08, wspace=0.08)
    rng = [tuple(np.percentile(c, (0.5, 99.5))) for c in cols]
    rng = [(a - 0.05 * (b - a + 1e-6), b + 0.05 * (b - a + 1e-6)) for a, b in rng]
    for r in range(n):
        for c in range(r + 1):
            ax = fig.add_subplot(sub[r, c])
            if r == c:
                ax.hist(cols[c], bins=40, range=rng[c], weights=weights, color=ps.COLOURS[0], histtype="stepfilled",
                        alpha=0.4)
                ax.hist(cols[c], bins=40, range=rng[c], weights=weights, color=ps.COLOURS[0], histtype="step")
                ax.set_yticks([])
            else:
                h, xe, ye = np.histogram2d(cols[c], cols[r], bins=36, range=[rng[c], rng[r]], weights=weights)
                ax.pcolormesh(xe, ye, h.T, cmap="Blues", shading="flat")
                ax.set_ylim(rng[r])
            if truths is not None and truths[c] is not None:
                ax.axvline(truths[c], color=ps.COLOURS[3], lw=1.3)
                if r != c and truths[r] is not None:
                    ax.axhline(truths[r], color=ps.COLOURS[3], lw=1.3)
            ax.set_xlim(rng[c])
            ax.tick_params(labelsize=8)
            if r == n - 1:
                ax.set_xlabel(labels[c], fontsize=10)
            else:
                ax.set_xticklabels([])
            if c == 0 and r > 0:
                ax.set_ylabel(labels[r], fontsize=10)
            elif c > 0:
                ax.set_yticklabels([])


def sheet(stage, i, lc, info, rng, path):
    """One star's page (module docstring)."""
    import matplotlib.pyplot as plt
    import star_plots as sp
    from matplotlib.ticker import FuncFormatter, NullFormatter

    from gaia_asteroseismology.conventions import microhertz_to_per_day
    st = stage["stars"]
    row = {k: (v[i].decode() if isinstance(v[i], bytes) else v[i]) for k, v in st.items()}
    jitter = float(row["jitter"])
    lc = sp.with_noise(lc, stage["attrs"], int(row["source_id"]), row["G"], row["bp_rp"])
    d = grid_draws(stage, i, rng)
    fit = fit_nuisances(lc, *d["best"], d["lsp_best"])
    g = lc["band"] == 0
    t = lc["t"][g]
    t_full = np.linspace(t.min() - 5, t.max() + 5, 40000)
    lo_w, hi_w = densest_window(t)
    t_zoom = np.linspace(lo_w, hi_w, 4000)
    full, zoom, at = (predict(lc, fit, tt) for tt in (t_full, t_zoom, t))
    off = ps.PPT
    with ps.style():
        fig = plt.figure(figsize=(16, 13))
        outer = fig.add_gridspec(3, 2, width_ratios=[1.55, 1], height_ratios=[1, 1, 1.1], hspace=0.38, wspace=0.18)
        for k, (tt, pr, ttl) in enumerate(((t_full, full, "Whole mission"), (t_zoom, zoom, "Densest 60 days"))):
            ax = fig.add_subplot(outer[k, 0])
            shade_windows(ax)
            m = (lc["t"][g] >= tt.min()) & (lc["t"][g] <= tt.max())
            ax.fill_between(ps.bjd(tt), off * (pr["mean"] - pr["sd"]), off * (pr["mean"] + pr["sd"]),
                            color=ps.COLOURS[0], alpha=0.25, lw=0, label=r"GP, $\pm 1\sigma$")
            ax.plot(ps.bjd(tt), off * pr["mean"], color=ps.COLOURS[0], lw=1.0, label="GP mean")
            if k == 1:
                ax.plot(ps.bjd(tt), off * pr["lsp"], color=ps.COLOURS[2], lw=1.0, ls="--", label="LSP part")
            ax.errorbar(ps.bjd(lc["t"][g][m]), off * (lc["y"][g][m] - fit["mean"]), off * lc["e"][g][m], fmt="o",
                        ms=3.5, lw=0.8, color="k", label=f"G epochs ({m.sum()})", zorder=5)
            ax.axhline(0, color="0.6", lw=0.8, zorder=0)
            ps.time_axis(ax, years=k == 0)
            ax.set_xlim(ps.bjd(tt.min()), ps.bjd(tt.max()))
            ax.set_ylabel(ps.FLUX_LABEL)
            ax.set_title(ttl, fontsize=12)
            ax.legend(loc="upper right", ncol=3, fontsize=9)
        ax = fig.add_subplot(outer[2, 0])
        f_uhz = np.geomspace(0.004, 25.0, 1500)
        p = sp.periodogram(t, lc["y"][g], microhertz_to_per_day(f_uhz))
        ax.plot(f_uhz, ps.PPT**2 * p, color="0.7", lw=0.8, label="Data")
        model = sp.model_periodogram(lc, fit["z"], microhertz_to_per_day(f_uhz))
        ax.plot(f_uhz, ps.PPT**2 * model["total"], color="k", lw=1.8,
                label=f"Model, $A$ = {ps.PPT * model['amplitude']:.2g} ppt")
        ax.plot(f_uhz, ps.PPT**2 * model["template"], color=ps.COLOURS[0], lw=1.2, ls="--", label="Template")
        ax.plot(f_uhz, ps.PPT**2 * model["lsp"], color=ps.COLOURS[2], lw=1.2, ls="--", label="LSP")
        ax.plot(f_uhz, ps.PPT**2 * model["noise"], color="0.3", lw=1.0, ls=":", label="Noise")
        q = np.percentile(uhz(d["x"]), (16, 50, 84))
        ax.axvspan(q[0], q[2], color=ps.COLOURS[0], alpha=0.18, lw=0, label=r"$\nu_{\max}$, 68\,\%")
        ax.axvline(q[1], color=ps.COLOURS[0], lw=1.6)
        ax.axvline(info["expected"], color=ps.COLOURS[3], lw=1.6, ls="--", label=r"$\nu_{\max}$ expected")
        for f in (1 / 365.25, 1 / 63.0):
            ax.axvline(uhz(np.log10(f)), color="0.6", lw=0.8, ls="-.")
        ax.set(xscale="log", yscale="log", xlim=(0.004, 25.0), xlabel=r"Frequency [$\mu$Hz]", ylabel=ps.POWER_LABEL)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.legend(loc="lower left", fontsize=8.5, ncol=3)
        cols = [np.log10(uhz(d["x"])), np.log10(uhz(d["x"] - d["u"])),
                np.log10(1.0 / 10 ** d["lsp"][:, 1]), d["lsp"][:, 0] + np.log10(ps.PPT)]
        labels = [r"$\log_{10}\nu_{\max}$ [µHz]", r"$\log_{10}\Delta\nu$ [µHz]", r"$\log_{10}$ LSP period [d]",
                  r"$\log_{10}\sigma_L$ [ppt]"]
        corner_axes(fig, outer[:, 1], cols, labels, truths=[np.log10(info["expected"]), None, None, None])
        sid = int(row["source_id"])
        fig.suptitle(rf"Gaia DR4 {sid}: $G$ = {float(row['G']):.2f}, S/N {info['snr']:.1f}, "
                     rf"$L$ = {info['L']:.0f} L$_\odot$, $T_{{\rm eff}}$ = {info['teff']:.0f} K;  "
                     rf"$\nu_{{\max}}$ = {q[1]:.2g} µHz (expected {info['expected']:.2g});  "
                     rf"{row['status']}, {int(row['cells'])} cells, {int(row['references'])} LSP ref., "
                     rf"jitter {ps.PPT * jitter:.2f} ppt", fontsize=12, y=0.93)
        fig.savefig(path, dpi=90, bbox_inches="tight")
        plt.close(fig)
    rms = float(np.std(at["residual"]))
    return {"numax_50": q[1], "amplitude_ppt": ps.PPT * fit["amplitude"], "log_q": fit["z"][2], "s": fit["z"][3],
            "residual_rms_ppt": ps.PPT * rms}


def _one(job):
    import star_plots as sp

    from gaia_asteroseismology.star_inference import star_stage as ss
    n, r = job
    stage = ss.read(STARS)
    rng = np.random.default_rng(r["source_id"] % 2**32)
    lc = sp.read_light_curve(PILOT / "pilot.h5", r["source_id"])
    path = OUT / "png" / f"{n:03d}_{r['source_id']}.png"
    extra = sheet(stage, r["i"], lc, r, rng, path)
    print(f"{n:3d} {r['source_id']}: offset {r['offset']:+.2f} dex, A {extra['amplitude_ppt']:.2f} ppt, "
          f"residual {extra['residual_rms_ppt']:.2f} ppt", flush=True)
    return {k: v for k, v in r.items() if k != "i"} | extra | {"png": path.name}


def merge_partial() -> int:
    """The fetched shards (``stars/shard_*.h5``, some still being written) merged into ``merge_partial/stars.h5``; a
    shard caught mid-write by the copy is left out and named."""
    from gaia_asteroseismology.star_inference import star_stage as ss
    good = []
    for path in sorted((RUN / "stars").glob("shard_*.h5")):
        try:
            ss.read(path)
            good.append(path)
        except Exception as error:  # noqa: BLE001
            print(f"{path.name}: unreadable, left out ({error!r:.80})")
    STARS.parent.mkdir(parents=True, exist_ok=True)
    n = ss.merge(good, STARS)
    print(f"merged {n} stars from {len(good)} shards into {STARS}")
    return n


GRID_PILOT_THERMOMETER = support.DATA / "runs" / "dr4-thermometer-v5" / "slim" / "thermometer.npz"   # T1's (2026-12-04)
GRID_PILOT_SNR = (("Faint", "S/N 3--10", (3.0, 10.0)), ("Bright", r"S/N $\geq$ 10", (10.0, np.inf)))


def grid_pilot_table() -> dict:
    """Per star of the grid pilot: its status, the pilot's S/N, ν_max's 16th, 50th, 84th percentiles from the cells [µHz]
    (a star stopped by its budget stores no quantiles), and ν_max expected from thermometer v5's (L, T_eff) at 1.2 M☉
    (``expected``) and from the RVS/XP spectra's log g and T_eff (``expected_logg``, ``study_support.spectra_expected_numax``;
    2026-12-10), with the band v5 puts it in."""
    from gaia_asteroseismology.star_inference import star_stage as ss
    stage = ss.read(STARS)
    st = stage["stars"]
    sid = np.asarray(st["source_id"], np.int64)
    with np.load(GRID_PILOT_THERMOMETER) as z:
        th = {k: z[k] for k in ("source_id", "ell", "teff", "status")}
    o = np.clip(np.searchsorted(th["source_id"], sid), 0, th["source_id"].size - 1)
    found = th["source_id"][o] == sid
    lum, teff = 10 ** th["ell"][o], th["teff"][o]
    band = found & (th["status"][o] == 0) & ps.t1_inside(teff, th["ell"][o])
    snr = dict(zip(*(np.load(PILOT / "pilot.npz")[k] for k in ("source_id", "snr")), strict=True))
    q = np.full((sid.size, 3), np.nan)
    for i in range(sid.size):
        if int(st["cells_count"][i]) > 0:
            m = ss.summaries(ss.star_cells(stage, i))
            q[i] = [m["numax_16"], m["numax_50"], m["numax_84"]]
    return {"source_id": sid, "status": np.array([x.decode() if isinstance(x, bytes) else str(x) for x in st["status"]]),
            "settled": np.asarray(st["settled"], bool), "snr": np.array([snr[int(x)] for x in sid]),
            "numax": uhz(q), "log_q": q, "expected": np.where(band, expected_numax(lum, teff), np.nan), "band": band,
            "expected_logg": np.where(band, support.spectra_expected_numax(sid), np.nan)}   # the spectra's log g


def grid_pilot_numbers(write: bool = True) -> dict:
    """The grid pilot's first look (``FIRST_LOOK_RUN=dr4-grid-pilot-v0``; numbers ``gpf``): the stars by status, and
    ν_max against the scaling relation (``grid_pilot_table``) by the pilot's S/N band, for the stars thermometer v5 puts
    in T1's band; figure gpf01."""
    t = grid_pilot_table()
    off = np.log10(t["numax"][:, 1] / t["expected"])
    half = (t["log_q"][:, 2] - t["log_q"][:, 0]) / 2
    ok = t["band"] & np.isfinite(off)
    nums = {"gpfStars": str(t["source_id"].size), "gpfTime": str(int((t["status"] == "time").sum())),
            "gpfOk": str(int((t["status"] == "ok").sum())), "gpfFailed": str(int((t["status"] == "failed").sum())),
            "gpfSettled": str(int(t["settled"].sum())), "gpfBand": str(int(ok.sum()))}
    for w, _, (lo, hi) in GRID_PILOT_SNR:
        m = ok & (t["snr"] >= lo) & (t["snr"] < hi)
        d = off[m]
        nums.update({f"gpf{w}N": str(int(m.sum())), f"gpf{w}Offset": f"{np.median(d):+.2f}",
                     f"gpf{w}Scatter": f"{1.4826 * np.median(np.abs(d - np.median(d))):.2f}",
                     f"gpf{w}Within": f"{100 * np.mean(np.abs(d) < 0.15):.0f}",
                     f"gpf{w}Half": f"{np.median(half[m]):.2f}"})
    nums.update(colour_numbers(t, off, ok))
    off_g = np.log10(t["numax"][:, 1] / t["expected_logg"])            # the same against the spectra's log g
    ok_g = t["band"] & np.isfinite(off_g)
    nums["gpfBandLogg"] = str(int(ok_g.sum()))
    for w, _, (lo, hi) in GRID_PILOT_SNR:
        d = off_g[ok_g & (t["snr"] >= lo) & (t["snr"] < hi)]
        nums.update({f"gpf{w}OffsetLogg": f"{np.median(d):+.2f}",
                     f"gpf{w}ScatterLogg": f"{1.4826 * np.median(np.abs(d - np.median(d))):.2f}",
                     f"gpf{w}WithinLogg": f"{100 * np.mean(np.abs(d) < 0.15):.0f}"})
    print(nums)
    grid_pilot_figure(t, ok, write)
    grid_pilot_figure(t, ok_g, write, key="expected_logg", name="gpf01_numax_expected_logg.pdf",
                      xlabel=r"Expected $\nu_{\max}$ from $\log g$ [$\mu$Hz]")
    if write:
        support.replace_numbers("gpf", nums)
    return nums


GRID_PILOT_COLOURS = (("One", (1.0, 2.0)), ("Two", (2.0, 2.5)), ("Three", (2.5, 3.2)), ("Four", (3.2, 6.0)))
SHORT_LAG_TABLE = support.DATA / "runs" / "dr4-short-lag-v0" / "summary" / "short_lag.npz"


def colour_numbers(t: dict, off, ok) -> dict:
    """ν_max's offset by colour, beside the giants' white noise over the jitter the stage applied (study 124's table,
    if fetched): the noise the likelihood was not told of, and where ν_max goes high."""
    from gaia_asteroseismology.star_inference import star_stage as ss
    st = ss.read(STARS)["stars"]
    c, G, jit = np.asarray(st["bp_rp"], float), np.asarray(st["G"], float), np.asarray(st["jitter"], float)
    ratio = np.full(c.size, np.nan)
    if SHORT_LAG_TABLE.exists():
        with np.load(SHORT_LAG_TABLE) as z:
            tab = {k: z[k] for k in z.files}
        for i in range(c.size):
            k = np.flatnonzero((tab["G_lo"] <= G[i]) & (G[i] < tab["G_hi"]) & (tab["c_lo"] <= c[i]) & (c[i] < tab["c_hi"]))
            if k.size:
                ratio[i] = tab["j0_linear"][k[0]] / jit[i]
    nums = {}
    for w, (lo, hi) in GRID_PILOT_COLOURS:
        m = ok & (c >= lo) & (c < hi)
        nums.update({f"gpfColour{w}N": str(int(m.sum())), f"gpfColour{w}Offset": f"{np.median(off[m]):+.2f}",
                     f"gpfColour{w}High": f"{100 * np.mean(off[m] > 0.3):.0f}",
                     f"gpfColour{w}Ratio": f"{np.nanmedian(ratio[m]):.1f}"})
    return nums


def grid_pilot_figure(t: dict, ok, write: bool = True, key: str = "expected", name: str = "gpf01_numax_expected.pdf",
                      xlabel: str = r"Expected $\nu_{\max}$ [$\mu$Hz]"):
    """gpf01: each band star's ν_max (median, 16th–84th percentile) against the expected (``key``: at 1.2 M☉; or
    ``expected_logg``, the spectra's log g, as ``name``), one panel per S/N band."""
    import matplotlib.pyplot as plt
    lo, hi = 0.1, 60.0
    with ps.style():
        fig, axs = plt.subplots(1, 2, figsize=(ps.WIDTH, 0.55 * ps.WIDTH), sharex=True, sharey=True)
        for ax, (_, label, (a, b)), colour in zip(axs, GRID_PILOT_SNR, (ps.COLOURS[0], ps.COLOURS[3]), strict=True):
            m = ok & (t["snr"] >= a) & (t["snr"] < b)
            x, y = t[key][m], t["numax"][m]
            ax.errorbar(x, y[:, 1], yerr=[y[:, 1] - y[:, 0], y[:, 2] - y[:, 1]], fmt="o", ms=4, color=colour,
                        ecolor=colour, elinewidth=0.8, alpha=0.8)
            g = np.geomspace(lo, hi, 10)
            ax.plot(g, g, "k-", lw=1.5)
            for f in (0.5, 2.0):
                ax.plot(g, f * g, "k:", lw=1)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal")
            ax.set_title(f"{label} ({int(m.sum())} stars)")
            ax.set_xlabel(xlabel)
        axs[0].set_ylabel(r"Measured $\nu_{\max}$ [$\mu$Hz]")
        ps.save(fig, name, write)


def main(limit=None):
    import csv

    import h5py

    from gaia_asteroseismology.star_inference import star_stage as ss
    if RUN_NAME != "dr4-bright-grid-v0" and (RUN / "stars").is_dir():   # the bright run: its merge as read
        merge_partial()
    stage = ss.read(STARS)
    st = stage["stars"]
    with h5py.File(PILOT / "pilot.h5") as h:
        src = h["sources"]
        pilot = {k: src[k][()] for k in ("source_id", "L", "Teff")}
    snr = dict(zip(*(np.load(PILOT / "pilot.npz")[k] for k in ("source_id", "snr")), strict=True))
    where = {int(s): j for j, s in enumerate(pilot["source_id"])}
    sids = np.asarray(st["source_id"], np.int64)
    info = []
    for i, sid in enumerate(sids):
        if int(st["cells_count"][i]) == 0:           # a failed star: no cells to draw
            print(f"{sid}: {st['status'][i].decode()}, no cells, skipped")
            continue
        j = where[int(sid)]
        lum, teff = float(pilot["L"][j]), float(pilot["Teff"][j])
        exp = float(expected_numax(lum, teff))
        info.append({"i": i, "source_id": int(sid), "L": lum, "teff": teff, "expected": exp, "snr": float(snr[int(sid)]),
                     "offset": float(np.log10(uhz(st["numax_50"][i]) / exp)) if np.isfinite(exp) else np.inf})
    info.sort(key=lambda r: r["offset"])
    (OUT / "png").mkdir(parents=True, exist_ok=True)
    from multiprocessing import get_context
    jobs = list(enumerate(info[:limit]))
    with get_context("spawn").Pool(WORKERS) as pool:
        rows = pool.map(_one, jobs, chunksize=1)
    with open(OUT / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    if RUN_NAME == "dr4-grid-pilot-v0" and "--numbers" in sys.argv:
        grid_pilot_numbers()
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else None)


NPE_PILOT_V1_STARS = support.DATA / "runs" / "dr4-npe-pilot-v1" / "merge1" / "stars.h5"
COLOUR_BINS = ((0.0, 2.0), (2.0, 2.5), (2.5, 3.2), (3.2, 6.0))


def npe_vs_grid(write: bool = True) -> dict:
    """NPE pilot v1 (study 119's unguided network, the giants' noise floor v1, thermometer v5) against the grid pilot
    (the old instrument) on the same stars: each star's ν_max from both, the difference in units of the two 68 %
    half-widths combined, and both against the scaling relation by colour (figure gpn01, numbers ``gpn``). The two
    differ in the method **and** the noise model (audit A1): the floor raises the red stars' white noise most."""
    import dr4_inputs

    from gaia_asteroseismology.conventions import per_day_to_microhertz as uhz
    from gaia_asteroseismology.star_inference import star_stage as ss
    t = grid_pilot_table()
    npe = ss.read(NPE_PILOT_V1_STARS)
    allowed = dr4_inputs.check_same(npe["attrs"], ss.read(STARS)["attrs"], allow=("instrument", "head"),
                                    what="NPE pilot v1 and the grid pilot")   # the method and floor v1: on purpose
    print("compared with different inputs, on purpose:", "; ".join(allowed))
    n = npe["stars"]
    ni = {int(x): i for i, x in enumerate(n["source_id"])}
    idx = np.array([ni.get(int(x), -1) for x in t["source_id"]])
    have = idx >= 0
    q = np.full((idx.size, 3), np.nan)
    q[have] = uhz(10 ** np.stack([np.asarray(n[f"numax_{k}"], float)[idx[have]] for k in ("16", "50", "84")], 1))
    colour = np.full(idx.size, np.nan)
    colour[have] = np.asarray(n["bp_rp"], float)[idx[have]]
    status = np.array([""] * idx.size, dtype=object)
    status[have] = [x.decode() if isinstance(x, bytes) else str(x) for x in np.asarray(n["status"])[idx[have]]]
    lg, ln = np.log10(t["numax"]), np.log10(q)
    ok = have & np.all(np.isfinite(lg), 1) & np.all(np.isfinite(ln), 1)
    d = ln[:, 1] - lg[:, 1]
    z = d / np.hypot((ln[:, 2] - ln[:, 0]) / 2, (lg[:, 2] - lg[:, 0]) / 2)
    inside = (lg[:, 1] >= ln[:, 0]) & (lg[:, 1] <= ln[:, 2])
    band = ok & np.isfinite(t["expected"]) & t["band"]
    og, on = lg[:, 1] - np.log10(t["expected"]), ln[:, 1] - np.log10(t["expected"])
    og_g, on_g = lg[:, 1] - np.log10(t["expected_logg"]), ln[:, 1] - np.log10(t["expected_logg"])
    band_g = ok & np.isfinite(t["expected_logg"]) & t["band"]
    red = ok & (colour >= 2.5)
    nums = {"gpnStars": str(int(ok.sum())), "gpnOk": str(int(np.sum(ok & (status == "ok")))),
            "gpnFlagged": str(int(np.sum(ok & (status == "flagged")))),
            "gpnZOne": f"{100 * np.mean(np.abs(z[ok]) < 1):.0f}", "gpnZTwo": f"{100 * np.mean(np.abs(z[ok]) < 2):.0f}",
            "gpnInside": f"{100 * np.mean(inside[ok]):.0f}",
            "gpnBlueDiff": f"{np.median(d[ok & (colour < 2.5)]):+.2f}", "gpnRedDiff": f"{np.median(d[red]):+.2f}",
            "gpnWidthNpe": f"{np.median((ln[ok, 2] - ln[ok, 0]) / 2):.2f}",
            "gpnWidthGrid": f"{np.median((lg[ok, 2] - lg[ok, 0]) / 2):.2f}", "gpnBand": str(int(band.sum()))}
    offs, offs_g = [], []
    for k, (lo, hi) in enumerate(COLOUR_BINS):
        m = band & (colour >= lo) & (colour < hi)
        offs.append((np.median(og[m]), np.median(on[m]), int(m.sum())))
        mg = band_g & (colour >= lo) & (colour < hi)
        nums.update({f"gpnGridOffLogg{'ABCD'[k]}": f"{np.median(og_g[mg]):+.2f}",
                     f"gpnNpeOffLogg{'ABCD'[k]}": f"{np.median(on_g[mg]):+.2f}"})
        offs_g.append((np.median(og_g[mg]), np.median(on_g[mg])))
        nums.update({f"gpnGridOff{'ABCD'[k]}": f"{offs[-1][0]:+.2f}", f"gpnNpeOff{'ABCD'[k]}": f"{offs[-1][1]:+.2f}",
                     f"gpnBandN{'ABCD'[k]}": str(offs[-1][2])})
    for series, name, ylab in ((offs, "gpn01_network_vs_grid.pdf", r"$\log_{10}\nu_{\max}$ less expected"),
                                (offs_g, "gpn01_network_vs_grid_logg.pdf",
                                 r"$\log_{10}\nu_{\max}$ less expected from $\log g$")):
        gpn_figure(t, q, ok, colour, series, name, ylab, write)
    print(nums)
    if write:
        support.replace_numbers("gpn", nums)
    return nums


def gpn_figure(t, q, ok, colour, offs, name, ylab, write):
    """gpn01: the network's ν_max against the grid's, and both less the expected by colour (``offs``)."""
    import matplotlib.pyplot as plt
    with ps.style():
        fig, axs = plt.subplots(1, 2, figsize=(ps.WIDTH, 0.5 * ps.WIDTH))
        sc = axs[0].scatter(t["numax"][ok, 1], q[ok, 1], c=colour[ok], s=10, cmap="coolwarm", vmin=1.5, vmax=3.5)
        lim = [0.1, 40]
        axs[0].plot(lim, lim, "k:", lw=1)
        axs[0].set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel=r"Grid $\nu_{\max}$ [$\mu$Hz]",
                   ylabel=r"Network $\nu_{\max}$ [$\mu$Hz]")
        fig.colorbar(sc, ax=axs[0], label=r"Colour $BP-RP$")
        x = np.arange(len(COLOUR_BINS))
        axs[1].plot(x, [o[0] for o in offs], "s-", color="0.5", lw=2, label="grid, old noise")
        axs[1].plot(x, [o[1] for o in offs], "o-", color=ps.COLOURS[3], lw=2, label="network, floor v1")
        axs[1].axhline(0, color="k", lw=1)
        axs[1].set_xticks(x, [f"{lo:.1f}--{hi:.1f}" if hi < 6 else f"$>${lo:.1f}" for lo, hi in COLOUR_BINS])
        axs[1].set(xlabel=r"Colour $BP-RP$", ylabel=ylab)
        axs[1].legend(frameon=False)
        fig.tight_layout()
        ps.save(fig, name, write)
