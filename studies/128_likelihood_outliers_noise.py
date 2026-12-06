"""
Study 128: the instrument under the likelihood's outliers (PLAN T1.28 R3; ``star_inference.instrument_fit``; the DR4
book's instrument chapter).

**The question** (Alexandre, 2026-12-05): R3 made ε one quantity, the share of epochs drawn from the likelihood's
outlier component t₁(r; 0, v + o²), o = max(10σ, 0.1), wherever it is fitted (the quiet stars, the giants' pairs) or
applied (every star's likelihood). Until then the quiet-star fit used a Gaussian of 10σ, so the ε it handed the
likelihood meant something else. What do ε by G and colour, and the jitter's sky map, look like when the quiet stars
are fitted with the component the likelihood applies?

**What it does** (local, about two hours on a laptop; the inputs are on disk):

* ``fit``: the in-use fit's configuration (``dr4-bright-grid-v0``'s ``instrument`` stage: the 309 638 quiet stars of
  ``dr4-campaign-v0/quiet/epochs.npz``, the whole sky, seven G bins with 10.8–11.6 its own, three colour bins, the
  star-excess model, four passes) refitted under the default outlier component (the Cauchy); and the same stars with
  eight colour bins and no sky map, for ε against colour at a finer step. Both cached in ``data/study128/``.
* ``figures``: ``lo01``, ε and j₀ against G by colour, the refit beside the fit in use (Gaussian outliers);
  ``lo02``, ε against colour by G, the fine-colour fit, with the giants' per-epoch ε from their pairs; ``lo03``, the
  jitter's sky factor e^η, the fit in use beside the refit, on one scale; ``lo04``, the drift fitted per colour group.
  Numbers ``lon``.

The quiet stars are those of audit item B3's cleaning (before the common windows were dropped); R5 re-cleans them and
refits on the cluster, so numbers may move a little there.

**The cluster run** ``dr4-quiet-refit-v0`` (PLAN T1.28 R5; ``run()``; Alexandre submits). The instrument in use
(``bright-v0``, and ``giants-v1`` built on it) was fitted on quiet stars whose clean-up kept DR4's common windows, while
every giant since 2026-12-03 is cleaned with them dropped: the instrument absorbed dimming its stars no longer have. The run
re-cleans the quiet stars with the current windows and refits them as ``bright-v0`` was fitted, under the likelihood's
outlier component (R3), its files recording the windows' version (``common_windows``: ``dr4-w1``):

  ===========  ===============  ===========================================================================
  stage        task             what it does
  ===========  ===============  ===========================================================================
  clean-quiet  epochs-to-clean  study 83's 256 raw batches of the quiet stars (the mirror's, ``dr4-mirror-quiet-v0``)
                                to clean files, the common windows ``dr4-w1`` dropped and counted; 6 batches a task,
                                43 tasks
  quiet        quiet-epochs     their G rows into the fit's input (``epochs.npz``, ~2 GB, one version or it raises)
  instrument   instrument-fit   ``bright-v0``'s configuration: the whole sky, G bins split at 10.8 and 11.6, three
                                colour bins, the star-excess model, the drift in 30-day bins, four passes, the scale
                                check; the outliers the likelihood's Cauchy (the default since R3)
  ===========  ===============  ===========================================================================

Resources (rusty, ``genx``, 1 CPU a task; study 83's measured sizes): clean-quiet 43 × (8 GB, 1 h), quiet 1 × (16 GB,
1 h), instrument 1 × (32 GB, 4 h; r1 took 2.5 h). Worst case 43 + 1 + 4 = 48 CPU-hours, no GPU; three jobs; the 43
cleaning tasks run at once (under genx's 50 running jobs and 256 cores), so about 6 h of wall time. On ceph: 256 clean
files of a few MB and 256 summaries in one directory, the input of ~2 GB, the instrument and its summary (~1 MB).

Usage:

    python studies/128_likelihood_outliers_noise.py fit       # the two fits (about two hours, cached)
    python studies/128_likelihood_outliers_noise.py           # figures and numbers from the caches
    gaia-seismo-jobs plan studies/128_likelihood_outliers_noise.py    # the cluster run (offline), for Alexandre
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import plot_style as ps  # noqa: E402
import study_support as support  # noqa: E402

from gaia_asteroseismology.star_inference import instrument_fit as fit  # noqa: E402

EPOCHS = support.DATA / "runs" / "dr4-campaign-v0" / "quiet" / "epochs.npz"
IN_USE = support.DATA / "runs" / "dr4-bright-grid-v0" / "instrument" / "instrument.npz"
OUT = support.DATA / "study128"
G_EDGES = (7.5, 8.5, 9.5, 10.5, 10.8, 11.6, 12.5, 13.5)           # the in-use fit's (dr4-bright-grid-v0)
FINE_COLOURS = (-np.inf, 0.7, 0.85, 1.0, 1.15, 1.3, 1.6, 2.0, np.inf)
COLOUR_GROUPS = ((-np.inf, 0.85), (0.85, 1.3), (1.3, 1.6), (1.6, np.inf))
GROUP_STARS = 25_000                                               # the drift per colour: stars per group at most
PILOTS = (support.DATA / "runs" / "dr4-grid-pilot-v0" / "pilot" / "pilot.h5",
          support.DATA / "runs" / "dr4-npe-pilot-v0" / "pilot" / "pilot.h5")


def load_stars() -> fit.QuietStars:
    with np.load(EPOCHS, allow_pickle=False) as f:
        return fit.QuietStars(f["source_id"], f["G"], f["bp_rp"], f["y"], f["sigma"], f["mask"].astype(bool), f["t"])


def run_fits(which: str = "all"):
    """The refit in the in-use configuration, the fine-colour fit, and the drift per colour group (module docstring)."""
    OUT.mkdir(parents=True, exist_ok=True)
    stars = load_stars()
    log = lambda m: print(m, flush=True)   # noqa: E731
    if which in ("all", "refit"):
        t0 = time.time()
        m = fit.fit_instrument(stars, g_edges=G_EDGES, iterations=4, drift_bin=30.0, star_excess=True, log=log)
        m.to_npz(OUT / "refit.npz")
        print(f"refit {time.time() - t0:.0f} s", flush=True)
    if which in ("all", "fine"):
        t0 = time.time()
        m = fit.fit_instrument(stars, g_edges=G_EDGES, colour_edges=FINE_COLOURS, sky=False, iterations=4,
                               drift_bin=30.0, star_excess=True, log=log)
        m.to_npz(OUT / "fine_colour.npz")
        print(f"fine {time.time() - t0:.0f} s", flush=True)
    if which in ("all", "drift"):
        rng = np.random.default_rng(0)
        out = {}
        for lo, hi in COLOUR_GROUPS:
            k = np.flatnonzero((stars.colour >= lo) & (stars.colour < hi))
            k = np.sort(rng.choice(k, GROUP_STARS, replace=False)) if k.size > GROUP_STARS else k
            t0 = time.time()
            m = fit.fit_instrument(stars.subset(k), G_EDGES, (-np.inf, np.inf), sky=False, iterations=3,
                                   drift_bin=30.0, log=lambda *_: None)
            out[f"{lo},{hi}"] = {"stars": int(k.size), "edges": m.drift_edges.tolist(), "drift": m.drift.tolist(),
                                 "error": m.drift_error.tolist()}
            print(f"drift {lo}–{hi}: {k.size} stars, {time.time() - t0:.0f} s", flush=True)
        (OUT / "drift_colour.json").write_text(json.dumps(out))


REFIT_NAME = "dr4-quiet-refit-v0"


def _campaign():
    """Study 83, for the quiet stars' inputs and its measured resources (read, never copied)."""
    spec = importlib.util.spec_from_file_location("s83", Path(__file__).parent / "83_dr4_campaign.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run():
    """The cluster run (module docstring): the quiet stars re-cleaned with the current common windows and refitted."""
    from gaia_asteroseismology.tasks import Run, Stage
    s83 = _campaign()
    src = s83.INPUTS["mirror"]
    n, per = src["batches"], src["per_task"]
    return Run(REFIT_NAME, (
        Stage("clean-quiet", "epochs-to-clean", {"batches": f"{src['quiet_epochs']}/quiet", "sources": src["quiet"],
                                                 "scan_law": src["scan_law"], "per_task": per, "n_batches": n},
              count=math.ceil(n / per), resources=s83.RES["clean"]),
        Stage("quiet", "quiet-epochs", {"clean": f"{REFIT_NAME}/clean-quiet", "batches": n},
              resources=s83.RES["quiet"], depends_on=("clean-quiet",)),
        Stage("instrument", "instrument-fit", {"epochs": f"{REFIT_NAME}/quiet/epochs.npz", "star_excess": True,
                                               "g_edges": s83.INSTRUMENT_G_EDGES},
              resources=s83.RES["instrument-refit"], depends_on=("quiet",)),
    ), description="Study 128 (T1.28 R5): the quiet stars re-cleaned with the common windows dr4-w1, the instrument refitted")


GIANT_G = (8.0, 10.8, 12.0, 13.0)                 # the giants' table (study 124's bins, coarser: 1 200 stars)
GIANT_COLOURS = (1.0, 1.6, 2.5, 6.0)


def giants_epsilon() -> dict:
    """The pilots' giants' per-epoch ε from their 106.5-minute pairs (``short_lag_jitter``, the likelihood's outliers;
    ``epoch_outlier_rate``), by G × colour, the held-out sky left out. Cached in ``data/study128/giants.json``."""
    import h5py

    from gaia_asteroseismology.tasks.short_lag import star_pairs
    from gaia_asteroseismology.validation.held_out_sky import HELD_OUT, leave_out
    path = OUT / "giants.json"
    if path.exists():
        return json.loads(path.read_text())
    stars, seen = [], set()
    for pilot in PILOTS:
        with h5py.File(pilot) as h:
            src = {k: h[f"sources/{k}"][()] for k in ("source_id", "start", "count", "G", "bp_rp")}
            lc = {k: h[f"lightcurves/{k}"][()] for k in ("time", "value", "error", "band", "fov")}
        held = leave_out(src["source_id"], HELD_OUT)
        for k, sid in enumerate(src["source_id"]):
            if int(sid) in seen or held[k]:
                continue
            seen.add(int(sid))
            s = slice(src["start"][k], src["start"][k] + src["count"][k])
            g = lc["band"][s] == 0
            v = lc["value"][s][g]
            med = np.median(v)
            pairs = star_pairs(lc["time"][s][g], v / med - 1.0, lc["error"][s][g] / med, lc["fov"][s][g])["short"]
            stars.append((float(src["G"][k]), float(src["bp_rp"][k]), pairs))
    G = np.array([s[0] for s in stars])
    c = np.array([s[1] for s in stars])
    out = {"stars": len(stars), "bins": []}
    for gi in range(len(GIANT_G) - 1):
        for ci in range(len(GIANT_COLOURS) - 1):
            sel = np.flatnonzero((G >= GIANT_G[gi]) & (G < GIANT_G[gi + 1]) & (c >= GIANT_COLOURS[ci])
                                 & (c < GIANT_COLOURS[ci + 1]))
            r = fit.short_lag_jitter([stars[i][2] for i in sel if stars[i][2][0].size >= 2], interval=False)
            out["bins"].append({"G": GIANT_G[gi:gi + 2], "colour": GIANT_COLOURS[ci:ci + 2], "stars": int(sel.size),
                                "colour_median": float(np.median(c[sel])), "pairs": int(r["pairs"]),
                                "eps_pair": float(r["eps"]), "eps_epoch": float(r["eps_epoch"])})
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    return out


def _colour_labels(edges) -> list[str]:
    e = list(edges)
    lab = []
    for lo, hi in zip(e[:-1], e[1:]):
        lab.append(rf"$<{hi:g}$" if not np.isfinite(lo) else rf"$>{lo:g}$" if not np.isfinite(hi) else rf"{lo:g}--{hi:g}")
    return lab


def _eta_rms(m) -> float:
    return float(np.sqrt(np.average(m.eta**2, weights=np.maximum(m.n_pixel, 1e-12))))


def figures(write: bool = True) -> dict:
    """lo01–lo04 and the numbers ``lon`` from the caches (module docstring)."""
    import matplotlib.pyplot as plt
    refit = fit.InstrumentFit.from_npz(OUT / "refit.npz")
    use = fit.InstrumentFit.from_npz(IN_USE)
    fine = fit.InstrumentFit.from_npz(OUT / "fine_colour.npz")
    drift = json.loads((OUT / "drift_colour.json").read_text())
    giants = giants_epsilon()
    gmid = 0.5 * (refit.g_edges[1:] + refit.g_edges[:-1])
    names = ("BP$-$RP $<0.85$", "0.85--1.3", "$>1.3$")
    num = {}
    from matplotlib.ticker import FuncFormatter, NullFormatter
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    with ps.style():
        # lo01: ε and j₀ against G, by colour, the refit beside the fit in use
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.3))
        for ci in range(refit.eps.shape[1]):
            col = ps.COLOURS[ci]
            ok_r, ok_u = refit.n_bin[:, ci] >= 20, use.n_bin[:, ci] >= 20
            axes[0].plot(gmid[ok_r], 100 * refit.eps[ok_r, ci], "o-", color=col, label=names[ci])
            axes[0].plot(gmid[ok_u], 100 * use.eps[ok_u, ci], "o--", color=col, mfc="white", alpha=0.7)
            axes[1].plot(gmid[ok_r], 1e3 * refit.j0[ok_r, ci], "o-", color=col)
            axes[1].plot(gmid[ok_u], 1e3 * use.j0[ok_u, ci], "o--", color=col, mfc="white", alpha=0.7)
        axes[0].set_yscale("log")
        axes[0].set(xlabel=r"$G$ [mag]", ylabel=r"Outlier rate $\varepsilon$ [\%]")
        axes[1].set(xlabel=r"$G$ [mag]", ylabel=r"Jitter $j_0$ [ppt]")
        axes[0].plot([], [], "k-o", label="Cauchy (new)")
        axes[0].plot([], [], "k--o", mfc="white", label="Gaussian (in use)")
        for ax in axes:
            ax.yaxis.set_major_formatter(plain)
            ax.yaxis.set_minor_formatter(NullFormatter())
        fig.tight_layout()
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5,
                   fontsize=9, frameon=False)
        ps.save(fig, "lo01_epsilon_jitter_by_g.pdf", write)

        # lo02: ε over G × colour (the fine-colour fit), and against colour with the giants' own
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
        nG, nC = fine.eps.shape
        img = np.where(fine.n_bin >= 20, 100 * fine.eps, np.nan)
        import matplotlib.colors as mcolors
        im = axes[0].imshow(img, origin="lower", aspect="auto", cmap=ps.colormap(ps.SEQUENTIAL),
                            norm=mcolors.LogNorm(vmin=max(np.nanmin(img), 0.1), vmax=np.nanmax(img)))
        for gi in range(nG):
            for ci in range(nC):
                if np.isfinite(img[gi, ci]):
                    axes[0].text(ci, gi, f"{img[gi, ci]:.1f}", ha="center", va="center", fontsize=7,
                                 color="white" if img[gi, ci] < np.sqrt(np.nanmin(img) * np.nanmax(img)) else "black")
        axes[0].set_xticks(range(nC))
        axes[0].set_xticklabels(_colour_labels(fine.colour_edges), rotation=60, fontsize=8)
        axes[0].set_yticks(range(nG))
        axes[0].set_yticklabels([f"{a:g}--{b:g}" for a, b in zip(fine.g_edges[:-1], fine.g_edges[1:])], fontsize=8)
        axes[0].set(xlabel="BP$-$RP [mag]", ylabel=r"$G$ [mag]")
        cb = fig.colorbar(im, ax=axes[0], label=r"$\varepsilon$ [\%]")
        cb.set_ticks([t for t in (0.1, 0.2, 0.5, 1.0) if im.norm.vmin <= t <= im.norm.vmax])
        cb.ax.yaxis.set_major_formatter(plain)
        cb.ax.yaxis.set_minor_formatter(NullFormatter())
        cmid = np.array([0.6, 0.775, 0.925, 1.075, 1.225, 1.45, 1.8, 2.3])     # the open ends drawn at a typical colour
        pick = {"9.5--10.5": 2, "10.8--11.6": 4, "12.5--13.5": 6}
        giant_rows = {"9.5--10.5": 0, "10.8--11.6": 1, "12.5--13.5": 2}
        for k, (lab, gi) in enumerate(pick.items()):
            ok = fine.n_bin[gi] >= 20
            axes[1].plot(cmid[ok], 100 * fine.eps[gi, ok], "o-", color=ps.COLOURS[k], label=rf"$G$ {lab}")
            rows = [b for b in giants["bins"] if b["G"][0] == GIANT_G[giant_rows[lab]]]
            axes[1].plot([b["colour_median"] for b in rows], [100 * b["eps_epoch"] for b in rows], "s",
                         color=ps.COLOURS[k], mfc="white", ms=7)
        axes[1].plot([], [], "ks", mfc="white", label="giants (pairs)")
        axes[1].set_yscale("log")
        axes[1].set(xlabel="BP$-$RP [mag]", ylabel=r"$\varepsilon$ [\%]")
        axes[1].set_yticks([0.1, 0.2, 0.5, 1.0])
        axes[1].yaxis.set_major_formatter(plain)
        axes[1].yaxis.set_minor_formatter(NullFormatter())
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        ps.save(fig, "lo02_epsilon_g_colour.pdf", write)

        # lo03: the jitter's sky factor, the fit in use and the refit on one scale
        fig = plt.figure(figsize=(ps.WIDTH, 7.6))
        for k, (m, title) in enumerate(((use, "Gaussian outliers (in use)"), (refit, "Cauchy outliers (new)"))):
            sky = np.where(m.n_pixel > 0, np.exp(m.eta), np.nan)
            ps.sky_map(fig, 211 + k, sky, r"Jitter sky factor $e^{\eta}$", log=True, vmin=2 / 3, vmax=1.5,
                       cmap=ps.DIVERGING, title=title)
        fig.tight_layout()
        ps.save(fig, "lo03_jitter_sky.pdf", write)

        # lo04: the drift fitted per colour group
        fig, ax = plt.subplots(figsize=(ps.WIDTH, 3.2))
        group_names = ("BP$-$RP $<0.85$", "0.85--1.3", "1.3--1.6", "$>1.6$")
        curves = []
        for k, (key, d) in enumerate(drift.items()):
            e = np.asarray(d["edges"])
            mid = ps.bjd(0.5 * (e[1:] + e[:-1]))
            y, s = 1e3 * np.asarray(d["drift"]), 1e3 * np.asarray(d["error"])
            curves.append(y)
            ax.errorbar(mid, y, s, fmt="o-", ms=3, color=ps.COLOURS[k], label=group_names[k])
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set(xlabel=ps.TIME_LABEL, ylabel=r"Drift $d(t)$ [ppt]")
        ps.time_axis(ax)
        fig.tight_layout()
        fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=9,
                   frameon=False)
        ps.save(fig, "lo04_drift_by_colour.pdf", write)

    # the numbers
    ok_r, ok_u = refit.n_bin >= 20, use.n_bin >= 20
    seen = (use.n_pixel > 0) & (refit.n_pixel > 0)
    num["EpsLow"], num["EpsHigh"] = 100 * refit.eps[ok_r].min(), 100 * refit.eps[ok_r].max()
    num["UseEpsLow"], num["UseEpsHigh"] = 100 * use.eps[ok_u].min(), 100 * use.eps[ok_u].max()
    ratio = refit.j0[ok_r & ok_u] / use.j0[ok_r & ok_u]
    num["JitterRatioLow"], num["JitterRatioHigh"] = ratio.min(), ratio.max()
    num["JitterMedian"], num["UseJitterMedian"] = 1e3 * np.median(refit.j0[ok_r]), 1e3 * np.median(use.j0[ok_u])
    num["EtaRms"], num["UseEtaRms"] = _eta_rms(refit), _eta_rms(use)
    num["EtaCorr"] = float(np.corrcoef(refit.eta[seen], use.eta[seen])[0, 1])
    num["SkyLow"], num["SkyHigh"] = np.exp(refit.eta[refit.n_pixel > 0]).min(), np.exp(refit.eta[refit.n_pixel > 0]).max()
    num["DriftRms"], num["UseDriftRms"] = 1e3 * np.std(refit.drift), 1e3 * np.std(use.drift)
    okf = fine.n_bin >= 20
    num["FineEpsLow"], num["FineEpsHigh"] = 100 * fine.eps[okf].min(), 100 * fine.eps[okf].max()
    words = ("Blue", "Solar", "Red", "Redder")
    for k, y in enumerate(curves):
        num[f"Drift{words[k]}"] = float(np.std(y))
    num["DriftRedderBlueCorr"] = float(np.corrcoef(curves[0], curves[3])[0, 1])
    num["DriftError"] = float(np.median([1e3 * np.median(d["error"]) for d in drift.values()]))
    num["VariableLow"], num["VariableHigh"] = 100 * refit.variable[ok_r].min(), 100 * refit.variable[ok_r].max()
    num["UseVariableLow"], num["UseVariableHigh"] = 100 * use.variable[ok_u].min(), 100 * use.variable[ok_u].max()
    ge = [100 * b["eps_epoch"] for b in giants["bins"] if b["pairs"] > 0]
    num["GiantStars"], num["GiantEpsLow"], num["GiantEpsHigh"] = giants["stars"], min(ge), max(ge)
    num["Stars"] = int(refit.n_bin.sum())
    fmt = {k: (f"{v:,}".replace(",", "\\,") if isinstance(v, int) else f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}")
           for k, v in num.items()}
    if write:
        support.replace_numbers("lon", {f"lon{k}": v for k, v in fmt.items()})
    print(json.dumps(fmt, indent=1))
    return num


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fit":
        run_fits(sys.argv[2] if len(sys.argv) > 2 else "all")
    elif len(sys.argv) > 1 and sys.argv[1] == "giants":
        print(giants_epsilon())
    else:
        figures()
