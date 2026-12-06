"""
Study 78: the LSP and ν_max, by injection (lab notebook A61; PLAN T1.13, T1.6L (f)).

A long secondary period will be in a large share of T1's giants (A45: sequence D, up to a third of the luminous
giants), and the first rehearsal showed what it can do (A59): in 10 of its 153 LSP stars the template took the LSP for
the star's oscillation, ν_c at the LSP's frequency with a sharp likelihood, 7 of them among the 43 stars that carry the
law's information; none of the per-star stage's stored diagnostics flagged them (the references kept, the
separability, log K), while ν_c sitting at the LSP's frequency did for 9 of the 10. This study measures, with truths
whose ν_max is known, how often the template is captured, what an LSP does to ν_c when it is not, and which flag
catches the captures, and calibrates that flag.

**The mocks** (``build_input``; the cluster task ``lsp-injection``, module ``tasks.lsp_injection``):

  kepler  study 77's real Kepler light curves at DR4's epochs (six sky positions; the 80-day filter, so no LSP of their
          own) plus an injected LSP, a Gaussian draw of an SHO whose period, rms and quality come from an OGLE donor;
  N       draws of the richer model N fitted to each star's Kepler spectrum, plus the same LSP: every part known;
  ogle    the 300 OGLE-III LMC giants of study 73 (I band, ~8 years at a cadence of days): five segments of each real
          light curve at DR4's LMC epochs (each segment's offset, within its fifth of the room, the one that finds an OGLE
          point within two days for most epochs: OGLE's seasonal gaps), the amplitude scaled from I to G (the simulator's band ratio, RP/G = 0.8, I as
          RP); the truth the fit of the whole dense light curve (study 73's N+L: ν_c and the LSP). Real LSPs, with
          whatever shape they have; the truth a model fit too.

**The LSP population** (the donors): each of the 300 OGLE fits gives an LSP's period P_L, rms σ_L and quality Q_L beside
its oscillation's ν_c and rms. A Kepler star takes as its r-th donor (r < 5) the r-th OGLE star nearest in log ν_c, and
the donor's sequence-D scaling: P_L = (P_L ν_c)_donor / ν_max, σ_L = (σ_L / σ_osc)_donor σ_osc, Q_L the donor's (clipped
to 1–30). So the LSPs' periods follow the oscillation's (some fall below the model's 300-day prior at high ν_max: T1.6L
(f)'s question, measured here) and their amplitudes span OGLE's ratios.

**The fits**: each mock with the adopted template (c = 1, s = 1) without an LSP, and with T1.13's LSP term, by maximum
likelihood from a grid of twelve ν_c starts (times three LSP periods), every start's optimum stored; the epoch errors 1, 4
and 16 × 10⁻³, five realizations.

**The cluster run** (``run()``; CPU, 1 core each):

  fits     ``lsp-injection``: 125 tasks, every 125th mock each (~320 mocks; the template from 12 starts, with the LSP
           from 36; the numpy fit and numpy draws, nothing compiled); 1 CPU, 4 GB, 8 h (24 s a mock on the laptop over a
           spread sample, ~2.1 h a task; the cluster's cores may be twice slower). The first submission was cancelled
           before it ran: its draws compiled JAX, 4–12 minutes a compilation on the cluster's CPU nodes.
  summary  ``lsp-injection-summary``: the shards into results.npz. 1 CPU, 8 GB, 20 min.

The input file (``--build-input``: data/lsp_injection/mocks.npz, a few MB) is copied by hand to
``<results>/gaia-seismo/lsp-injection-v0/input/mocks.npz``. On ceph: 125 shard files and one summary, ~100 MB.

Usage:

    python studies/78_lsp_injection.py --build-input     # needs study 77's mocks.npz and study 73's data
    python studies/78_lsp_injection.py --time
    gaia-seismo-jobs plan studies/78_lsp_injection.py --machine rusty
    gaia-seismo-jobs submit lsp-injection-v1 --context --resources
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import study_support as support  # noqa: E402

NAME = "lsp-injection-v1"
INPUT = support.DATA / "lsp_injection" / "mocks.npz"
REMOTE_INPUT = "lsp-injection-v0/input/mocks.npz"            # copied there for v0; v1 reads the same file
KEPLER_INPUT = support.DATA / "template_injection" / "mocks.npz"            # study 77's
MICROHERTZ_PER_DAY = 1e6 / 86400.0
DONORS = 5                            # = realizations
I_TO_G = 1.0 / 0.8                    # the simulator's band ratio (waveforms.PULSATION_BAND_RATIO): RP/G = 0.8, I as RP
OGLE_NEAREST = 2.0                    # d
N_TASKS = 125
CPU_ENV = {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
           "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}     # one core: numpy's BLAS too (OMP_NUM_THREADS is set
#                                                                 at run time from SLURM_CPUS_PER_TASK, jobs.bundles)
FITS_CPU = {"partition": "genx", "cpus_per_task": 1, "mem": "4G", "time": "08:00:00", "environment": CPU_ENV}
SUMMARY_CPU = {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "00:20:00", "environment": CPU_ENV}


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ogle_truths() -> list[dict]:
    """Study 73's N+L fits of the dense OGLE light curves: ν_c [d⁻¹], the oscillation's rms, the LSP (P, σ, Q)."""
    s72, s73 = _load("s72", "72_kepler_luminous.py"), _load("s73", "73_ogle_lmc.py")
    out = []
    for r in json.loads((s73.OUT / "compare.json").read_text()):
        f = r["fits"].get("N+L")
        if f is None:
            continue
        p = np.asarray(f["p"])
        modes, _, _ = s73.gp_parts("N+L", p, s72)
        osc = modes[:-1]
        lsp = modes[-1]
        out.append({"id": r["id"], "nu": 10 ** p[0], "osc_rms": float(np.sqrt(sum(m.sigma**2 for m in osc))),
                    "lsp_sigma": lsp.sigma, "lsp_period": lsp.period, "lsp_q": lsp.Q})
    return out


def build_input(path: Path = INPUT, kepler_input: Path = KEPLER_INPUT, stars: int = 0, ogle: int = 0) -> Path:
    """The mocks' file (module docstring); ``stars``, ``ogle`` > 0 keep only that many (tests)."""
    s73 = _load("s73", "73_ogle_lmc.py")
    k = dict(np.load(kepler_input))
    if stars:
        keep = np.arange(min(stars, k["kic"].size))
        for key in ("kic", "numax_yu", "e_numax_yu", "dnu_yu", "has_N", "nu_N", "count_N"):
            k[key] = k[key][keep]
        for s in k["sets"]:
            k[f"k_{s}"] = k[f"k_{s}"][keep]
        rows = [k["terms_N"][a:a + n] for a, n in zip(k["start_N"][keep], k["count_N"], strict=True)]
        k["terms_N"], k["start_N"] = np.concatenate(rows), np.cumsum([0] + [len(x) for x in rows])[:-1]
    out = {key: v for key, v in k.items() if key.split("_")[0] in ("sets", "kic", "numax", "e", "dnu", "t", "tk", "k")
           or key.endswith("_N")}
    out["osc_rms"] = np.array([float(np.sqrt(np.sum(k["terms_N"][a:a + n, 0] ** 2)))
                               for a, n in zip(k["start_N"], k["count_N"], strict=True)])
    og = ogle_truths()
    if ogle:
        og = og[:ogle]
    lnu = np.log10([o["nu"] for o in og])
    nu_k = np.log10(k["numax_yu"] / MICROHERTZ_PER_DAY)
    shape = (nu_k.size, DONORS)
    lsp = {"period": np.zeros(shape), "sigma": np.zeros(shape), "q": np.zeros(shape)}
    for i, x in enumerate(nu_k):
        for r, j in enumerate(np.argsort(np.abs(lnu - x))[:DONORS]):
            d = og[j]
            lsp["period"][i, r] = d["lsp_period"] * d["nu"] / 10**x
            lsp["sigma"][i, r] = d["lsp_sigma"] / d["osc_rms"] * out["osc_rms"][i]
            lsp["q"][i, r] = np.clip(d["lsp_q"], 1.0, 30.0)
    out.update({f"lsp_{key}": v for key, v in lsp.items()})
    t = np.asarray(k["t_lmc"], float)
    flux = np.full((len(og), DONORS, t.size), np.nan)
    for i, o in enumerate(og):
        lc = s73.load(o["id"])
        room = max(lc["t"].max() - lc["t"].min() - (t.max() - t.min()), 0.0)
        for r in range(DONORS):            # segment r: the offset within its fifth of the room covering most epochs
            best = None
            for off in np.linspace(r, r + 1, 25)[:-1] * room / DONORS:
                ts = t - t.min() + lc["t"].min() + off
                j = np.clip(np.searchsorted(lc["t"], ts), 1, lc["t"].size - 1)
                near = np.where(np.abs(lc["t"][j] - ts) < np.abs(lc["t"][j - 1] - ts), j, j - 1)
                ok = (np.abs(lc["t"][near] - ts) <= OGLE_NEAREST) & (ts <= lc["t"].max())
                if best is None or ok.sum() > best[0].sum():
                    best = (ok, near)
            ok, near = best
            flux[i, r, ok] = I_TO_G * lc["y"][near[ok]]
    out.update({"ogle_t": t, "ogle_flux": flux, "ogle_id": np.array([o["id"] for o in og]),
                "ogle_nu": np.array([o["nu"] for o in og]),
                "ogle_osc_rms": I_TO_G * np.array([o["osc_rms"] for o in og]),
                "ogle_lsp_sigma": I_TO_G * np.array([o["lsp_sigma"] for o in og]),
                "ogle_lsp_period": np.array([o["lsp_period"] for o in og]),
                "ogle_lsp_q": np.array([o["lsp_q"] for o in og])})
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return path


def run(local: bool = False, root: str = ""):
    """The cluster run (module docstring); ``local``: 2 tasks of 2 mocks each (tests; ``root`` the local results'
    project folder holding ``<run>/input/mocks.npz``)."""
    from gaia_asteroseismology.tasks import Run, Stage
    count = 2 if local else N_TASKS
    fits = {"mocks_file": f"{root}/{REMOTE_INPUT}" if root else REMOTE_INPUT, "prior": "t1-v1"}
    if local:
        fits.update({"limit": 2, "realizations": 1, "n_starts": 2, "sets": "b70"})
    return Run(NAME, (
        Stage("fits", "lsp-injection", fits, count=count, resources={} if local else FITS_CPU),
        Stage("summary", "lsp-injection-summary", {"from_stage": "fits", "from_count": count},
              resources={} if local else SUMMARY_CPU, depends_on=("fits",))),
        description="Study 78: the LSP and nu_max, injected into Kepler, richer and OGLE stars at DR4's epochs")


def time_fits(n: int = 6):
    """Seconds per mock on the laptop (one thread)."""
    import os
    os.environ.setdefault("XLA_FLAGS", CPU_ENV["XLA_FLAGS"])
    from gaia_asteroseismology.tasks.lsp_injection import lsp_injection, mocks
    from gaia_asteroseismology.tasks.registry import TaskContext
    inp = dict(np.load(INPUT))
    total = len(mocks(inp, ["b70", "ecl0", "b45", "b20", "bulge", "lmc"], [0.001, 0.004, 0.016], DONORS))
    ctx = TaskContext(NAME, "fits", 0, N_TASKS, support.DATA / "lsp_injection" / "timing", {})
    t0 = time.time()
    lsp_injection(ctx, mocks_file=str(INPUT), limit=n)
    dt = (time.time() - t0) / n
    print(f"{total} mocks; {dt:.1f} s per mock (compilation included) -> {total * dt / 3600:.0f} CPU-hours, "
          f"{total / N_TASKS * dt / 60:.0f} min per task of {N_TASKS}")
    return dt


CAPTURE = 0.3                 # dex: ν_c within this of the LSP's frequency, and this far from the truth, is a capture
CORE = 0.1                    # dex: |log ν_c − truth| within this is a measurement (its offset a bias)
RATIO_EDGES = (0.0, 0.5, 1.0, 2.0, 4.0, 1e9)   # σ_L / σ_osc: the LSP's strength against the oscillation's
FLAG_DEX = np.linspace(0.05, 1.0, 20)          # thresholds of the flag |log ν_c − log f_L(fitted)| < θ


def lsp_reading(z: dict) -> dict:
    """What the decisions read (lab notebook A64): per model, truth and LSP strength, the capture rate, the other aliases
    and the core bias; the flag's recall and false alarms over its threshold; the LSPs below the prior's 300-day edge."""
    from gaia_asteroseismology.tasks.lsp_injection import KINDS, MODELS
    kind = z["kind"].astype(int)
    truth = np.log10(z["truth_nu"])
    fl = np.log10(z["truth_fl"])
    resolvable = np.abs(fl - truth) > CAPTURE              # an LSP within 0.3 dex of ν_c cannot be told apart by frequency
    r_bin = np.digitize(z["truth_ratio"], RATIO_EDGES[1:-1])
    below = 1.0 / z["truth_fl"] < 300.0                    # an LSP faster than the model's prior allows
    out = {"n": int(kind.size), "resolvable": float(resolvable.mean()), "below_edge": float(below.mean()), "cells": [],
           "ratio": {"median": float(np.median(z["truth_ratio"])), "p99": float(np.quantile(z["truth_ratio"], 0.99)),
                     "max": float(np.max(z["truth_ratio"]))}}
    caught = {}
    for m in MODELS:
        nu = z[f"{m}_lognu"]
        cap = resolvable & (np.abs(nu - fl) < CAPTURE) & (np.abs(nu - truth) > CAPTURE)
        core = np.abs(nu - truth) < np.minimum(CORE, 0.5 * np.log10(1 + 0.184 / (z["truth_nu"] * 1e6 / 86400.0)))
        #      the alias-free window: half the distance to Gaia's 0.184 µHz precession alias, at most CORE (A64)
        caught[m] = cap
        for k, kname in enumerate(KINDS):
            for b in range(-1, len(RATIO_EDGES) - 1):
                for edge in ("all", "below", "inside"):
                    sel = (kind == k) & resolvable & ((r_bin == b) if b >= 0 else True)
                    sel &= below if edge == "below" else (~below if edge == "inside" else True)
                    if sel.sum() < 5:
                        continue
                    d = (nu - truth)[sel & core]
                    out["cells"].append({"model": m, "kind": kname, "ratio_bin": b, "edge": edge, "n": int(sel.sum()),
                                         "capture": float(cap[sel].mean()), "core": float(core[sel].mean()),
                                         "bias": float(np.median(d)) if d.size >= 5 else np.nan})
    near = np.abs(z["lsp_lognu"] - z["lsp_fl"])            # the flag, from the LSP model's own fit only
    out["flag"] = []
    for k, kname in enumerate(KINDS):
        sel = (kind == k) & resolvable
        pos, neg = sel & caught["lsp"], sel & ~caught["lsp"]
        for th in FLAG_DEX:
            out["flag"].append({"kind": kname, "threshold": float(th), "captured": int(pos.sum()), "others": int(neg.sum()),
                                "recall": float(np.mean(near[pos] < th)) if pos.any() else np.nan,
                                "false_alarm": float(np.mean(near[neg] < th)) if neg.any() else np.nan})
    return out


def analyse(results: Path | None = None, write_numbers: bool = True, draft: bool = False) -> dict:
    """bn01–bn03 and numbers lin… from a summary's results.npz (A61); ``draft``: the laptop's spread sample (A64), its
    figures named bn0*_draft and no numbers written."""
    import matplotlib.pyplot as plt
    results = results or support.DATA / "runs" / NAME / "summary" / "results.npz"
    z = dict(np.load(results))
    r = lsp_reading(z)
    tag = "_draft" if draft else ""
    centres = [0.25, 0.7, 1.4, 2.8, 6.0]
    big = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
           "legend.fontsize": 12}
    colours = {"template": "tab:blue", "lsp": "tab:green"}
    labels = {"template": "template", "lsp": "template + LSP"}

    def series(model, kind, key, edge="all"):
        y = np.full(len(centres), np.nan)
        for c in r["cells"]:
            if c["model"] == model and c["kind"] == kind and c["edge"] == edge and c["ratio_bin"] >= 0:
                y[c["ratio_bin"]] = c[key]
        return y

    from matplotlib.ticker import NullFormatter

    def ticks(ax, values):
        ax.set_xticks(values, [f"{v:g}" for v in values])
        ax.xaxis.set_minor_formatter(NullFormatter())

    titles = {"kepler": "Kepler + injected LSP", "N": "model N + injected LSP", "ogle": "OGLE (real LSPs)"}
    with plt.rc_context(big):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)       # bn01: how often the LSP captures ν_c
        for ax, kind in zip(axes, ("kepler", "N", "ogle"), strict=True):
            for m in ("template", "lsp"):
                ax.plot(centres, 100 * series(m, kind, "capture"), color=colours[m], marker="o", lw=2, ms=6,
                        label=labels[m])
            ax.set(xscale="log", xlim=(0.15, 5), title=titles[kind], xlabel=r"LSP rms / oscillation rms", ylim=(0, 10))
            ticks(ax, (0.25, 0.5, 1, 2, 4))
        axes[0].set_ylabel(r"$\nu_c$ captured by the LSP [%]")
        axes[0].legend(loc="upper left", frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / f"bn01_lsp_capture{tag}.pdf", bbox_inches="tight")
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)       # bn02: the bias left when not captured
        for ax, kind in zip(axes, ("kepler", "N", "ogle"), strict=True):
            for m in ("template", "lsp"):
                ax.plot(centres, series(m, kind, "bias"), color=colours[m], marker="o", lw=2, ms=6, label=labels[m])
            ax.axhline(0, color="k", lw=0.8)
            ax.set(xscale="log", xlim=(0.15, 5), title=titles[kind], xlabel=r"LSP rms / oscillation rms", ylim=(-0.08, 0.08))
            ticks(ax, (0.25, 0.5, 1, 2, 4))
        axes[0].set_ylabel(r"bias of $\log\nu_c$ [dex]")
        axes[0].legend(loc="lower left", frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / f"bn02_lsp_bias{tag}.pdf", bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 5))                                # bn03: the flag's trade-off
        for kind, col in zip(("kepler", "N", "ogle"), ("tab:blue", "tab:orange", "k"), strict=True):
            rows = [f for f in r["flag"] if f["kind"] == kind]
            if rows and rows[0]["captured"] >= 3:
                ax.plot([100 * f["false_alarm"] for f in rows], [100 * f["recall"] for f in rows], marker="o", ms=4,
                        lw=2, color=col, label=f"{titles[kind]} ({rows[0]['captured']} captured)")
        ax.plot([0, 100], [0, 100], color="0.6", ls=":")
        ax.set(xlabel="false alarms [%]", ylabel="captures flagged [%]", xlim=(0, 100), ylim=(0, 100))
        ax.legend(loc="lower right", frameon=False, fontsize=11)
        fig.tight_layout()
        fig.savefig(support.FIGURES / f"bn03_lsp_flag{tag}.pdf", bbox_inches="tight")
        plt.close(fig)
        edge = edge_reading(z)                                                # bn04: the prior's 300-day edge
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, m in zip(axes, ("template", "lsp"), strict=True):
            for side, ls in (("below", "-"), ("inside", "--")):
                rows = [e for e in edge if e["model"] == m and e["edge"] == side]
                ax.plot([e["numax"] for e in rows], [100 * e["capture"] for e in rows], color=colours[m], ls=ls,
                        marker="o", lw=2, ms=6, label="LSP period < 300 d" if side == "below" else "≥ 300 d")
            ax.set(xscale="log", title=labels[m], xlabel=r"$\nu_{\max}$ [µHz]", ylim=(0, 20))
            ticks(ax, (0.5, 1, 2, 5))
        axes[0].set_ylabel(r"$\nu_c$ captured by the LSP [%]")
        axes[0].legend(loc="upper left", frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / f"bn04_lsp_edge{tag}.pdf", bbox_inches="tight")
        plt.close(fig)
    r["edge"] = edge_reading(z)
    r["core77"] = core_against_study77(z)
    (support.DATA / "lsp_injection" / f"reading{tag}.json").write_text(json.dumps(r, indent=1, default=float))
    if write_numbers and not draft:
        support.replace_numbers("lin", lin_numbers(r))
    return r


NUMAX_EDGES = (0.3, 1.0, 3.0, 10.0)   # µHz: bn04's bins (the Kepler and N mocks)


def edge_reading(z: dict) -> list[dict]:
    """Capture rate of the Kepler and N mocks by ν_max bin, LSPs faster than the prior's 300-day edge against slower."""
    truth, fl = np.log10(z["truth_nu"]), np.log10(z["truth_fl"])
    numax = z["truth_nu"] * MICROHERTZ_PER_DAY
    base = (np.abs(fl - truth) > CAPTURE) & (z["kind"] < 2)
    below = 1.0 / z["truth_fl"] < 300.0
    out = []
    for m in ("template", "lsp"):
        nu = z[f"{m}_lognu"]
        cap = (np.abs(nu - fl) < CAPTURE) & (np.abs(nu - truth) > CAPTURE)
        for lo, hi in zip(NUMAX_EDGES, NUMAX_EDGES[1:], strict=False):
            for side, e in (("below", below), ("inside", ~below)):
                sel = base & e & (numax >= lo) & (numax < hi)
                if sel.sum() >= 20:
                    out.append({"model": m, "edge": side, "numax": float(np.sqrt(lo * hi)), "lo": lo, "hi": hi,
                                "n": int(sel.sum()), "capture": float(cap[sel].mean())})
    return out


def core_against_study77(z: dict, path: Path | None = None) -> list[dict]:
    """Share of fits within the alias-free window of the truth, model N's mocks, by noise: study 77's (the same stars,
    epochs and seeds, no LSP) against study 78's, the template without and with the LSP term."""
    path = path or support.DATA / "runs" / "template-injection-v2" / "summary" / "results.npz"
    if not path.exists():
        return []
    a = dict(np.load(path))

    def window(nu):
        return np.minimum(CORE, 0.5 * np.log10(1 + 0.184 / (nu * MICROHERTZ_PER_DAY)))
    out = []
    for s in (1e-3, 4e-3, 16e-3):
        sa = (a["kind"] == 1) & (a["sigma"] == s) & np.isfinite(a["truth_nu"])
        sb = (z["kind"] == 1) & (z["sigma"] == s) & (np.abs(np.log10(z["truth_fl"] / z["truth_nu"])) > CAPTURE)
        row = {"sigma": s, "none": float(np.mean(np.abs(a["template_lognu"][sa] - np.log10(a["truth_nu"][sa]))
                                                 < window(a["truth_nu"][sa])))}
        for m in ("template", "lsp"):
            row[m] = float(np.mean(np.abs(z[f"{m}_lognu"][sb] - np.log10(z["truth_nu"][sb])) < window(z["truth_nu"][sb])))
        out.append(row)
    return out


def lin_numbers(r: dict) -> dict:
    """The numbers A61 quotes (written with the cluster's results)."""
    out = {"linMocks": f"{r['n']:,}".replace(",", "\\,"), "linBelowEdge": f"{100 * r['below_edge']:.0f}"}
    out |= {"linRatioMed": f"{r['ratio']['median']:.2f}", "linRatioNinetyNine": f"{r['ratio']['p99']:.1f}",
            "linRatioMax": f"{r['ratio']['max']:.1f}"}
    pct = lambda v: f"{100 * v:.1f}"                                          # noqa: E731
    word = {"template": "Template", "lsp": "Lsp"}
    kword = {"kepler": "Kepler", "N": "N", "ogle": "Ogle"}
    for c in r["cells"]:
        if c["ratio_bin"] == -1 and c["edge"] in ("below", "inside"):
            out[f"linCapture{word[c['model']]}{kword[c['kind']]}{c['edge'].capitalize()}"] = pct(c["capture"])
        if c["ratio_bin"] == -1 and c["edge"] == "all":
            out[f"linCore{word[c['model']]}{kword[c['kind']]}"] = f"{100 * c['core']:.0f}"
    biases = [abs(c["bias"]) for c in r["cells"] if c["edge"] == "all" and c["ratio_bin"] >= 0 and c["n"] >= 1000
              and np.isfinite(c["bias"])]
    out["linBiasMax"] = f"{max(biases):.3f}"
    for e in r.get("edge", []):
        if e["lo"] == 1.0:
            out[f"linEdge{word[e['model']]}{e['edge'].capitalize()}"] = pct(e["capture"])
            out[f"linEdgeN{e['edge'].capitalize()}"] = f"{e['n']:,}".replace(",", "\\,")
    for row, tag in zip(r.get("core77", []), ("One", "Four", "Sixteen"), strict=False):
        for k, w in (("none", "None"), ("template", "Template"), ("lsp", "Lsp")):
            out[f"linCoreN{tag}{w}"] = f"{100 * row[k]:.1f}"
    for f in r["flag"]:                                                       # the flag at θ = 0.3 and 0.6 dex
        for th, tw in ((0.3, "Narrow"), (0.6, "Wide")):
            if abs(f["threshold"] - th) < 1e-6:
                k = kword[f["kind"]]
                out[f"linFlag{k}{tw}Recall"] = f"{100 * f['recall']:.0f}"
                out[f"linFlag{k}{tw}False"] = f"{100 * f['false_alarm']:.1f}"
                out[f"linFlag{k}Captured"] = str(f["captured"])
                tp, fp = f["recall"] * f["captured"], f["false_alarm"] * f["others"]
                out[f"linFlag{k}{tw}Precision"] = f"{100 * tp / (tp + fp):.0f}"
    for c in r["cells"]:
        if c["ratio_bin"] == -1 and c["edge"] == "all":
            key = {"template": "Template", "lsp": "Lsp"}[c["model"]] + {"kepler": "Kepler", "N": "N",
                                                                         "ogle": "Ogle"}[c["kind"]]
            out[f"linCapture{key}"] = f"{100 * c['capture']:.1f}"
    return out


if __name__ == "__main__":
    if "--analyse" in sys.argv[1:]:
        analyse()
    if "--draft" in sys.argv[1:]:
        analyse(support.DATA / "injection_drafts" / "lsp" / "results.npz", draft=True)
    if "--build-input" in sys.argv[1:]:
        print(build_input())
    if "--time" in sys.argv[1:]:
        time_fits()
