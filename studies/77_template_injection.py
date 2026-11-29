"""
Study 77: the template as a measuring stick, tested by injection (lab notebook A60; the paper's section on the template;
PLAN T1.6V's first form).

The question the paper must answer before it measures anything: the per-star likelihood uses a fixed, simple template
(three modes and granulation at the scaling relation's spacing, c = 1, s = 1; A59), not a model of the star. Gaia's
epochs see one band of excess power (A57–A59), so the template is a measuring stick: what matters is how its ν_c relates
to the star's ν_max, with what bias and what scatter, on real stars and on stars richer than the template. And would a
single mode do as well? Previous answers came from expected-value (KL) fits of a template against richer models (A57,
A58, A59's shape test); this study fits light curves.

**The mocks** (``build_input``; the cluster task ``template-injection``, module ``tasks.template_injection``): study 72's
199 Kepler luminous giants (Yu et al. 2020's ν_max; log L ≥ 2.5), at each of DR4's six sky positions
(``data/dr4_sampling.npz``: 50–183 epochs), three epoch errors (1, 4 and 16 × 10⁻³; T1's is 4 × 10⁻³) and five
realizations, four truths:

  kepler  the star's real light curve (KEPSEISMIC, the 80-day filter, so nothing slower than ~0.15 µHz and no LSP) at
          DR4's epochs, the nearest Kepler point, Kepler's 48 months limiting the epochs;
  N       draws of the richer model N fitted to the star's Kepler spectrum (a five-mode comb, two free Harvey terms, a
          low-frequency term; study 72);
  P       draws of the ℓ = 0, 1, 2 comb P (the 60 stars it was fitted to);
  T       the control: draws of the adopted template itself at Yu et al.'s ν_max: the fitting method's own bias at Gaia's
          sampling, against which the others are read.

**The fits**: each mock with one mode (s = 0), the adopted template (c = 1, s = 1) and the template with s and c free,
by maximum likelihood (the mean profiled, the jitter free, 24 starts in ν_c over 0.05–5 µHz for every model and star).

**The cluster run** (``run()``; CPU, 1 core each):

  fits     ``template-injection``: 125 tasks, every 125th mock each (~470 mocks, 3 models × 24 starts, the numpy fit:
           nothing compiled, the draws' covariances numpy too); 1 CPU, 4 GB, 8 h (genx: rusty's shared-node partition; the default `gen` gives each task a whole node; 14 s a mock on the laptop over a
           spread sample, ~1.8 h a task; the cluster's cores may be twice slower). v0 (JAX fits) and v1 (JAX draws) were
           cancelled: a JAX compilation took 4–12 minutes on the cluster's CPU nodes.
  summary  ``template-injection-summary``: the shards into results.npz. 1 CPU, 8 GB, 20 min.

The input file (``--build-input``: data/template_injection/mocks.npz, ~5 MB) is copied by hand to
``<results>/gaia-seismo/template-injection-v0/input/mocks.npz`` before the run (done for v0; later versions read it there). On ceph: 125 shard files and one summary,
~50 MB in all (125 shard files).

Usage:

    python studies/77_template_injection.py --build-input      # data/template_injection/mocks.npz
    python studies/77_template_injection.py --time             # a few mocks on the laptop: seconds per mock
    gaia-seismo-jobs plan studies/77_template_injection.py --machine rusty
    gaia-seismo-jobs submit template-injection-v2 --context --resources
    python studies/77_template_injection.py --analyse          # data/runs/template-injection-v2/summary -> bl0*, tin…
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

NAME = "template-injection-v2"
INPUT = support.DATA / "template_injection" / "mocks.npz"
REMOTE_INPUT = "template-injection-v0/input/mocks.npz"      # copied there for v0; v1 reads the same file
MICROHERTZ_PER_DAY = 1e6 / 86400.0
KEPLER_SPAN = 1500.0                 # d: DR4's epochs kept for the Kepler arm (Kepler's 48 months, with room)
NEAREST = 1.0                        # d: an epoch takes a Kepler point at most this far away, or none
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


def _terms(modes) -> np.ndarray:
    """SHO modes as (σ, ν₀ [d⁻¹], Q) rows."""
    return np.array([(m.sigma, 1.0 / m.period, m.Q) for m in modes], float)


def build_input(path: Path = INPUT, stars: int = 0) -> Path:
    """The mocks' file (module docstring); ``stars`` > 0 keeps only the first ``stars`` (tests)."""
    from gaia_asteroseismology.stars.solar_like import nested_template_modes
    s72 = _load("s72", "72_kepler_luminous.py")
    z = np.load(support.DATA / "dr3_rehearsal" / "kepler_yu20.npz")
    yu = {int(k): (float(n), float(en), float(d)) for k, n, en, d in
          zip(z["KIC"], z["numax"], z["e_numax"], z["Dnu"], strict=True)}
    rows = sorted(json.loads((s72.OUT / "compare.json").read_text()), key=lambda r: r["numax_kepler_uhz"])
    if stars:
        rows = rows[:: max(1, len(rows) // stars)][:stars]
    sampling = np.load(support.DATA / "dr4_sampling.npz")
    sets = [k[2:] for k in sampling.files if k.startswith("t_")]
    out = {"sets": np.array(sets), "kic": np.array([r["kic"] for r in rows]),
           "numax_yu": np.array([yu[r["kic"]][0] for r in rows]), "e_numax_yu": np.array([yu[r["kic"]][1] for r in rows]),
           "dnu_yu": np.array([yu[r["kic"]][2] for r in rows])}
    for s in sets:
        t = np.sort(sampling[f"t_{s}"].astype(float))
        out[f"t_{s}"] = t
        out[f"tk_{s}"] = t[t - t.min() <= KEPLER_SPAN]
    lcs = {r["kic"]: s72.load(r["kic"]) for r in rows}
    for s in sets:
        tk = out[f"tk_{s}"]
        k = np.full((len(rows), tk.size), np.nan)
        for i, r in enumerate(rows):
            lc = lcs[r["kic"]]
            ts = tk - tk.min() + lc["t"].min()
            j = np.clip(np.searchsorted(lc["t"], ts), 1, lc["t"].size - 1)
            near = np.where(np.abs(lc["t"][j] - ts) < np.abs(lc["t"][j - 1] - ts), j, j - 1)
            ok = (np.abs(lc["t"][near] - ts) <= NEAREST) & (ts <= lc["t"].max())
            k[i, ok] = lc["flux"][near[ok]]
        out[f"k_{s}"] = k
    for kind in ("N", "P", "T"):
        has, nu, terms, start, count = [], [], [], [], []
        for r in rows:
            if kind == "T":
                n_fit = r["fits"]["N"]
                rms = float(np.sqrt(np.sum(_terms(s72.model_modes("N", np.asarray(n_fit["p"])))[:, 0] ** 2)))
                nu_c = yu[r["kic"]][0] / MICROHERTZ_PER_DAY
                q = 10 ** r["fits"]["T"]["p"][2]
                sig, nu0, qq = nested_template_modes(nu_c, nu_c / q, rms, 1.0, 1.0)
                tr = np.array([(a, b, c) for a, b, c in zip(sig, nu0, qq, strict=True) if a > 0], float)
            elif kind in r["fits"]:
                p = np.asarray(r["fits"][kind]["p"])
                tr, nu_c = _terms(s72.model_modes(kind, p)), 10 ** p[0]
            else:
                tr, nu_c = np.zeros((0, 3)), np.nan
            has.append(tr.shape[0] > 0)
            nu.append(nu_c)
            start.append(sum(count))
            count.append(tr.shape[0])
            terms.append(tr)
        out.update({f"has_{kind}": np.array(has), f"nu_{kind}": np.array(nu), f"terms_{kind}": np.concatenate(terms),
                    f"start_{kind}": np.array(start), f"count_{kind}": np.array(count)})
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return path


def run(local: bool = False, root: str = ""):
    """The cluster run (module docstring); ``local``: 2 tasks of 2 mocks each, for the tests (``root``: the local
    results' project folder holding ``<run>/input/mocks.npz``)."""
    from gaia_asteroseismology.tasks import Run, Stage
    count = 2 if local else N_TASKS
    fits = {"mocks_file": f"{root}/{REMOTE_INPUT}" if root else REMOTE_INPUT}
    if local:
        fits.update({"limit": 2, "realizations": 1, "n_starts": 2})
    return Run(NAME, (
        Stage("fits", "template-injection", fits, count=count, resources={} if local else FITS_CPU),
        Stage("summary", "template-injection-summary", {"from_stage": "fits", "from_count": count},
              resources={} if local else SUMMARY_CPU, depends_on=("fits",))),
        description="Study 77: the template against one mode on injected Kepler light curves and richer models")


def time_fits(n: int = 6):
    """Seconds per mock on the laptop: the first ``n`` mocks of a task's share, on one thread."""
    import os
    os.environ.setdefault("XLA_FLAGS", CPU_ENV["XLA_FLAGS"])
    from gaia_asteroseismology.tasks.registry import TaskContext
    from gaia_asteroseismology.tasks.template_injection import mocks, template_injection
    inp = dict(np.load(INPUT))
    total = len(mocks(inp, [0.001, 0.004, 0.016], 5))
    out = support.DATA / "template_injection" / "timing"
    ctx = TaskContext(NAME, "fits", 0, N_TASKS, out, {})
    t0 = time.time()
    template_injection(ctx, mocks_file=str(INPUT), limit=n)
    dt = (time.time() - t0) / n
    print(f"{total} mocks; {dt:.1f} s per mock (compilation included) -> {total * dt / 3600:.0f} CPU-hours, "
          f"{total / N_TASKS * dt / 60:.0f} min per task of {N_TASKS}")
    return dt


NU_EDGES = (0.25, 0.5, 1.0, 2.0, 4.0, 10.0)          # µHz: Yu et al.'s ν_max bins (the Kepler stars span 0.25–9.4)
EPOCH_EDGES = (0, 55, 95, 10_000)                   # G epochs: sparse, typical, rich (A62, gold-v2)
EPOCH_NAMES = ("sparse", "typical", "rich")
CORE = 0.1                                          # dex: |log ν_c − truth| beyond this is an alias, not a bias
ALIAS_UHZ = 0.184                                   # µHz: Gaia's 63-day precession alias (A62), the nearest one


def core_width(numax_uhz):
    """Half the distance in log ν to the nearest alias at ν_max, at most CORE: inside it an offset is a bias; beyond it
    the next peak of the alias forest may have won (at 1 µHz the alias is 0.08 dex away, at 4 µHz 0.02 dex)."""
    return np.minimum(CORE, 0.5 * np.log10(1 + ALIAS_UHZ / np.asarray(numax_uhz, float)))
MODEL_COLOURS = {"one": "tab:red", "template": "tab:blue", "free": "tab:green"}
MODEL_LABELS = {"one": "one mode", "template": "template (c=1, s=1)", "free": "template, c and s free"}


def _median_and_error(x: np.ndarray, rng) -> tuple[float, float]:
    """The median and its bootstrap error (200 resamples); NaN for fewer than 5 values."""
    x = x[np.isfinite(x)]
    if x.size < 5:
        return np.nan, np.nan
    boots = np.median(rng.choice(x, (200, x.size)), axis=1)
    return float(np.median(x)), float(np.std(boots))


def reading(z: dict) -> dict:
    """The quantities the decisions read (lab notebook A64): per model, truth, ν_max bin and epoch stratum, the alias
    rate, the core bias with its error, the core scatter and the median stated error; ν_c's offset between the free
    template and the adopted one; the free template's c against the truth's."""
    from gaia_asteroseismology.stars.solar_like import large_separation
    from gaia_asteroseismology.tasks.template_injection import KINDS, MODELS
    rng = np.random.default_rng(77)
    kind = z["kind"].astype(int)
    numax = z["numax_yu"]
    ref = np.where(kind == 0, np.log10(numax / MICROHERTZ_PER_DAY), np.log10(z["truth_nu"]))
    nu_bin = np.digitize(numax, NU_EDGES[1:-1])
    ep_bin = np.digitize(z["epochs"], EPOCH_EDGES[1:-1])
    out = {"n": int(kind.size), "cells": []}
    for m in MODELS:
        d = z[f"{m}_lognu"] - ref
        for k, kname in enumerate(KINDS):
            for e in (-1, 0, 1, 2):
                for b in range(len(NU_EDGES) - 1):
                    sel = (kind == k) & (nu_bin == b) & ((ep_bin == e) if e >= 0 else True) & np.isfinite(d)
                    if sel.sum() < 5:
                        continue
                    core = sel & (np.abs(d) < core_width(numax))
                    med, err = _median_and_error(d[core], rng)
                    dc = d[core]
                    out["cells"].append({"model": m, "kind": kname, "epochs": EPOCH_NAMES[e] if e >= 0 else "all",
                                         "nu_bin": b, "n": int(sel.sum()), "alias": float(1 - core.sum() / sel.sum()),
                                         "bias": med, "bias_err": err,
                                         "scatter": float(1.4826 * np.median(np.abs(dc - np.median(dc))))
                                         if dc.size >= 5 else np.nan,
                                         "stated": float(np.nanmedian(z[f"{m}_err"][core])) if core.any() else np.nan})
    both = np.isfinite(z["free_lognu"]) & np.isfinite(z["template_lognu"])
    diff = z["free_lognu"] - z["template_lognu"]
    out["free_minus_template_median"] = float(np.median(diff[both]))
    out["free_minus_template_within"] = float(np.mean(np.abs(diff[both]) < 0.01))
    c_true = np.where(kind == 0, np.log10(z_dnu(z) / (large_separation(numax / MICROHERTZ_PER_DAY) * MICROHERTZ_PER_DAY)),
                      np.where(kind == 3, 0.0, np.nan))
    dc = z["free_logc"] - c_true
    out["c"] = []
    for k in (0, 3):
        for e in range(3):
            for b in range(len(NU_EDGES) - 1):
                sel = (kind == k) & (ep_bin == e) & (nu_bin == b) & np.isfinite(dc) \
                    & (np.abs(z["free_lognu"] - ref) < core_width(numax))
                if sel.sum() >= 5:
                    out["c"].append({"kind": KINDS[k], "epochs": EPOCH_NAMES[e], "nu_bin": b, "n": int(sel.sum()),
                                     "within": float(np.mean(np.abs(dc[sel]) < 0.05)),
                                     "median": float(np.median(dc[sel]))})
    nll = {m: z[f"{m}_nll"] for m in MODELS}
    out["two_dnll_free_template"] = float(np.nanmedian(2 * (nll["template"] - nll["free"])))
    out["two_dnll_template_one"] = float(np.nanmedian(2 * (nll["one"] - nll["template"])))
    return out


def z_dnu(z: dict) -> np.ndarray:
    """Yu et al.'s Δν per row [µHz] (the mocks file's, by star)."""
    inp = dict(np.load(INPUT))
    return np.asarray(inp["dnu_yu"])[z["star"].astype(int)]


TRUTH_STARTED = support.DATA / "template_injection" / "truth_started.npz"


def truth_started_rows(path: Path = TRUTH_STARTED) -> dict:
    """The truth-started fits in the run's row format (``reading`` reads both): the truth's ν_c, no stated errors."""
    z = dict(np.load(path))
    from gaia_asteroseismology.tasks.template_injection import MODELS
    out = {**z, "truth_nu": 10 ** z["truth"]}
    for m in MODELS:
        out[f"{m}_err"] = np.full(z["kind"].size, np.nan)
    return out


def analyse(results: Path | None = None, write_numbers: bool = True, draft: bool = False, truth: bool = False) -> dict:
    """bl01–bl04 and numbers tin… from a summary's results.npz (A60); ``draft``: the laptop's spread sample (A64), its
    figures named bl0*_draft and no numbers written; ``truth``: the truth-started fits (A64: where the right peak sits),
    figures bl0*_truth."""
    import matplotlib.pyplot as plt
    if truth:
        z = truth_started_rows()
    else:
        results = results or support.DATA / "runs" / NAME / "summary" / "results.npz"
        z = dict(np.load(results))
    r = reading(z)
    cells = r["cells"]
    centres = np.sqrt(np.array(NU_EDGES[:-1]) * np.array(NU_EDGES[1:]))
    tag = "_truth" if truth else ("_draft" if draft else "")
    draft = draft or truth
    big = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
           "legend.fontsize": 12}

    def series(model, kind, epochs, key):
        y = np.full(len(centres), np.nan)
        e = np.full(len(centres), np.nan)
        for c in cells:
            if c["model"] == model and c["kind"] == kind and c["epochs"] == epochs:
                y[c["nu_bin"]] = c[key]
                e[c["nu_bin"]] = c.get(key + "_err", np.nan)
        return y, e

    with plt.rc_context(big):
        fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True)       # bl01: the bias, by truth
        for ax, kind, title in zip(axes, ("kepler", "N", "P", "T"),
                                   ("Kepler light curves", "model N", "model P", "control: the template"),
                                   strict=True):
            for m, col in MODEL_COLOURS.items():
                y, e = series(m, kind, "all", "bias")
                ax.errorbar(centres * (1 + 0.04 * list(MODEL_COLOURS).index(m)), y, yerr=e, color=col, marker="o",
                            lw=2, ms=6, capsize=3, label=MODEL_LABELS[m])
            ax.axhline(0, color="k", lw=0.8)
            ax.set(xscale="log", xlim=(0.2, 12), title=title, xlabel=r"$\nu_{\max}$ [µHz]", ylim=(-0.06, 0.06))
        axes[0].set_ylabel(r"bias of $\log\nu_c$ [dex]")
        axes[0].legend(loc="lower left", frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / f"bl01_injection_bias{tag}.pdf", bbox_inches="tight")
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)       # bl02: the alias rate, by epochs
        for ax, ep in zip(axes, EPOCH_NAMES, strict=True):
            for m, col in MODEL_COLOURS.items():
                y, _ = series(m, "N", ep, "alias")      # N: DR4's full epochs (Kepler's arm is sparse only)
                ax.plot(centres, 100 * y, color=col, marker="o", lw=2, ms=6, label=MODEL_LABELS[m])
            ax.set(xscale="log", xlim=(0.2, 12), title=f"{ep} epochs (model N)", xlabel=r"$\nu_{\max}$ [µHz]",
                   ylim=(0, 100))
        axes[0].set_ylabel("aliases [%]")
        axes[0].legend(loc="upper left", frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / f"bl02_injection_aliases{tag}.pdf", bbox_inches="tight")
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)       # bl03: the bias against the error
        for ax, ep in zip(axes, EPOCH_NAMES, strict=True):
            for m in ("template", "free"):
                y, _ = series(m, "N", ep, "bias")
                s_, _ = series(m, "N", ep, "scatter")
                ax.plot(centres, np.abs(y) / s_, color=MODEL_COLOURS[m], marker="o", lw=2, ms=6, label=MODEL_LABELS[m])
            for n_stars, ls in ((100, "--"), (10_000, ":")):
                ax.axhline(1 / np.sqrt(n_stars), color="0.4", ls=ls, lw=1.2)
                ax.text(centres[-1], 1.15 / np.sqrt(n_stars), f"N = {n_stars:,}", ha="right", fontsize=11)
            ax.set(xscale="log", yscale="log", xlim=(0.2, 12), title=f"{ep} epochs", xlabel=r"$\nu_{\max}$ [µHz]", ylim=(3e-3, 3))
        axes[0].set_ylabel("|bias| / per-star scatter")
        axes[0].legend(loc="upper left", frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / f"bl03_injection_budget{tag}.pdf", bbox_inches="tight")
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)       # bl04: c recovered by the free template
        for ax, kind, title in zip(axes, ("kepler", "T"), ("Kepler (sparse epochs only)",
                                                           "control (truth: c = 1)"), strict=True):
            for e, col in zip(range(3), ("tab:orange", "tab:purple", "k"), strict=True):
                y = np.full(len(centres), np.nan)
                for c in r["c"]:
                    if c["kind"] == kind and c["epochs"] == EPOCH_NAMES[e]:
                        y[c["nu_bin"]] = c["within"]
                ax.plot(centres, 100 * y, color=col, marker="o", lw=2, ms=6, label=f"{EPOCH_NAMES[e]} epochs")
            ax.set(xscale="log", xlim=(0.2, 12), title=title, xlabel=r"$\nu_{\max}$ [µHz]", ylim=(0, 100))
        axes[0].set_ylabel(r"$c$ within 0.05 dex [%]")
        axes[0].legend(loc="upper right", frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / f"bl04_injection_spacing{tag}.pdf", bbox_inches="tight")
        plt.close(fig)
    if write_numbers and not draft:
        support.replace_numbers("tin", tin_numbers(r))
    (support.DATA / "template_injection" / f"reading{tag}.json").write_text(json.dumps(r, indent=1, default=float))
    return r


def truth_numbers(r: dict) -> dict:
    """The numbers A64 quotes from the truth-started fits (prefix tts)."""
    pick = {(c["model"], c["kind"], c["epochs"], c["nu_bin"]): c for c in r["cells"]}
    out = {"ttsMocks": f"{r['n']:,}".replace(",", "\\,"),
           "ttsTwoDnllFree": f"{r['two_dnll_free_template']:.1f}", "ttsTwoDnllOne": f"{r['two_dnll_template_one']:.1f}"}
    biases = [abs(c["bias"]) for c in r["cells"] if c["epochs"] == "all" and np.isfinite(c["bias"])]
    out["ttsMaxBias"] = f"{max(biases):.3f}"
    for m, mn in (("one", "One"), ("template", "Template"), ("free", "Free")):
        for kind, kn in (("kepler", "Kepler"), ("N", "N")):
            c = pick[(m, kind, "all", 0)]
            out[f"tts{mn}{kn}Scatter"] = f"{c['scatter']:.3f}"
            out[f"tts{mn}{kn}Stay"] = f"{100 * (1 - c['alias']):.0f}"
            out[f"tts{mn}{kn}Bias"] = f"{c['bias']:+.4f}"
            out[f"tts{mn}{kn}BiasErr"] = f"{c['bias_err']:.4f}"
    return out


def tin_numbers(r: dict) -> dict:
    """The numbers A60 quotes (written with the cluster's results, not the draft's)."""
    pick = {(c["model"], c["kind"], c["epochs"], c["nu_bin"]): c for c in r["cells"]}
    out = {"tinMocks": f"{r['n']:,}".replace(",", "\\,"),
           "tinFreeMinusTemplate": f"{r['free_minus_template_median']:+.3f}",
           "tinFreeWithin": f"{100 * r['free_minus_template_within']:.0f}"}
    for m, mn in (("one", "One"), ("template", "Template"), ("free", "Free")):
        for b, bn in enumerate(("A", "B", "C", "D", "E")):
            c = pick.get((m, "kepler", "all", b))
            if c:
                out[f"tin{mn}Bias{bn}"] = f"{c['bias']:+.3f}"
                out[f"tin{mn}Alias{bn}"] = f"{100 * c['alias']:.0f}"
    return out


def _truth_started_share(args):
    """Worker: mocks i ≡ index (mod count) of every ``every``-th, each fitted by every model from starts at the truth's
    ν_c (two linewidths), so that the optimizer climbs the true peak whether or not it is the tallest (A64)."""
    import os
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    from gaia_asteroseismology.tasks import template_injection as ti
    index, count, every = args
    inp = ti.load_input(INPUT)
    sets = [str(x) for x in inp["sets"]]
    sig_list = [0.001, 0.004, 0.016]
    todo = ti.mocks(inp, sig_list, 5)[::every][index::count]
    fits, rows = {}, []
    for k, star, j, q, r in todo:
        kind, set_name, sigma = ti.KINDS[k], sets[j], sig_list[q]
        mock_seed = 77 * 1_000_003 + (((k * 1000 + star) * 100 + j) * 10 + q) * 100 + r       # the run's own mocks
        t, y, sig, truth_nu = ti.make_mock(inp, kind, star, set_name, sigma, mock_seed)
        x0 = np.log10(inp["numax_yu"][star] / MICROHERTZ_PER_DAY) if kind == "kepler" else np.log10(truth_nu)
        row = {"kind": k, "star": star, "set": j, "sigma": sigma, "realization": r,
               "epochs": int(np.sum(sig < ti.MASKED / 10)), "numax_yu": float(inp["numax_yu"][star]), "truth": x0}
        for m in ti.MODELS:
            key = (set_name, kind == "kepler", m)
            if key not in fits:
                fits[key] = ti.model_fit(t, m)
            grid, bounds = ti.starts_and_bounds(m, y, sig, 2)
            starts = []
            for dq in (1.0, 0.5):                                   # Q = 10 and Q ≈ 3 at the truth's ν_c
                p0 = list(grid[0])
                p0[0], p0[1] = x0, x0 - dq
                starts.append(p0)
            res = fits[key].fit_light_curve(y, ti.model_hold(m), starts, bounds, sigma=sig)
            row[f"{m}_lognu"], row[f"{m}_nll"] = float(res["p"][0]), res["nll"]
            if m == "free":
                row["free_shape"], row["free_logc"] = float(res["p"][2]), float(res["p"][3])
        rows.append(row)
    return rows


def truth_started(every: int = 6, procs: int = 16) -> Path:
    """Every ``every``-th mock of the run, fitted from the truth (``_truth_started_share``), on the laptop."""
    from multiprocessing import Pool
    with Pool(procs) as pool:
        parts = pool.map(_truth_started_share, [(i, procs, every) for i in range(procs)])
    rows = [r for part in parts for r in part]
    np.savez(TRUTH_STARTED, **{k: np.array([r[k] for r in rows]) for k in rows[0]})
    print(len(rows), "mocks fitted from the truth ->", TRUTH_STARTED)
    return TRUTH_STARTED


if __name__ == "__main__":
    if "--truth-started" in sys.argv[1:]:
        truth_started(every=3)
    if "--analyse" in sys.argv[1:]:
        analyse()
    if "--draft" in sys.argv[1:]:
        analyse(support.DATA / "injection_drafts" / "template" / "results.npz", draft=True)
    if "--truth-analyse" in sys.argv[1:]:
        support.replace_numbers("tts", truth_numbers(analyse(truth=True)))
    if "--build-input" in sys.argv[1:]:
        print(build_input())
    if "--time" in sys.argv[1:]:
        time_fits()
