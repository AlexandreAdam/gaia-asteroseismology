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
    right = {m: np.abs(z[f"{m}_lognu"] - ref) < core_width(numax) for m in MODELS}     # the right peak won
    out["free_given_template"] = float(right["free"][right["template"]].mean())
    out["template_given_free"] = float(right["template"][right["free"]].mean())
    both_right = right["template"] & right["free"] & both
    out["both_right_within"] = float(np.mean(np.abs(diff[both_right]) < 0.01))
    out["right_by_sigma"] = {f"{s:g}": float(right["template"][z["sigma"] == s].mean()) for s in np.unique(z["sigma"])}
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
        for ax, kind, title in zip(axes, ("kepler", "T"), ("Kepler (no typical epochs)",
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
        support.replace_numbers("tin", tin_numbers(r) | filled_numbers(z))
    (support.DATA / "template_injection" / f"reading{tag}.json").write_text(json.dumps(r, indent=1, default=float))
    return r


FILLED = support.DATA / "template_injection" / "filled_share.npy"


def filled_share() -> np.ndarray:
    """Per star, the share of its KEPSEISMIC light curve's points inside gaps the inpainting filled (runs of a constant
    value): the Kepler mocks read the light curve at DR4's epochs, so an epoch falling there sees a constant, not the
    star. Cached; needs study 72's light curves."""
    if FILLED.exists():
        return np.load(FILLED)
    s72 = _load("s72", "72_kepler_luminous.py")
    kic = np.load(INPUT)["kic"]
    out = np.zeros(kic.size)
    for i, k in enumerate(kic):
        f = s72.load(int(k))["flux"]
        flat = np.zeros(f.size, bool)
        same = np.abs(np.diff(f)) < 1e-9
        flat[1:] |= same
        flat[:-1] |= same
        out[i] = flat.mean()
    np.save(FILLED, out)
    return out


def filled_numbers(z: dict) -> dict:
    """The Kepler arm's bias by ν_max bin on the stars without filled gaps (A60's check), prefix tin."""
    share = filled_share()
    kind = z["kind"].astype(int)
    numax = z["numax_yu"]
    clean = share[z["star"].astype(int)] <= 0.02
    d = z["template_lognu"] - np.log10(numax / MICROHERTZ_PER_DAY)
    b = np.digitize(numax, NU_EDGES[1:-1])
    rng = np.random.default_rng(77)
    out = {"tinFilledStars": str(int((share > 0.02).sum())), "tinFilledHeavy": str(int((share > 0.2).sum())),
           "tinFilledMax": f"{100 * share.max():.0f}"}
    inp = np.load(INPUT)
    n_k = sorted(int(inp[f"tk_{v}"].size) for v in inp["sets"])               # DR4's epochs inside Kepler's span
    out["tinKeplerEpochsSparse"] = f"{n_k[0]}--{n_k[-2]}"
    out["tinKeplerEpochsRich"] = str(n_k[-1])
    t_all = sorted(int(inp[f"t_{v}"].size) for v in inp["sets"])
    out["tinDrFourEpochs"] = f"{t_all[0]}--{t_all[-1]}"
    for k, bn in enumerate(("A", "B", "C", "D")):
        sel = (kind == 0) & (b == k) & clean & np.isfinite(d)
        core = sel & (np.abs(d) < core_width(numax))
        med, err = _median_and_error(d[core], rng)
        out[f"tinCleanBias{bn}"], out[f"tinCleanBiasErr{bn}"] = f"{med:+.3f}", f"{err:.3f}"
    return out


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
    c = pick[("template", "kepler", "all", 1)]                          # 0.5–1 µHz: Kepler's one offset bin (A60)
    out["ttsTemplateKeplerBiasB"], out["ttsTemplateKeplerBiasErrB"] = f"{c['bias']:+.4f}", f"{c['bias_err']:.4f}"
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
    for b, bn in enumerate(("A", "B", "C", "D", "E")):                # the template beside its control, N and errors
        k, n, t = (pick.get(("template", kind, "all", b)) for kind in ("kepler", "N", "T"))
        out[f"tinTemplateBiasErr{bn}"] = f"{k['bias_err']:.3f}"
        out[f"tinNBias{bn}"] = f"{n['bias']:+.3f}"
        out[f"tinControlBias{bn}"] = f"{t['bias']:+.3f}"
        out[f"tinControlBiasErr{bn}"] = f"{t['bias_err']:.3f}"
        out[f"tinControlAlias{bn}"] = f"{100 * t['alias']:.0f}"
        out[f"tinRatio{bn}"] = f"{abs(k['bias']) / k['scatter']:.2f}"
        out[f"tinRatioN{bn}"] = f"{abs(n['bias']) / n['scatter']:.2f}"
    for e, en in (("sparse", "Sparse"), ("rich", "Rich")):
        out[f"tinControlAlias{en}A"] = f"{100 * pick[('template', 'T', e, 0)]['alias']:.0f}"
    out["tinFreeGivenTemplate"] = f"{100 * r['free_given_template']:.0f}"
    out["tinTemplateGivenFree"] = f"{100 * r['template_given_free']:.0f}"
    out["tinBothRightWithin"] = f"{100 * r['both_right_within']:.0f}"
    for s, sn in (("0.001", "One"), ("0.004", "Four"), ("0.016", "Sixteen")):
        out[f"tinRight{sn}"] = f"{100 * r['right_by_sigma'][s]:.0f}"
    out["tinTwoDnllFree"] = f"{r['two_dnll_free_template']:.1f}"
    out["tinTwoDnllOne"] = f"{r['two_dnll_template_one']:.1f}"
    cw = {(c["kind"], c["epochs"], c["nu_bin"]): c for c in r["c"]}
    out["tinCKeplerRichA"] = f"{100 * cw[('kepler', 'rich', 0)]['within']:.0f}"
    out["tinCKeplerSparseA"] = f"{100 * cw[('kepler', 'sparse', 0)]['within']:.0f}"
    out["tinCControlRichA"] = f"{100 * cw[('T', 'rich', 0)]['within']:.0f}"
    out["tinCControlRichB"] = f"{100 * cw[('T', 'rich', 1)]['within']:.0f}"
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


EXAMPLE = 13                                      # KIC 5565602, ν_max 0.43 µHz: low ν_max, models N, P, T, no filled gaps
PROFILES = support.DATA / "template_injection" / "profiles.npz"
PROFILE_MOCKS = (("kepler", "ecl0"), ("kepler", "b45"), ("N", "b45"))     # sparse and rich Kepler, rich N; σ = 4e-3
PROFILE_GRID = np.geomspace(0.1, 2.0, 900)          # µHz: ν_c over the window's aliases around the example's ν_max


def _example_mock(kind: str, set_name: str, sigma: float = 0.004, r: int = 0):
    """The run's own mock (its seed, as the cluster task draws it) of the example star."""
    from gaia_asteroseismology.tasks import template_injection as ti
    inp = ti.load_input(INPUT)
    k, j = ti.KINDS.index(kind), [str(v) for v in inp["sets"]].index(set_name)
    q = (0.001, 0.004, 0.016).index(sigma)
    seed = 77 * 1_000_003 + (((k * 1000 + EXAMPLE) * 100 + j) * 10 + q) * 100 + r
    return ti.make_mock(inp, kind, EXAMPLE, set_name, sigma, seed)


def _profile(args):
    """−log L along ν_c (the linewidth, rms and jitter profiled, warm-started point to point) for one mock and model."""
    import os
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    from gaia_asteroseismology.tasks import template_injection as ti
    from gaia_asteroseismology.validation import misspecification as ms
    kind, set_name, model = args
    t, y, sig, _ = _example_mock(kind, set_name)
    fit = ms.LightCurveFit(t, free=("log_linewidth", "log_amplitude", "jitter"))
    ok = sig < ti.MASKED / 10
    la = float(np.clip(0.5 * np.log10(max(np.var(y[ok]) - np.mean(sig[ok] ** 2), 1e-8)), -4.9, -0.1))
    nll, p = [], None
    for nu in PROFILE_GRID:
        x = np.log10(nu / MICROHERTZ_PER_DAY)
        hold = {**ti.model_hold(model), "log_nu_c": x}
        starts = [[x - 1.0, la, 1e-4]] + ([list(p)] if p is not None else [])
        res = fit.fit_light_curve(y, hold, starts, [(x - 5.0, x + 0.3), (-5.0, 0.0), (0.0, 0.05)], sigma=sig)
        nll.append(res["nll"])
        p = res["p"] if np.all(np.isfinite(res["p"])) else p
    return np.array(nll)


def profiles(procs: int = 6) -> Path:
    """Every example mock's −log L along ν_c for the single mode and the template (bl06), in parallel."""
    from multiprocessing import Pool
    jobs = [(k, s_, m) for k, s_ in PROFILE_MOCKS for m in ("one", "template")]
    with Pool(procs) as pool:
        out = pool.map(_profile, jobs)
    np.savez(PROFILES, grid=PROFILE_GRID, **{f"{k}_{s_}_{m}": v for (k, s_, m), v in zip(jobs, out, strict=True)})
    return PROFILES


def _psd(terms, f):
    """One-sided PSD of SHO terms (σ, ν₀, Q) at f [d⁻¹], normalized to integrate to their variance."""
    from gaia_asteroseismology.stars.star_model import SHOMode, kernel_from_modes
    modes = [SHOMode(float(s_), 1.0 / float(nu), float(q)) for s_, nu, q in terms if s_ > 0]
    p = np.asarray(kernel_from_modes(modes).get_psd(2 * np.pi * f), float)
    fine = np.geomspace(1e-5, 10.0, 20000)
    pf = np.asarray(kernel_from_modes(modes).get_psd(2 * np.pi * fine), float)
    return p * sum(s_**2 for s_, _, _ in terms) / np.trapezoid(pf, fine)


def context_figures():
    """bl05 (the injection, on the example star), bl06 (the likelihood along ν_c of three of its mocks), bl07 (the
    fitted ν_c against the truth, every mock)."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.tasks import template_injection as ti
    s72 = _load("s72", "72_kepler_luminous.py")
    inp = ti.load_input(INPUT)
    kic, numax = int(inp["kic"][EXAMPLE]), float(inp["numax_yu"][EXAMPLE])
    big = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
           "legend.fontsize": 12}
    truth_colour = {"kepler": "k", "N": "tab:purple", "P": "tab:orange", "T": "tab:blue"}
    truth_label = {"kepler": "Kepler", "N": "model N", "P": "model P", "T": "template (control)"}
    with plt.rc_context(big):
        lc = s72.load(kic)                                                       # bl05: the injection
        fig = plt.figure(figsize=(15, 8.5))
        gs = fig.add_gridspec(2, 3, height_ratios=(1, 1), hspace=0.45, wspace=0.28)
        ax = fig.add_subplot(gs[0, :2])
        t, y, sig, _ = _example_mock("kepler", "b45", sigma=0.001)
        ok = sig < ti.MASKED / 10
        ax.plot(lc["t"] - lc["t"].min(), 1e3 * lc["flux"], color="0.75", lw=0.6, label="Kepler, 30-minute cadence")
        ax.plot(t[ok] - t.min(), 1e3 * y[ok], "o", color="k", ms=5,         # DR4's epochs moved to Kepler's start
                label=f"at DR4's epochs, β = 45° ({ok.sum()} in Kepler's span)")
        ax.set(xlabel="days from Kepler's first point", ylabel="flux [ppt]",
               title=f"KIC {kic} (ν_max {numax:.2f} µHz): the real light curve, sampled as Gaia")
        ax.legend(loc="lower left", frameon=False, ncol=2)
        ax = fig.add_subplot(gs[0, 2])
        f = np.geomspace(0.02, 10, 600) / MICROHERTZ_PER_DAY
        fk = lc["f"]
        sel = (fk > f[0]) & (fk < f[-1])
        kern = np.ones(25) / 25
        ax.plot(fk[sel] * MICROHERTZ_PER_DAY, np.convolve(lc["psd"][sel], kern, "same") / MICROHERTZ_PER_DAY,
                color="0.6", lw=1, label="Kepler")
        top = 0.0
        for kind in ("N", "P", "T"):
            p_ = _psd(ti.terms_of(inp, kind, EXAMPLE), f) / MICROHERTZ_PER_DAY
            top = max(top, float(np.max(p_)))
            ax.plot(f * MICROHERTZ_PER_DAY, p_, color=truth_colour[kind], lw=2, label=truth_label[kind])
        ax.axvline(numax, color="k", ls=":", lw=1.2)
        ax.set(xscale="log", yscale="log", xlabel="frequency [µHz]", ylabel="PSD [flux² / µHz]", xlim=(0.02, 10),
               title="the truths' spectra")
        ax.set_ylim(top * 1e-5, top * 2)
        ax.legend(loc="lower left", frameon=False, fontsize=11)
        for i, kind in enumerate(("N", "P", "T")):
            ax = fig.add_subplot(gs[1, i])
            t, y, sig, _ = _example_mock(kind, "b45", sigma=0.004)
            ax.errorbar(t - t[0], 1e3 * y, yerr=1e3 * sig, fmt="o", ms=4, color=truth_colour[kind], elinewidth=0.8)
            ax.set(xlabel="time [d]", title=f"{truth_label[kind]}: a draw, σ = 4 ppt")
            if i == 0:
                ax.set_ylabel("flux [ppt]")
        fig.savefig(support.FIGURES / "bl05_injection_data.pdf", bbox_inches="tight")
        plt.close(fig)

        if PROFILES.exists():                                                    # bl06: the likelihood along ν_c
            z = np.load(PROFILES)
            dnu = float(inp["dnu_yu"][EXAMPLE])
            best = {k: float(z["grid"][np.nanargmin(z[k])]) for k in z.files if k != "grid"}
            support.replace_numbers("tix", {
                "tixKic": str(kic), "tixNumax": f"{numax:.2f}", "tixDnu": f"{dnu:.2f}",
                "tixSparseBest": f"{best['kepler_ecl0_template']:.2f}", "tixRichBest": f"{best['kepler_b45_template']:.2f}",
                "tixRichOneBest": f"{best['kepler_b45_one']:.2f}", "tixNBest": f"{best['N_b45_template']:.3f}",
                "tixNTruth": f"{float(inp['nu_N'][EXAMPLE]) * MICROHERTZ_PER_DAY:.3f}",
                "tixRichOffsetDnu": f"{(best['kepler_b45_template'] - numax) / dnu:+.2f}"})
            fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
            titles = {"kepler_ecl0": "Kepler, sparse (ecliptic)", "kepler_b45": "Kepler, rich (β = 45°)",
                      "N_b45": "model N, rich (β = 45°)"}
            for ax, (kind, set_name) in zip(axes, PROFILE_MOCKS, strict=True):
                key = f"{kind}_{set_name}"
                for m in ("one", "template"):
                    nll = z[f"{key}_{m}"]
                    ax.plot(z["grid"], np.exp(-(nll - np.nanmin(nll))), color=MODEL_COLOURS[m], lw=1.5,
                            label=MODEL_LABELS[m])
                truth = numax if kind == "kepler" else float(inp[f"nu_{kind}"][EXAMPLE]) * MICROHERTZ_PER_DAY
                ax.axvline(truth, color="k", ls="--", lw=1.2, label="truth")
                ax.set(xscale="log", xlim=(0.1, 2.0), title=titles[key], xlabel=r"$\nu_c$ [µHz]")
                ax.set_xticks([0.1, 0.2, 0.5, 1.0, 2.0])
                ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
                ax.xaxis.set_minor_formatter(plt.NullFormatter())
            axes[0].set_ylabel("likelihood / its maximum")
            axes[0].legend(loc="upper right", frameon=False, fontsize=11)
            fig.tight_layout()
            fig.savefig(support.FIGURES / "bl06_injection_likelihood.pdf", bbox_inches="tight")
            plt.close(fig)

        z = dict(np.load(support.DATA / "runs" / NAME / "summary" / "results.npz"))   # bl07: fitted against true
        kind = z["kind"].astype(int)
        true = np.where(kind == 0, z["numax_yu"], z["truth_nu"] * MICROHERTZ_PER_DAY)
        fit = 10 ** z["template_lognu"] * MICROHERTZ_PER_DAY
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), sharex=True, sharey=True)
        bins = np.geomspace(0.05, 10, 120)
        for ax, (k, name) in zip(axes, enumerate(ti.KINDS), strict=True):
            sel = (kind == k) & np.isfinite(fit)
            ax.hist2d(true[sel], fit[sel], bins=[bins, bins], cmap="Greys", norm="log")
            ax.plot([0.05, 10], [0.05, 10], color="tab:red", lw=1, alpha=0.7)
            ax.set(xscale="log", yscale="log", title=truth_label[name], xlabel=r"true $\nu_{\max}$ [µHz]")
        axes[0].set_ylabel(r"fitted $\nu_c$ [µHz]")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bl07_injection_fitted_true.pdf", bbox_inches="tight")
        plt.close(fig)


USABLE_NATS = 3.0                                   # a prior can lift a peak this far below the best (e^3 ≈ 20)


def model_comparison() -> dict:
    """bl08 and numbers tmq: the three models compared where the population needs them, on the true peak. Each mock of
    the truth-started third is paired with the run's grid fit of the same mock (same seed). Per model, truth and ν_max
    bin: the fit on the true peak (2 Δlog L against the single mode, the same number of parameters for the template, two
    more for the free one); the share of mocks whose true peak is a local optimum within ``USABLE_NATS`` of the model's
    best (what a prior on ν_max must overcome); the true peak's scatter; and their ratio, share / scatter², each star's
    information on log ν_max once a prior has picked the peak, relative to the single mode's."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.tasks.template_injection import KINDS, MODELS
    run = dict(np.load(support.DATA / "runs" / NAME / "summary" / "results.npz"))
    tr = dict(np.load(TRUTH_STARTED))

    def key(z):
        return (((z["kind"] * 1000 + z["star"]) * 10 + z["set"]) * 100 + np.round(z["sigma"] * 1e3).astype(int)) * 10 \
            + z["realization"]
    where = {k: i for i, k in enumerate(key(run))}
    j = np.array([where[k] for k in key(tr)])
    kind, numax = tr["kind"].astype(int), tr["numax_yu"]
    ref = np.where(kind == 0, np.log10(numax / MICROHERTZ_PER_DAY), tr["truth"])
    on = {m: np.abs(tr[f"{m}_lognu"] - ref) < core_width(numax) for m in MODELS}
    deficit = {m: np.where(on[m], tr[f"{m}_nll"] - run[f"{m}_nll"][j], np.inf) for m in MODELS}
    b = np.digitize(numax, NU_EDGES[1:-1])
    nb = 4                                                                 # the last bin has too few true peaks
    rng = np.random.default_rng(77)
    out = {"pairs": int(j.size), "kinds": {}}
    for k, kname in enumerate(KINDS):
        res = {q: {m: np.full((nb, 2), np.nan) for m in MODELS} for q in ("fit", "usable", "scatter", "info")}
        for bb in range(nb):
            sel = (kind == k) & (b == bb)
            for m in MODELS:
                both = sel & on["one"] & on[m]
                d2 = 2 * (tr["one_nll"] - tr[f"{m}_nll"])[both]
                use = np.isfinite(deficit[m][sel]) & (deficit[m][sel] < USABLE_NATS)
                dc = (tr[f"{m}_lognu"] - ref)[sel & on[m]]
                boot = []
                for _ in range(200):                                       # the ratio's error, stars resampled
                    u = rng.choice(use, use.size)
                    d = rng.choice(dc, dc.size)
                    boot.append(u.mean() / (1.4826 * np.median(np.abs(d - np.median(d)))) ** 2)
                sc = 1.4826 * np.median(np.abs(dc - np.median(dc)))
                res["fit"][m][bb] = (np.median(d2), 1.2533 * np.std(d2) / np.sqrt(max(d2.size, 1)))
                res["usable"][m][bb] = (use.mean(), np.sqrt(use.mean() * (1 - use.mean()) / use.size))
                res["scatter"][m][bb] = (sc, np.std([1.4826 * np.median(np.abs(x - np.median(x)))
                                                     for x in (rng.choice(dc, dc.size) for _ in range(100))]))
                res["info"][m][bb] = (use.mean() / sc**2, np.std(boot))
            for m in MODELS[::-1]:                                         # relative to the single mode
                res["info"][m][bb] = res["info"][m][bb] / res["info"]["one"][bb][0]
        out["kinds"][kname] = {q: {m: v.tolist() for m, v in d.items()} for q, d in res.items()}

    centres = np.sqrt(np.array(NU_EDGES[:nb]) * np.array(NU_EDGES[1:nb + 1]))
    big = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
           "legend.fontsize": 12}
    panels = (("fit", r"$2\,\Delta\log L$ vs one mode", "fit on the true peak"),
              ("usable", f"true peak within {USABLE_NATS:g} nats [%]", "the prior can pick it"),
              ("scatter", r"scatter of $\log\nu_c$ [dex]", "precision on the true peak"),
              ("info", "information / one mode's", "information per star"))
    styles = {"kepler": ("-", "Kepler"), "N": ("--", "model N"), "T": (":", "control")}
    with plt.rc_context(big):
        fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
        for ax, (q, ylabel, title) in zip(axes, panels, strict=True):
            for kname, (ls, lab) in styles.items():
                if q in ("scatter", "info") and kname == "T":
                    continue
                for m in MODELS:
                    v = np.array(out["kinds"][kname][q][m])
                    y, e = (100 * v[:, 0], 100 * v[:, 1]) if q == "usable" else (v[:, 0], v[:, 1])
                    ax.errorbar(centres * (1 + 0.03 * (MODELS.index(m) - 1)), y, yerr=e, color=MODEL_COLOURS[m], ls=ls,
                                marker="o", ms=5, lw=2, capsize=2)
            ax.set(xscale="log", title=title, ylabel=ylabel, xlabel=r"$\nu_{\max}$ [µHz]", xlim=(0.25, 4.5))
            ax.set_xticks([0.3, 1, 3])
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
            if q in ("fit", "info"):
                ax.axhline(0 if q == "fit" else 1, color="0.5", lw=1)
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], color=MODEL_COLOURS[m], lw=2, label=MODEL_LABELS[m]) for m in MODELS]
        handles += [Line2D([], [], color="k", ls=ls, lw=1.5, label=lab) for ls, lab in styles.values()]
        fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.08))
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bl08_injection_models.pdf", bbox_inches="tight")
        plt.close(fig)

    kk = out["kinds"]
    num = {"tmqPairs": f"{out['pairs']:,}".replace(",", "\\,"), "tmqNats": f"{USABLE_NATS:g}"}
    for kname, kn in (("kepler", "Kepler"), ("N", "N"), ("T", "Control")):
        for m, mn in (("one", "One"), ("template", "Template"), ("free", "Free")):
            for bb, bn in enumerate("AB"):
                num[f"tmq{kn}{mn}Usable{bn}"] = f"{100 * kk[kname]['usable'][m][bb][0]:.0f}"
                num[f"tmq{kn}{mn}Fit{bn}"] = f"{kk[kname]['fit'][m][bb][0]:.1f}"
                if kname != "T":
                    num[f"tmq{kn}{mn}Info{bn}"] = f"{kk[kname]['info'][m][bb][0]:.1f}"
                    num[f"tmq{kn}{mn}Scatter{bn}"] = f"{kk[kname]['scatter'][m][bb][0]:.3f}"
        num[f"tmq{kn}FreeFitCD"] = f"{np.mean([kk[kname]['fit']['free'][bb][0] for bb in (2, 3)]):.1f}"
    support.replace_numbers("tmq", num)
    return out


SCORES = support.DATA / "template_injection" / "posterior_curves.npz"
SCORE_HALF, SCORE_STEP, SCORE_PER_TRUTH = 0.3, 0.003, 30          # dex around the truth, its step; mocks per truth


def _score_mocks() -> list[tuple]:
    """The scored sample: per truth (Kepler, N, the control), ``SCORE_PER_TRUTH`` mocks at T1's noise (σ = 4e-3,
    realization 0) with ν_max below 1 µHz (where the law's information is), drawn at random over stars and sky."""
    from gaia_asteroseismology.tasks import template_injection as ti
    inp = ti.load_input(INPUT)
    rng = np.random.default_rng(770)
    out = []
    for kind in ("kepler", "N", "T"):
        has = np.ones(inp["kic"].size, bool) if kind == "kepler" else inp[f"has_{kind}"].astype(bool)
        stars = np.flatnonzero(has & (inp["numax_yu"] < 1.0))
        pairs = [(int(st), str(se)) for st in stars for se in inp["sets"]]
        for i in rng.choice(len(pairs), SCORE_PER_TRUTH, replace=False):
            out.append((kind, *pairs[i]))
    return out


def _score_curve(args):
    """−log L along log ν_c within ±``SCORE_HALF`` dex of the truth, the other parameters profiled (warm-started)."""
    import os
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    from gaia_asteroseismology.tasks import template_injection as ti
    from gaia_asteroseismology.validation import misspecification as ms
    kind, star, set_name, model = args
    inp = ti.load_input(INPUT)
    k, j = ti.KINDS.index(kind), [str(v) for v in inp["sets"]].index(set_name)
    seed = 77 * 1_000_003 + (((k * 1000 + star) * 100 + j) * 10 + 1) * 100 + 0        # σ index 1 (4e-3), r = 0
    t, y, sig, truth_nu = ti.make_mock(inp, kind, star, set_name, 0.004, seed)
    x0 = np.log10(inp["numax_yu"][star] / MICROHERTZ_PER_DAY) if kind == "kepler" else np.log10(truth_nu)
    grid = x0 + np.arange(-SCORE_HALF, SCORE_HALF + 1e-9, SCORE_STEP)
    free = ("log_linewidth", "log_amplitude", "jitter")
    if model == "free":
        free = ("log_linewidth", "shape", "log_dnu_factor", "log_amplitude", "jitter")
    fit = ms.LightCurveFit(t, free=free)
    ok = sig < ti.MASKED / 10
    la = float(np.clip(0.5 * np.log10(max(np.var(y[ok]) - np.mean(sig[ok] ** 2), 1e-8)), -4.9, -0.1))
    nll, p = [], None
    for x in grid:
        hold = {**ti.model_hold(model), "log_nu_c": x}
        start = [x - 1.0, la, 1e-4] if model != "free" else [x - 1.0, 0.5, 0.0, la, 1e-4]
        bounds = [(x - 5.0, x + 0.3), (-5.0, 0.0), (0.0, 0.05)]
        if model == "free":
            bounds = [(x - 5.0, x + 0.3), (0.0, 1.0), (-0.5, 0.5), (-5.0, 0.0), (0.0, 0.05)]
        res = fit.fit_light_curve(y, hold, [start] + ([list(p)] if p is not None else []), bounds, sigma=sig)
        nll.append(res["nll"])
        p = res["p"] if np.all(np.isfinite(res["p"])) else p
    return x0, np.array(nll)


def posterior_curves(procs: int = 8) -> Path:
    """Every scored mock's likelihood curve for the three models (``_score_curve``), in parallel; saved as it goes."""
    from multiprocessing import Pool
    mocks = _score_mocks()
    jobs = [(kind, st, se, m) for kind, st, se in mocks for m in ("one", "template", "free")]
    with Pool(procs) as pool:
        out = pool.map(_score_curve, jobs, chunksize=1)
    np.savez(SCORES, kind=np.array([j[0] for j in jobs]), star=np.array([j[1] for j in jobs]),
             set=np.array([j[2] for j in jobs]), model=np.array([j[3] for j in jobs]),
             x0=np.array([o[0] for o in out]), nll=np.array([o[1] for o in out]),
             offsets=np.arange(-SCORE_HALF, SCORE_HALF + 1e-9, SCORE_STEP))
    return SCORES


MARGINAL = support.DATA / "template_injection" / "posterior_curves_marginal.npz"
MARGINAL_S, MARGINAL_C_SD = 5, 0.05                 # Lobatto nodes in s (uniform on [0, 1]); the prior's sd on log₁₀ c


def marginal_nodes():
    """(s, log₁₀ c, log weight) of the integration nodes: Lobatto in s (its ends the single mode and the template),
    Gauss–Hermite in log₁₀ c for a Gaussian prior of sd ``MARGINAL_C_SD`` centred on c = 1 (the law's spacing)."""
    from gaia_asteroseismology.star_inference.grid_evaluator import gauss_lobatto
    s_nodes, log_ws = gauss_lobatto(MARGINAL_S, 0.0, 1.0)
    x, w = np.polynomial.hermite_e.hermegauss(3)
    out = [(float(sv), float(MARGINAL_C_SD * xc), float(lw + np.log(wc / np.sqrt(2 * np.pi))))
           for sv, lw in zip(s_nodes, log_ws, strict=True) for xc, wc in zip(x, w, strict=True)]
    return out


def _marginal_curve(args):
    """−log L along log ν_c at one (s, log c) node, the linewidth, rms and jitter profiled (as ``_score_curve``)."""
    import os
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    from gaia_asteroseismology.tasks import template_injection as ti
    from gaia_asteroseismology.validation import misspecification as ms
    kind, star, set_name, s_node, logc = args
    inp = ti.load_input(INPUT)
    k, j = ti.KINDS.index(kind), [str(v) for v in inp["sets"]].index(set_name)
    seed = 77 * 1_000_003 + (((k * 1000 + star) * 100 + j) * 10 + 1) * 100 + 0
    t, y, sig, truth_nu = ti.make_mock(inp, kind, star, set_name, 0.004, seed)
    x0 = np.log10(inp["numax_yu"][star] / MICROHERTZ_PER_DAY) if kind == "kepler" else np.log10(truth_nu)
    grid = x0 + np.arange(-SCORE_HALF, SCORE_HALF + 1e-9, SCORE_STEP)
    fit = ms.LightCurveFit(t, free=("log_linewidth", "log_amplitude", "jitter"))
    ok = sig < ti.MASKED / 10
    la = float(np.clip(0.5 * np.log10(max(np.var(y[ok]) - np.mean(sig[ok] ** 2), 1e-8)), -4.9, -0.1))
    nll, p = [], None
    for x in grid:
        hold = {**ti.model_hold("template"), "shape": s_node, "log_dnu_factor": logc, "log_nu_c": x}
        res = fit.fit_light_curve(y, hold, [[x - 1.0, la, 1e-4]] + ([list(p)] if p is not None else []),
                                  [(x - 5.0, x + 0.3), (-5.0, 0.0), (0.0, 0.05)], sigma=sig)
        nll.append(res["nll"])
        p = res["p"] if np.all(np.isfinite(res["p"])) else p
    return np.array(nll)


def marginal_curves(procs: int = 8) -> Path:
    """The scored mocks' likelihood with s and c integrated over ``marginal_nodes`` (A60: the pipeline integrates the
    shape and the spacing rather than maximizing over them): −log Σ_k w_k L_k along ν_c, saved with the nodes' own."""
    from multiprocessing import Pool
    mocks, nodes = _score_mocks(), marginal_nodes()
    jobs = [(kind, st, se, sv, lc) for kind, st, se in mocks for sv, lc, _ in nodes]
    with Pool(procs) as pool:
        curves = np.array(pool.map(_marginal_curve, jobs, chunksize=1)).reshape(len(mocks), len(nodes), -1)
    logw = np.array([lw for *_, lw in nodes])
    marg = -np.logaddexp.reduce(-curves + logw[None, :, None], axis=1)
    np.savez(MARGINAL, kind=np.array([m[0] for m in mocks]), star=np.array([m[1] for m in mocks]),
             set=np.array([m[2] for m in mocks]), nll=marg, nodes=np.array(nodes), node_nll=curves)
    return MARGINAL


PRIOR_WIDTHS = (0.05, 0.1, 0.15)                   # dex: a Gaussian prior on log ν_max at the truth, the law's scale


def posterior_scores() -> dict:
    """bl09 and numbers tps: each model's whole likelihood curve combined with a prior on log ν_max centred on the
    truth (the population's role: the law predicts each star's ν_max to about 0.1 dex), per mock:

        gain  = log p(x_true | data) − log π(x_true)        [nat; > 0 the data moved the posterior towards the truth]
        mass  = the posterior's share within the alias-free window of the truth
        shift = the posterior mean of log ν_c − the truth   [dex; its mean over mocks is the bias the population inherits]

    A broad likelihood that covers the truth and a sharp one on the right peak both score well; a sharp one on a wrong
    peak scores badly, so the single mode's breadth and the template's precision are judged on one scale."""
    import matplotlib.pyplot as plt
    z = dict(np.load(SCORES))
    off = z["offsets"]
    models = ("one", "template", "free")
    if MARGINAL.exists():                                   # s and c integrated: the pipeline's way (A60)
        mz = np.load(MARGINAL)
        z = {"kind": np.r_[z["kind"], mz["kind"]], "star": np.r_[z["star"], mz["star"]], "set": np.r_[z["set"], mz["set"]],
             "model": np.r_[z["model"], np.full(mz["kind"].size, "marginal")],
             "x0": np.r_[z["x0"], np.full(mz["kind"].size, np.nan)], "nll": np.r_[z["nll"], mz["nll"]], "offsets": off}
        models = models + ("marginal",)
    colour = {**MODEL_COLOURS, "marginal": "tab:olive"}
    label = {**MODEL_LABELS, "marginal": "template, c and s integrated"}
    rng = np.random.default_rng(77)
    numax = {}
    from gaia_asteroseismology.tasks import template_injection as ti
    inp = ti.load_input(INPUT)
    rows = []
    for kind, star, model, x0, nll in zip(z["kind"], z["star"], z["model"], z["x0"], z["nll"], strict=True):
        w = float(core_width(np.array([inp["numax_yu"][int(star)]]))[0])
        ll = -(nll - np.nanmin(nll))
        for sp in PRIOR_WIDTHS:
            lp = -0.5 * (off / sp) ** 2
            post = np.exp(ll + lp - np.nanmax(ll + lp))
            post /= np.trapezoid(post, off)
            prior = np.exp(lp) / np.trapezoid(np.exp(lp), off)
            i0 = int(np.argmin(np.abs(off)))
            rows.append({"kind": str(kind), "model": str(model), "prior": sp,
                         "gain": float(np.log(post[i0]) - np.log(prior[i0])),
                         "mass": float(np.trapezoid(np.where(np.abs(off) < w, post, 0.0), off)),
                         "shift": float(np.trapezoid(off * post, off)),
                         "mass_prior": float(np.trapezoid(np.where(np.abs(off) < w, prior, 0.0), off))})
        numax[int(star)] = w
    out = {}
    for kind in ("kepler", "N", "T"):
        for m in models:
            for sp in PRIOR_WIDTHS:
                r = [q for q in rows if q["kind"] == kind and q["model"] == m and q["prior"] == sp]
                g, ms_, sh, mp = (np.array([q[k] for q in r]) for k in ("gain", "mass", "shift", "mass_prior"))
                boot = lambda v: float(np.std([rng.choice(v, v.size).mean() for _ in range(500)]))   # noqa: E731
                out[(kind, m, sp)] = {"gain": (g.mean(), boot(g)), "mass": (ms_.mean(), boot(ms_)),
                                      "shift": (sh.mean(), boot(sh)), "mass_prior": mp.mean(),
                                      "misled": float(np.mean(g < 0)), "n": int(g.size)}
    big = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
           "legend.fontsize": 12}
    styles = {"kepler": ("-", "Kepler"), "N": ("--", "model N"), "T": (":", "control")}
    panels = (("gain", "information at the truth [nat]", "what the data add to the prior"),
              ("mass", "posterior mass near the truth", "posterior on the right peak"),
              ("shift", "mean posterior shift [dex]", "bias the population inherits"))
    with plt.rc_context(big):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
        for ax, (q, ylabel, title) in zip(axes, panels, strict=True):
            for kind, (ls, _) in styles.items():
                for i, m in enumerate(models):
                    v = np.array([out[(kind, m, sp)][q] for sp in PRIOR_WIDTHS])
                    ax.errorbar(np.array(PRIOR_WIDTHS) * (1 + 0.04 * (i - 1)), v[:, 0], yerr=v[:, 1], ls=ls, marker="o",
                                ms=5, lw=2, capsize=2, color=colour[m])
            if q == "mass":
                ax.plot(PRIOR_WIDTHS, [np.mean([out[(k, "one", sp)]["mass_prior"] for k in styles]) for sp in PRIOR_WIDTHS],
                        color="0.5", lw=1.5, label="the prior alone")
                ax.legend(loc="upper right", frameon=False)
            if q in ("gain", "shift"):
                ax.axhline(0, color="0.5", lw=1)
            ax.set(title=title, ylabel=ylabel, xlabel="prior width on log ν_max [dex]", xticks=PRIOR_WIDTHS)
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], color=colour[m], lw=2, label=label[m]) for m in models]
        handles += [Line2D([], [], color="k", ls=ls, lw=1.5, label=lab) for ls, lab in styles.values()]
        fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.14))
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bl09_injection_posterior.pdf", bbox_inches="tight")
        plt.close(fig)
    num = {"tpsMocks": str(SCORE_PER_TRUTH), "tpsHalf": f"{SCORE_HALF:g}"}
    for kind, kn in (("kepler", "Kepler"), ("N", "N"), ("T", "Control")):
        for m, mn in (("one", "One"), ("template", "Template"), ("free", "Free"), ("marginal", "Marginal")):
            if m not in models:
                continue
            for sp, sn in zip(PRIOR_WIDTHS, ("Narrow", "Mid", "Wide"), strict=True):
                o = out[(kind, m, sp)]
                num |= {f"tps{kn}{mn}Gain{sn}": f"{o['gain'][0]:.2f}", f"tps{kn}{mn}GainErr{sn}": f"{o['gain'][1]:.2f}",
                        f"tps{kn}{mn}Mass{sn}": f"{100 * o['mass'][0]:.0f}", f"tps{kn}{mn}Misled{sn}": f"{100 * o['misled']:.0f}",
                        f"tps{kn}{mn}Shift{sn}": f"{o['shift'][0]:+.3f}", f"tps{kn}{mn}ShiftErr{sn}": f"{o['shift'][1]:.3f}"}
    num["tpsPriorMassMid"] = f"{100 * out[('kepler', 'one', 0.1)]['mass_prior']:.0f}"
    key = [f"{k}|{st}|{se}" for k, st, se in zip(z["kind"], z["star"], z["set"], strict=True)]
    gain = {(r_["kind"], r_["model"], key[i // len(PRIOR_WIDTHS)], r_["prior"]): r_["gain"] for i, r_ in enumerate(rows)}
    for kind, kn in (("kepler", "Kepler"), ("N", "N"), ("T", "Control")):        # paired, same mock: the noise cancels
        for a, b, tag in (("template", "one", "TemplateOne"), ("free", "template", "FreeTemplate"),
                          ("marginal", "template", "MarginalTemplate"), ("marginal", "free", "MarginalFree")):
            if a not in models:
                continue
            d = np.array([gain[(kind, a, k_, 0.1)] - gain[(kind, b, k_, 0.1)]
                          for k_ in sorted({k_ for (kd, _, k_, _) in gain if kd == kind})])
            num[f"tps{kn}Paired{tag}"] = f"{d.mean():+.2f}"
            num[f"tps{kn}Paired{tag}Err"] = f"{d.std() / np.sqrt(d.size):.2f}"
            num[f"tps{kn}Paired{tag}Better"] = f"{100 * np.mean(d > 0):.0f}"
    sd_ratio = []
    for nll in z["nll"]:
        lp = -0.5 * (off / 0.1) ** 2
        post = np.exp(-(nll - np.nanmin(nll)) + lp - np.nanmax(-(nll - np.nanmin(nll)) + lp))
        post /= np.trapezoid(post, off)
        mu = np.trapezoid(off * post, off)
        sd_ratio.append(np.sqrt(np.trapezoid((off - mu) ** 2 * post, off)) / 0.1)
    num["tpsSdRatioLo"], num["tpsSdRatioMed"] = f"{np.percentile(sd_ratio, 25):.2f}", f"{np.median(sd_ratio):.2f}"
    support.replace_numbers("tps", num)
    for k, v in out.items():
        print(k, {q: (round(v[q][0], 3), round(v[q][1], 3)) for q in ("gain", "mass", "shift")}, "misled", round(v["misled"], 2))
    return out


if __name__ == "__main__":
    if "--truth-started" in sys.argv[1:]:
        truth_started(every=3)
    if "--profiles" in sys.argv[1:]:
        print(profiles())
    if "--context" in sys.argv[1:]:
        context_figures()
    if "--models" in sys.argv[1:]:
        model_comparison()
    if "--posterior-curves" in sys.argv[1:]:
        print(posterior_curves())
    if "--posterior-scores" in sys.argv[1:]:
        posterior_scores()
    if "--marginal-curves" in sys.argv[1:]:
        print(marginal_curves())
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
