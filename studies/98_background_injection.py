"""
Study 98: the extended template on real light curves: does a free background earn its keep, and does it move ν_c?
(lab notebook A66, "An extended background").

Study 97 measured the template's mismatch with model N on the Kepler giants' power spectra: a free granulation and
envelope background, in place of the template's tied granulation term, nearly halves it and removes the plain
template's centre offset. Part of that is by construction (model N's background has the same form), and it is at
unlimited data. This study asks the same of light curves at DR4's epochs and T1's noise, real ones included:

  * the mocks: study 78's (``lsp-injection``; its input on ceph), one realization at T1's noise (σ = 4 × 10⁻³): the 199
    Kepler giants' real light curves read at DR4's epochs at six sky positions, the same with model N's draws, each with
    an LSP from its OGLE donor, and the 300 real OGLE-III LMC light curves at DR4's LMC epochs (truth: the dense light
    curve's N+L fit): 2 688 mocks;
  * the models, each by maximum likelihood from the same starts (``LightCurveFit``): ``lsp``, the template with its
    LSP (study 78's); ``lsp_bg``, the same with the template's tied granulation term replaced by free granulation and
    envelope terms at model N's median frequencies (0.295 and 1.30 ν_c), their amplitudes fitted, also started from
    ``lsp``'s optimum, each term Harvey's profile 1/(1 + x⁴) (an SHO of quality 1/√2, x = 2πν/ω₀); and ``lsp_bgk``, the
    same with Karoff's profile 1/(1 + x² + x⁴) (quality 1/√3, as in Huber et al. 2009: a ν⁻² stretch below the ν⁻⁴
    tail, more power around the knee, where the faint stars' bias lives, study 93 v1).

  fits     200 tasks (``lsp-injection --models lsp,lsp_bg,lsp_bgk``), 13–14 mocks each: genx, 1 CPU, 4 GB, 3 hours.
           Each task saves its rows after every mock and resumes from them when rerun (``asl resubmit`` after a time
           limit loses at most one mock a task).
  summary  1 task (``lsp-injection-summary --partial``: an unfinished task gives the mocks it saved). genx, 1 CPU,
           8 GB, 20 min.

**v0 timed out** (2026-12-01): its 50 tasks of ~54 mocks all hit the 3-hour limit, and wrote nothing (rows were saved
only at the end). Measured on the laptop afterwards, a mock costs 29 s (Kepler), 49 s (model N) and 119 s (OGLE) for the
three models, about 47 s on average, so a v0 task needed about 45 laptop-minutes: genx was more than four times slower,
or some mocks run far longer than these three. v1 prints each mock's time, so the logs will say which.

Cost: 2 688 mocks; at genx's v0 rate (at least 200 s a mock) about 150 CPU-hours, worst case 600 (200 tasks × 3 hours).
50 tasks run at once (genx's per-user limit), so four waves, about 3 hours' wall time at that rate. On ceph: 200 shards
(and as many partial files while running) and a summary, a few MB.

**The reading, fixed before the data** (``--read``; figure bt01, numbers ``bgi``), by kind (Kepler, model N, OGLE):

  * whether the background earns its keep, for each profile: Δ = −log L(lsp) + log L(lsp_bg or lsp_bgk) per mock, and
    ΔBIC = 2Δ − 2 ln n (two parameters more); the share of mocks with ΔBIC > 0 and the median Δ. On model N's mocks
    the Harvey background should win (N's background has its form); on Kepler's and OGLE's it is the real test;
  * Harvey or Karoff: −log L(lsp_bg) + log L(lsp_bgk) per mock (the same parameters, so ΔBIC = 2Δ), the share
    preferring Karoff's profile;
  * whether ν_c moves: the share of fits within 0.1 dex of the truth (the right alias) for each model, and, among the
    mocks all three fit there, the median of log₁₀(ν_c / truth) for each: study 97's offset at Gaia's sampling, and
    study 93 v1's faint stars pulled low;
  * the background's amplitudes real light curves prefer: the median β_gran and β_env for each profile, against model
    N's (0.73, 0.60).

What it decides: whether the extended template goes to the coverage test on the grid (study 93 v2) and, if that holds,
into the likelihood after DR4's first look.

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/98_background_injection.py --machine rusty
    gaia-seismo-jobs submit background-injection-v1 --context --resources
    python studies/98_background_injection.py --read         # after the fetch
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

NAME = "background-injection-v1"
REMOTE_INPUT = "lsp-injection-v0/input/mocks.npz"            # study 78's input on ceph
N_TASKS = 200
MODELS = ("lsp", "lsp_bg", "lsp_bgk")
BACKGROUNDS = {"lsp_bg": "Harvey", "lsp_bgk": "Karoff"}
FITS_SETS = ("b70", "ecl0", "b45", "b20", "bulge", "lmc")     # lsp-injection's sets, in its order (the seeds)
FITS = {"prior": "t1-v1", "mocks_file": REMOTE_INPUT, "models": ",".join(MODELS), "sigmas": "0.004", "realizations": 1, "n_starts": 12,
        "seed": 98}
CPU_ENV = {"JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
FITS_CPU = {"partition": "genx", "cpus_per_task": 1, "mem": "4G", "time": "03:00:00", "environment": CPU_ENV}
SUMMARY_CPU = {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "00:20:00", "environment": CPU_ENV}
KINDS = {0: "Kepler", 1: "model N", 2: "OGLE"}
RIGHT_ALIAS = 0.1          # dex: a fit this close to the truth found the right alias


def run(local: bool = False):
    """The run (module docstring); ``local``: two tasks of two mocks, few starts (the tests)."""
    import study_support as support

    from gaia_asteroseismology.tasks import Run, Stage
    fits = dict(FITS)
    n = N_TASKS
    res = (lambda r: r)
    if local:
        fits.update(mocks_file=str(support.DATA / "lsp_injection" / "mocks.npz"), limit=2, n_starts=3)
        n, res = 2, (lambda r: {})
    return Run(NAME, (Stage("fits", "lsp-injection", fits, count=n, resources=res(FITS_CPU)),
                      Stage("summary", "lsp-injection-summary", {"from_stage": "fits", "from_count": n, "partial": True},
                            resources=res(SUMMARY_CPU), depends_on=("fits",))),
               description="Study 98: the template with and without a free background (Harvey, Karoff) on study 78's "
                           "mocks")


def read(path: Path | None = None, write: bool = True) -> dict:
    """bt01 and numbers ``bgi`` (module docstring); ``path`` a summary's ``results.npz`` (by default the run's; a
    partial one while the run goes on, ``summary-partial``)."""
    import matplotlib.pyplot as plt
    import study_support as support
    path = path or support.DATA / "runs" / NAME / "summary" / "results.npz"
    z = dict(np.load(path))
    n_epochs = np.maximum(z["epochs"], 2)
    dbic = {b: 2 * (z["lsp_nll"] - z[f"{b}_nll"]) - 2 * np.log(n_epochs) for b in BACKGROUNDS}
    delta = {b: z["lsp_nll"] - z[f"{b}_nll"] for b in BACKGROUNDS}
    karoff = 2 * (z["lsp_bg_nll"] - z["lsp_bgk_nll"])             # > 0: Karoff's profile preferred (same parameters)
    truth = np.log10(z["truth_nu"])
    off = {m: z[f"{m}_lognu"] - truth for m in MODELS}
    right = {m: np.abs(off[m]) < RIGHT_ALIAS for m in MODELS}
    nums, out = {}, {}
    for k, name in KINDS.items():
        sel = (z["kind"] == k) & np.all([np.isfinite(z[f"{m}_nll"]) for m in MODELS], axis=0)
        if not sel.any():
            continue
        w = {"Kepler": "Kepler", "model N": "N", "OGLE": "Ogle"}[name]
        all_right = sel & np.all([right[m] for m in MODELS], axis=0)
        o = {"n": int(sel.sum()), "all_right": int(all_right.sum()),
             "karoff": float(np.mean(karoff[sel] > 0)), "karoff_delta": float(np.median(karoff[sel]) / 2)}
        nums.update({f"bgi{w}N": str(o["n"]), f"bgi{w}AllRight": str(o["all_right"]),
                     f"bgi{w}KaroffOverHarvey": f"{100 * o['karoff']:.0f}", f"bgi{w}KaroffDelta": f"{o['karoff_delta']:.1f}"})
        for m in MODELS:
            mw = {"lsp": "Lsp", "lsp_bg": "Harvey", "lsp_bgk": "Karoff"}[m]
            o[f"right_{m}"] = float(np.mean(right[m][sel]))
            o[f"offset_{m}"] = float(np.median(off[m][all_right])) if all_right.any() else np.nan
            nums[f"bgi{w}Right{mw}"] = f"{100 * o[f'right_{m}']:.0f}"
            nums[f"bgi{w}Offset{mw}"] = f"{o[f'offset_{m}']:+.3f}"
        for b, bw in BACKGROUNDS.items():
            o[f"prefer_{b}"] = float(np.mean(dbic[b][sel] > 0))
            o[f"delta_{b}"] = float(np.median(delta[b][sel]))
            o[f"beta_gran_{b}"] = float(np.median(10 ** z[f"{b}_bg_gran"][sel]))
            o[f"beta_env_{b}"] = float(np.median(10 ** z[f"{b}_bg_env"][sel]))
            from gaia_asteroseismology.tasks.lsp_injection import BG_BOUNDS
            o[f"at_bound_{b}"] = float(np.mean(z[f"{b}_bg_gran"][sel] <= BG_BOUNDS[0] + 1e-3))
            nums[f"bgi{w}AtBound{bw}"] = f"{100 * o[f'at_bound_{b}']:.0f}"
            nums.update({f"bgi{w}Prefer{bw}": f"{100 * o[f'prefer_{b}']:.0f}", f"bgi{w}Delta{bw}": f"{o[f'delta_{b}']:.1f}",
                         f"bgi{w}BetaGran{bw}": f"{o[f'beta_gran_{b}']:.2f}",
                         f"bgi{w}BetaEnv{bw}": f"{o[f'beta_env_{b}']:.2f}"})
        out[name] = o
    big = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
           "legend.fontsize": 12}
    colours = {"Kepler": "tab:blue", "model N": "tab:orange", "OGLE": "tab:green"}
    with plt.rc_context(big):
        fig, axes = plt.subplots(1, 3, figsize=(19, 5))
        bins = np.linspace(-20, 60, 41)
        for k, name in KINDS.items():
            sel = z["kind"] == k
            for b, ls in (("lsp_bg", "-"), ("lsp_bgk", "--")):
                d = dbic[b][sel & np.isfinite(dbic[b])]
                if d.size:
                    axes[0].hist(np.clip(d, bins[0], bins[-1]), bins, histtype="step", lw=2.2, ls=ls,
                                 color=colours[name], density=True,
                                 label=f"{name}, {BACKGROUNDS[b]}")
            d = karoff[sel & np.isfinite(karoff)]
            if d.size:
                axes[1].hist(np.clip(d, -30, 30), np.linspace(-30, 30, 31), histtype="step", lw=2.2,
                             color=colours[name], density=True, label=name)
        axes[0].axvline(0, color="0.5", ls=":")
        axes[0].set(xlabel="ΔBIC against lsp (> 0: background worth it)", ylabel="share of mocks",
                    title="is the background worth it?")
        axes[0].legend(frameon=False, fontsize=11)
        axes[1].axvline(0, color="0.5", ls=":")
        axes[1].set(xlabel="ΔBIC Karoff − Harvey (> 0: Karoff)", title="which profile?")
        axes[1].legend(frameon=False)
        markers = {"lsp": ("o", "none"), "lsp_bg": ("s", None), "lsp_bgk": ("D", None)}
        for j, (k, name) in enumerate(KINDS.items()):
            sel = (z["kind"] == k) & np.all([right[m] for m in MODELS], axis=0)
            for dx, m in zip((-0.2, 0.0, 0.2), MODELS, strict=True):
                if sel.any():
                    q = np.quantile(off[m][sel], [0.25, 0.5, 0.75])
                    mk, face = markers[m]
                    axes[2].errorbar(j + dx, q[1], [[q[1] - q[0]], [q[2] - q[1]]], fmt=mk, ms=9, capsize=4,
                                     color=colours[name], mfc=face or colours[name])
        axes[2].axhline(0, color="0.5", ls=":")
        axes[2].set_xticks(range(len(KINDS)), list(KINDS.values()))
        axes[2].set(ylabel=r"$\log_{10}(\nu_c/\mathrm{truth})$",
                    title="does ν_c move? (○ lsp, ■ Harvey, ◆ Karoff)")
        fig.tight_layout()
        if write:
            fig.savefig(support.FIGURES / "bt01_background_injection.pdf", bbox_inches="tight")
        plt.close(fig)
    nums["bgiMocks"] = str(int(z["kind"].size))
    nums["bgiPenalty"] = f"{np.median(2 * np.log(n_epochs)):.1f}"
    if write:
        support.replace_numbers("bgi", nums)
    return {"kinds": out, "numbers": nums}


def snr_split(path: Path | None = None, write: bool = True) -> dict:
    """Numbers ``bgs``: the fits by S/N third (each mock rebuilt from its seed, its S/N as study 93's, the light curve's
    spread over its noise), for Kepler and model N: the median log₁₀(ν_c / truth) and the share on the right alias for
    each model. Does the free background move the faint stars, which study 93 v1 found pulled low?"""
    import study_support as support

    from gaia_asteroseismology.tasks import lsp_injection as li
    from gaia_asteroseismology.tasks.template_injection import MASKED
    if path is None:
        final = support.DATA / "runs" / NAME / "summary" / "results.npz"
        path = final if final.exists() else final.parent.parent / "summary-partial" / "results.npz"
    z = dict(np.load(path))
    inp = li.load_input(support.DATA / "lsp_injection" / "mocks.npz")
    names = FITS_SETS
    snr = np.full(z["kind"].size, np.nan)
    for j in range(z["kind"].size):
        k, s_, st, r = int(z["kind"][j]), int(z["star"][j]), str(z["set"][j]), int(z["realization"][j])
        si = names.index(st) if st in names else 99
        seed = FITS["seed"] * 1_000_003 + ((((k * 1000 + s_) * 100 + si) * 10 + 0) * 100 + r)
        _, y, sig, _ = li.make_mock(inp, k, s_, st, float(z["sigma"][j]), r, seed)
        ok = sig < MASKED / 10
        snr[j] = np.std(y[ok]) / np.median(sig[ok])
    truth = np.log10(z["truth_nu"])
    nums, out = {}, {}
    for k, w in ((0, "Kepler"), (1, "N")):
        sel = z["kind"] == k
        q1, q2 = np.quantile(snr[sel], [1 / 3, 2 / 3])
        for third, s3 in (("Faint", sel & (snr < q1)), ("Middle", sel & (snr >= q1) & (snr < q2)),
                          ("Bright", sel & (snr >= q2))):
            nums[f"bgs{w}{third}Snr"] = f"{np.median(snr[s3]):.2f}"
            for m, mw in (("lsp", "Plain"), ("lsp_bg", "Harvey"), ("lsp_bgk", "Karoff")):
                o = z[f"{m}_lognu"][s3] - truth[s3]
                o = o[np.isfinite(o)]
                out[(w, third, m)] = (float(np.median(o)), float(np.mean(np.abs(o) < RIGHT_ALIAS)))
                nums[f"bgs{w}{third}{mw}Offset"] = f"{np.median(o):+.2f}"
                nums[f"bgs{w}{third}{mw}Right"] = f"{100 * np.mean(np.abs(o) < RIGHT_ALIAS):.0f}"
    if write:
        support.replace_numbers("bgs", nums)
    return {"groups": out, "numbers": nums}


if __name__ == "__main__" and "--snr-split" in sys.argv[1:]:
    print(snr_split()["numbers"])

if __name__ == "__main__" and "--read" in sys.argv[1:]:
    import study_support as _support
    _final = _support.DATA / "runs" / NAME / "summary" / "results.npz"
    print(read(None if _final.exists() else _final.parent.parent / "summary-partial" / "results.npz")["numbers"])
