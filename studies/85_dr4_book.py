"""
Study 85: the DR4 result book's figures and numbers (``notes/dr4_book/dr4_book.tex``), from the DR4 campaign (study 83)
and the law from its pilot (study 84), or, as a dry run before the data exist, from the rehearsal's pilot r2 and study
84's dry run on it.

The book is not the lab notebook: it shows what DR4 gives, in a fixed order, the figures prepared in advance so that they
appear as the runs finish. Every figure and number is made here, from the runs' own outputs:

  dr01  the sample: the pilot's S/N and G-epoch distributions (its cells).
  dr02  the instrument: the jitter j₀ by G and colour (fitted on the quiet stars), the drift's rms.
  dr03  the per-star stage's health: k̂, the effective sample, the seconds a star; the stars' fates (ok, flagged,
        retried by rung 1, failed, captured by the LSP flag).
  dr04  the stars: ν_max against the luminosity (the thermometer's ℓ̂), and the ν_max precision against S/N.
  dr05  the law: the four exponents and the budget parameters with their errors, the fit beside its arms (no
        selection term, the contamination component).
  dr06  the S/N split: each budget parameter in each G bin, brightest first, and each bin's difference from the
        brightest over its error (the runbook's "law by G bins").
  dr07  the held-out check: the held-out stars' log predictive scores for the baseline and the contamination model.

Numbers ``drb``. Before DR4, ``python studies/85_dr4_book.py --dry`` builds the book on the rehearsal's pilot r2 (after
``studies/84_dr4_law.py``'s dry run, local); on DR4, ``python studies/85_dr4_book.py`` after the fetches of
``dr4-campaign-v0`` and ``dr4-law-v0``. Then ``cd notes/dr4_book && latexmk -pdf dr4_book.tex``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

SOURCES = {   # each piece: (the DR4 campaign's path, the dry run's path), under data/runs
    "pilot": ("dr4-campaign-v0/pilot/pilot.npz", "rehearsal-v1-pilot-r2/select/pilot.npz"),
    "pilot_summary": ("dr4-campaign-v0/pilot/summary.json", "rehearsal-v1-pilot-r2/select/summary.json"),
    "instrument": ("dr4-campaign-v0/instrument/summary.json", "rehearsal-v1-pilot-r2/instrument/summary.json"),
    "stars": ("dr4-campaign-v0/merge1/stars.h5", "rehearsal-v1-pilot-r2/merge1/stars.h5"),
    "thermometer": ("dr4-campaign-v0/thermo-summary/thermometer.npz", "rehearsal-v1-pilot-r2/survey/thermometer.npz"),
    "law": ("dr4-law-v0", "dr4-law-v0-dry"),
}
EXPONENTS = ("a_g", "b_nu", "a_rho", "b_dnu")
SYMBOLS = {"a_g": "$a_g$", "b_nu": r"$b_\nu$", "a_rho": r"$a_\rho$", "b_dnu": r"$b_{\Delta\nu}$"}
BUDGET = {"b1": ({"a_g": -1.0}, 0.01), "c1": ({"a_g": 4.0, "b_nu": 1.0}, 0.1),          # study 66's (A54)
          "b2": ({"a_rho": -1.5}, 0.01), "c2": ({"a_rho": 6.0, "b_dnu": 1.0}, 0.1)}
BUDGET_WORDS = {"b1": "BOne", "c1": "COne", "b2": "BTwo", "c2": "CTwo"}
BIG = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
       "legend.fontsize": 12}


def _paths(dry: bool) -> dict:
    import study_support as support
    return {k: support.DATA / "runs" / v[1 if dry else 0] for k, v in SOURCES.items()}


def _fit(folder: Path) -> dict | None:
    f = folder / "fit.npz"
    if not f.exists():
        return None
    js = json.loads((folder / "fit.json").read_text())
    with np.load(f) as z:
        names = [str(n) for n in z["names"]]
        return {"names": names, "theta": dict(zip(names, z["theta"], strict=True)), "cov": np.asarray(z["covariance"]),
                "json": js}


def _budget(fit: dict) -> dict:
    """Each budget parameter's value and error (the linear combinations of the exponents, A54)."""
    out = {}
    for k, (combo, _) in BUDGET.items():
        g = np.zeros(len(fit["names"]))
        for n, w in combo.items():
            g[fit["names"].index(n)] = w
        out[k] = (float(sum(w * fit["theta"][n] for n, w in combo.items())),
                  float(np.sqrt(max(g @ fit["cov"] @ g, 0.0))))
    return out


def build(dry: bool = False, write: bool = True) -> dict:
    """Every figure and number of the book (module docstring)."""
    import matplotlib.pyplot as plt
    import study_support as support

    from gaia_asteroseismology.conventions import per_day_to_microhertz
    from gaia_asteroseismology.star_inference import star_stage as ss
    P = _paths(dry)
    nums = {"drbSource": "a dry run on the rehearsal's pilot r2 (simulated DR4 files)" if dry else "Gaia DR4"}
    figs = support.FIGURES

    def save(fig, name):
        if write:
            fig.savefig(figs / name, bbox_inches="tight")
        plt.close(fig)

    with plt.rc_context(BIG):
        # dr01: the sample
        if P["pilot"].exists():
            with np.load(P["pilot"]) as z:
                snr, n_g = np.asarray(z["snr"], float), np.asarray(z["n_g"], float)
            fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
            ax[0].hist(np.log10(np.maximum(snr, 1e-3)), 30, color="tab:blue")
            ax[0].set(xlabel=r"$\log_{10}$ S/N", ylabel="stars", title="the pilot's S/N")
            ax[1].hist(n_g, 30, color="tab:green")
            ax[1].set(xlabel="G epochs", title="the pilot's epochs")
            fig.tight_layout()
            save(fig, "dr01_sample.pdf")
            nums.update(drbPilotStars=str(snr.size), drbSnrMedian=f"{np.median(snr):.2f}",
                        drbEpochsMedian=f"{np.median(n_g):.0f}")
        if P["pilot_summary"].exists():
            ps = json.loads(P["pilot_summary"].read_text())
            nums.update(drbListStars=str(ps.get("stars", "")), drbOutsideG=str(ps.get("outside_g", "")))
        # dr02: the instrument
        if P["instrument"].exists():
            ins = json.loads(P["instrument"].read_text())
            j0, g_edges = np.asarray(ins["j0"], float), np.asarray(ins["g_edges"], float)
            g = 0.5 * (g_edges[1:] + g_edges[:-1])
            fig, ax = plt.subplots(figsize=(8, 4.8))
            labels = ["blue", "middle", "red"]
            for c in range(j0.shape[1]):
                ax.plot(g, 1e3 * j0[:, c], "o-", lw=2, ms=8, label=f"{labels[c] if c < 3 else c} colours")
            ax.set(xlabel="G", ylabel=r"jitter $j_0$ [$10^{-3}$]", title="the instrument, fitted on the quiet stars")
            ax.legend(frameon=False)
            fig.tight_layout()
            save(fig, "dr02_instrument.pdf")
            nums.update(drbJitterMedian=f"{1e3 * np.median(j0):.2f}", drbJitterLow=f"{1e3 * j0.min():.2f}",
                        drbJitterHigh=f"{1e3 * j0.max():.2f}", drbQuietStars=str(ins.get("stars", "")),
                        drbDriftRms=f"{1e3 * float(ins.get('drift_rms') or np.nan):.2f}")
        # dr03, dr04: the stage and the stars
        if P["stars"].exists():
            st = ss.read(P["stars"])["stars"]
            status = np.char.decode(np.asarray(st["status"]).astype("S8"))
            khat, ess, sec = (np.asarray(st[k], float) for k in ("k_hat", "is_ess", "seconds"))
            rung = np.asarray(st.get("rung", np.zeros(status.size)), int)
            ok = np.isin(status, ("ok", "time"))
            fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
            ax[0].hist(np.clip(khat[np.isfinite(khat)], -0.5, 3), 30, color="tab:purple")
            ax[0].axvline(0.7, color="k", ls="--")
            ax[0].set(xlabel=r"$\hat k$", ylabel="stars", title=r"$\hat k$ (flag above 0.7)")
            ax[1].hist(np.log10(np.maximum(ess[np.isfinite(ess)], 0.5)), 30, color="tab:cyan")
            ax[1].set(xlabel=r"$\log_{10}$ effective draws", title="the effective sample")
            ax[2].hist(sec[np.isfinite(sec)], 30, color="tab:orange")
            ax[2].set(xlabel="A100-seconds a star", title="the cost")
            fig.tight_layout()
            save(fig, "dr03_stage.pdf")
            nums.update(drbStageStars=str(status.size), drbStageOk=str(int(ok.sum())),
                        drbStageFlagged=str(int(np.sum(status == "flagged"))),
                        drbStageFailed=str(int(np.sum(status == "failed"))), drbRetried=str(int(np.sum(rung == 1))),
                        drbKhatMedian=f"{np.nanmedian(khat):.2f}", drbEssMedian=f"{np.nanmedian(ess):.0f}",
                        drbSecondsMedian=f"{np.nanmedian(sec):.0f}",
                        drbCaptured=str(int(np.sum(st["lsp_flag"]))) if "lsp_flag" in st else "--")
            numax = per_day_to_microhertz(10 ** np.asarray(st["numax_50"], float))
            width = 0.5 * (np.asarray(st["numax_84"], float) - np.asarray(st["numax_16"], float))   # dex
            fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
            if P["thermometer"].exists():
                with np.load(P["thermometer"]) as z:
                    idx = {int(s): i for i, s in enumerate(z["source_id"])}
                    ell = np.array([z["ell"][idx[int(s)]] if int(s) in idx else np.nan for s in st["source_id"]])
                ax[0].scatter(ell[ok], numax[ok], s=18, color="tab:blue", label="ok")
                ax[0].scatter(ell[~ok], numax[~ok], s=18, color="tab:red", label="flagged / failed")
                ax[0].set(yscale="log", xlabel=r"$\hat\ell=\log_{10}L/L_\odot$", ylabel=r"$\nu_{\max}$ [µHz]",
                          title=r"$\nu_{\max}$ against luminosity")
                ax[0].legend(frameon=False)
            if P["pilot"].exists():
                with np.load(P["pilot"]) as z:
                    sidx = {int(s): i for i, s in enumerate(z["source_id"])}
                    snr_star = np.array([z["snr"][sidx[int(s)]] if int(s) in sidx else np.nan for s in st["source_id"]])
                ax[1].scatter(snr_star[ok], width[ok], s=18, color="tab:blue")
                ax[1].set(xscale="log", yscale="log", xlabel="S/N", ylabel=r"$\nu_{\max}$'s 68 % half-width [dex]",
                          title="precision against S/N")
            fig.tight_layout()
            save(fig, "dr04_stars.pdf")
            nums.update(drbWidthMedian=f"{np.nanmedian(width[ok]):.3f}")
        # dr05, dr06, dr07: the law
        law = P["law"]
        fits = {a: _fit(law / a) for a in ("fit", "fit-nosel", "fit-contam")}
        if fits["fit"] is not None:
            js = fits["fit"]["json"]
            nums.update(drbFitStars=str(js["stars_used"]), drbHeldOut=str(js["left_out"].get("held_out", 0)),
                        drbOutsideDomain=str(js["left_out"].get("outside_domain", 0)),
                        drbFitConverged="yes" if js["fit_cells"].get("converged") else "no")
            fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
            arms = {"fit": ("the stage's draws", "tab:blue"), "fit-nosel": ("no selection term", "tab:green"),
                    "fit-contam": ("contamination", "tab:red")}
            for j, (arm, (label, colour)) in enumerate(arms.items()):
                f = fits[arm]
                if f is None:
                    continue
                err = np.sqrt(np.diag(f["cov"]))
                xs = np.arange(len(EXPONENTS)) + 0.2 * (j - 1)
                ax[0].errorbar(xs, [f["theta"][k] for k in EXPONENTS],
                               [err[f["names"].index(k)] for k in EXPONENTS], fmt="o", ms=8, capsize=3,
                               color=colour, label=label)
                b = _budget(f)
                ax[1].errorbar(np.arange(len(BUDGET)) + 0.2 * (j - 1), [b[k][0] for k in BUDGET],
                               [b[k][1] for k in BUDGET], fmt="o", ms=8, capsize=3, color=colour)
            ax[0].set_xticks(range(len(EXPONENTS)), [SYMBOLS[k] for k in EXPONENTS])
            ax[0].set(ylabel="value", title="the law's exponents")
            ax[0].legend(frameon=False)
            ax[1].set_xticks(range(len(BUDGET)), ["$b_1$", "$c_1$", "$b_2$", "$c_2$"])
            ax[1].set(title="the budget parameters")
            fig.tight_layout()
            save(fig, "dr05_law.pdf")
            f = fits["fit"]
            err = np.sqrt(np.diag(f["cov"]))
            for k in EXPONENTS:
                w = k.replace("_", "").capitalize()
                nums[f"drb{w}"] = f"{f['theta'][k]:.3f}"
                nums[f"drb{w}Err"] = f"{err[f['names'].index(k)]:.3f}"
            for k, (v, e) in _budget(f).items():
                nums[f"drb{BUDGET_WORDS[k]}"] = f"{v:.3f}"
                nums[f"drb{BUDGET_WORDS[k]}Err"] = f"{e:.3f}"
        bins = [b for b in (_fit(law / f"fit-g{k}") for k in range(1, 7)) if b is not None]
        if len(bins) >= 2:
            fig, ax = plt.subplots(figsize=(10, 4.8))
            colours = plt.get_cmap("viridis")(np.linspace(0, 0.85, len(bins)))
            ref = _budget(bins[0])
            worst = 0.0
            for j, bf in enumerate(bins):
                b = _budget(bf)
                gr = bf["json"].get("g_range") or [np.nan, np.nan]
                xs = np.arange(len(BUDGET)) + 0.7 / len(bins) * (j - (len(bins) - 1) / 2)
                ax.errorbar(xs, [(b[k][0] - ref[k][0]) / BUDGET[k][1] for k in BUDGET],
                            [b[k][1] / BUDGET[k][1] for k in BUDGET], fmt="o", ms=8, capsize=3, color=colours[j],
                            label=f"G {gr[0]:.1f}–{gr[1]:.1f} ({bf['json']['stars_used']} stars)")
                if j:
                    worst = max(worst, max(abs(b[k][0] - ref[k][0]) / max(np.hypot(b[k][1], ref[k][1]), 1e-12)
                                           for k in BUDGET))
            ax.axhline(0, color="0.5", lw=1)
            ax.set_xticks(range(len(BUDGET)), ["$b_1$", "$c_1$", "$b_2$", "$c_2$"])
            ax.set(ylabel="against the brightest bin / budget", title="the law from each G bin")
            ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
            fig.tight_layout()
            save(fig, "dr06_g_bins.pdf")
            nums.update(drbBins=str(len(bins)), drbBinsWorst=f"{worst:.1f}")
        preds = {}
        for arm, label in (("predictive", "baseline"), ("pred-contam", "contamination")):
            f = law / arm / "per_star.npz"
            if f.exists():
                with np.load(f) as z:
                    preds[label] = np.asarray(z["score"], float)
        if preds:
            fig, ax = plt.subplots(figsize=(8, 4.8))
            for label, sc in preds.items():
                ax.hist(sc, 20, histtype="step", lw=2.2, label=f"{label}: mean {np.mean(sc):.2f}")
            ax.set(xlabel="held-out star's log predictive score [nat]", ylabel="stars",
                   title="the held-out check")
            ax.legend(frameon=False)
            fig.tight_layout()
            save(fig, "dr07_predictive.pdf")
            nums.update(drbPredStars=str(len(next(iter(preds.values())))),
                        drbPredScore=f"{np.mean(preds.get('baseline', [np.nan])):.2f}",
                        drbPredScoreContam=f"{np.mean(preds.get('contamination', [np.nan])):.2f}")
    if write:
        support.replace_numbers("drb", nums)
    return {"numbers": nums}


if __name__ == "__main__":
    out = build(dry="--dry" in sys.argv[1:])
    print(out["numbers"])
