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

  dr09–dr10  the sky: the pilot's epochs, the dust prior (the jitter's sky factor: dr33).
  dr11–dr23  the checks at each of the runbook's go/no-go points, each beside its expected value, and the "where to spend
             the GPU" grid that orders the full run (``dr4_book_checks.py``; the list's figures dry-run on DR3's
             December query).

A figure whose run has not finished is skipped (the book shows a box), and its numbers read "--". Numbers ``drb``. Before DR4, ``python studies/85_dr4_book.py --dry`` builds the book on the rehearsal's pilot r2 (after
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
    "pilot": ("dr4-bright-grid-v0/pilot/pilot.npz", "rehearsal-v1-pilot-r2/select/pilot.npz"),
    "pilot_summary": ("dr4-bright-grid-v0/pilot/summary.json", "rehearsal-v1-pilot-r2/select/summary.json"),
    "instrument": ("dr4-campaign-v0/instrument/summary.json", "rehearsal-v1-pilot-r2/instrument/summary.json"),
    "stars": ("dr4-bright-grid-v0/merge/stars.h5", "rehearsal-v1-pilot-r2/merge1/stars.h5"),
    "thermometer": ("dr4-thermometer-v3/slim/thermometer.npz",   # its columns but the covariances (study 83's
                    "rehearsal-v1-pilot-r2/survey/thermometer.npz"),     # v3, 2026-12-03: the 3 800 K step fixed)
    "rvsxp": ("dr4-rvsxp-labels-v0/cut/labels.npz",              # the RVS and XP spectra fits' labels (dr38, dr39)
              "dr4-rvsxp-labels-v0/cut/labels.npz"),
    "law": ("dr4-law-v0", "dr4-law-v0-dry"),
    "instrument_map": ("dr4-campaign-v0/instrument/instrument.npz", "rehearsal-v1-pilot-r2/instrument/instrument.npz"),
    "instrument_refit": ("dr4-bright-grid-v0/instrument/instrument.npz",   # the refit the bright run read (dr32, dr33)
                         "rehearsal-v1-pilot-r2/instrument/instrument.npz"),
    "dust": ("dr4-campaign-v0/dust-summary/dust_prior.npz", "dust-prior-list-v0/summary/dust_prior.npz"),   # dry: DR3's list
    # the checks (dr4_book_checks.py); D0 reads study 102's mirror run (dr4-mirror-v0), not dr4-list
    "list_summary": ("dr4-mirror-v0/merge/summary.json", "dr4-mirror-v0-dry/merge/summary.json"),
    "parameters": ("dr4-mirror-slim-ap-v0/slim/precut.npz", "dr4-mirror-slim-ap-v0-dry/slim/precut.npz"),  # dr27
    "catalogue_flags": ("dr4-catalogue-match-v0/merge/AllSourceFlags.npz",     # study 111: DR4's flags of the
                        "dr4-catalogue-match-v0/merge/AllSourceFlags.npz"),    # not-quiet stars (dr35)
    "catalogue_summary": ("dr4-catalogue-match-v0/merge/summary.json", "dr4-catalogue-match-v0/merge/summary.json"),
    "precut": ("dr4-mirror-slim-v0/slim/precut.npz", "../december_list/query.npz"),   # the figures' columns (study
                                                                                     # 102's slim step); dry: DR3's query
    "candidates": ("dr4-bright-grid-v0/pilot/candidates.npz", "rehearsal-v1-pilot-r2/select/candidates.npz"),
    "stars_rung0": ("dr4-bright-grid-v0/merge/stars.h5", "rehearsal-v1-pilot-r2/merge/stars.h5"),
    "quiet": ("dr4-campaign-v0/quiet/epochs.npz", "rehearsal-v1-pilot-r2/quiet/epochs.npz"),
    "metallicity": ("dr4-thermometer-v2/metallicity/summary.json",   # v2's (the campaign's read no clean flag)
                     "metallicity-validation-v0/summary/summary.json"),
}
DRY_FIGURES = "dr4_dry"        # the dry run's figures, under figures/: the book shows only figures/ (DR4's)
LAW_MAXITER = 10_000           # study 84's FIT["maxiter"]
JITTER_REFERENCES = (          # dr02's references, per transit (A46, A49)
    (2.0e-3, "Simulator floor at $G=12$", ":"),
    (1.4e-3, r"DR3 per-CCD scatter$/\sqrt{9}$", "--"),
    (1.2e-3, "Planted in the rehearsal", "-."))
EXPONENTS = ("a_g", "b_nu", "a_rho", "b_dnu")
SYMBOLS = {"a_g": "$a_g$", "b_nu": r"$b_\nu$", "a_rho": r"$a_\rho$", "b_dnu": r"$b_{\Delta\nu}$"}
BUDGET = {"b1": ({"a_g": -1.0}, 0.01), "c1": ({"a_g": 4.0, "b_nu": 1.0}, 0.1),          # study 66's (A54)
          "b2": ({"a_rho": -1.5}, 0.01), "c2": ({"a_rho": 6.0, "b_dnu": 1.0}, 0.1)}
BUDGET_WORDS = {"b1": "BOne", "c1": "COne", "b2": "BTwo", "c2": "CTwo"}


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


ARM_LABELS = {"fit": "Baseline fit", "fit-nosel": "Without the selection term",
              "fit-contam": "With a contamination component"}
BUDGET_LABELS = [r"$b_1$", r"$c_1$", r"$b_2$", r"$c_2$"]


def _colour_labels(edges) -> list[str]:
    """The instrument's colour bins as legend labels (BP − RP)."""
    e = [None if v is None else float(v) for v in edges]
    out = []
    for lo, hi in zip(e[:-1], e[1:], strict=True):
        if lo is None:
            out.append(rf"$G_{{BP}}-G_{{RP}}<{hi:g}$")
        elif hi is None:
            out.append(rf"$G_{{BP}}-G_{{RP}}>{lo:g}$")
        else:
            out.append(rf"${lo:g}<G_{{BP}}-G_{{RP}}<{hi:g}$")
    return out


def build(dry: bool = False, write: bool = True) -> dict:
    """Every figure and number of the book (module docstring)."""
    import dr4_book_checks
    import matplotlib.pyplot as plt
    import plot_style as ps
    import study_support as support

    from gaia_asteroseismology.conventions import per_day_to_microhertz
    P = _paths(dry)
    nums = {"drbSource": "a dry run on the rehearsal's pilot r2 (simulated DR4 files)" if dry else "Gaia DR4"}
    WIDTH, COLOURS = ps.WIDTH, ps.COLOURS

    if dry and write:                              # the dry run's figures apart (figures/dr4_dry/), never taken for DR4's
        (support.FIGURES / DRY_FIGURES).mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        ps.save(fig, f"{DRY_FIGURES}/{name}" if dry else name, write)

    with ps.style():
        # dr01: the sample
        if P["pilot"].exists():
            with np.load(P["pilot"]) as z:
                snr, n_g = np.asarray(z["snr"], float), np.asarray(z["n_g"], float)
            fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.9))
            pos = snr[snr > 0]
            ax[0].hist(pos, np.geomspace(pos.min(), pos.max(), 25), color=COLOURS[0])
            ax[0].set(xscale="log", xlabel="Signal-to-noise ratio", ylabel="Number of stars")
            ax[1].hist(n_g, 25, color=COLOURS[1])
            ax[1].set(xlabel="Number of G-band epochs", ylabel="Number of stars")
            save(fig, "dr01_sample.pdf")
            nums.update(drbPilotStars=str(snr.size), drbSnrMedian=f"{np.median(snr):.2f}",
                        drbEpochsMedian=f"{np.median(n_g):.0f}")
        if P["pilot_summary"].exists():
            pilot_summary = json.loads(P["pilot_summary"].read_text())
            nums.update(drbListStars=str(pilot_summary.get("stars", "")),
                        drbOutsideG=str(pilot_summary.get("outside_g", "")))
        # dr02: the instrument
        if P["instrument"].exists():
            ins = json.loads(P["instrument"].read_text())
            j0, g_edges = np.asarray(ins["j0"], float), np.asarray(ins["g_edges"], float)
            g = 0.5 * (g_edges[1:] + g_edges[:-1])
            labels = _colour_labels(ins.get("colour_edges") or [None] * (j0.shape[1] + 1))
            fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.1), gridspec_kw={"width_ratios": [1.25, 1]})
            ax = axes[0]
            for c in range(j0.shape[1]):
                ax.plot(g, 1e3 * j0[:, c], "o-", color=COLOURS[c], label=labels[c] if c < len(labels) else None)
            for v, lab, ls in JITTER_REFERENCES:
                ax.axhline(1e3 * v, color="0.4", ls=ls, lw=1.2, label=lab)
            ax.set(xlabel="G magnitude", ylabel=r"Excess white noise $j_0$ [$10^{-3}$]")
            fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3,
                       fontsize=9)
            # beside it: the quiet stars' colours against the giants' (past the reddest quiet bin, j0 is held flat)
            colour_sets = []
            if P["quiet"].exists():
                with np.load(P["quiet"]) as z:
                    colour_sets.append(("Quiet stars", np.asarray(z["bp_rp"], float), COLOURS[5]))
            if P["pilot"].exists() and P["stars"].exists():
                colour_sets.append(("Pilot giants", np.asarray(dr4_book_checks.read_stage(P["stars"])["stars"]["bp_rp"], float),
                                    COLOURS[3]))
            bins = np.linspace(0.0, 4.0, 41)
            red_quiet = np.nan
            for label, c, colour in colour_sets:
                c = c[np.isfinite(c)]
                axes[1].hist(c, bins, histtype="step", lw=2, color=colour, density=True, label=label)
                if label == "Quiet stars" and c.size:
                    red_quiet = float(np.percentile(c, 99))
            if np.isfinite(red_quiet):
                axes[1].axvspan(red_quiet, bins[-1], color="0.85", zorder=0)
                axes[1].text(red_quiet + 0.1, 0.97, "No quiet stars:\n$j_0$ extrapolated",
                             transform=axes[1].get_xaxis_transform(), va="top", fontsize=9)
            for e in (ins.get("colour_edges") or [])[1:-1]:
                axes[1].axvline(float(e), color="k", lw=1)
            axes[1].set(xlabel=r"Colour $G_{BP}-G_{RP}$", ylabel="Density of stars")
            axes[1].legend(loc="center right", fontsize=9)
            save(fig, "dr02_instrument.pdf")
            if np.isfinite(red_quiet) and colour_sets[-1][0] == "Pilot giants":
                giants = colour_sets[-1][1]
                nums["drbRedderThanQuiet"] = f"{100 * np.mean(giants[np.isfinite(giants)] > red_quiet):.0f}"
            nums.update(drbJitterMedian=f"{1e3 * np.median(j0):.2f}", drbJitterLow=f"{1e3 * j0.min():.2f}",
                        drbJitterHigh=f"{1e3 * j0.max():.2f}", drbQuietStars=str(ins.get("stars", "")),
                        drbDriftRms=f"{1e3 * float(ins.get('drift_rms') or np.nan):.2f}")
        # dr03, dr04: the stage and the stars
        if P["stars"].exists():
            st = dr4_book_checks.read_stage(P["stars"])["stars"]
            status = np.char.decode(np.asarray(st["status"]).astype("S8"))
            khat, ess, sec = (np.asarray(st[k], float) for k in ("k_hat", "is_ess", "seconds"))
            rung = np.asarray(st.get("rung", np.zeros(status.size)), int)
            ok = np.isin(status, ("ok", "time"))
            fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.6))
            ax[0].hist(np.clip(khat[np.isfinite(khat)], -0.5, 3), 25, color=COLOURS[4])
            ax[0].axvline(0.7, color="k", ls="--", lw=1.2)
            ax[0].text(0.75, 0.95, "flag", transform=ax[0].get_xaxis_transform(), va="top", fontsize=11)
            ax[0].set(xlabel=r"Pareto $\hat k$ of the weights", ylabel="Number of stars")
            e = ess[np.isfinite(ess) & (ess > 0)]
            ax[1].hist(e, np.geomspace(max(e.min(), 0.5), e.max(), 25), color=COLOURS[0])
            ax[1].set(xscale="log", xlabel="Effective number of draws")
            ax[2].hist(sec[np.isfinite(sec)], 25, color=COLOURS[2])
            ax[2].set(xlabel="GPU time per star [A100-s]")
            save(fig, "dr03_stage.pdf")
            nums.update(drbStageStars=str(status.size), drbStageOk=str(int(ok.sum())),
                        drbStageFlagged=str(int(np.sum(status == "flagged"))),
                        drbStageFailed=str(int(np.sum(status == "failed"))), drbRetried=str(int(np.sum(rung == 1))),
                        drbKhatMedian=f"{np.nanmedian(khat):.2f}", drbEssMedian=f"{np.nanmedian(ess):.0f}",
                        drbSecondsMedian=f"{np.nanmedian(sec):.0f}",
                        drbCaptured=str(int(np.sum(st["lsp_flag"]))) if "lsp_flag" in st else "--")
            numax = per_day_to_microhertz(10 ** np.asarray(st["numax_50"], float))
            width = 0.5 * (np.asarray(st["numax_84"], float) - np.asarray(st["numax_16"], float))   # dex
            fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 3.0))
            if P["thermometer"].exists():
                with np.load(P["thermometer"]) as z:
                    idx = {int(s): i for i, s in enumerate(z["source_id"])}
                    ell = np.array([z["ell"][idx[int(s)]] if int(s) in idx else np.nan for s in st["source_id"]])
                ax[0].scatter(ell[ok], numax[ok], s=14, color=COLOURS[0], label="Kept")
                ax[0].scatter(ell[~ok], numax[~ok], s=14, color=COLOURS[3], label="Flagged or failed")
                ax[0].set(yscale="log", xlabel=r"Luminosity $\log_{10}(L/L_\odot)$",
                          ylabel=r"$\nu_{\max}$ [$\mu$Hz]")
                ax[0].legend(loc="best")
            if P["pilot"].exists():
                with np.load(P["pilot"]) as z:
                    sidx = {int(s): i for i, s in enumerate(z["source_id"])}
                    snr_star = np.array([z["snr"][sidx[int(s)]] if int(s) in sidx else np.nan for s in st["source_id"]])
                ax[1].scatter(snr_star[ok], width[ok], s=14, color=COLOURS[0])
                ax[1].set(xscale="log", yscale="log", xlabel="Signal-to-noise ratio",
                          ylabel=r"Uncertainty on $\log_{10}\nu_{\max}$ [dex]")
            save(fig, "dr04_stars.pdf")
            nums.update(drbWidthMedian=f"{np.nanmedian(width[ok]):.3f}")
        # dr09, dr10: the sky (the jitter's sky factor is dr33's, in the instrument chapter)
        if P["pilot"].exists():
            with np.load(P["pilot"]) as z:
                sid, n_g = np.asarray(z["source_id"], np.int64), np.asarray(z["n_g"], float)
            level = 2 if sid.size >= 1000 else 1
            fig = plt.figure(figsize=(WIDTH, 4.2))
            ps.sky_map(fig, 111, ps.pixel_means(sid, n_g, level), "Mean number of G-band epochs per star",
                       cmap="viridis")
            save(fig, "dr09_sky_epochs.pdf")
            nums.update(drbSkyEpochsLevel=str(level))
        if P["dust"].exists():
            with np.load(P["dust"]) as z:
                sid, mean, sd = np.asarray(z["source_id"], np.int64), np.asarray(z["mean"], float), np.asarray(z["sd"], float)
            fig = plt.figure(figsize=(WIDTH, 3.6))
            ps.sky_map(fig, 121, ps.pixel_means(sid, mean, 5), r"Dust prior mean $A_0$ [mag]", cmap="magma_r",
                       log=True)
            ps.sky_map(fig, 122, ps.pixel_means(sid, sd, 5), r"Dust prior standard deviation [mag]",
                       cmap="magma_r", log=True, latitude_label=False)
            save(fig, "dr10_sky_dust.pdf")
            nums.update(drbDustStars=f"{sid.size:,}".replace(",", r"\,"), drbDustMeanMedian=f"{np.nanmedian(mean):.2f}",
                        drbDustSdMedian=f"{np.nanmedian(sd):.2f}")
        dr4_book_checks.build_checks(P, nums, save, dry, LAW_MAXITER)
        # dr05, dr06, dr07: the law
        law = P["law"]
        fits = {a: _fit(law / a) for a in ("fit", "fit-nosel", "fit-contam")}
        if fits["fit"] is not None:
            js = fits["fit"]["json"]
            nums.update(drbFitStars=str(js["stars_used"]), drbHeldOut=str(js["left_out"].get("held_out", 0)),
                        drbOutsideDomain=str(js["left_out"].get("outside_domain", 0)),
                        drbFitConverged="yes" if js["fit_cells"].get("converged") else "no")
            fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 3.0))
            for j, arm in enumerate(ARM_LABELS):
                f = fits[arm]
                if f is None:
                    continue
                err = np.sqrt(np.diag(f["cov"]))
                xs = np.arange(len(EXPONENTS)) + 0.2 * (j - 1)
                ax[0].errorbar(xs, [f["theta"][k] for k in EXPONENTS], [err[f["names"].index(k)] for k in EXPONENTS],
                               fmt="o", capsize=3, color=COLOURS[j], label=ARM_LABELS[arm])
                b = _budget(f)
                ax[1].errorbar(np.arange(len(BUDGET)) + 0.2 * (j - 1), [b[k][0] for k in BUDGET],
                               [b[k][1] for k in BUDGET], fmt="o", capsize=3, color=COLOURS[j])
            ax[0].set_xticks(range(len(EXPONENTS)), [SYMBOLS[k] for k in EXPONENTS])
            ax[0].set(ylabel="Exponent", title="Scaling-relation exponents")
            ax[1].set_xticks(range(len(BUDGET)), BUDGET_LABELS)
            ax[1].set(ylabel="Value", title="Budget parameters")
            fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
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
            fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
            colours = plt.get_cmap("viridis")(np.linspace(0, 0.85, len(bins)))
            ref = _budget(bins[0])
            worst = 0.0
            for j, bf in enumerate(bins):
                b = _budget(bf)
                gr = bf["json"].get("g_range") or [np.nan, np.nan]
                xs = np.arange(len(BUDGET)) + 0.7 / len(bins) * (j - (len(bins) - 1) / 2)
                ax.errorbar(xs, [(b[k][0] - ref[k][0]) / BUDGET[k][1] for k in BUDGET],
                            [b[k][1] / BUDGET[k][1] for k in BUDGET], fmt="o", capsize=3, color=colours[j],
                            label=rf"$G={gr[0]:.1f}$--${gr[1]:.1f}$ ({bf['json']['stars_used']} stars)")
                if j:
                    worst = max(worst, max(abs(b[k][0] - ref[k][0]) / max(np.hypot(b[k][1], ref[k][1]), 1e-12)
                                           for k in BUDGET))
            ax.axhline(0, color="0.5", lw=1)
            ax.set_xticks(range(len(BUDGET)), BUDGET_LABELS)
            ax.set(ylabel="Difference from the brightest bin\n[units of the science budget]")
            ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
            save(fig, "dr06_g_bins.pdf")
            nums.update(drbBins=str(len(bins)), drbBinsWorst=f"{worst:.1f}")
        preds = {}
        for arm, label in (("predictive", "Baseline law"), ("pred-contam", "With contamination")):
            f = law / arm / "per_star.npz"
            if f.exists():
                with np.load(f) as z:
                    preds[label] = np.asarray(z["score"], float)
        if preds:
            fig, ax = plt.subplots(figsize=(0.62 * WIDTH, 3.0))
            for j, (label, sc) in enumerate(preds.items()):
                ax.hist(sc, 15, histtype="step", lw=2, color=COLOURS[j], label=f"{label} (mean {np.mean(sc):.2f})")
            ax.set(xlabel="Log predictive score per held-out star [nat]", ylabel="Number of stars")
            ax.legend(loc="best")
            save(fig, "dr07_predictive.pdf")
            nums.update(drbPredStars=str(len(next(iter(preds.values())))),
                        drbPredScore=f"{np.mean(preds.get('Baseline law', [np.nan])):.2f}",
                        drbPredScoreContam=f"{np.mean(preds.get('With contamination', [np.nan])):.2f}")
    book = support.ROOT / "notes" / "dr4_book" / "dr4_book.tex"      # a number whose run is missing reads "--"
    if book.exists():
        import re
        for name in set(re.findall(r"\\(drb[A-Za-z]+)", book.read_text())) - {"drbFigure"}:
            nums.setdefault(name, "--")
    if write:
        support.replace_numbers("drb", nums)
    return {"numbers": nums}


if __name__ == "__main__":
    out = build(dry="--dry" in sys.argv[1:])
    print(out["numbers"])
