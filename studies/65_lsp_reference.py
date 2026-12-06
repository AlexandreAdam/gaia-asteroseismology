"""
Study 65: study 56's stars again, the LSP's reference chosen among several bands of ν_max (T1.13 (f); lab notebook A45,
"The model on simulated stars", and A16, "Finding the LSP before the template bends to it").

Study 56 found the one model (template plus LSP) right without an LSP and wrong in half the stars with a strong one:
the LSP was integrated at a template-only fit's best cell, where the template had already bent to the LSP's power
with a low ν_max, so the LSP looked unnecessary (6 of 12 strongly biased stars missed, up to 30 σ). The fix
(``star_stage.lsp_grid``), after the evaluation of the likelihood at the truth on study 56's missed stars (A45): three
failures, three remedies.
  * a star whose true ν_c lay beyond the grid's edge (0.7 d⁻¹, the edge at 0.5): the per-star stage's wider range of x,
    the training prior's shoulders included (``--x-range stage``: 2.5 × 10⁻⁴ to 2 d⁻¹);
  * a star whose truth was better by a few nats but not searched: the template-only pass's best cell in each of eight
    bands of x is a candidate reference, screened with a small LSP integral (96 points: a 48-point screen is noisy by a few nats, enough to admit a far-off candidate into the tie);
  * a star whose slow oscillation and LSP the data cannot tell apart (both explanations equally likely): every
    candidate within 5 nats of the best is kept as a reference, each with its full LSP integral (256 points) and its own
    grid, each cell given to the nearest reference with its log K, so that the posterior keeps both explanations.
Everything else is study 56's.

Versions. ``lsp-reference-v0`` (2026-11-24, A50): the large LSPs found, but three references kept in 37 of 45 fits,
mostly where no LSP is detected (every band's LSP negligible, the scores within a nat or two), three identical grids,
35 A100-minutes a star. ``lsp-reference-v1`` (2026-11-25): the same with T1.13 (f)'s merge (``--lsp-merge 1``: a
near-tied band whose LSP gives the kept one's likelihood within a nat, both ways, is merged into it), to confirm the
cost falls to about one grid a star while the large LSPs are still found and a real degeneracy keeps both references.
Its numbers are ``lsv…``, v0's stay ``lsr…``.

The stars and conditions: study 56's 15 stars (3 per S/N stratum) under three of its four conditions, those where an
LSP was missed or must stay absent:

  none     no LSP: the fix must change nothing (the evidence still against an LSP, ν_max as before);
  medium   2 ×, 400 d (study 56 missed the brightest star's);
  strong   8 ×, 1500 d (study 56 missed 6 of 12).

  grid     45 tasks (15 stars × 3 conditions, index = condition × 15 + star), one A100 80 GB, 1 CPU, 32 GB, 1 h
           (≈ 25 minutes expected, as study 56's, plus 8 small LSP integrals); star_<i>.npz.
  summary  one task (``grid-summary``): grids.npz and summary.json (fetched).

Read against study 56's summary (``lsp-branch-v0``, already fetched): the same stars and light curves, so each star's
ν_max bias with the old reference and the new one side by side. What it decides: whether the eight-band reference finds
the strong LSPs (their ν_max within 2 σ, their amplitude recovered) without disturbing the stars without one; if so, it
is the per-star stage's default (``star-stage --lsp-bands 8``). Figure av05, numbers ``lsr…``.

Usage (Alexandre submits; plan on the machine that submits):

    gaia-seismo-jobs plan studies/65_lsp_reference.py --machine rusty-local
    gaia-seismo-jobs submit lsp-reference-v1 --context --resources
    rsync -av rusty:<results>/gaia-seismo/lsp-reference-v1/summary/ data/runs/lsp-reference-v1/summary/
    python studies/65_lsp_reference.py --figures         # v1: figure av06, numbers lsv…
"""
from __future__ import annotations

from gaia_asteroseismology.tasks import Run, Stage

NAME = "lsp-reference-v1"
STUDY56 = "lsp-branch-v0"
STRATA = "0,0.1,0.3,1,3,1e9"
PER_STRATUM = 3
N_STARS = 5 * PER_STRATUM
CONDITIONS = {"none": "none", "medium": "2,400,5", "strong": "8,1500,5"}
STARS = ",".join(str(k * 12 + j) for k in range(5) for j in range(PER_STRATUM))   # study 55's numbering, as study 56
OPTIONS = {"prior": "t1-v1", "strata": STRATA, "per_stratum": 12, "stars": STARS, "n_draw": 6000, "seed": 55, "arms": "grid",
           "max_cells": 20_000, "grid_minutes": 10.0, "no_reference": True, "chunk": 16384, "lsp_branch": True,
           "inject_lsp": "/".join(CONDITIONS.values()), "lsp_points": 256, "lsp_bands": 8, "lsp_tie": 5.0, "lsp_merge": 1.0,
           "x_range": "stage"}
LOCAL = {"prior": "t1-v1", "strata": STRATA, "per_stratum": 1, "stars": "4", "n_draw": 600, "seed": 55, "arms": "grid", "n_q": 1,
         "n_s": 2, "refits": 0, "max_cells": 300, "no_reference": True, "offsets_x": "0", "offsets_d": "0",
         "chunk": 1024, "lsp_branch": True, "inject_lsp": "none/8,1500,5", "lsp_points": 32, "lsp_bands": 3,
         "x_range": "stage"}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "32G",
       "time": "01:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
SUMMARY = {"cpus_per_task": 1, "mem": "8G", "time": "00:20:00"}


def run(local: bool = False) -> Run:
    n = 2 if local else N_STARS * len(CONDITIONS)
    stages = (Stage("grid", "grid-refine", LOCAL if local else OPTIONS, count=n, resources={} if local else GPU),
              Stage("summary", "grid-summary", {"from_stage": "grid", "from_count": n},
                    resources={} if local else SUMMARY, depends_on=("grid",)))
    return Run(NAME, stages, description="Study 65: study 56's stars, the LSP's reference chosen among bands")


def figures(summary_dir, study56_dir, write_numbers: bool = False, prefix: str = "lsr",
            figure: str = "av05_lsp_reference.pdf"):
    """av05 (v0; v1's ``figure`` av06): each star's ν_max bias with the LSP modelled, study 56's single reference
    against the eight bands, by condition; numbers lsr… (v1: lsv…)."""
    import importlib.util
    import json
    import sys
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    sys.path.insert(0, str(Path(__file__).parent))
    import study_support as support
    from misspecification_figures import style
    spec = importlib.util.spec_from_file_location("s56", Path(__file__).with_name("56_lsp_branch.py"))
    s56 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s56)

    def load(d, conditions):
        rows = json.loads((Path(d) / "summary.json").read_text())
        z = dict(np.load(Path(d) / "grids.npz"))
        out = {}
        for i, r in enumerate(rows):
            th = r["theta"]
            truth = float(np.log10(th[1]))
            mo = s56.moments(z, i, "lsp")
            out[(conditions[r.get("condition", 0)], r["star"])] = {
                "bias": (mo["x"][0] - truth) / mo["x"][1], "sigma_l": r["lsp"]["phi_bar"][0],
                "sigma_inj": (r.get("injected_lsp") or {}).get("sigma", 0.0), "log_k": r["lsp"]["log_k"],
                "bias_template": (s56.moments(z, i, "grid")["x"][0] - truth) / s56.moments(z, i, "grid")["x"][1]}
        return out
    new = load(summary_dir, list(CONDITIONS))
    old = load(study56_dir, list(s56.CONDITIONS))
    names = list(CONDITIONS)
    titles = {"none": "no LSP", "medium": "medium LSP", "strong": "large LSP"}
    with style():
        fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6), sharey=True)
        for ax, c in zip(axes, names, strict=True):
            keys = [k for k in new if k[0] == c and k in old]
            a = np.abs([old[k]["bias"] for k in keys])
            b = np.abs([new[k]["bias"] for k in keys])
            for ya, yb in zip(a, b, strict=True):
                fixed = ya > 3 and yb < 2
                ax.plot([0, 1], [ya, yb], color="tab:blue" if fixed else "0.6", lw=1.2, marker="o", ms=5)
            ax.axhline(1.0, color="k", lw=0.8, ls=":")
            ax.set(xlim=(-0.4, 1.4), xticks=[0, 1], xticklabels=["one reference", "eight bands"], title=titles[c],
                   yscale="log", ylim=(0.01, 200))
        axes[0].set_ylabel(r"$\nu_{\max}$ off by (error bars)")
        fig.tight_layout()
        fig.savefig(support.FIGURES / figure, bbox_inches="tight")
        plt.close(fig)
    strong = [k for k in new if k[0] == "strong" and k in old]
    biased = [k for k in strong if abs(new[k]["bias_template"]) > 3]
    numbers = {"lsrStrongBiased": str(len(biased)),
               "lsrStrongFixedOld": str(sum(abs(old[k]["bias"]) < 2 for k in biased)),
               "lsrStrongFixedNew": str(sum(abs(new[k]["bias"]) < 2 for k in biased)),
               "lsrStrongWorstNew": f"{max(abs(new[k]['bias']) for k in biased):.1f}" if biased else "nan",
               "lsrNoneShift": f"{np.median([abs(new[k]['bias'] - old[k]['bias']) for k in new if k[0] == 'none' and k in old]):.2f}",
               "lsrNoneAgainst": str(sum(new[k]["log_k"] < 0 for k in new if k[0] == "none")),
               "lsrMediumFixedNew": str(sum(abs(new[k]["bias"]) < 2 for k in new if k[0] == "medium")),
               "lsrMediumN": str(sum(k[0] == "medium" for k in new)), "lsrNoneN": str(sum(k[0] == "none" for k in new))}
    rows = json.loads((Path(summary_dir) / "summary.json").read_text())
    lsp = [r["lsp"] for r in rows]
    sep = np.array([x["separability_error"] for x in lsp], float)
    worst = max(biased, key=lambda k: abs(new[k]["bias"])) if biased else None
    numbers.update({"lsrWorstInjected": f"{new[worst]['sigma_inj']:.2f}" if worst else "nan",
                    "lsrWorstFound": f"{new[worst]['sigma_l']:.3f}" if worst else "nan",
                    "lsrRuns": str(len(rows)), "lsrSepOver": str(int(np.sum(sep > 0.1))),
                    "lsrEssMedian": f"{np.median([x['ess'] for x in lsp]):.0f}",
                    "lsrMinutes": f"{np.median([x['marginal_seconds'] for x in lsp]) / 60:.0f}",
                    "lsrThreeRefs": str(sum(len(x["references"]) == 3 for x in lsp)),
                    "lsrTimeCapped": str(sum(bool(x["time"]) for x in lsp)),
                    "lsrOneRef": str(sum(len(x["references"]) == 1 for x in lsp)),
                    "lsrNoneOneRef": str(sum(len(x["references"]) == 1 for x, r in zip(lsp, rows, strict=True)
                                             if r.get("condition", 0) == 0)),
                    "lsrStrongSeveral": str(sum(len(x["references"]) > 1 for x, r in zip(lsp, rows, strict=True)
                                                if r.get("condition", 0) == 2)),
                    "lsrTotalHours": f"{sum(x['marginal_seconds'] for x in lsp) / 3600:.0f}"})
    if write_numbers:
        support.replace_numbers(prefix, {prefix + k[3:]: v for k, v in numbers.items()})
    print(json.dumps(numbers, indent=1))
    return new, old


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    import study_support as support
    if "--figures" in sys.argv[1:]:
        figures(support.DATA / "runs" / NAME / "summary", support.DATA / "runs" / STUDY56 / "summary",
                write_numbers=True, prefix="lsv", figure="av06_lsp_reference_merge.pdf")
