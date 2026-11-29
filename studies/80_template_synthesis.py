"""
Study 80: where the template investigation stands, and what the compute in flight will decide (lab notebook A63).

No new measurement: the numbers and two figures of the synthesis chapter, from what the earlier studies saved.

  bo01  the law's two exponents (a_g of the ν_max relation, a_ρ of the Δν relation) in each population fit of the first
        rehearsal's stored likelihoods (study 76, ``data/rehearsal_anatomy_fits.json``, and the run's own fit): what the
        exact cells term, the mass-spread prior and the contamination component each did.
  bo02  the runs submitted on 2026-11-28 against December 2: each run's expected window, from the laptop's timings and
        the cluster's per-user limits (genx: 50 running jobs; gpu: 16 GPUs), the cluster's cores taken as one to two times
        slower than the laptop's.

Numbers ``tsy…``: the runs' sizes and expected windows, the population fits' costs.

Usage:

    python studies/80_template_synthesis.py      # figures bo01, bo02; numbers tsy…
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import study_support as support  # noqa: E402

FITS = support.DATA / "rehearsal_anatomy_fits.json"
MAXITER = 30000
SUBMITTED = datetime(2026, 11, 28, 11, 18)           # template-injection-v2 and lsp-injection-v1
GOLD_SUBMITTED = datetime(2026, 11, 28, 11, 34)
DR4 = datetime(2026, 12, 2, 9, 0)
GENX_SLOTS, GPU_SLOTS = 50, 16
SECONDS_PER_MOCK = {"template": 14.0, "lsp": 24.0}   # laptop, one core, a spread sample of 24 mocks each (2026-11-28)
SLOWDOWN = (1.0, 2.0)                                # the cluster's cores against the laptop's
GOLD_NEW, GOLD_PARTIAL, GOLD_COPIED = 48, 6, 76      # gold-v2's references: new stars, one run left, copied from v1
RUN_HOURS = (0.5, 3.6)                               # a nested-sampling run, faint to bright (gold-v0, gold-v1)
ARM_HOURS = (0.5, 1.0)                               # a star's arms (≈ 30 min grid + 20 min random, study 70)


def run_sizes() -> dict:
    """The mocks in each injection run (the tasks' own lists)."""
    from gaia_asteroseismology.tasks import lsp_injection, template_injection
    t = dict(np.load(support.DATA / "template_injection" / "mocks.npz"))
    lp = lsp_injection.load_input(support.DATA / "lsp_injection" / "mocks.npz")
    sets = "b70,ecl0,b45,b20,bulge,lmc".split(",")
    return {"template": len(template_injection.mocks(t, [0.001, 0.004, 0.016], 5)),
            "lsp": len(lsp_injection.mocks(lp, sets, [0.001, 0.004, 0.016], 5))}


def windows(sizes: dict) -> dict:
    """Each run's expected finish (earliest, latest): the work spread over the cluster's slots, the injection runs sharing
    genx's 50, study 77's ahead of study 78's in the queue; gold-v2's references on 16 GPUs, then its arms."""
    cpu = {k: sizes[k] * SECONDS_PER_MOCK[k] / 3600 for k in sizes}
    out = {}
    for i, f in enumerate(SLOWDOWN):
        t_end = SUBMITTED + timedelta(hours=f * cpu["template"] / GENX_SLOTS)
        l_end = SUBMITTED + timedelta(hours=f * (cpu["template"] + cpu["lsp"]) / GENX_SLOTS)
        runs = 2 * GOLD_NEW + GOLD_PARTIAL
        ref_end = GOLD_SUBMITTED + timedelta(hours=runs * RUN_HOURS[i] / GPU_SLOTS + RUN_HOURS[i] * 2)
        arm_end = ref_end + timedelta(hours=(GOLD_NEW + GOLD_PARTIAL + GOLD_COPIED) * ARM_HOURS[i] / GPU_SLOTS)
        for k, v in {"template": t_end, "lsp": l_end, "reference": ref_end, "arms": arm_end}.items():
            out.setdefault(k, [None, None])[i] = v
    return {k: tuple(v) for k, v in out.items()} | {"cpu": cpu}


def _when(t: datetime) -> str:
    return t.strftime("%b %-d, %H:00").replace("Nov", "Nov.").replace("Dec", "Dec.")


def figures(write_numbers: bool = True) -> dict:
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    fits = json.loads(FITS.read_text())
    rows = [("run (approx.)", None), ("exact, all", f"cells/all/{MAXITER}"),
            ("+ mass prior", f"mass_prior/all/{MAXITER}"), ("+ contamination", f"contaminated/all/{MAXITER}"),
            ("captured removed", f"cells/uncaptured/{MAXITER}"), ("true y", f"truth/all/{MAXITER}")]
    numbers_76 = json.loads((support.DATA / "numbers.json").read_text())
    with _plain():
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
        for ax, (par, true, label) in zip(axes, (("a_g", 1.0, r"$a_g$ ($\nu_{\max}$ relation)"),
                                                 ("a_rho", 0.5, r"$a_\rho$ ($\Delta\nu$ relation)")), strict=True):
            for j, (name, key) in enumerate(rows):
                if key is None:
                    short = {"a_g": "Ag", "a_rho": "Arho"}[par]
                    v, e = float(numbers_76[f"rhaRun{short}"]), float(numbers_76[f"rhaRunErr{short}"])
                else:
                    v, e = fits[key]["theta"][par], fits[key]["error"][par]
                ok = abs(v - true) < 2 * e
                ax.errorbar(v, j, xerr=e, fmt="o", ms=8, lw=2, color="tab:green" if ok else "tab:red")
            ax.axvline(true, color="k", lw=1, ls=":")
            ax.set(title=label, xlabel="fitted value")
        axes[0].set_yticks(range(len(rows)), [r[0] for r in rows])
        axes[0].invert_yaxis()
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bo01_population_fits.pdf", bbox_inches="tight")
        plt.close(fig)
    sizes = run_sizes()
    w = windows(sizes)
    with _plain():
        fig, ax = plt.subplots(figsize=(10, 3.6))
        bars = [("study 77: template vs one mode", SUBMITTED, w["template"]),
                ("study 78: the LSP and its flag", SUBMITTED, w["lsp"]),
                ("gold-v2: references", GOLD_SUBMITTED, w["reference"]),
                ("gold-v2: every method's arms", None, w["arms"])]
        for j, (name, start, (early, late)) in enumerate(bars):
            s = start if start is not None else w["reference"][0]
            ax.barh(j, mdates.date2num(early) - mdates.date2num(s), left=mdates.date2num(s), color="tab:blue",
                    height=0.5)
            ax.barh(j, mdates.date2num(late) - mdates.date2num(early), left=mdates.date2num(early), color="tab:blue",
                    alpha=0.3, height=0.5)
        ax.axvline(mdates.date2num(DR4), color="tab:red", lw=2)
        ax.text(mdates.date2num(DR4), -0.7, " DR4", color="tab:red", fontsize=13, va="center")
        ax.set_yticks(range(len(bars)), [b[0] for b in bars])
        ax.invert_yaxis()
        ax.set_xlim(mdates.date2num(SUBMITTED - timedelta(hours=2)), mdates.date2num(DR4 + timedelta(hours=6)))
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:00"))
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bo02_runs_timeline.pdf", bbox_inches="tight")
        plt.close(fig)
    exact = fits[f"cells/all/{MAXITER}"]["seconds"] / 3600
    contaminated = fits[f"contaminated/all/{MAXITER}"]["seconds"] / 3600
    count = lambda n: f"{n:,}".replace(",", "\\,")  # noqa: E731
    numbers = {"tsyTemplateMocks": count(sizes["template"]), "tsyLspMocks": count(sizes["lsp"]),
               "tsyTemplateCpu": f"{w['cpu']['template']:.0f}", "tsyLspCpu": f"{w['cpu']['lsp']:.0f}",
               "tsyGenxSlots": str(GENX_SLOTS), "tsyGpuSlots": str(GPU_SLOTS),
               "tsyGoldNew": str(GOLD_NEW), "tsyGoldPartial": str(GOLD_PARTIAL), "tsyGoldCopied": str(GOLD_COPIED),
               "tsyExactHours": f"{exact:.1f}", "tsyContaminatedHours": f"{contaminated:.1f}",
               "tsyContaminatedCost": f"{contaminated / exact:.1f}"}
    for k, tag in (("template", "Template"), ("lsp", "Lsp"), ("reference", "Reference"), ("arms", "Arms")):
        numbers[f"tsy{tag}Early"], numbers[f"tsy{tag}Late"] = _when(w[k][0]), _when(w[k][1])
    if write_numbers:
        support.replace_numbers("tsy", numbers)
    print(json.dumps(numbers, indent=1))
    return numbers


class _plain:
    """Large type for the figures (your preference: simple figures, big fonts)."""

    def __enter__(self):
        import matplotlib.pyplot as plt
        self._ctx = plt.rc_context({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14,
                                    "xtick.labelsize": 12, "ytick.labelsize": 13})
        return self._ctx.__enter__()

    def __exit__(self, *a):
        return self._ctx.__exit__(*a)


if __name__ == "__main__":
    figures()
