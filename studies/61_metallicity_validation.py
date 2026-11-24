"""
Study 61: DR3's metallicities for the December list against APOGEE DR17 and GALAH DR4, the rehearsal of DR4's validation
on 2 December (T1.17 (a); lab notebook A47).

T1's metallicities will be DR4's own (decided 2026-11-24); how reliable they are is unknown until the release. This run
builds and rehearses the measurement on DR3's sources, so that on 2 December the same task reads DR4's: for each source
(GSP-Spec, GSP-Spec with clean flags, GSP-Phot), on the stars of the refined list, against each survey, the offset,
robust scatter, outlier share and pull (whether the stated errors are honest) per bin of the reference's T_eff (3300–4000,
4000–4500, 4500–5200 K), and the list's coverage by each source (``stars.metallicity``, task ``metallicity-validation``).
GALAH matters beside APOGEE: the XP catalogues were trained on APOGEE.

Inputs beside the runs on ceph: study 60's ``data/dr3_metallicities/query.npz`` (must have finished), the list
``december-list-refine-v0/summary/list.npz``, and the surveys in ``data/reference_surveys/``
(``allStarLite-dr17-synspec_rev1.fits``, 1.83 GB; ``galah_dr4_allstar_240705.fits``, 723 MB).

  validate   one task (``metallicity-validation``): 1 CPU, 16 GB (the catalogues' columns in memory), 30 min. Writes
             summary/summary.json (kB): fetched.

Figures from the fetched summary: ay02 (offset and scatter per T_eff bin, each source against each survey); numbers
``mv…``.

Usage (Alexandre submits; plan on the machine that submits):

    gaia-seismo-jobs plan studies/61_metallicity_validation.py --machine rusty-local
    gaia-seismo-jobs submit metallicity-validation-v0 --context --resources
    gaia-seismo-jobs fetch metallicity-validation-v0
"""
from __future__ import annotations

from gaia_asteroseismology.tasks import Run, Stage

NAME = "metallicity-validation-v0"
OPTIONS = {"candidates": "data/dr3_metallicities/query.npz", "list_file": "december-list-refine-v0/summary/list.npz",
           "apogee": "data/reference_surveys/allStarLite-dr17-synspec_rev1.fits",
           "galah": "data/reference_surveys/galah_dr4_allstar_240705.fits"}
CPU = {"cpus_per_task": 1, "mem": "16G", "time": "00:30:00"}
SOURCES = (("mh_gspspec", "GSP-Spec"), ("mh_gspspec_clean", "GSP-Spec, clean flags"), ("mh_gspphot", "GSP-Phot"))


def run(local: bool = False, **paths) -> Run:
    """``paths``: local files for the tests (candidates, list_file, apogee, galah)."""
    opts = {**OPTIONS, **paths}
    return Run(NAME, (Stage("summary", "metallicity-validation", opts, resources={} if local else CPU),),
               description="Study 61: DR3's metallicities against APOGEE and GALAH, the rehearsal for DR4")


def figures(summary_dir, write_numbers: bool = False):
    import json
    import sys
    from pathlib import Path

    import matplotlib.pyplot as plt
    sys.path.insert(0, str(Path(__file__).parent))
    import study_support as support
    from misspecification_figures import style
    s = json.loads((Path(summary_dir) / "summary.json").read_text())
    bins = ["3300-4000", "4000-4500", "4500-5200"]
    centres = [3650, 4250, 4850]
    colours = {"mh_gspspec": "tab:blue", "mh_gspspec_clean": "tab:green", "mh_gspphot": "tab:orange"}
    refs = sorted({r for v in s["sources"].values() for r in v["against"]})
    with style():
        fig, axes = plt.subplots(2, len(refs), figsize=(5.0 * len(refs), 7.0), squeeze=False)
        for j, ref in enumerate(refs):
            for name, label in SOURCES:
                if name not in s["sources"]:
                    continue
                c = s["sources"][name]["against"][ref]
                axes[0, j].plot(centres, [c[b]["offset"] for b in bins], "o-", color=colours[name], ms=7, label=label)
                axes[1, j].plot(centres, [c[b]["scatter"] for b in bins], "o-", color=colours[name], ms=7)
            axes[0, j].axhline(0, color="k", lw=0.8)
            axes[0, j].set(title=f"against {ref.upper()}", ylabel="offset [dex]")
            axes[1, j].set(xlabel=r"$T_{\\rm eff}$ of the reference [K]", ylabel="robust scatter [dex]")
        axes[0, 0].legend(frameon=False, fontsize=10)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ay02_metallicity_validation.pdf", bbox_inches="tight")
        plt.close(fig)
    numbers = {"mvList": f"{s['list']:,}".replace(",", "\\,")}
    for name, word in (("mh_gspspec", "Spec"), ("mh_gspspec_clean", "Clean"), ("mh_gspphot", "Phot")):
        if name in s["sources"]:
            numbers[f"mv{word}Coverage"] = f"{100 * s['sources'][name]['coverage']:.0f}"
            for ref in refs:
                c = s["sources"][name]["against"][ref]["3300-4000"]
                numbers[f"mv{word}{ref.capitalize()}CoolScatter"] = f"{c['scatter']:.2f}"
                numbers[f"mv{word}{ref.capitalize()}CoolOffset"] = f"{c['offset']:+.2f}"
                numbers[f"mv{word}{ref.capitalize()}CoolN"] = str(c["n"])
    if write_numbers:
        support.replace_numbers("mv", numbers)
    print(json.dumps(numbers, indent=1))
    return numbers
