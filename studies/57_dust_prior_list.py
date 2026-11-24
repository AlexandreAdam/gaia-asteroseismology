"""
Study 57: each star of the December 2 list's prior on A₀ from the dust maps, on rusty (T1.7; lab notebook A34).

Study 50's refined list (``december-list-refine-v0/summary/list.npz`` beside the runs: 3 909 990 candidates of T1's
domain from DR3) through the same prior as study 49's rehearsal (``stars.dust_prior``, task ``dust-prior``), with each
star's own parallax zero point (``--zero-point corrected``: the list's ``parallax_corrected``, Lindegren et al. 2021
per star). The priors are what the thermometer reads on December 2, by source_id, with DR4's photometry (the distance
inside them DR3's: DR4's parallaxes will move them, a refit then, not a rerun of the maps' reading unless they move
far; design/dr4_assumptions.md).

Cost, measured on the laptop with the four maps (2026-11-23, 20 052 stars spread over the list): 1.33 ms a star on one
core including the maps' loading, 14.6 GB peak, no NaN.

  prior    16 tasks (``dust-prior``): each takes every 16th star (~244 000, ~6 minutes); 1 CPU, 32 GB, 1 h. The maps
           from ``dust_maps/`` beside the runs. Writes prior/prior_<i>.npz (~12 MB each).
  summary  one task (``dust-prior-summary``): the shards into summary/dust_prior.npz (sorted by source_id, ~190 MB) and
           summary/summary.json (stars, median prior and width per region): fetched.

Figures from the fetched summary and the laptop's copy of the list (``data/runs/december-list-refine-v0``): the
priors on the sky (200 000 stars drawn at random) and their widths against their means by region (ay01); numbers ``dpl…``.

Usage (Alexandre submits; plan on the machine that submits):

    gaia-seismo-jobs plan studies/57_dust_prior_list.py --machine rusty
    gaia-seismo-jobs submit dust-prior-list-v0 --context --resources
    gaia-seismo-jobs fetch dust-prior-list-v0
"""
from __future__ import annotations

from gaia_asteroseismology.tasks import Run, Stage

NAME = "dust-prior-list-v0"
STAR_FILE = "december-list-refine-v0/summary/list.npz"
MAP_DIR = "dust_maps"
SHARDS = 16
CPU = {"cpus_per_task": 1, "mem": "32G", "time": "01:00:00"}
SUMMARY = {"cpus_per_task": 1, "mem": "8G", "time": "00:20:00"}


def run(local: bool = False) -> Run:
    opts = {"star_file": STAR_FILE, "map_dir": MAP_DIR, "zero_point": "corrected"}
    n = 1 if local else SHARDS
    stages = (Stage("prior", "dust-prior", opts, count=n, resources={} if local else CPU),
              Stage("summary", "dust-prior-summary", {"from_stage": "prior", "from_count": n},
                    resources={} if local else SUMMARY, depends_on=("prior",)))
    return Run(NAME, stages, description="Study 57: the December 2 list's priors on A0 from the dust maps")


def figures(summary_dir, write_numbers: bool = False, list_file=None):
    import importlib.util
    import json
    import sys
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    sys.path.insert(0, str(Path(__file__).parent))
    import study_support as support
    from matplotlib.colors import LogNorm

    from gaia_asteroseismology.stars.dust_prior import REGIONS
    spec = importlib.util.spec_from_file_location("s48", Path(__file__).with_name("48_dust_maps.py"))
    s48 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s48)
    summary = json.loads((Path(summary_dir) / "summary.json").read_text())
    z = dict(np.load(Path(summary_dir) / "dust_prior.npz"))
    list_file = list_file or support.DATA / "runs" / "december-list-refine-v0" / "summary" / "list.npz"
    with np.load(list_file) as f:
        sid, l_all, b_all = f["source_id"], f["l"], f["b"]
    order = np.argsort(sid)
    at = order[np.searchsorted(sid[order], z["source_id"])]
    if not np.array_equal(sid[at], z["source_id"]):
        raise ValueError("the priors' source_ids are not all in the list")
    l, b = l_all[at], b_all[at]
    mean, sd, region = z["mean"], z["sd"], z["region"]
    name = {r: n[0].upper() + n[1:] for r, n in REGIONS.items()}
    pick = np.random.default_rng(57).choice(mean.size, min(200_000, mean.size), replace=False)
    with s48.style():
        fig = plt.figure(figsize=(s48.WIDTH, 7.0))
        ax = s48.mollweide_axes(fig, 211)
        k = pick[np.argsort(mean[pick])]
        m = ax.scatter(s48.x_of(l[k]), np.radians(b[k]), c=np.maximum(mean[k], 0.02), s=0.3, lw=0, cmap="magma_r",
                       norm=LogNorm(0.02, 20), rasterized=True)
        s48.draw_footprints(ax)
        count = lambda n: f"{n:,}".replace(",", r"\,")  # noqa: E731
        ax.set_title(rf"Prior on $A_0$, December 2 list (mean; {count(pick.size)} of {count(mean.size)})", pad=12)
        fig.colorbar(m, ax=ax, orientation="horizontal", fraction=0.05, pad=0.08, aspect=40, label=r"$A_0$ [mag]")
        a1 = fig.add_subplot(212)
        for r, colour in s48.REGION_COLOURS.items():
            q = pick[region[pick] == r]
            if q.size:
                a1.scatter(np.maximum(mean[q], 1e-3), sd[q], s=0.4, lw=0, color=colour, rasterized=True,
                           label=f"{r}: {name[r]}")
        a1.set(xscale="log", yscale="log", xlabel=r"Prior mean $\mu$ [mag]", ylabel=r"Prior width $\sigma$ [mag]",
               xlim=(0.01, 20), ylim=(0.02, 5))
        a1.legend(loc="upper left", fontsize=8, frameon=False, markerscale=10)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ay01_list_prior.pdf", bbox_inches="tight")
        plt.close(fig)
    numbers = {"dplStars": f"{mean.size:,}".replace(",", "\\,"), "dplNan": str(int(np.isnan(mean).sum())),
               "dplMean": f"{np.median(mean):.2f}", "dplSd": f"{np.median(sd):.2f}",
               "dplWide": f"{100 * np.mean(sd > 0.5):.0f}"}
    for r, word in zip(range(1, 6), ("One", "Two", "Three", "Four", "Five"), strict=True):
        q = region == r
        numbers[f"dplRegion{word}Pct"] = f"{100 * q.mean():.0f}"
        numbers[f"dplRegion{word}Mean"] = f"{np.median(mean[q]):.2f}" if q.any() else "--"
        numbers[f"dplRegion{word}Sd"] = f"{np.median(sd[q]):.2f}" if q.any() else "--"
    if write_numbers:
        support.replace_numbers("dpl", numbers)
    print(json.dumps(summary, indent=1))
    print(numbers)
    return numbers
