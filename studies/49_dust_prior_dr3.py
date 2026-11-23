"""
Study 49: each DR3 rehearsal giant's prior on A₀ from the dust maps, on rusty (T1.7; lab notebook A34, A43).

The prior (``stars.dust_prior``, A43) reads four maps that live on rusty's ceph, not on the laptop, so it runs there.
Its first star list is the DR3 rehearsal sample (``dr3-rehearsal/sample.npz`` beside the runs: 120 593 giants, the whole
sky, study 41), the stand-in for December 2's list: it measures how long the prior takes per star, checks it end to end
on real positions and parallaxes, and gives the priors that the thermometer's checks on DR3's sample (A34) need.

  prior    four tasks (``dust-prior``): each takes every fourth star; 1 CPU, 32 GB (the maps in memory: Bayestar19's
           samples and Edenhofer's mean and error twice, integrated and not), 2 h. The maps from ``dust_maps/`` beside
           the runs (Bayestar19, Edenhofer 2024, Marshall 2006, SFD in dustmaps' layout); the parallax corrected by
           Lindegren et al. 2021's mean zero point (−0.017 mas) until the per-star correction is wired. Writes
           prior/prior_<i>.npz (~1 MB each).
  summary  one task (``dust-prior-summary``): the shards into summary/dust_prior.npz (sorted by source_id, ~5 MB) and
           summary/summary.json (stars, median prior and width per region): fetched.

Needs on rusty: ``dustmaps`` in the environment (``pip install --no-deps dustmaps==1.0.14``, after checking that
astropy, h5py, healpy, tqdm and progressbar2 import) and the maps under the project's folder
(``mv ~/ceph/dust_maps ~/ceph/gaia-seismo/dust_maps``).

Usage (Alexandre submits; plan on the machine that submits):

    gaia-seismo-jobs plan studies/49_dust_prior_dr3.py --machine <profile>
    gaia-seismo-jobs submit dust-prior-dr3-v0 --context --resources
    gaia-seismo-jobs fetch dust-prior-dr3-v0
"""
from __future__ import annotations

from gaia_asteroseismology.tasks import Run, Stage

NAME = "dust-prior-dr3-v1"            # v0 (2026-11-23): southern stars off the plane NaN (Edenhofer read past its last bin)
STAR_FILE = "dr3-rehearsal/sample.npz"
MAP_DIR = "dust_maps"
ZERO_POINT = "-0.017"                    # mas, Lindegren et al. 2021's mean for DR3 (always stated: a string)
SHARDS = 4
CPU = {"cpus_per_task": 1, "mem": "32G", "time": "02:00:00"}
SUMMARY = {"cpus_per_task": 1, "mem": "8G", "time": "00:15:00"}


def run(local: bool = False) -> Run:
    opts = {"star_file": STAR_FILE, "map_dir": MAP_DIR, "zero_point": ZERO_POINT}
    stages = (Stage("prior", "dust-prior", opts, count=1 if local else SHARDS, resources={} if local else CPU),
              Stage("summary", "dust-prior-summary", {"from_stage": "prior", "from_count": 1 if local else SHARDS},
                    resources={} if local else SUMMARY, depends_on=("prior",)))
    return Run(NAME, stages, description="Study 49: each DR3 rehearsal giant's prior on A0 from the dust maps")


def figures(summary_dir, write_numbers: bool = False):
    """From the fetched summary (and the laptop's rehearsal sample for positions): aw01, the priors on the sky; aw02,
    their widths against their means by region, and the priors against SFD's whole column; numbers ``dpr…``."""
    import json
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import study_support as support
    from matplotlib.colors import LogNorm

    from gaia_asteroseismology.stars.dust_prior import REGIONS
    spec = __import__("importlib.util").util.spec_from_file_location("s48", Path(__file__).with_name("48_dust_maps.py"))
    s48 = __import__("importlib.util").util.module_from_spec(spec)
    spec.loader.exec_module(s48)
    summary = json.loads((Path(summary_dir) / "summary.json").read_text())
    z = dict(np.load(Path(summary_dir) / "dust_prior.npz"))
    sample = dict(np.load(support.ROOT / "data" / "dr3_rehearsal" / "sample.npz"))
    order = np.argsort(sample["source_id"])
    at = order[np.searchsorted(sample["source_id"][order], z["source_id"])]
    l, b = sample["l"][at], sample["b"][at]
    mean, sd, region, sfd = z["mean"], z["sd"], z["region"], z["a0_sfd"]
    name = {r: n[0].upper() + n[1:] for r, n in REGIONS.items()}
    with s48.style():
        fig = plt.figure(figsize=(s48.WIDTH, 4.3))
        ax = s48.mollweide_axes(fig, 111)
        k = np.argsort(mean)
        m = ax.scatter(s48.x_of(l[k]), np.radians(b[k]), c=np.maximum(mean[k], 0.02), s=0.4, lw=0,
                       cmap="magma_r", norm=LogNorm(0.02, 20), rasterized=True)
        s48.draw_footprints(ax)
        ax.set_title(r"Prior on $A_0$ of DR3's 120\,593 rehearsal giants (mean)", pad=12)
        fig.colorbar(m, ax=ax, orientation="horizontal", fraction=0.05, pad=0.08, aspect=40, label=r"$A_0$ [mag]")
        fig.savefig(support.FIGURES / "aw01_prior_sky.pdf", bbox_inches="tight")
        plt.close(fig)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(s48.WIDTH, 3.2))
        for r, colour in s48.REGION_COLOURS.items():
            q = region == r
            if q.any():
                a1.scatter(np.maximum(mean[q], 1e-3), sd[q], s=0.5, lw=0, color=colour, rasterized=True,
                           label=f"{r}: {name[r]}")
        a1.set(xscale="log", yscale="log", xlabel=r"Prior mean $\mu$ [mag]", ylabel=r"Prior width $\sigma$ [mag]",
               xlim=(0.01, 20), ylim=(0.02, 5))
        a1.legend(loc="upper left", fontsize=7, frameon=False, markerscale=8)
        bins = np.linspace(-1.5, 0.5, 60)
        for r in (2, 3):
            q = region == r
            a2.hist(mean[q] - sfd[q], bins=bins, histtype="step", lw=1.3, color=s48.REGION_COLOURS[r], label=name[r])
        a2.axvline(0, color="k", lw=0.8)
        a2.set(xlabel=r"Prior mean $-$ SFD's column [mag]", ylabel="Giants per bin")
        a2.legend(loc="upper left", fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "aw02_prior_widths.pdf", bbox_inches="tight")
        plt.close(fig)
    numbers = {"dprStars": f"{mean.size:,}".replace(",", "\\,"), "dprNan": str(int(np.isnan(mean).sum()))}
    for r, word in zip(range(1, 6), ("One", "Two", "Three", "Four", "Five"), strict=True):
        q = region == r
        numbers[f"dprRegion{word}Stars"] = f"{int(q.sum()):,}".replace(",", "\\,")
        numbers[f"dprRegion{word}Mean"] = f"{np.median(mean[q]):.2f}"
        numbers[f"dprRegion{word}Sd"] = f"{np.median(sd[q]):.2f}"
        numbers[f"dprRegion{word}Lo"] = f"{np.percentile(mean[q], 16):.2f}"
        numbers[f"dprRegion{word}Hi"] = f"{np.percentile(mean[q], 84):.2f}"
    for r, word in ((2, "Two"), (3, "Three")):
        q = region == r
        numbers[f"dprSfd{word}"] = f"{np.median(mean[q] - sfd[q]):.2f}"
        numbers[f"dprSfdAbove{word}"] = f"{100 * np.mean(mean[q] > sfd[q]):.0f}"
    numbers["dprEdenRelSd"] = f"{np.median(sd[region == 3] / mean[region == 3]):.2f}"
    if write_numbers:
        support.replace_numbers("dpr", numbers)
    print(json.dumps(summary, indent=1))
    print(numbers)
    return numbers
