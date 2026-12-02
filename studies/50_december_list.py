"""
Study 50: the December 2 star list, a rough selection of T1's domain with margins, from Gaia DR3 (T1.7; lab notebook
A34).

On December 2 the grid pipeline runs on DR4's epoch photometry for T1's stars. DR4's own quantities (its parallaxes,
photometry, the robust G scale ŝ_G, the number of G rows) decide the final selection (``amortized.domain.T1``: log L
2.5–3.7, T_eff 3300–5200 K, G 8–13, ≥ 30 G rows, ŝ_G ≤ 0.1), but the list of candidates, their dust priors and their
2MASS photometry must be ready before: a **superset** of T1's domain, selected on DR3 with margins wide enough that
DR4's changes (photometry recalibrated, parallaxes some three times more precise, variability) move no T1 star out of
it. The archive closes on 2026-11-25 at 12:00 CET until DR4: the query must run before.

**The query** (DR3 ``gaia_source``, every source: in DR3 only variables have epoch photometry, in DR4 every source):

* 7.5 ≤ G ≤ 13.5: T1's 8–13 with 0.5 mag either side (DR4's recalibration, the stars' variability).
* G_BP − G_RP > ``BP_RP_MIN`` = 0.85: T1's hot edge, 5200 K, is (BP − RP)₀ ≈ 0.96–0.99 for giants (Mucciarelli et
  al. 2021's relation, [Fe/H] −1 to +0.3), 0.85 is about 5400 K; reddening only moves hotter stars in (a superset).
* ϖ/σ_ϖ > 2: a parallax's random error shrinks as T^−½ (T^−1.5 is the proper motions'), so DR4's 66 months against
  DR3's 34 give about √(66/34) ≈ 1.4 times more precise parallaxes, and DR3's 2 is DR4's ~2.8: generous against T1's
  luminosity errors, which need DR4's ϖ/σ_ϖ of about 5 (DR3's ~3.6). (Corrected 2026-11-23: an earlier version used
  T^−1.5.)
* Luminous enough at the bright end of its parallax: G + 5 log₁₀(ϖ − 2σ_ϖ) − 10 < ``M_QUERY`` = 2.7 (ϖ in mas, no
  extinction). T1's faintest star (log L = 2.5 at 3300 K: M_bol = −1.51, BC_G = −1.72 from MARCS) has M_G ≈ +0.2;
  with 0.5 mag of margin, ``M_DOMAIN`` = +0.7; and up to 2 mag of A_G allowed here (``A_G_MAX``), refined per star
  below. No upper luminosity cut (few stars; the variables beyond log L 3.7 are cut on DR4's ŝ_G). No RUWE cut, no
  variability cut (DR4's).

Columns: position, astrometry, mean photometry, ``phot_g_n_obs``, ``phot_variable_flag``, ``has_epoch_photometry``,
RUWE, and the five the parallax zero point needs (Lindegren et al. 2021: ``nu_eff_used_in_astrometry``,
``pseudocolour``, ``ecl_lat``, ``astrometric_params_solved``, G).

**The refinement** (laptop, after the fetch): each star's parallax corrected by its own zero point
(``gaiadr3_zeropoint``; Lindegren's mean −0.017 mas where the correction is undefined, outside its colour and
magnitude ranges), and kept if, at the bright end of its parallax and with the most extinction SFD allows along its line
of sight (A_G ≤ 0.8 A₀ from SFD, recalibrated, capped at ``A_G_MAX``; A_G/A₀ is 0.62–0.82 for giants of 3300–5200 K in
MARCS),

    G + 5 log₁₀(ϖ_c − 2σ_ϖ) − 10 − min(0.8 A₀^SFD, A_G_MAX) < M_DOMAIN,

the star could be as luminous as T1's faintest. Writes ``data/december_list/list.npz`` (the kept stars, every
column, ϖ_c and the zero point used) for the dust prior (study 49's task) and the DR4 epoch photometry on December 2.
The DR3 → DR4 source_id changes (DR4's neighbourhood table) are matched on December 2.

Usage (Alexandre, on a rusty login node in tmux, decided 2026-11-23: network-bound, ~1 GB of memory, a few hundred
slice files; outputs on ceph through ``GAIA_SEISMO_ROOT``, SFD from ``GAIA_SEISMO_DUST_MAPS``; needs astroquery,
matplotlib, SciencePlots and gaiadr3_zeropoint in the environment; each step resumes where it stopped):

    export GAIA_SEISMO_ROOT=~/ceph/gaia-seismo GAIA_SEISMO_DUST_MAPS=~/ceph/gaia-seismo/dust_maps
    python studies/50_december_list.py --count       # the query's size (one count), before fetching
    python studies/50_december_list.py --check       # five rows: the columns exist
    python studies/50_december_list.py --fetch       # the query, in slices -> data/december_list/query.npz
    python studies/50_december_list.py --refine      # the zero point and SFD's bound -> list.npz, numbers dl…

or the refinement on the cluster, where the query is (a job of one core, 32 GB, under an hour; list.npz fetched):

    gaia-seismo-jobs plan studies/50_december_list.py --machine <profile>
    gaia-seismo-jobs submit december-list-refine-v0 --context --resources
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import study_support as support  # noqa: E402

from gaia_asteroseismology.observations import gaia_archive as archive  # noqa: E402
from gaia_asteroseismology.stars.star_list import (  # noqa: E402,F401
    M_QUERY,
    QUERY_BP_RP_MIN,
    QUERY_G_RANGE,
    QUERY_PARALLAX_SNR_MIN,
    refine_mask,
    zero_points_dr3,
)
from gaia_asteroseismology.tasks import Run, Stage  # noqa: E402

OUT = support.ROOT / "data" / "december_list"
MAPS = Path(os.getenv("GAIA_SEISMO_DUST_MAPS", support.ROOT / "data" / "dust_maps"))   # SFD, for the refinement
G_RANGE = QUERY_G_RANGE           # the query's constants live in stars.star_list (T1.14a; study 102 shares them)
BP_RP_MIN = QUERY_BP_RP_MIN
PLX_SNR_MIN = QUERY_PARALLAX_SNR_MIN

COLUMNS = """g.source_id, g.ra, g.dec, g.l, g.b, g.parallax, g.parallax_error, g.pmra, g.pmdec, g.ruwe,
       g.phot_g_mean_mag, g.phot_bp_mean_mag, g.phot_rp_mean_mag, g.bp_rp, g.phot_g_n_obs,
       g.phot_variable_flag, g.has_epoch_photometry, g.random_index,
       g.nu_eff_used_in_astrometry, g.pseudocolour, g.ecl_lat, g.astrometric_params_solved"""
CUTS = f"""g.phot_g_mean_mag BETWEEN {G_RANGE[0]} AND {G_RANGE[1]} AND g.bp_rp > {BP_RP_MIN}
  AND g.parallax_over_error > {PLX_SNR_MIN}
  AND g.parallax - 2 * g.parallax_error < POWER(10, ({M_QUERY + 10:.2f} - g.phot_g_mean_mag) / 5)"""
SLICE = "g.source_id >= {lo} AND g.source_id < {hi}"


def query(top: int = 0) -> str:
    head = f"SELECT TOP {top} " if top else "SELECT "
    return f"{head}{COLUMNS}\nFROM gaiadr3.gaia_source AS g\nWHERE {SLICE} AND {CUTS}"


def count() -> int:
    table = archive.fetch_table(f"SELECT COUNT(*) AS n FROM gaiadr3.gaia_source AS g WHERE {CUTS}", 4)
    if table is None:
        raise RuntimeError("the count query keeps failing")
    return int(table["n"][0])


def check():
    table = archive.fetch_table(query(top=5).replace(SLICE, "1 = 1"), 4)
    print(table)


def fetch() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    out = archive.SlicedQuery(query(), OUT / "query_slices").fetch()
    np.savez(OUT / "query.npz", **out)
    return out


def refine() -> dict:
    """The refinement on the laptop (``stars.star_list.refine``): list.npz and the numbers."""
    import json

    from gaia_asteroseismology.stars.dust_prior import DustMaps
    from gaia_asteroseismology.stars.star_list import refine as refine_list
    z = dict(np.load(OUT / "query.npz"))
    out, summary = refine_list(z, DustMaps(MAPS).reader("sfd"))
    np.savez(OUT / "list.npz", **out)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    return numbers_from(summary, write=True)


def numbers_from(summary: dict, write: bool = False) -> dict:
    numbers = {"dlQuery": f"{summary['query']:,}".replace(",", "\\,"),
               "dlKept": f"{summary['kept']:,}".replace(",", "\\,"),
               "dlKeptPct": f"{100 * summary['kept'] / summary['query']:.0f}",
               "dlZpMedian": f"{summary['zero_point_median']:.3f}",
               "dlEpochShare": f"{100 * summary['epoch_photometry_share']:.0f}"}
    if write:
        support.replace_numbers("dl", numbers)
    print("\n".join(f"{a} = {b}" for a, b in numbers.items()))
    return numbers


# On the cluster (2026-11-23: the query is on rusty's ceph, 2 GB): ``star-list-refine`` beside the runs.
NAME = "december-list-refine-v0"
REFINE = {"cpus_per_task": 1, "mem": "32G", "time": "01:00:00"}


def run(local: bool = False) -> Run:
    opts = {"query_file": "data/december_list/query.npz", "map_dir": "dust_maps"}
    return Run(NAME, (Stage("summary", "star-list-refine", opts, resources={} if local else REFINE),),
               description="Study 50: the December 2 list refined (zero point, SFD's bound) on the cluster")


def list_numbers(path) -> dict:
    """What the refined list holds: its magnitudes, how much lies in the plane and south of δ = −30° (where the dust
    prior leans on Marshall and SFD), the share DR3 flags variable, and SFD's column."""
    with np.load(path) as z:
        g, b, dec = z["phot_g_mean_mag"], z["b"], z["dec"]
        var, a0, mg = z["phot_variable_flag"], z["a0_sfd"], z["m_g_bright"]
        pct = lambda v: f"{100 * np.mean(v):.0f}"  # noqa: E731
        numbers = {"dlGMedian": f"{np.median(g):.1f}", "dlPlane": pct(np.abs(b) < 10), "dlSouth": pct(dec <= -30),
                   "dlVariable": pct(var == "VARIABLE"), "dlAzeroMedian": f"{np.nanmedian(a0):.1f}",
                   "dlAzeroHigh": pct(a0 > 3), "dlMgMedian": f"{np.nanmedian(mg):.1f}"}
    print("\n".join(f"{a} = {b}" for a, b in numbers.items()))
    return numbers


def figures(summary_dir, write_numbers: bool = False):
    import json
    numbers = numbers_from(json.loads((Path(summary_dir) / "summary.json").read_text()))
    if (Path(summary_dir) / "list.npz").exists():
        numbers.update(list_numbers(Path(summary_dir) / "list.npz"))
    if write_numbers:
        support.replace_numbers("dl", numbers)
    return numbers


if __name__ == "__main__":
    steps = {"--count": lambda: print(count()), "--check": check, "--fetch": fetch, "--refine": refine}
    args = [a for a in sys.argv[1:] if a in steps]
    if not args:
        print(__doc__)
    for a in args:
        steps[a]()
