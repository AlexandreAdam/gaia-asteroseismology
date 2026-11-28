"""
Study 81: DR4's tables for the December 2 list and for the quiet stars, fetched on the release day (T1.18 items 1, 3
and 5; audit D6).

**The list's DR4 rows (items 1 and 3).** The December list (study 50: 3.9 × 10⁶ DR3 stars, ``list.npz``) is too large
to upload to the archive, so the archive repeats its selection: study 50's own cuts on ``gaiadr3.gaia_source`` (its 4.8 ×
10⁶ query stars, a superset of the list), joined through ``gaiadr4.dr3_neighbourhood`` (every DR4 source within 2″ of
each, with its separation, G difference and ``probable_match``) to ``gaiadr4.gaia_source`` and, by a left outer join,
DR4's ``astrophysical_parameters`` (GSP-Spec, GSP-Phot, FLAME: T1.17's candidates and the thermometer's inputs). One
row per (DR3 star, DR4 neighbour), sliced on the DR3 source_id (``gaia_archive.SlicedQuery``: counted, resumable).
Then, on the laptop or a login node, ``source_identity.dr4_table_of`` keeps the list's stars whose DR4 identity is
unambiguous (``same`` or ``changed``) with their DR4 row, keyed by the DR4 source_id, and writes:

* ``sources.npz``: the list's DR4 rows under DR4's column names (``dr3_source_id`` kept), the input of
  ``epochs-to-clean`` (``--sources``), ``dust-prior`` (``--star-file``: ``l``, ``b``, ``dec``, ``parallax``,
  ``parallax_error``; its zero point stated, register C2) and ``metallicity-validation`` (``--candidates``, ``--list-file``);
  its source_id the ids ``fetch_raw_epochs`` asks for;
* ``identity.npz``: every listed DR3 star, its DR4 id (−1 if none kept) and its status; the counts in ``summary.json``,
  so the losses are seen (register D1).

**The quiet stars (item 5).** ``instrument_fit.quiet_sample``'s cuts on ``gaiadr4.gaia_source`` (7.5 ≤ G ≤ 13.5,
M_G = G + 5 log₁₀ ϖ − 10 > 2, ϖ/σ_ϖ > 10, RUWE < 1.4, not flagged variable, a colour), thinned to some ``QUIET_TARGET``
stars by ``random_index`` (its cut set from DR4's own count and largest ``random_index``, measured first:
``quiet_cut.json``). Writes ``quiet_sources.npz``, the quiet stars' ``--sources`` for ``epochs-to-clean``; their
epochs then go through ``quiet-epochs`` to ``instrument-fit``. The ≥ 30 G epochs are counted there, from the epochs.

**Names from the draft.** The DR4 table and column names are the draft data model's (register A6, D1, D2); ``--check``
runs five rows of each query before anything is fetched, so a renamed column fails in seconds, not after hours.

Usage (Alexandre, on a rusty login node in tmux, as study 50: network-bound, light; outputs on ceph through
``GAIA_SEISMO_ROOT``; each step resumes where it stopped):

    export GAIA_SEISMO_ROOT=~/ceph/gaia-seismo
    python studies/81_dr4_tables.py --check           # five rows of each query: DR4's names exist
    python studies/81_dr4_tables.py --fetch-list      # the list's DR4 rows, in slices -> data/dr4_tables/list_rows.npz
    python studies/81_dr4_tables.py --count-quiet     # the quiet stars' count and DR4's random_index range
    python studies/81_dr4_tables.py --fetch-quiet     # the quiet stars, thinned -> quiet_sources.npz
    python studies/81_dr4_tables.py --tables          # sources.npz, identity.npz, summary.json (a few GB of memory)

``--pixel-counts`` with ``--fetch-list`` counts the rows pixel by pixel (768 small queries) instead of in one
sky-wide aggregate, if the join makes that one time out.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import study_support as support  # noqa: E402

from gaia_asteroseismology.observations import gaia_archive as archive  # noqa: E402
from gaia_asteroseismology.star_inference import instrument_fit as quiet  # noqa: E402

OUT = support.ROOT / "data" / "dr4_tables"
LIST = support.ROOT / "data" / "december_list" / "list.npz"
QUIET_TARGET = 300_000           # quiet stars: ~100 a level-4 pixel; their epochs are some 6000 anonymous DataLink calls

NEIGHBOURHOOD = "n.dr3_source_id, n.source_id, n.angular_distance, n.magnitude_difference, n.probable_match"
DR4_COLUMNS = """d.ra, d.dec, d.l, d.b, d.parallax, d.parallax_error, d.pmra, d.pmdec, d.ruwe,
       d.phot_g_mean_mag, d.phot_bp_mean_mag, d.phot_rp_mean_mag, d.bp_rp, d.phot_g_n_obs, d.phot_variable_flag,
       d.ipd_gof_harmonic_amplitude, d.nu_eff_used_in_astrometry, d.pseudocolour, d.ecl_lat,
       d.astrometric_params_solved"""
AP_COLUMNS = """ap.mh_gspspec, ap.mh_gspspec_lower, ap.mh_gspspec_upper, ap.alphafe_gspspec, ap.fem_gspspec,
       ap.teff_gspspec, ap.logg_gspspec, ap.flags_gspspec,
       ap.mh_gspphot, ap.mh_gspphot_lower, ap.mh_gspphot_upper, ap.teff_gspphot, ap.teff_gspphot_lower,
       ap.teff_gspphot_upper, ap.logg_gspphot, ap.azero_gspphot, ap.libname_gspphot,
       ap.lum_flame, ap.lum_flame_lower, ap.lum_flame_upper, ap.radius_flame, ap.mass_flame"""
QUIET_COLUMNS = """g.source_id, g.ra, g.dec, g.l, g.b, g.parallax, g.parallax_error, g.ruwe, g.phot_g_mean_mag, g.bp_rp,
       g.phot_variable_flag, g.random_index"""
SLICE = "g.source_id >= {lo} AND g.source_id < {hi}"
QUIET_CUTS = (f"g.phot_g_mean_mag BETWEEN {quiet.QUIET_G_RANGE[0]} AND {quiet.QUIET_G_RANGE[1]}"
              f" AND g.parallax_over_error > {quiet.QUIET_PARALLAX_SNR_MIN}"
              f" AND g.phot_g_mean_mag + 5 * LOG10(g.parallax) - 10 > {quiet.QUIET_ABSOLUTE_MIN}"
              f" AND g.ruwe < {quiet.QUIET_RUWE_MAX} AND g.phot_variable_flag <> 'VARIABLE' AND g.bp_rp IS NOT NULL")


def _study50():
    spec = importlib.util.spec_from_file_location("s50", Path(__file__).with_name("50_december_list.py"))
    s50 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s50)
    return s50


def list_query(top: int = 0) -> str:
    """Study 50's DR3 selection, joined through DR4's neighbourhood to DR4's rows (module docstring); the DR3 table is
    aliased ``g``, so the slices and counts run on the DR3 source_id."""
    head = f"SELECT TOP {top} " if top else "SELECT "
    return (f"{head}{NEIGHBOURHOOD},\n       {DR4_COLUMNS},\n       {AP_COLUMNS}\n"
            "FROM gaiadr3.gaia_source AS g\n"
            "JOIN gaiadr4.dr3_neighbourhood AS n ON n.dr3_source_id = g.source_id\n"
            "JOIN gaiadr4.gaia_source AS d ON d.source_id = n.source_id\n"
            "LEFT OUTER JOIN gaiadr4.astrophysical_parameters AS ap ON ap.source_id = d.source_id\n"
            f"WHERE {SLICE} AND {_study50().CUTS}")


def quiet_query(subset: str = "", top: int = 0) -> str:
    head = f"SELECT TOP {top} " if top else "SELECT "
    return f"{head}{QUIET_COLUMNS}\nFROM gaiadr4.gaia_source AS g\nWHERE {SLICE} AND {QUIET_CUTS}" + (
        f" AND {subset}" if subset else "")


def quiet_subset(count: int, random_index_max: int, target: int) -> str:
    """The cut on random_index keeping about ``target`` of ``count`` quiet stars ('' if they are fewer)."""
    if count <= target:
        return ""
    return f"g.random_index < {int((random_index_max + 1) * target / count)}"


def check(run=archive.launch):
    for q in (list_query(top=5), quiet_query(top=5)):
        print(archive.fetch_table(q.replace(SLICE, "1 = 1"), 4, run))


def fetch_list(run=archive.launch, pixel_counts: bool = False, wait: float = 10.0) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    pixels = range(archive.N_LEVEL3) if pixel_counts else None
    out = archive.SlicedQuery(list_query(), OUT / "list_slices", run=run, wait=wait, pixels=pixels).fetch()
    np.savez(OUT / "list_rows.npz", **out)
    return out


def count_quiet(run=archive.launch) -> dict:
    n = archive.fetch_table(f"SELECT COUNT(*) AS n FROM gaiadr4.gaia_source AS g WHERE {QUIET_CUTS}", 4, run)
    m = archive.fetch_table("SELECT MAX(g.random_index) AS m FROM gaiadr4.gaia_source AS g", 4, run)
    if n is None or m is None:
        raise RuntimeError("the quiet stars' count keeps failing")
    out = {"count": int(n["n"][0]), "random_index_max": int(m["m"][0]), "target": QUIET_TARGET}
    out["subset"] = quiet_subset(out["count"], out["random_index_max"], QUIET_TARGET)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "quiet_cut.json").write_text(json.dumps(out, indent=1))
    print(out)
    return out


def fetch_quiet(run=archive.launch, wait: float = 10.0) -> dict:
    cut = OUT / "quiet_cut.json"
    if not cut.exists():
        raise FileNotFoundError(f"{cut}: run --count-quiet first")
    out = archive.SlicedQuery(quiet_query(json.loads(cut.read_text())["subset"]), OUT / "quiet_slices", run=run,
                              wait=wait).fetch()
    np.savez(OUT / "quiet_sources.npz", **out)
    return out


def tables() -> dict:
    """The list's DR4 rows and identities (module docstring): sources.npz, identity.npz, summary.json."""
    from gaia_asteroseismology.observations.source_identity import dr4_table_of
    with np.load(LIST) as f:
        dr3_ids = f["source_id"]
    rows = dict(np.load(OUT / "list_rows.npz"))
    table, identity = dr4_table_of(dr3_ids, rows)
    np.savez(OUT / "sources.npz", **table)
    np.savez(OUT / "identity.npz", **{k: v for k, v in identity.items() if k != "counts"})
    summary = {"listed": int(dr3_ids.size), "rows_fetched": int(rows["source_id"].size), "kept": int(table["source_id"].size),
               "counts": identity["counts"]}
    if (OUT / "quiet_sources.npz").exists():
        with np.load(OUT / "quiet_sources.npz") as f:
            summary["quiet_stars"] = int(f["source_id"].size)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    pixel = "--pixel-counts" in sys.argv
    steps = {"--check": check, "--fetch-list": lambda: fetch_list(pixel_counts=pixel), "--count-quiet": count_quiet,
             "--fetch-quiet": fetch_quiet, "--tables": tables}
    args = [a for a in sys.argv[1:] if a in steps]
    if not args:
        print(__doc__)
    for a in args:
        steps[a]()
