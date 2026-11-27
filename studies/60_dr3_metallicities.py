"""
Study 60: DR3's own metallicities for the December 2 list, fetched before the archive closes (2026-11-25 12:00 CET)
(T1.17 (a); lab notebook A47).

T1 needs each giant's [M/H] and its error (T1.17): through its mass, 0.36 dex of mass per dex of [Fe/H] at fixed L and
T_eff (A31), and as a possible term of the relations. Which source to use is T1.17 (a)'s decision, still open; what
cannot wait is DR3's own, which live in the Gaia archive and nowhere else until DR4:

* **GSP-Spec** (``astrophysical_parameters``: ``mh_gspspec``, its 16th–84th percentiles, ``alphafe_gspspec``,
  ``fem_gspspec``, ``teff_gspspec``, ``logg_gspspec`` and the quality string ``flags_gspspec``), from the RVS spectra:
  calibrated and in range for G 8–13, but its flags drop many cool giants;
* **GSP-Phot** (``mh_gspphot`` and percentiles, ``teff_gspphot``, ``logg_gspphot``, ``azero_gspphot``, ``libname_gspphot``),
  from the XP spectra: nearly every star, known to be biased for cool giants;
* **FLAME**'s luminosity, radius and mass (``lum_flame``, ``radius_flame``, ``mass_flame``), for the checks of A34.

The XP-based catalogues (e.g. Andrae et al. 2023) and APOGEE, against which the choice is validated, are external and can
be fetched any time.

**The query**: study 50's selection (the same cuts and slices: 4.8 million rows, a superset of the refined list) with
``gaiadr3.astrophysical_parameters`` joined by source_id (a left outer join: one row per source whatever DR3 has), only
source_id and the parameters' columns returned. Fetched slice by slice as study 50 (``gaia_archive.SlicedQuery``: the
archive's 50 000 rows a job; each slice saved as it arrives, a rerun resumes) into ``data/dr3_metallicities/query.npz``.

Usage (Alexandre, on a rusty login node in tmux, as study 50: network-bound, about 1 GB of memory, a few hundred slice
files; outputs on ceph through ``GAIA_SEISMO_ROOT``):

    export GAIA_SEISMO_ROOT=~/ceph/gaia-seismo
    python studies/60_dr3_metallicities.py --check      # five rows: the columns exist
    python studies/60_dr3_metallicities.py --fetch      # the slices -> data/dr3_metallicities/query.npz
    python studies/60_dr3_metallicities.py --merge      # offline: the cached slices -> query.npz, the missing pixels named
    python studies/60_dr3_metallicities.py --numbers    # (laptop or rusty) coverage on the refined list -> numbers mh…
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import study_support as support  # noqa: E402

from gaia_asteroseismology.observations import gaia_archive as archive  # noqa: E402

OUT = support.ROOT / "data" / "dr3_metallicities"
LIST = support.ROOT / "data" / "runs" / "december-list-refine-v0" / "summary" / "list.npz"
COLUMNS = """g.source_id,
       ap.mh_gspspec, ap.mh_gspspec_lower, ap.mh_gspspec_upper, ap.alphafe_gspspec, ap.fem_gspspec,
       ap.teff_gspspec, ap.logg_gspspec, ap.flags_gspspec,
       ap.mh_gspphot, ap.mh_gspphot_lower, ap.mh_gspphot_upper, ap.teff_gspphot, ap.logg_gspphot,
       ap.azero_gspphot, ap.libname_gspphot,
       ap.lum_flame, ap.radius_flame, ap.mass_flame"""


def _study50():
    spec = importlib.util.spec_from_file_location("s50", Path(__file__).with_name("50_december_list.py"))
    s50 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s50)
    return s50


def query(top: int = 0) -> str:
    s50 = _study50()
    head = f"SELECT TOP {top} " if top else "SELECT "
    return (f"{head}{COLUMNS}\nFROM gaiadr3.gaia_source AS g\n"
            f"LEFT OUTER JOIN gaiadr3.astrophysical_parameters AS ap ON ap.source_id = g.source_id\n"
            f"WHERE {s50.SLICE} AND {s50.CUTS}")


def check():
    """Five rows from the first level-3 pixel (a sky-wide TOP over the join fails with HTTP 500, 2026-11-24)."""
    table = archive.fetch_table(query(top=5).format(lo=0, hi=archive.LEVEL3), 4)
    print(table)


def fetch() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    out = archive.SlicedQuery(query(), OUT / "query_slices").fetch()
    np.savez(OUT / "query.npz", **out)
    return out


def merge(cache=None, out=None, partial: bool = False) -> dict:
    """The cached slices into ``query.npz`` without the archive: every slice file (pixel ranges and source_id ranges),
    duplicates dropped by source_id, checked per level-3 pixel against the cached counts. Refuses while pixels are
    short (naming them: rerun ``--fetch``, which resumes) unless ``partial`` (``--partial``), which writes
    ``query_partial.npz`` instead."""
    cache = OUT / "query_slices" if cache is None else Path(cache)
    out = OUT if out is None else Path(out)
    with np.load(cache / "counts.npz") as f:
        counts = {int(k): int(n) for k, n in zip(f["k"], f["n"])}
    parts = [dict(np.load(f, allow_pickle=False)) for f in sorted(cache.glob("*.npz")) if f.name != "counts.npz"]
    if not parts:
        raise RuntimeError(f"no slice files in {cache}")
    z = {col: np.concatenate([p[col] for p in parts]) for col in parts[0]}
    _, first = np.unique(z["source_id"], return_index=True)
    z = {k: v[first] for k, v in z.items()}
    got = np.bincount(z["source_id"] // archive.LEVEL3, minlength=archive.N_LEVEL3)
    import json
    for f in cache.glob("failed_*.json"):                 # ranges the archive would not return: skipped, recorded
        r = json.loads(f.read_text())
        got[r["lo"] // archive.LEVEL3] += r["rows"]
    short = {k: (int(got[k]), n) for k, n in counts.items() if got[k] != n}
    print(f"{z['source_id'].size} rows from {len(parts)} slice files; {sum(counts.values())} counted; "
          f"{len(short)} of {len(counts)} level-3 pixels short", flush=True)
    for k, (g, n) in list(short.items())[:20]:
        print(f"  pixel {k}: {g} of {n}", flush=True)
    if short and not partial:
        raise RuntimeError("slices missing: rerun --fetch (it resumes from the cache), or --merge --partial")
    skipped = archive.skipped_rows(cache)
    if skipped:
        print(f"{skipped} rows skipped by the fetch (the archive would not return them)", flush=True)
    np.savez(out / ("query_partial.npz" if short else "query.npz"), **z)
    return z


def coverage(z: dict, keep: np.ndarray) -> dict:
    """Shares of the refined list with each source's metallicity, and GSP-Spec's with its first flags clean."""
    def share(mask):
        return float(np.mean(mask[keep]))
    spec = np.isfinite(z["mh_gspspec"])
    flags = np.asarray(z["flags_gspspec"], str)
    clean = spec & np.array([len(f) >= 13 and set(f[:13]) <= {"0"} for f in flags])   # the first 13 flags all zero
    return {"gspspec": share(spec), "gspspec_clean": share(clean), "gspphot": share(np.isfinite(z["mh_gspphot"])),
            "flame": share(np.isfinite(z["lum_flame"]))}


def numbers():
    z = dict(np.load(OUT / "query.npz"))
    with np.load(LIST) as f:
        listed = f["source_id"]
    keep = np.isin(z["source_id"], listed)
    c = coverage(z, keep)
    numbers = {"mhRows": f"{z['source_id'].size / 1e6:.2f}", "mhListed": f"{keep.sum() / 1e6:.2f}",
               "mhSpec": f"{100 * c['gspspec']:.0f}", "mhSpecClean": f"{100 * c['gspspec_clean']:.0f}",
               "mhPhot": f"{100 * c['gspphot']:.0f}", "mhFlame": f"{100 * c['flame']:.0f}"}
    support.replace_numbers("mh", numbers)
    print(numbers)
    return numbers


if __name__ == "__main__":
    steps = {"--check": check, "--fetch": fetch, "--merge": lambda: merge(partial="--partial" in sys.argv),
             "--numbers": numbers}
    args = [a for a in sys.argv[1:] if a in steps]
    if not args:
        print(__doc__)
    for a in args:
        steps[a]()
