"""
Study 67: the thermometer's inputs tested, its downloads first (T1.7g; lab notebook A34, A42; PLAN T1.7g).

The thermometer fits T_eff and A₀ together from Gaia's G, BP, RP (2014–2020 means) and 2MASS's J, H, K_s (one epoch,
1998–2001), the 2MASS bands charged a variance from the star's own variability, (v_x r)², whose ratios v_x are provisional.
A collaborator's concern (2026-11-25): a colour mixing a mean with a two-decade-old snapshot at an unknown phase. This study
compares configurations on DR3's giants against APOGEE's temperatures, split by variability amplitude, and on synthetic
variable giants; its inputs beyond what is in hand:

  in hand   2MASS J, H, K_s and AllWISE W1, W2 (2010) for all of study 41's giants (study 42's match,
            data/infrared-match-dr3-v0/summary/match.npz); APOGEE DR17 on rusty (study 61);
  --xp      an XP catalogue's T_eff, log g, [M/H], E(B−V) for the giants: Zhang, Green & Rix (2023, MNRAS 524, 1855),
            through CDS's XMatch (VizieR), a positional match within 1.5″ of each giant's Gaia position;
  --catwise CatWISE2020's W1, W2 (VizieR II/365; its mean epoch near 2015, contemporaneous with Gaia's), the same way;
            most T1 giants saturate WISE (W1 ≲ 8, W2 ≲ 7), so it serves the fainter ones only.

Each is one XMatch call uploading the giants' (source_id, ra, dec) (120 593 rows, ~4 MB) and returning their matches only
(~10–20 MB each), written to data/thermometer_inputs/<name>.npz. ``--check`` first asks XMatch which of the candidate
VizieR tables exist (``CANDIDATES``): VizieR's catalogue numbers are not verified here (its web pages answered 404 on
2026-11-25), so the check names the ones to use.

The analysis (to build): the three configurations of T1.7g (six bands with 2MASS; Gaia alone with the dust prior; Gaia
with CatWISE where unsaturated) and the XP catalogue's own T_eff, each against APOGEE by amplitude.

Usage (the laptop or a rusty login node: CDS's services, anonymously; nothing of ours is sent but the giants' Gaia
identifiers and positions):

    python studies/67_thermometer_inputs.py --check          # which VizieR tables XMatch serves
    python studies/67_thermometer_inputs.py --xp             # -> data/thermometer_inputs/xp.npz
    python studies/67_thermometer_inputs.py --catwise        # -> data/thermometer_inputs/catwise.npz
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import study_support as support  # noqa: E402

OUT = support.ROOT / "data" / "thermometer_inputs"
SAMPLE = support.ROOT / "data" / "dr3_rehearsal" / "sample.npz"
RADIUS = 1.5                                     # arcsec
CANDIDATES = {"xp": ("vizier:J/MNRAS/524/1855/table1", "vizier:J/MNRAS/524/1855/catalog", "vizier:J/MNRAS/524/1855"),
              "catwise": ("vizier:II/365/catwise",)}


def giants():
    """Study 41's giants: (source_id, ra, dec) as an astropy table for XMatch."""
    from astropy.table import Table
    with np.load(SAMPLE, allow_pickle=False) as z:
        return Table({"source_id": z["source_id"], "ra": z["ra"], "dec": z["dec"]})


def check() -> dict:
    """Which candidate tables XMatch serves."""
    from astroquery.xmatch import XMatch
    found = {k: [t for t in v if XMatch.is_table_available(t)] for k, v in CANDIDATES.items()}
    for k, v in found.items():
        print(f"{k}: {v or 'none of ' + str(CANDIDATES[k])}")
    return found


def fetch(name: str, table: str | None = None):
    """One XMatch call (module docstring) into data/thermometer_inputs/<name>.npz; ``table``: the VizieR table (default:
    the first candidate XMatch serves)."""
    import astropy.units as u
    from astroquery.xmatch import XMatch
    if table is None:
        tables = [t for t in CANDIDATES[name] if XMatch.is_table_available(t)]
        if not tables:
            raise RuntimeError(f"none of {CANDIDATES[name]} is served: run --check, then pass the table")
        table = tables[0]
    result = XMatch.query(cat1=giants(), cat2=table, max_distance=RADIUS * u.arcsec, colRA1="ra", colDec1="dec")
    OUT.mkdir(parents=True, exist_ok=True)
    cols = {}
    for c in result.colnames:
        v = np.asarray(result[c].filled(np.nan) if hasattr(result[c], "filled") and result[c].dtype.kind == "f"
                       else result[c])
        cols[c.replace("/", "_")] = v.astype(str) if v.dtype.kind in "OU" else v
    np.savez(OUT / f"{name}.npz", table=np.array(table), **cols)
    print(f"{name}: {len(result)} matches of {len(giants())} giants from {table} -> {OUT / (name + '.npz')}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--check" in args:
        check()
    for name in ("xp", "catwise"):
        if f"--{name}" in args:
            i = args.index(f"--{name}")
            fetch(name, args[i + 1] if i + 1 < len(args) and not args[i + 1].startswith("--") else None)
    if not args:
        print(__doc__)
