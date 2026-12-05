"""
Study 127: is the per-star fit calibrated? The grid's ν_max on DR4 for giants whose ν_max Kepler or TESS measured
(Alexandre, 2026-12-04: "cross match our sample with Yu's catalog, and the other one, and run our fits to see if our
pipeline is at least calibrated"; PLAN's Science goal, "Anchors").

**The catalogues** (``CATALOGUES``): Yu et al. 2018 (Kepler, 16 094 giants, ν_max 4–273 µHz) and Yu et al. 2020
(Kepler's luminous giants, ν_max down to ~0.1 µHz), already on disk from study 41 (``data/dr3_rehearsal/``), and Hon et
al. 2021 (TESS, ~158 000 giants from the quick-look pipeline's full-frame images), fetched here. Yu 2018 carries the
KIC positions; Yu 2020 only KIC numbers, and Hon 2021 TIC numbers (positions if VizieR gives them): the missing
positions come from the TIC at MAST, which carries each star's KIC number (``--fetch``).

**The match**: each catalogue star to DR4's pre-cut list (``PRECUT``: 2.78 × 10⁶ stars, the stars whose epochs were
cleaned) by position, the nearest within ``RADIUS``,

    θ = angle between the catalogue's J2000 position and DR4's,   θ < RADIUS = 2″

(a giant's proper motion moves it well under 0.2″ between 2000 and DR4's epoch). Where the TIC gives a Gaia DR2
source_id, it is checked against the pre-cut star's DR3 id. Stars in DR4's held-out sky (``held_out_sky.held_out_by_sky``,
"test": the lune and the bulge wedge) are never chosen (runbook D2: not measured or fitted before the unveil).

**The choice** (``choose``): the matched stars with catalogue ν_max in ``BINS`` [µHz], up to ``PER_BIN`` from Kepler
(Yu 2020 first where both give one) and up to ``PER_BIN`` from TESS per bin, drawn at random (``SEED``): at most 300
stars, the grid pilot's size. The bins stop at 20 µHz: above it Gaia's 46 µHz spin alias makes another test, and the
interim prior ``t1-dr4`` reaches ν_c = 2.5 d⁻¹ (29 µHz).

**The run** (``kepler-tess-calibration-v1``), the grid pilot's per-star fit unchanged (study 83's ``GRID_PILOT_STAGE``:
``star-stage --method grid``, prior ``t1-dr4``, 8 LSP bands, 30 min a star, the fixed blend prior) on the chosen
stars' light curves from the network pilot's clean files (the widened common windows dropped), with the giants'
instrument (``INSTRUMENT``, study 124: each star's jitter max(j₀ e^η, j_g(G, BP−RP))). Beyond BP−RP 2.5 the red
giants' white noise is 1.5–9 times the bright run's jitter, and the grid pilot's ν_max excess follows colour; most
Kepler and TESS giants are red, so on the old file the run would measure that missing noise, not the calibration.
The floor is v1's, fitted without the held-out sky (Alexandre, 2026-12-04: the held-out stars are kept even from the
noise model; v0's included the lune and the bulge wedge). Submit it once ``dr4-instrument-giants-v1`` has finished.
``kepler-tess-calibration-v0`` failed at its pilot (submitted on a commit without ``--source-ids``) and ran nothing.

   pilot   pilot-select   the named stars only (``--source-ids``), every one kept that passes T1's G range, 30 G
                          rows and the excess scale's cut; 1 genx task, 1 CPU, 16 GB, 3 h (it reads every clean file)
   stars   star-stage     ``ceil(n / 4)`` A100 tasks of 4 stars, 1 GPU, 1 CPU, 64 GB, 3 h (stops at 165 min)
   merge   star-merge     1 genx task, 16 GB, 30 min: stars.h5

**The comparison** (``compare``): each star's ν_max quantiles from its cells (``star_stage.summaries``; a star stopped by
its budget stores none in its row), in µHz, against each catalogue's ν_max ± σ,

    δ = log₁₀(ν̂_50 / ν_cat),      covered ⇔ |δ| ≤ √(h² + (σ_cat / (ν_cat ln 10))²),   h = ½ log₁₀(ν̂_84 / ν̂_16),

per bin and catalogue: the median δ (the bias), 1.4826 MAD δ (the scatter) and the covered share (68 % if calibrated).
ν̂ is the template's ν_c read as ν_max (T1.6L: the population layer calibrates the two; this measures that offset).

Symbols
-------
==============  ==========  ===============================================================
symbol          code        meaning
==============  ==========  ===============================================================
θ               ``sep``     a match's angular distance [arcsec]
ν_cat, σ_cat    ``numax``   a catalogue's ν_max and its error [µHz]
ν̂_16, 50, 84    ``q``       the grid's ν_max quantiles [µHz]
δ               ``delta``   log₁₀ of ours over the catalogue's
h               ``half``    half our 68 % interval in log₁₀
==============  ==========  ===============================================================

Usage:

    python studies/127_kepler_tess_calibration.py --fetch    # Alexandre (network): Hon 2021 (VizieR), the TIC rows of
                                                             # Yu 2020's KICs and of Hon's stars below 25 µHz (MAST)
    python studies/127_kepler_tess_calibration.py --match    # the match and the choice -> data/kepler_tess/stars.npz
    gaia-seismo-jobs plan studies/127_kepler_tess_calibration.py --machine rusty   # on the laptop: the ids are local
    gaia-seismo-jobs submit kepler-tess-calibration-v1 --context --resources
    python studies/127_kepler_tess_calibration.py --read     # after fetching merge/: the comparison, figure kc01

Only KIC and TIC numbers go to MAST; nothing about our stars. Writes ``data/kepler_tess/`` (never committed) and ~100 MB
on ceph (the pilot's light curves, ~2 MB; the stage's shards; stars.h5, ~100 MB as the grid pilot's).

Reference: the model and the code (notes/model), Chapter B2, "What Kepler and TESS delivered"; PLAN, "Science goal"
(Anchors); design/dr4_runbook.md, D2d (the grid pilot this reuses).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_support as support  # noqa: E402

_spec = importlib.util.spec_from_file_location("campaign", Path(__file__).resolve().parent / "83_dr4_campaign.py")
campaign = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(campaign)

NAME = "kepler-tess-calibration-v1"
INSTRUMENT = "dr4-instrument-giants-v1/instrument/instrument.npz"   # study 124's floor without the held-out sky
OUT = support.DATA / "kepler_tess"
PRECUT = support.DATA / "runs" / "dr4-mirror-slim-v0" / "slim" / "precut.npz"
REHEARSAL = support.DATA / "dr3_rehearsal"
CATALOGUES = {"yu18": REHEARSAL / "kepler_yu18.npz",              # study 41's fetch: J/ApJS/236/42/giants
              "yu20": REHEARSAL / "kepler_yu20.npz",              # J/MNRAS/493/1388/table1 (no positions)
              "hon21": OUT / "hon21.npz"}                         # fetched here
HON = "J/ApJ/919/131"                  # Hon et al. 2021, ApJ 919, 131 (VizieR); the table holding TIC and ν_max is taken
VIZIER_SERVER = "vizier.cfa.harvard.edu"   # as study 41 (the CDS endpoint answered 404 on 2026-11-20)
TIC_CHUNK = 500                        # ids per MAST query
HON_TIC_MAX = 25.0                     # Hon's stars whose TIC rows are fetched: ν_max below this [µHz]
RADIUS = 2.0                           # the match radius [arcsec]
BINS = ((0.1, 1.0), (1.0, 3.0), (3.0, 5.0), (5.0, 10.0), (10.0, 20.0))    # catalogue ν_max [µHz]
PER_BIN = 30                           # stars per bin from Kepler, and again from TESS
SEED = 127
STARS_PER_TASK = 4                     # the grid pilot's: 30 min a star, 165 min a task
FAMILY = {"yu20": "kepler", "yu18": "kepler", "hon21": "tess"}


# --- fetch (network; Alexandre) -------------------------------------------------------------------------------------

def _plain(table) -> dict:
    """An astropy table as plain arrays (masked values as NaN or "")."""
    out = {}
    for name in table.colnames:
        col = table[name]
        if col.dtype.kind in "iuf":
            out[name] = np.ma.filled(np.ma.asarray(col, float), np.nan)
        else:
            out[name] = np.array([str(x) for x in np.ma.filled(np.ma.asarray(col).astype(str), "")])
    return out


def _tic_rows(column: str, values) -> dict:
    """The TIC rows whose ``column`` (``KIC`` or ``ID``) is one of ``values``, ``TIC_CHUNK`` at a time; ID, KIC, GAIA
    (DR2 source_id), ra, dec (J2000), Tmag. A chunk that fails raises."""
    from astroquery.mast import Catalogs
    values = [int(v) for v in np.unique(np.asarray(values, np.int64))]
    keep = ("ID", "KIC", "GAIA", "ra", "dec", "Tmag")
    parts = []
    for k in range(0, len(values), TIC_CHUNK):
        t = Catalogs.query_criteria(catalog="Tic", **{column: values[k:k + TIC_CHUNK]})
        part = {}
        for c in keep:
            col = np.ma.asarray(t[c])
            part[c] = (np.ma.filled(col.astype(float), np.nan) if c in ("ra", "dec", "Tmag")      # ids as text:
                       else np.array([str(_int(x)) for x in np.ma.filled(col.astype(str), "")]))  # never floats
        parts.append(part)
        print(f"TIC by {column}: {min(k + TIC_CHUNK, len(values))} of {len(values)}", flush=True)
    return {c: np.concatenate([p[c] for p in parts]) for c in keep}


def _column(d: dict, *names) -> np.ndarray | None:
    """The first of ``names`` among ``d``'s columns (case-insensitive), or None."""
    low = {k.lower(): k for k in d}
    for n in names:
        if n.lower() in low:
            return d[low[n.lower()]]
    return None


def fetch() -> None:
    """Hon 2021 from VizieR (every column, the table with TIC and ν_max), then the TIC rows of Yu 2020's KICs and of
    Hon's stars below ``HON_TIC_MAX`` (their positions and DR2 ids). Files already there are kept."""
    OUT.mkdir(parents=True, exist_ok=True)
    if not CATALOGUES["hon21"].exists():
        from astroquery.vizier import Vizier
        tables = Vizier(row_limit=-1, vizier_server=VIZIER_SERVER, columns=["**"], timeout=600).get_catalogs(HON)
        best = max((t for t in tables if {"tic", "numax"} <= {c.lower() for c in t.colnames}), key=len)
        np.savez(CATALOGUES["hon21"], **_plain(best))
        print(f"Hon 2021: {len(best)} rows, columns {best.colnames}", flush=True)
    if not (OUT / "yu20_tic.npz").exists():
        with np.load(CATALOGUES["yu20"]) as z:
            np.savez(OUT / "yu20_tic.npz", **_tic_rows("KIC", z["KIC"]))
    if not (OUT / "hon21_tic.npz").exists():
        with np.load(CATALOGUES["hon21"]) as z:
            h = {k: z[k] for k in z.files}
        nu = np.asarray(_column(h, "numax"), float)
        np.savez(OUT / "hon21_tic.npz", **_tic_rows("ID", np.array([_int(x) for x in _column(h, "TIC", "TICID", "TIC_ID")], np.int64)[nu < HON_TIC_MAX]))


# --- match and choose -----------------------------------------------------------------------------------------------

def _xyz(ra, dec) -> np.ndarray:
    r, d = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    return np.c_[np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)]


def nearest(ra, dec, ra0, dec0) -> tuple[np.ndarray, np.ndarray]:
    """For each (ra, dec), the index of the nearest (ra0, dec0) and its distance [arcsec]; NaN positions get −1."""
    from scipy.spatial import cKDTree
    ok = np.isfinite(ra) & np.isfinite(dec)
    j, sep = np.full(np.size(ra), -1), np.full(np.size(ra), np.inf)
    if ok.any():
        d, i = cKDTree(_xyz(ra0, dec0)).query(_xyz(np.asarray(ra)[ok], np.asarray(dec)[ok]))
        j[ok], sep[ok] = i, np.degrees(2 * np.arcsin(np.clip(d / 2, 0, 1))) * 3600
    return j, sep


def catalogue_rows() -> dict:
    """Every catalogue star with a position: catalogue, KIC, TIC, DR2 id (TIC's, 0 if none), ra, dec, ν_max ± σ,
    Δν ± σ [µHz]."""
    rows = []
    with np.load(CATALOGUES["yu18"]) as z:
        n = z["KIC"].size
        rows.append({"catalogue": np.full(n, "yu18"), "kic": z["KIC"].astype(np.int64), "tic": np.zeros(n, np.int64),
                     "dr2": np.zeros(n, np.int64), "ra": z["_RA"], "dec": z["_DE"], "numax": z["numax"],
                     "e_numax": z["e_numax"], "dnu": z["Delnu"], "e_dnu": z["e_Delnu"]})
        pos18 = dict(zip(z["KIC"].astype(np.int64).tolist(), zip(z["_RA"], z["_DE"], strict=True), strict=True))
    with np.load(CATALOGUES["yu20"]) as z:
        kic = z["KIC"].astype(np.int64)
        tic = _tic_by(OUT / "yu20_tic.npz", "KIC", kic)
        ra, dec = tic["ra"], tic["dec"]
        for i, k in enumerate(kic):                   # Yu 2018's KIC position where the TIC has none
            if not np.isfinite(ra[i]) and int(k) in pos18:
                ra[i], dec[i] = pos18[int(k)]
        rows.append({"catalogue": np.full(kic.size, "yu20"), "kic": kic, "tic": tic["ID"], "dr2": tic["GAIA"],
                     "ra": ra, "dec": dec, "numax": z["numax"], "e_numax": z["e_numax"], "dnu": z["Dnu"],
                     "e_dnu": z["e_Dnu"]})
    if CATALOGUES["hon21"].exists():
        with np.load(CATALOGUES["hon21"]) as z:
            h = {k: z[k] for k in z.files}
        ticn = np.array([_int(x) for x in _column(h, "TIC", "TICID", "TIC_ID")], np.int64)
        n = ticn.size
        tic = _tic_by(OUT / "hon21_tic.npz", "ID", ticn)
        ra = _column(h, "RAJ2000", "_RA", "RA_ICRS", "RAdeg")
        dec = _column(h, "DEJ2000", "_DE", "DE_ICRS", "DEdeg")
        ra = np.where(np.isfinite(tic["ra"]), tic["ra"], np.asarray(ra, float) if ra is not None else np.nan)
        dec = np.where(np.isfinite(tic["dec"]), tic["dec"], np.asarray(dec, float) if dec is not None else np.nan)
        nan = np.full(n, np.nan)
        dnu, e_dnu = _column(h, "Dnu", "Delnu"), _column(h, "e_Dnu", "e_Delnu")
        rows.append({"catalogue": np.full(n, "hon21"), "kic": np.zeros(n, np.int64), "tic": ticn, "dr2": tic["GAIA"],
                     "ra": ra, "dec": dec, "numax": np.asarray(_column(h, "numax"), float),
                     "e_numax": np.asarray(_column(h, "e_numax"), float),
                     "dnu": np.asarray(dnu, float) if dnu is not None else nan,
                     "e_dnu": np.asarray(e_dnu, float) if e_dnu is not None else nan})
    out = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    for k in ("ra", "dec", "numax", "e_numax", "dnu", "e_dnu"):
        out[k] = np.asarray(out[k], float)
    return out


def _tic_by(path: Path, column: str, values) -> dict:
    """The TIC rows (``_tic_rows``' file) for ``values`` of ``column``, in their order; missing: NaN, 0 (no file: all
    missing). Where a value has several rows, the brightest."""
    values = np.asarray(values, np.int64)
    out = {"ID": np.zeros(values.size, np.int64), "GAIA": np.zeros(values.size, np.int64),
           "ra": np.full(values.size, np.nan), "dec": np.full(values.size, np.nan)}
    if not path.exists():
        return out
    with np.load(path, allow_pickle=False) as z:
        t = {k: z[k] for k in z.files}
    key = np.array([_int(x) for x in t[column]], np.int64)
    order = np.argsort(np.asarray(t["Tmag"], float))[::-1]       # brightest last: it wins in the dict
    at = {int(key[i]): i for i in order}
    for n, v in enumerate(values):
        i = at.get(int(v))
        if i is not None:
            out["ID"][n], out["GAIA"][n] = _int(t["ID"][i]), _int(t["GAIA"][i])
            out["ra"][n], out["dec"][n] = float(t["ra"][i]), float(t["dec"][i])
    return out


def _int(x) -> int:
    """A catalogue's id as an integer (0 if empty or masked); never through float, which loses digits past 2⁵³ (a
    trailing ".0" from a numeric column is dropped first)."""
    s = str(x).strip()
    s = s[:-2] if s.endswith(".0") else s
    return int(s) if s.lstrip("-").isdigit() else 0


def match(rows: dict, precut: dict, radius: float = RADIUS) -> dict:
    """Each catalogue row's DR4 star (module docstring): ``source_id`` (0 if none within ``radius``), ``sep``, G, the
    G observations, whether the TIC's DR2 id agrees with the star's DR3 id (−1 where there is no DR2 id), and
    ``held_out`` (DR4's held-out sky)."""
    from gaia_asteroseismology.validation.held_out_sky import held_out_by_sky
    j, sep = nearest(rows["ra"], rows["dec"], precut["ra"], precut["dec"])
    hit = (j >= 0) & (sep < radius)
    sid = np.where(hit, precut["source_id"][np.maximum(j, 0)], 0).astype(np.int64)
    dr3 = np.where(hit, precut["dr3_source_id"][np.maximum(j, 0)], 0).astype(np.int64)
    agree = np.where(rows["dr2"] > 0, (rows["dr2"] == dr3).astype(int), -1)
    held = np.zeros(sid.size, bool)
    held[hit] = held_out_by_sky(sid[hit], "test")
    return {**rows, "source_id": sid, "sep": sep, "G": np.where(hit, precut["phot_g_mean_mag"][np.maximum(j, 0)], np.nan),
            "n_obs": np.where(hit, precut["phot_g_n_obs"][np.maximum(j, 0)], 0), "dr2_agrees": agree, "held_out": held}


def bin_of(numax) -> np.ndarray:
    """Each ν_max's bin in ``BINS`` (−1 outside)."""
    nu = np.asarray(numax, float)
    out = np.full(nu.size, -1)
    for b, (lo, hi) in enumerate(BINS):
        out[(nu >= lo) & (nu < hi)] = b
    return out


def choose(m: dict, per_bin: int = PER_BIN, seed: int = SEED) -> np.ndarray:
    """The run's DR4 source_ids (module docstring): per bin, up to ``per_bin`` Kepler stars (Yu 2020's bin where both
    catalogues give one) and up to ``per_bin`` TESS stars not already chosen; matched, outside the held-out sky."""
    rng = np.random.default_rng(seed)
    ok = (m["source_id"] > 0) & ~m["held_out"] & np.isfinite(m["numax"])
    fam = np.array([FAMILY[c] for c in m["catalogue"]])
    b = bin_of(m["numax"])
    chosen: list[int] = []
    for family, order in (("kepler", ("yu20", "yu18")), ("tess", ("hon21",))):
        seen: dict[int, int] = {}                  # a star's bin from its first catalogue in ``order``
        for cat in order:
            for i in np.flatnonzero(ok & (m["catalogue"] == cat) & (fam == family)):
                seen.setdefault(int(m["source_id"][i]), int(b[i]))
        for k in range(len(BINS)):
            pool = sorted(s for s, kb in seen.items() if kb == k and s not in chosen)
            take = rng.choice(len(pool), min(per_bin, len(pool)), replace=False) if pool else []
            chosen += [pool[t] for t in sorted(take)]
    return np.array(sorted(chosen), np.int64)


def match_and_choose() -> dict:
    with np.load(PRECUT) as z:
        precut = {k: z[k] for k in ("source_id", "ra", "dec", "dr3_source_id", "phot_g_mean_mag", "phot_g_n_obs")}
    m = match(catalogue_rows(), precut)
    ids = choose(m)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "stars.npz", **m, chosen=np.isin(m["source_id"], ids))
    np.save(OUT / "chosen.npy", ids)
    summary = {"chosen": int(ids.size), "radius_arcsec": RADIUS}
    for cat in CATALOGUES:
        c = m["catalogue"] == cat
        hit = c & (m["source_id"] > 0)
        summary[cat] = {"rows": int(c.sum()), "with_position": int((c & np.isfinite(m["ra"])).sum()),
                        "matched": int(hit.sum()), "held_out": int((hit & m["held_out"]).sum()),
                        "dr2_agrees": int((hit & (m["dr2_agrees"] == 1)).sum()),
                        "dr2_differs": int((hit & (m["dr2_agrees"] == 0)).sum()),
                        "matched_per_bin": np.bincount(bin_of(m["numax"][hit])[bin_of(m["numax"][hit]) >= 0],
                                                       minlength=len(BINS)).tolist(),
                        "chosen_per_bin": np.bincount(
                            bin_of(m["numax"][hit & np.isin(m["source_id"], ids)])[
                                bin_of(m["numax"][hit & np.isin(m["source_id"], ids)]) >= 0],
                            minlength=len(BINS)).tolist()}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return summary


# --- the run --------------------------------------------------------------------------------------------------------

def chosen_ids() -> np.ndarray:
    path = OUT / "chosen.npy"
    if not path.exists():
        raise FileNotFoundError(f"{path}: run --match first (after --fetch)")
    return np.load(path)


def run(local: bool = False, ids=None):
    """The calibration run (module docstring): the named stars' light curves, the grid on each, the merge."""
    from gaia_asteroseismology.tasks import Run, Stage
    ids = chosen_ids() if ids is None else np.asarray(ids, np.int64)
    res = (lambda name: {}) if local else (lambda name: campaign.RES[name])
    n = 1 if local else math.ceil(ids.size / STARS_PER_TASK)
    k = campaign.batch_counts()
    pilot = {"clean": f"{campaign.NPE_PILOT}/clean-list", "batches": k["list"], "instrument": INSTRUMENT,
             "epoch_strata": campaign.PILOT_EPOCH_STRATA, "hold_out_sky": "test",
             "source_ids": ",".join(str(int(x)) for x in ids)}
    stage = {**campaign.GRID_PILOT_STAGE, "lightcurves": f"{NAME}/pilot/pilot.h5", "instrument": INSTRUMENT}
    return Run(NAME, (
        Stage("pilot", "pilot-select", pilot, resources=res("pilot-v1")),
        Stage("stars", "star-stage", stage, count=n, resources=res("grid-pilot"), depends_on=("pilot",)),
        Stage("merge", "star-merge", {"from_stage": "stars", "from_count": n}, resources=res("merge"),
              depends_on=("stars",)),
    ), description="Study 127: the grid on giants with Kepler's or TESS's ν_max (Yu 2018, 2020; Hon 2021)")


# --- the comparison -------------------------------------------------------------------------------------------------

def ours(path=support.DATA / "runs" / NAME / "merge" / "stars.h5") -> dict:
    """Per star of the run: source_id, status, ν_max's 16th, 50th, 84th percentiles [µHz] from its cells."""
    from gaia_asteroseismology.conventions import per_day_to_microhertz
    from gaia_asteroseismology.star_inference import star_stage as ss
    stage = ss.read(path)
    st = stage["stars"]
    q = np.full((len(st["source_id"]), 3), np.nan)
    for i in range(q.shape[0]):
        if int(st["cells_count"][i]) > 0:
            s = ss.summaries(ss.star_cells(stage, i))
            q[i] = [s["numax_16"], s["numax_50"], s["numax_84"]]
    return {"source_id": np.asarray(st["source_id"], np.int64),
            "status": np.array([x.decode() if isinstance(x, bytes) else str(x) for x in st["status"]]),
            "q": per_day_to_microhertz(10 ** q)}


def compare(o: dict, m: dict) -> dict:
    """Each star once per catalogue family (Kepler: Yu 2020's row where both Yu catalogues give one; TESS: Hon's): δ, h
    and covered (module docstring); then per bin and family the count, median δ, robust scatter and covered share."""
    at = {int(s): i for i, s in enumerate(o["source_id"])}
    rank = {"yu20": 0, "yu18": 1, "hon21": 2}                  # within a family, a star's first catalogue only
    order = sorted(range(len(m["source_id"])), key=lambda i: rank[str(m["catalogue"][i])])
    rows, seen = [], set()
    for i in order:
        s, key = int(m["source_id"][i]), (int(m["source_id"][i]), FAMILY[str(m["catalogue"][i])])
        if s in at and np.isfinite(m["numax"][i]) and key not in seen:
            seen.add(key)
            rows.append((i, at[s]))
    ci, oi = (np.array(x, int) for x in zip(*rows, strict=True)) if rows else (np.zeros(0, int), np.zeros(0, int))
    q = o["q"][oi]
    nu, e = m["numax"][ci], m["e_numax"][ci]
    delta = np.log10(q[:, 1] / nu)
    half = 0.5 * np.log10(q[:, 2] / q[:, 0])
    width = np.sqrt(half**2 + np.nan_to_num(e / (nu * np.log(10))) ** 2)
    covered = np.abs(delta) <= width
    fam = np.array([FAMILY[c] for c in m["catalogue"][ci]])
    b = bin_of(nu)
    table = {}
    for family in ("kepler", "tess"):
        for k, (lo, hi) in enumerate(BINS):
            s = (fam == family) & (b == k) & np.isfinite(delta)
            d = delta[s]
            table[f"{family}_{lo:g}_{hi:g}"] = {
                "n": int(s.sum()), "bias": float(np.median(d)) if d.size else np.nan,
                "scatter": float(1.4826 * np.median(np.abs(d - np.median(d)))) if d.size else np.nan,
                "covered": float(np.mean(covered[s])) if d.size else np.nan}
    return {"catalogue": m["catalogue"][ci], "source_id": m["source_id"][ci], "numax": nu, "e_numax": e, "q": q,
            "delta": delta, "half": half, "covered": covered, "family": fam, "status": o["status"][oi],
            "table": table}


def figure(c: dict) -> None:
    """kc01: our ν_max against the catalogues' (left) and δ against the catalogues' ν_max (right), Kepler and TESS."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    with ps.style():
        fig, ax = plt.subplots(1, 2, figsize=(ps.WIDTH, 0.45 * ps.WIDTH))
        for family, colour, label in (("kepler", ps.COLOURS[0], "Kepler"), ("tess", ps.COLOURS[1], "TESS")):
            s = (c["family"] == family) & np.isfinite(c["delta"])
            if not s.any():
                continue
            q = c["q"][s]
            ax[0].errorbar(c["numax"][s], q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt="o", ms=4,
                           color=colour, alpha=0.7, lw=1, label=label)
            ax[1].plot(c["numax"][s], c["delta"][s], "o", ms=4, color=colour, alpha=0.7)
        lim = (BINS[0][0], BINS[-1][1])
        ax[0].plot(lim, lim, "k--", lw=1.5)
        ax[0].set(xscale="log", yscale="log", xlim=lim, xlabel=r"Catalogue $\nu_{\max}$ ($\mu$Hz)",
                  ylabel=r"Our $\nu_{\max}$ ($\mu$Hz)")
        ax[0].legend()
        ax[1].axhline(0, color="k", ls="--", lw=1.5)
        ax[1].set(xscale="log", xlim=lim, xlabel=r"Catalogue $\nu_{\max}$ ($\mu$Hz)", ylabel="log ours / catalogue")
        fig.tight_layout()
        ps.save(fig, "kc01_kepler_tess.pdf")


def read() -> dict:
    with np.load(OUT / "stars.npz", allow_pickle=False) as z:
        m = {k: z[k] for k in z.files}
    c = compare(ours(), m)
    counts = {s: int((c["status"] == s).sum()) for s in np.unique(c["status"])}
    print(json.dumps({"pairs": int(c["delta"].size), "status": counts, "table": c["table"]}, indent=1))
    figure(c)
    return c


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--fetch", action="store_true", help="Hon 2021 and the TIC rows (network)")
    p.add_argument("--match", action="store_true", help="the match and the choice")
    p.add_argument("--read", action="store_true", help="the comparison, after the run's merge is fetched")
    a = p.parse_args()
    if a.fetch:
        fetch()
    if a.match:
        match_and_choose()
    if a.read:
        read()
    if not (a.fetch or a.match or a.read):
        p.print_help()


if __name__ == "__main__":
    main()


def book_figure(write: bool = True) -> dict:
    """kc02 for the DR4 book: our ν_max against the catalogue's, one panel per experiment (Kepler: Yu 2018/2020; TESS:
    Hon 2021), each star's median with its 68 % interval and each ν_max bin's median; numbers ``kcb`` (per bin and
    family: the stars, the median log₁₀ ours/catalogue and the share covered). 2026-12-05 (Alexandre: "prediction vs true
    for both experiments")."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    with np.load(OUT / "stars.npz", allow_pickle=False) as z:
        m = {k: z[k] for k in z.files}
    c = compare(ours(), m)
    nums, lim = {}, (0.1, 30.0)
    with ps.style():
        fig, axs = plt.subplots(1, 2, figsize=(ps.WIDTH, 0.52 * ps.WIDTH), sharey=True)
        for ax, (family, colour, title) in zip(axs, (("kepler", ps.COLOURS[0], "Kepler"),
                                                     ("tess", ps.COLOURS[1], "TESS")), strict=True):
            s = (c["family"] == family) & np.isfinite(c["delta"])
            q = c["q"][s]
            ax.errorbar(c["numax"][s], q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt="o", ms=3,
                        color=colour, alpha=0.45, lw=0.8)
            xs, ys = [], []
            for k, (lo, hi) in enumerate(BINS):
                b = s & (c["numax"] >= lo) & (c["numax"] < hi)
                tag = f"{'Kep' if family == 'kepler' else 'Tess'}{'ABCDE'[k]}"
                if b.sum():
                    xs.append(np.median(c["numax"][b]))
                    ys.append(np.median(c["q"][b, 1]))
                    nums.update({f"kcb{tag}N": str(int(b.sum())), f"kcb{tag}Bias": f"{np.median(c['delta'][b]):+.2f}",
                                 f"kcb{tag}Cov": f"{100 * np.mean(c['covered'][b]):.0f}"})
                else:
                    nums.update({f"kcb{tag}N": "0", f"kcb{tag}Bias": "--", f"kcb{tag}Cov": "--"})
            ax.plot(xs, ys, "s", ms=9, color="k", label="median per bin")
            ax.plot(lim, lim, "k--", lw=1.5, label="equal")
            ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, title=title,
                   xlabel=r"Catalogue $\nu_{\max}$ [$\mu$Hz]")
        axs[0].set_ylabel(r"Our $\nu_{\max}$ [$\mu$Hz]")
        axs[0].legend(frameon=False, loc="upper left")
        fig.tight_layout()
        ps.save(fig, "kc02_predicted_vs_true.pdf", write)
    nums["kcbStars"] = str(int(np.isfinite(c["delta"]).sum()))
    nums["kcbTime"] = str(int(np.sum(c["status"] == "time")))
    print(nums)
    if write:
        support.replace_numbers("kcb", nums)
    return nums
