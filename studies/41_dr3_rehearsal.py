"""
Study 41: what DR3 must give before the archive closes (2026-11-25 12:00 CET, until DR4 on 2026-12-02): a real sample
for the DR4 reader and a dress rehearsal (T1.9), the domain's purity on real variability (T1.6 (a)), and the Kepler
field's giants for the anchors (T1.8a).

**The giant sample**, selected as DR4's will be, so that the rehearsal and the purity are those of T1: DR3 sources
with epoch photometry (``has_epoch_photometry``: in DR3 only the ~11.7 M variable candidates; in DR4 every source),
8 ≤ G ≤ 13, BP − RP > 1, a parallax measured to better than 20 % (ϖ/σ_ϖ > 5) and luminous, M_G = G + 5 log₁₀(ϖ/mas)
− 10 < 1 (study 38's cut, no extinction: generous on purpose; T1's own cuts, log L ≥ 2.5 and T_eff ≤ 5200 K, are
applied after, from the stored quantities). No RUWE cut: large-amplitude variables often have a high RUWE and the
purity must see them; RUWE is stored. Per star: astrometry, the mean photometry, the radial velocity, GSP-Phot's
T_eff, log g, [M/H] and extinction, FLAME's L, radius and mass, GSP-Spec's [M/H], [α/Fe], log g, T_eff and flags, the
variability classifier's best class and score, and the long-period-variable table's frequency, amplitude, mean
spectral feature (``median_delta_wl_rp``) and carbon flag. If more than ``SAMPLE_MAX`` stars pass, a random subset of
that size by ``random_index`` (uniform over the sky's rows).

**Their epoch photometry**, by DataLink in ``DATAMODEL_GAIA`` (DPAC's model, the one DR4 keeps), 50 sources a call
(the archive's anonymous limit), 1000 a file (``PER_FILE``), flattened to one row per transit (DR4's layout; every column kept
under its archive name: times, fluxes and errors per band, ``transit_id``, the 25 photometry flags and the 3
variability rejections). ~20 transits a star in DR3 (34 months), ~3 kB a star compressed.

**The Kepler field**, every DR3 giant within ``KEPLER_RADIUS`` of the field's centre (RA, Dec) = (290.67°, 44.50°):
G ≤ 15, BP − RP > 0.9, ϖ/σ_ϖ > 5, M_G < 3.5 (down the red-giant branch: Kepler's giants with ν_max up to ~250 µHz,
whose overlap with the luminous ones measures the catalogues' offset), with the sample's columns. Cross-matched later,
on the laptop, by position against the Kepler giant catalogues (VizieR, which stays open).

**The Kepler catalogues' stars**, for the anchors (T1.8a): Yu et al. 2018 (16 094 giants, ν_max 4–273 µHz) and
Yu et al. 2020 (the luminous giants, the low ν_max that matters most) from VizieR, and Gaia DR3 for each of their
stars by position (within 1.5″; every neighbour kept), with no cuts at all: the field query above keeps ϖ/σ_ϖ > 5,
which would drop the most distant, most luminous Kepler giants. The catalogues' ν_max and Δν are the anchors'
measurements (no light curve refitted, A31); Gaia gives each star's L, T_eff and [M/H].

Usage (run by Alexandre: network, the archive anonymously; each step resumes where it stopped):

    python studies/41_dr3_rehearsal.py --login ...   # first, to use a Gaia account (prompts in the terminal)
    python studies/41_dr3_rehearsal.py --count       # the sample's size (one query), and the Kepler field's
    python studies/41_dr3_rehearsal.py --check       # five rows of each query: the joins' columns exist
    python studies/41_dr3_rehearsal.py --sample      # the sample, in slices  -> data/dr3_rehearsal/sample.npz
    python studies/41_dr3_rehearsal.py --epochs      # its epoch photometry   -> data/dr3_rehearsal/epochs/
    python studies/41_dr3_rehearsal.py --kepler      # the Kepler field       -> data/dr3_rehearsal/kepler.npz
    python studies/41_dr3_rehearsal.py --numbers     # what was fetched, and the reader's checks -> numbers rh… (A33)
    python studies/41_dr3_rehearsal.py --kepler-match  # the Kepler giant catalogues (VizieR) and Gaia DR3 for each
                                                     #   of their stars, by position, no cuts -> kepler_match.npz

Nothing is committed from data/dr3_rehearsal/ (data). Numbers and figures come with the analyses that read it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import study_support as support  # noqa: E402

from gaia_asteroseismology.observations import gaia_archive as archive  # noqa: E402

OUT = support.ROOT / "data" / "dr3_rehearsal"
SAMPLE_MAX = 150_000                 # DR3 has 120 593 (2026-11-18): all of them
PER_FILE = 1000                      # sources a file of epochs (20 DataLink calls of 50)
KEPLER_CENTRE, KEPLER_RADIUS = (290.6667, 44.5), 9.0        # degrees; the field's corners reach ~8°

COLUMNS = """g.source_id, g.ra, g.dec, g.l, g.b, g.parallax, g.parallax_error, g.pmra, g.pmdec, g.ruwe,
       g.radial_velocity, g.phot_g_mean_mag, g.phot_bp_mean_mag, g.phot_rp_mean_mag, g.bp_rp, g.phot_g_n_obs,
       g.phot_variable_flag, g.has_epoch_photometry, g.random_index,
       ap.teff_gspphot, ap.logg_gspphot, ap.mh_gspphot, ap.ag_gspphot, ap.ebpminrp_gspphot,
       ap.lum_flame, ap.radius_flame, ap.mass_flame,
       ap.mh_gspspec, ap.alphafe_gspspec, ap.logg_gspspec, ap.teff_gspspec, ap.flags_gspspec,
       vc.best_class_name, vc.best_class_score,
       lpv.frequency AS lpv_frequency, lpv.amplitude AS lpv_amplitude, lpv.median_delta_wl_rp, lpv.is_cstar"""
JOINS = """FROM gaiadr3.gaia_source AS g
LEFT OUTER JOIN gaiadr3.astrophysical_parameters AS ap ON ap.source_id = g.source_id
LEFT OUTER JOIN gaiadr3.vari_classifier_result AS vc ON vc.source_id = g.source_id
LEFT OUTER JOIN gaiadr3.vari_long_period_variable AS lpv ON lpv.source_id = g.source_id"""
SAMPLE_CUTS = """g.has_epoch_photometry = 'True' AND g.phot_g_mean_mag BETWEEN 8 AND 13 AND g.bp_rp > 1.0
  AND g.parallax > 0 AND g.parallax_over_error > 5 AND g.parallax < POWER(10, (11 - g.phot_g_mean_mag) / 5)"""
KEPLER_CUTS = f"""1 = CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', {KEPLER_CENTRE[0]}, {KEPLER_CENTRE[1]},
  {KEPLER_RADIUS})) AND g.phot_g_mean_mag < 15 AND g.bp_rp > 0.9
  AND g.parallax > 0 AND g.parallax_over_error > 5 AND g.parallax < POWER(10, (13.5 - g.phot_g_mean_mag) / 5)"""
SLICE = "g.source_id >= {lo} AND g.source_id < {hi}"


def query(cuts: str, extra: str = "", top: int = 0) -> str:
    """The full query of a selection, sliceable (``archive.SlicedQuery``)."""
    head = f"SELECT TOP {top} " if top else "SELECT "
    where = f"WHERE {SLICE} AND {cuts}" + (f" AND {extra}" if extra else "")
    return f"{head}{COLUMNS}\n{JOINS}\n{where}"


def count(cuts: str) -> int:
    table = archive.fetch_table(f"SELECT COUNT(*) AS n FROM gaiadr3.gaia_source AS g WHERE {cuts}", 4)
    if table is None:
        raise RuntimeError("the count query keeps failing")
    return int(table["n"][0])


def subset(n: int) -> str:
    """The random subset's cut on random_index, if more than SAMPLE_MAX stars pass (module docstring)."""
    if n <= SAMPLE_MAX:
        return ""
    return f"g.random_index < {int(archive.DR3_RANDOM_INDEX_MAX * SAMPLE_MAX / n)}"


def sample_count() -> int:
    """The sample's size before any subset (one sky-wide count, cached)."""
    path = OUT / "count_sample.npz"
    if not path.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(path, n=count(SAMPLE_CUTS))
    return int(np.load(path)["n"])


def kepler_query() -> archive.SlicedQuery:
    """The Kepler field, sliced over the level-3 pixels its cone touches (no sky-wide scan)."""
    return archive.SlicedQuery(query(KEPLER_CUTS), OUT / "kepler_slices",
                               pixels=archive.cone_pixels(*KEPLER_CENTRE, KEPLER_RADIUS))


def fetch_sample() -> dict:
    n = sample_count()
    cut = subset(n)
    print(f"{n} stars pass; {'all' if not cut else f'a random {SAMPLE_MAX}'} fetched", flush=True)
    out = archive.SlicedQuery(query(SAMPLE_CUTS, cut), OUT / "sample_slices").fetch()
    np.savez(OUT / "sample.npz", **out)
    return out


def fetch_kepler() -> dict:
    out = kepler_query().fetch()
    np.savez(OUT / "kepler.npz", **out)
    return out


def fetch_epochs() -> list:
    with np.load(OUT / "sample.npz") as f:
        ids = f["source_id"]
    return archive.fetch_epochs(ids, OUT / "epochs", per_file=PER_FILE)


KEPLER_CATALOGUES = {"yu18": "J/ApJS/236/42/giants",          # Yu et al. 2018: 16 094 giants, ν_max 4–273 µHz
                     "yu20": "J/MNRAS/493/1388/table1"}       # Yu et al. 2020: the luminous giants, ν_max below ~4 µHz
VIZIER_SERVER = "vizier.cfa.harvard.edu"                      # the CDS server's astroquery endpoint answered 404 (2026-11-20)
MATCH_RADIUS = 1.5                                            # arcsec: KIC positions (J2000) against Gaia's (J2016)
QUERY_MATCH = """SELECT k.cat, k.kic, k.ra AS kic_ra, k.dec AS kic_dec,
       DISTANCE(POINT('ICRS', k.ra, k.dec), POINT('ICRS', g.ra, g.dec)) * 3600 AS sep_arcsec,
       {columns}
FROM tap_upload.kepler AS k
JOIN gaiadr3.gaia_source AS g ON 1 = CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', k.ra, k.dec, {radius}))
LEFT OUTER JOIN gaiadr3.astrophysical_parameters AS ap ON ap.source_id = g.source_id
LEFT OUTER JOIN gaiadr3.vari_classifier_result AS vc ON vc.source_id = g.source_id
LEFT OUTER JOIN gaiadr3.vari_long_period_variable AS lpv ON lpv.source_id = g.source_id"""


def fetch_kepler_catalogues() -> dict:
    """The Kepler giant catalogues (``KEPLER_CATALOGUES``), every column, from VizieR (it stays open): one file each."""
    from astroquery.vizier import Vizier
    out = {}
    for name, cat in KEPLER_CATALOGUES.items():
        path = OUT / f"kepler_{name}.npz"
        if not path.exists():
            table = Vizier(row_limit=-1, vizier_server=VIZIER_SERVER, columns=["**"]).get_catalogs(cat)[0]
            OUT.mkdir(parents=True, exist_ok=True)
            np.savez(path, **archive.as_arrays(table))
        out[name] = dict(np.load(path))
        print(f"{name}: {len(out[name]['KIC'])} stars, ν_max {np.nanmin(out[name]['numax']):.2f}–"
              f"{np.nanmax(out[name]['numax']):.1f} µHz")
    return out


def fetch_kepler_match() -> dict:
    """Gaia DR3 for every star of the catalogues: their positions uploaded, ``gaia_source`` within ``MATCH_RADIUS``,
    with the sample's columns; no cuts (the most luminous Kepler giants are distant: a parallax cut would drop the
    stars the anchor needs most), every neighbour kept (the right one chosen later by separation and magnitude)."""
    from astropy.table import Table
    path = OUT / "kepler_match.npz"
    if path.exists():
        return dict(np.load(path))
    cats = fetch_kepler_catalogues()
    upload = Table({"cat": np.concatenate([[n] * len(c["KIC"]) for n, c in cats.items()]),
                    "kic": np.concatenate([c["KIC"] for c in cats.values()]).astype(np.int64),
                    "ra": np.concatenate([c["_RA"] for c in cats.values()]),
                    "dec": np.concatenate([c["_DE"] for c in cats.values()])})
    upload = upload[np.isfinite(upload["ra"]) & np.isfinite(upload["dec"])]
    vot = OUT / "kepler_upload.xml"
    upload.write(vot, format="votable", overwrite=True)
    query = QUERY_MATCH.format(columns=COLUMNS, radius=MATCH_RADIUS / 3600)

    def run(q):
        from astroquery.gaia import Gaia
        Gaia.ROW_LIMIT = -1
        return Gaia.launch_job_async(q, upload_resource=str(vot), upload_table_name="kepler").get_results()

    table = archive.fetch_table(query, 4, run=run)
    if table is None:
        raise RuntimeError("the Kepler cross-match keeps failing")
    out = archive.as_arrays(table)
    np.savez(path, **out)
    n_kic = len(np.unique(out["kic"]))
    print(f"cross-match: {len(out['kic'])} Gaia neighbours for {n_kic} of {len(upload)} catalogue stars")
    return out


def reader_numbers() -> dict:
    """The DR4 reader on the real DR3 fixture, and a simulated round trip through a fake DR4 VOTable (lab notebook A33)."""
    import tempfile

    from astropy.table import Table

    from gaia_asteroseismology.amortized.stream import challenge_config, stream_rng
    from gaia_asteroseismology.observations import gaia_epochs as ge
    from gaia_asteroseismology.observations.file_schema import FLAG_UNUSABLE
    from gaia_asteroseismology.observations.hdf5_files import read_lightcurves
    from gaia_asteroseismology.simulation.dr4_files import dr4_epoch_columns, write_votable
    from gaia_asteroseismology.simulation.epoch_library import build_epoch_library
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    from gaia_asteroseismology.validation.self_challenge import draw_challenge
    fixture = support.ROOT / "tests" / "data" / "dr3_epoch_photometry_gaia.ecsv"
    flat = archive.flatten_per_source(Table.read(fixture, format="ascii.ecsv"))
    rows = ge.epoch_rows(flat, "DR3")
    bad = (rows["flag"] & FLAG_UNUSABLE).astype(bool)
    reasons = (rows["flag"] >> 1).astype(bool) & ~bad
    out = {"rhFixStars": str(len(np.unique(flat["source_id"]))), "rhFixTransits": str(len(flat["transit_id"])),
           "rhFixRows": str(len(rows["time"])), "rhFixUnusable": str(int(bad.sum())), "rhFixKept": str(int((~bad).sum())),
           "rhFixFlaggedKept": str(int(reasons.sum())),
           "rhFixNoisy": str(int((((rows["flag"] >> ge.FLAG_MAP["satellite_or_noisy"]) & 1).astype(bool) & ~bad).sum())),
           "rhFixVariability": str(int((((rows["flag"] >> ge.FLAG_MAP["variability"]) & 1).astype(bool) & ~bad).sum()))}
    lib = build_epoch_library(200, np.random.default_rng(0), split_seed=2026)
    ch = draw_challenge(challenge_config(20, library=lib, split="validation",
                                         prior=TemplatePrior(shape_range=(0.0, 0.0))), stream_rng(1, "validation", 0))
    sim = {k: np.asarray(v) for k, v in ch.rows.items()}
    with tempfile.TemporaryDirectory() as d:
        back = ge.read_epoch_file(write_votable(Path(d) / "ep.xml", dr4_epoch_columns(sim, np.random.default_rng(1))))
        src = {"source_id": np.unique(sim["source_id"]), "ra": np.zeros(len(np.unique(sim["source_id"]))),
               "dec": np.zeros(len(np.unique(sim["source_id"])))}
        kept = sum(len(lc) for lc in read_lightcurves(ge.write_exchange_file(Path(d) / "x.h5", src, back,
                                                                             allow_no_scan_angle=True)).lightcurves)

    def keyed(r):
        k = np.lexsort((r["time"], r["band"], r["source_id"]))
        return {name: np.asarray(v)[k] for name, v in r.items()}

    a, b = keyed(sim), keyed(back)
    usable = ~(a["flag"] & FLAG_UNUSABLE).astype(bool) & (a["value"] > 0) & (a["error"] > 0)
    rel = np.abs(b["value"][usable] / a["value"][usable] - 1)
    out.update({"rhTripStars": str(len(src["source_id"])), "rhTripRows": str(len(a["time"])),
                "rhTripTransits": str(len(np.unique(np.stack([sim["source_id"], sim["transit_id"]], 1), axis=0))),
                "rhTripKept": str(kept), "rhTripTimeMismatch": str(int(np.sum(a["time"] != b["time"]))),
                "rhTripFovMismatch": str(int(np.sum(a["fov"] != b["fov"]))),
                "rhTripFluxRel": f"{rel.max():.0e}".replace("e-0", "e-")})
    return out


def numbers() -> dict:
    """What study 41 fetched, and the reader's checks (lab notebook A33)."""
    out = {}
    if (OUT / "sample.npz").exists():
        z = dict(np.load(OUT / "sample.npz"))
        n = len(z["source_id"])
        cls = z["best_class_name"]
        out.update({"rhSample": support.sci(n, 2) if n >= 1e5 else str(n), "rhSampleExact": f"{n:,}".replace(",", "\\,"),
                    "rhSampleLpvShare": f"{100 * np.mean(cls == 'LPV'):.0f}",
                    "rhSampleUnclassified": f"{100 * np.mean(cls == ''):.0f}",
                    "rhSampleLpvTable": f"{100 * np.mean(np.isfinite(z['lpv_frequency'])):.0f}",
                    "rhSampleTeffShare": f"{100 * np.mean(np.isfinite(z['teff_gspphot'])):.0f}",
                    "rhSampleLumShare": f"{100 * np.mean(np.isfinite(z['lum_flame'])):.0f}",
                    "rhSampleRuweShare": f"{100 * np.mean(z['ruwe'] > 1.4):.1f}",
                    "rhSampleMgMedian": f"{np.median(z['phot_g_mean_mag'] + 5 * np.log10(z['parallax']) - 10):.1f}"})
    for tag, name in (("Yu", "yu18"), ("Lum", "yu20")):
        f = OUT / f"kepler_{name}.npz"
        if f.exists():
            c = dict(np.load(f))
            out.update({f"rhCat{tag}": f"{len(c['KIC']):,}".replace(",", "\\,"),
                        f"rhCat{tag}NumaxMin": f"{np.nanmin(c['numax']):.2f}",
                        f"rhCat{tag}NumaxMax": f"{np.nanmax(c['numax']):.0f}"})
    if (OUT / "kepler_slices" / "counts.npz").exists():
        with np.load(OUT / "kepler_slices" / "counts.npz") as f:
            out["rhKeplerField"] = f"{int(f['n'].sum()):,}".replace(",", "\\,")
            out["rhKeplerPixels"] = str(len(f["k"]))
            out["rhKeplerPixelMax"] = f"{int(f['n'].max()):,}".replace(",", "\\,")
    out.update(reader_numbers())
    return out


def check():
    """Five rows of each query (the joins' columns exist), and one DataLink call of three of them."""
    for name, cuts in (("sample", SAMPLE_CUTS), ("kepler", KEPLER_CUTS)):
        k = archive.cone_pixels(*KEPLER_CENTRE, KEPLER_RADIUS)[0]          # one pixel: no sky-wide scan
        q = query(cuts, top=5).format(lo=k * archive.LEVEL3, hi=(k + 1) * archive.LEVEL3)
        table = archive.fetch_table(q, 2)
        if table is None:
            raise RuntimeError(f"the {name} query fails")
        print(f"{name}: {len(table)} rows, {len(table.colnames)} columns")
        if name == "sample":
            tables = archive.load_epochs(np.asarray(table["source_id"][:3]))
            flat = archive.flatten_per_source(tables[0]) if tables else {}
            print(f"  epochs: {len(tables)} tables, {len(flat.get('source_id', []))} transits in the first")


def main():
    args = set(sys.argv[1:])
    if "--login" in args:                    # prompts for the Gaia account in the terminal: nothing stored here
        from astroquery.gaia import Gaia
        Gaia.login()
        args.discard("--login")
    if "--count" in args:
        print(f"sample   {sample_count()}")
        print(f"kepler   {sum(kepler_query().counts().values())}")
    if "--check" in args:
        check()
    if "--sample" in args:
        fetch_sample()
    if "--epochs" in args:
        fetch_epochs()
    if "--kepler" in args:
        fetch_kepler()
    if "--kepler-match" in args:
        fetch_kepler_match()
    if "--numbers" in args:
        num = numbers()
        for k, v in num.items():
            print(f"{k:22s} {v}")
        support.replace_numbers("rh", num)
    if not args:
        print(__doc__)


if __name__ == "__main__":
    main()
