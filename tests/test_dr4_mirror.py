"""DR4's sample from a Gaia mirror (``observations.gaia_mirror``, ``tasks.dr4_mirror``; study 102), on a synthetic
mirror: bulk files over two HEALPix ranges, gaia_source, astrophysical parameters, the DR3 neighbourhood, epoch
photometry per source in one file (DR3's layout, arrays as CSV strings) and per transit in the other (DR4's data model),
and the commanded scan law. The check finds every column; the extract selects the list (query cuts, the pre-cut) and the
thinned quiet stars and takes their epochs; the merge writes the campaign's files; the scan law keeps one sample in ten
minutes; and ``epochs-to-clean`` turns the mirror's batches into clean files holding the pre-cut stars' rows."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gaia_asteroseismology.observations import gaia_mirror as gm

LEVEL = 8


def _sid(pixel, j):
    return (int(pixel) << gm.shift(LEVEL)) + int(j)


def _cell(v):
    a = np.asarray(v).reshape(-1)
    return "[" + ", ".join("null" if (a.dtype.kind == "f" and np.isnan(x)) else str(x) for x in a) + "]"


@pytest.fixture(scope="module")
def mirror(tmp_path_factory):
    from gaia_asteroseismology.amortized.stream import challenge_config, stream_rng
    from gaia_asteroseismology.simulation.dr4_files import (
        commanded_scan_law_columns,
        dr4_epoch_columns,
    )
    from gaia_asteroseismology.simulation.epoch_library import build_epoch_library
    from gaia_asteroseismology.simulation.nominal_scanning_law import NominalScanningLaw
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    from gaia_asteroseismology.validation.self_challenge import draw_challenge
    root = tmp_path_factory.mktemp("mirror")
    lib = build_epoch_library(200, np.random.default_rng(0), split_seed=2026)
    ch = draw_challenge(challenge_config(6, library=lib, split="validation", prior=TemplatePrior(shape_range=(0.0, 0.0))),
                        stream_rng(2, "validation", 0))
    old = np.asarray(ch.sources["source_id"], np.int64)
    new = np.array([_sid(10 if i < 3 else 20, i) for i in range(old.size)])           # two sky ranges
    remap = dict(zip(old.tolist(), new.tolist(), strict=True))
    rows = {k: np.asarray(v) for k, v in ch.rows.items()}
    rows["source_id"] = np.array([remap[int(s)] for s in rows["source_id"]], np.int64)
    ep = dr4_epoch_columns(rows, np.random.default_rng(1))
    n = new.size
    giants = {"source_id": new, "ra": np.asarray(ch.sources["ra"], float), "dec": np.asarray(ch.sources["dec"], float),
              "phot_g_mean_mag": np.r_[np.full(n - 1, 11.0), 14.0],                    # the last: outside the query
              "parallax": np.full(n, 0.3), "parallax_error": np.full(n, 0.02), "bp_rp": np.full(n, 1.4),
              "ruwe": np.full(n, 1.0), "phot_variable_flag": np.array(["VARIABLE"] * n),
              "random_index": np.arange(n) + 10}
    dwarfs = {"source_id": np.array([_sid(10, 100), _sid(20, 101), _sid(20, 102)]),
              "ra": np.array([10.0, 20.0, 30.0]), "dec": np.array([5.0, 6.0, 7.0]),
              "phot_g_mean_mag": np.full(3, 10.0), "parallax": np.full(3, 20.0), "parallax_error": np.full(3, 0.05),
              "bp_rp": np.full(3, 0.8), "ruwe": np.full(3, 1.0), "phot_variable_flag": np.array(["NOT_AVAILABLE"] * 3),
              "random_index": np.array([1, 2, 700_000])}                              # the third thinned out at 0.5
    src = {k: np.concatenate([giants[k], dwarfs[k]]) for k in giants}
    m = src["source_id"].size
    src.update({"l": np.linspace(40, 200, m), "b": np.full(m, 30.0), "ref_epoch": np.full(m, 2017.5),
                "pmra": np.zeros(m), "pmdec": np.zeros(m), "phot_bp_mean_mag": src["phot_g_mean_mag"] + 0.8,
                "phot_rp_mean_mag": src["phot_g_mean_mag"] - 0.6, "phot_g_n_obs": np.full(m, 300),
                "phot_g_mean_flux": np.full(m, 1e5), "phot_g_mean_flux_error": np.full(m, 10.0),
                "ipd_gof_harmonic_amplitude": np.full(m, 0.01), "nu_eff_used_in_astrometry": np.full(m, 1.5),
                "pseudocolour": np.full(m, np.nan), "ecl_lat": np.full(m, 20.0),
                "astrometric_params_solved": np.full(m, 31)})
    ranges = ((0, 15), (16, 31))
    for table in ("gaia_source", "astrophysical_parameters", "neighbourhood", "epochs", "scan_law"):
        (root / table).mkdir()
    for lo, hi in ranges:
        tag = f"{lo:06d}-{hi:06d}"
        a, b = lo << gm.shift(LEVEL), (hi + 1) << gm.shift(LEVEL)
        inr = (src["source_id"] >= a) & (src["source_id"] < b)
        pd.DataFrame({k: v[inr] for k, v in src.items()}).to_csv(root / "gaia_source" / f"GaiaSource_{tag}.csv.gz",
                                                                 index=False, na_rep="null")
        sid = src["source_id"][inr]
        pd.DataFrame({"source_id": sid, "lum_flame": np.full(sid.size, 500.0), "teff_gspphot": np.full(sid.size, 4300.0),
                      **{c: np.full(sid.size, np.nan) for c in ("mh_gspspec", "mh_gspspec_lower", "mh_gspspec_upper",
                         "alphafe_gspspec", "fem_gspspec", "teff_gspspec", "logg_gspspec", "flags_gspspec", "mh_gspphot",
                         "mh_gspphot_lower", "mh_gspphot_upper", "teff_gspphot_lower", "teff_gspphot_upper",
                         "logg_gspphot", "azero_gspphot", "libname_gspphot", "lum_flame_lower", "lum_flame_upper",
                         "radius_flame", "mass_flame")}}).to_csv(
            root / "astrophysical_parameters" / f"AstrophysicalParameters_{tag}.csv.gz", index=False, na_rep="null")
        esid = np.asarray(ep["source_id"], np.int64)
        e_in = (esid >= a) & (esid < b)
        if lo == 0:                                                     # per source, arrays as strings (DR3's layout)
            recs = []
            for s in np.unique(esid[e_in]):
                k = esid == s
                recs.append({"solution_id": int(ep["solution_id"][k][0]), "source_id": int(s),
                             **{c: _cell(np.asarray(v)[k]) for c, v in ep.items() if c not in ("solution_id", "source_id")}})
            pd.DataFrame(recs).to_csv(root / "epochs" / f"EpochPhotometry_{tag}.csv.gz", index=False)
        else:                                                           # one row per transit, CCD flags as arrays
            frame = {c: (np.asarray(v)[e_in] if np.asarray(v).ndim == 1 else [_cell(r) for r in np.asarray(v)[e_in]])
                     for c, v in ep.items()}
            pd.DataFrame(frame).to_csv(root / "epochs" / f"EpochPhotometry_{tag}.csv.gz", index=False, na_rep="null")
    pd.DataFrame({"source_id": src["source_id"][:n], "dr3_source_id": np.arange(n) + 7,
                  "angular_distance": np.full(n, 0.01), "magnitude_difference": np.zeros(n),
                  "probable_match": np.array(["true"] * (n - 1) + ["false"])}).to_csv(
        root / "neighbourhood" / "Dr3Neighbourhood_000000-000031.csv.gz", index=False)
    nsl = NominalScanningLaw()
    t = np.arange(np.ceil(nsl.t[0] * 144) / 144, nsl.t[-1], 1 / 144) + 1e-7
    law = commanded_scan_law_columns(nsl, np.sort(np.r_[t, t[:-1] + 0.003]))           # off-grid samples, dropped
    pd.DataFrame(law).to_csv(root / "scan_law" / "CommandedScanLaw_000-001.csv.gz", index=False)
    return {"root": root, "epochs": ep, "giants": new, "n_giant_list": n - 1}


def _ctx(root, stage, index=0, count=1):
    from gaia_asteroseismology.tasks.registry import TaskContext
    return TaskContext("dr4-mirror-test", stage, index, count, root / "run")


def _paths(root):
    return {t: str(root / t) for t in ("gaia_source", "astrophysical_parameters", "neighbourhood", "epochs")}


def test_names_give_the_ranges_and_the_overlaps():
    assert gm.healpix_range("GaiaSource_000016-000031.csv.gz") == (16 << 35 + 8, 32 << 35 + 8)
    with pytest.raises(ValueError):
        gm.healpix_range("gaia_source_part.csv.gz")
    paths = ["E_000000-000015.csv.gz", "E_000016-000031.csv.gz"]
    assert [p.name for p in gm.overlapping(paths, *gm.healpix_range("G_000010-000020.csv"))] == [p.split("/")[-1] for p in paths]


def test_the_mirror_end_to_end(mirror, monkeypatch, tmp_path):
    from gaia_asteroseismology.observations.hdf5_files import read_lightcurves
    from gaia_asteroseismology.stars import dust_prior
    from gaia_asteroseismology.tasks import get_task

    class NoDust:
        def __init__(self, *a, **k):
            pass

        def reader(self, name):
            return lambda l, b: (np.zeros(np.size(l)), np.zeros(np.size(l)))

    monkeypatch.setattr(dust_prior, "DustMaps", NoDust)
    root = mirror["root"]
    out = tmp_path
    check = get_task("mirror-check").function(_ctx(out, "check"), **_paths(root), scan_law=str(root / "scan_law"))
    assert check["tables"] == 5
    report = json.loads((out / "run" / "check" / "check.json").read_text())
    assert report["problems"] == [] and report["epochs"]["per_source_epochs"]
    extract = get_task("mirror-extract").function
    sums = [extract(_ctx(out, "extract", i, 2), **_paths(root), map_dir="maps", zero_point="0.0", quiet_share=0.5)
            for i in range(2)]
    assert sum(s["query"] for s in sums) == mirror["n_giant_list"] and sum(s["quiet"] for s in sums) == 2
    again = extract(_ctx(out, "extract", 0, 2), **_paths(root), map_dir="maps", zero_point="0.0", quiet_share=0.5)
    assert again == sums[0]                                            # done: its summary returned
    merged = get_task("mirror-merge").function(_ctx(out, "merge"), from_stage="extract", from_count=2)
    precut = dict(np.load(out / "run" / "merge" / "precut.npz"))
    assert merged["precut"] == precut["source_id"].size == mirror["n_giant_list"]
    summary = json.loads((out / "run" / "merge" / "summary.json").read_text())
    assert summary["precut"] == {"outside_g": 0, "too_faint": 0, "kept": mirror["n_giant_list"]}
    assert summary["identity"] == {"dr3_matched": mirror["n_giant_list"], "no_dr3": 0}
    assert np.all(precut["lum_flame"] == 500.0) and set(precut["dr3_source_id"]) == set(np.arange(5) + 7)
    quiet = dict(np.load(out / "run" / "merge" / "quiet_sources.npz"))
    assert quiet["source_id"].size == 2
    law = get_task("mirror-scan-law").function(_ctx(out, "scan-law"), scan_law=str(root / "scan_law"))
    ep_t = np.asarray(mirror["epochs"]["g_obs_time"], float)
    assert law["samples"] > 1000
    clean = get_task("epochs-to-clean").function
    for i in range(2):
        clean(_ctx(out, "clean", i, 2), batches=str(out / "run" / "extract" / "list"),
              sources=str(out / "run" / "merge" / "precut.npz"), scan_law=str(out / "run" / "scan-law" / "scan_law.npz"))
    from gaia_asteroseismology.observations import gaia_epochs as ge
    from gaia_asteroseismology.observations.scan_law import ScanLaw
    src = ge.sources_from_gaia(precut)                                  # the reader's direct path on the same stars
    rows = ge.epoch_rows({k: np.asarray(v) for k, v in mirror["epochs"].items()}, "DR4")
    from gaia_asteroseismology.observations.common_dimming import in_common_windows
    keep = np.isin(rows["source_id"], src["source_id"]) & ~in_common_windows(rows["time"])  # the clean-up drops those
    rows = {k: v[keep] for k, v in rows.items()}
    law_file = ScanLaw.read(out / "run" / "scan-law" / "scan_law.npz")
    direct = read_lightcurves(ge.write_exchange_file(tmp_path / "direct.h5", src,
                                                     ge.attach_scan_angles(rows, src, law_file)))
    got = []
    for i in range(2):
        for lc in read_lightcurves(out / "run" / "clean" / f"clean_{i:04d}.h5").lightcurves:
            got.append(int(lc.source_id))
            ref = direct.lightcurves.by_id(lc.source_id)
            np.testing.assert_array_equal(lc.band, ref.band)
            np.testing.assert_allclose(lc.t, ref.t, rtol=0, atol=1e-9)
            np.testing.assert_allclose(lc.value, ref.value, rtol=1e-6)      # float32 fluxes through CSV text
            np.testing.assert_allclose(lc.epochs.psi, ref.epochs.psi, atol=1e-9)
    assert sorted(got) == sorted(precut["source_id"].tolist())
    assert ep_t.size > 0


def _study():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("s102", Path(__file__).parents[1] / "studies" / "102_dr4_mirror.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_study_s_runs_take_the_mirror_from_the_environment():
    from gaia_asteroseismology.tasks import validate_run
    s = _study()
    env = {"GAIA_DR4_MIRROR": "/mnt/gaia/dr4", "GAIA_DR4_MIRROR_EPOCHS": "/mnt/other/epochs"}
    r = s.run(env=env)
    assert [st.name for st in r.stages] == ["extract", "merge", "scan-law"] and r.stages[0].count == s.EXTRACT_TASKS
    ex = r.stages[0].config
    assert ex["gaia_source"] == ("/mnt/gaia/dr4/All-source/AllSourceAstrometry,/mnt/gaia/dr4/All-source/"
                                 "AllSourcePhotometry,/mnt/gaia/dr4/All-source/AllSourceFlags")
    assert ex["epochs"] == "/mnt/other/epochs"
    assert ex["zero_point"] == s.ZERO_POINT and r.stages[0].resources["partition"] == "genx"
    assert all(st.resources["cpus_per_task"] == 1 for st in r.stages) and len(r.stages) <= 50
    validate_run(r)
    check = s.run(env={**env, "GAIA_DR4_MIRROR_STEP": "check"})
    assert check.name == s.CHECK_NAME and check.stages[0].config["scan_law"] == "/mnt/gaia/dr4/Auxiliary/CommandedScanLaw"
    validate_run(check)
    with pytest.raises(ValueError):
        s.run(env={})                                                   # no mirror: no plan
    with pytest.raises(ValueError):
        s.run(env={"GAIA_DR4_MIRROR": "relative/path"})


def test_the_cuts_are_the_queries():
    """Study 50's query cuts and study 81's quiet cuts, row by row on edge cases."""
    from gaia_asteroseismology.star_inference.instrument_fit import quiet_query_mask
    from gaia_asteroseismology.stars.star_list import M_QUERY, query_mask
    G = np.array([11.0, 7.4, 11.0, 11.0, 11.0, 11.0])
    plx = np.array([0.5, 0.5, 0.5, 0.05, 0.5, 10 ** ((M_QUERY + 10 - 11.0) / 5) + 0.2])
    z = {"phot_g_mean_mag": G, "parallax": plx, "parallax_error": np.array([0.02, 0.02, 0.02, 0.05, 0.02, 0.05]),
         "bp_rp": np.array([1.4, 1.4, 0.8, 1.4, np.nan, 1.4])}
    np.testing.assert_array_equal(query_mask(z), [True, False, False, False, False, False])
    q = {"phot_g_mean_mag": np.full(4, 10.0), "parallax": np.array([20.0, 20.0, 0.5, 20.0]),
         "parallax_error": np.array([0.1, 0.1, 0.01, 0.1]), "ruwe": np.array([1.0, 1.0, 1.0, 1.5]),
         "phot_variable_flag": np.array(["NOT_AVAILABLE", "VARIABLE", "NOT_AVAILABLE", "NOT_AVAILABLE"]),
         "bp_rp": np.full(4, 0.8)}
    np.testing.assert_array_equal(quiet_query_mask(q), [True, False, False, False])     # variable, luminous, RUWE


def _dr4_layout(root, out):
    """The synthetic mirror rewritten in DR4's own layout (the Flatiron mirror, 2026-12-02): each table a folder whose
    data/ holds region=<cell>/sector_001/ Parquet files, gaia_source split into All-source astrometry, photometry and
    flags under DR4's names (random_index_as, astrometric_params, in_gaia_source), the epochs one row per transit with
    the CCD flags as lists, plus one source not in gaia_source (dropped)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    def frame(table):
        parts = [gm.read_table(p) for p in gm.files(root / table)]
        return {c: np.concatenate([np.asarray(p[c]) for p in parts]) for c in parts[0]}

    def write(table, cols, name):
        sid = np.asarray(cols["source_id"], np.int64)
        for cell in np.unique(sid >> gm.shift(LEVEL)):
            k = (sid >> gm.shift(LEVEL)) == cell
            d = out / table / "data" / f"region={cell:04d}" / "sector_001"
            d.mkdir(parents=True, exist_ok=True)
            arrays = {}
            for c, v in cols.items():
                v = np.asarray(v)[k]
                arrays[c] = pa.array([list(r) for r in v]) if v.ndim > 1 else pa.array(v.tolist() if v.dtype == object
                                                                                      else v)
            pq.write_table(pa.table(arrays), d / f"{name}_{cell:04d}_001_001.parquet", compression="zstd")

    src = frame("gaia_source")
    extra = {k: np.r_[v, v[:1]] for k, v in src.items()}                # a copy of the first star, not in gaia_source
    extra["source_id"][-1] = int(extra["source_id"][0]) + 9999
    n = extra["source_id"].size
    gs = np.r_[np.ones(n - 1, bool), False]
    astro = ["ra", "dec", "l", "b", "ref_epoch", "parallax", "parallax_error", "pmra", "pmdec", "ruwe",
             "ipd_gof_harmonic_amplitude", "nu_eff_used_in_astrometry", "pseudocolour", "ecl_lat"]
    phot = ["phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag", "bp_rp", "phot_g_n_obs", "phot_g_mean_flux",
            "phot_g_mean_flux_error"]
    write("AllSourceAstrometry", {"source_id": extra["source_id"], **{c: extra[c] for c in astro},
                                  "astrometric_params": extra["astrometric_params_solved"], "in_gaia_source": gs,
                                  "random_index_as": extra["random_index"]}, "AllSourceAstrometry")
    write("AllSourcePhotometry", {"source_id": extra["source_id"], **{c: extra[c] for c in phot},
                                  "in_gaia_source": gs}, "AllSourcePhotometry")
    write("AllSourceFlags", {"source_id": extra["source_id"], "phot_variable_flag": extra["phot_variable_flag"],
                             "in_gaia_source": gs}, "AllSourceFlags")
    write("ApXp", frame("astrophysical_parameters"), "ApXp")
    write("Dr3Neighbourhood", {k: (np.asarray(v) == "true") | (np.asarray(v) == True) if k == "probable_match"  # noqa: E712
                               else v for k, v in frame("neighbourhood").items()}, "Dr3Neighbourhood")
    return {"gaia_source": ",".join(str(out / t) for t in ("AllSourceAstrometry", "AllSourcePhotometry",
                                                           "AllSourceFlags")),
            "astrophysical_parameters": str(out / "ApXp"), "neighbourhood": str(out / "Dr3Neighbourhood"),
            "epochs": str(out / "EpochPhotometry")}, write


@pytest.mark.parametrize("reader", ["pyarrow", "polars", "duckdb"])
def test_the_mirror_in_dr4_s_own_layout(mirror, monkeypatch, tmp_path, reader):
    """The same stars through DR4's layout (cells, zstd Parquet, the All-source tables joined, DR4's names) give the
    same sample, the same quiet stars and the same epochs as through DR3's, with each Parquet reader (rusty's pyarrow
    has no zstd: polars or duckdb read in its place)."""
    pytest.importorskip(reader)
    monkeypatch.setenv("GAIA_PARQUET_READER", reader)
    from gaia_asteroseismology.stars import dust_prior
    from gaia_asteroseismology.tasks import get_task

    class NoDust:
        def __init__(self, *a, **k):
            pass

        def reader(self, name):
            return lambda l, b: (np.zeros(np.size(l)), np.zeros(np.size(l)))

    monkeypatch.setattr(dust_prior, "DustMaps", NoDust)
    root = mirror["root"]
    paths, write = _dr4_layout(root, tmp_path / "dr4")
    write("EpochPhotometry", {k: np.asarray(v) for k, v in mirror["epochs"].items()}, "EpochPhotometry")
    assert gm.partitioned(paths["epochs"]) and gm.regions(paths["epochs"]) == ["0010", "0020"]
    get_task("mirror-check").function(_ctx(tmp_path, "check"), **paths, scan_law=str(root / "scan_law"))
    report = json.loads((tmp_path / "run" / "check" / "check.json").read_text())
    assert report["problems"] == [] and report["gaia_source"]["aliases_used"] == DR4_ALIASES_INV
    assert report["gaia_source"]["astrometric_params_values"]["31"] > 0
    runs = {}
    for name, p in (("dr3", _paths(root)), ("dr4", paths)):
        out = tmp_path / name
        extract = get_task("mirror-extract").function
        for i in range(2):
            extract(_ctx(out, "extract", i, 2), **p, map_dir="maps", zero_point="0.0", quiet_share=0.5)
        get_task("mirror-merge").function(_ctx(out, "merge"), from_stage="extract", from_count=2)
        runs[name] = {f: dict(np.load(out / "run" / "merge" / f"{f}.npz")) for f in ("precut", "quiet_sources")}
        runs[name]["epochs"] = [dict(np.load(out / "run" / "extract" / "list" / f"batch_{i:04d}.npz")) for i in range(2)]
    for f in ("precut", "quiet_sources"):
        a, b = runs["dr3"][f], runs["dr4"][f]
        np.testing.assert_array_equal(a["source_id"], b["source_id"])
        for c in ("parallax", "phot_g_mean_mag", "dr3_source_id", "lum_flame"):
            if c in a:
                np.testing.assert_allclose(np.asarray(a[c], float), np.asarray(b[c], float), equal_nan=True)
    n_dr3 = sum(e["e_source_id"].size for e in runs["dr3"]["epochs"])
    n_dr4 = sum(e["e_source_id"].size for e in runs["dr4"]["epochs"])
    assert n_dr4 == n_dr3 > 0                                           # every transit, not one row a star
    t3 = np.sort(np.concatenate([e["e_g_obs_time"] for e in runs["dr3"]["epochs"]]))
    t4 = np.sort(np.concatenate([e["e_g_obs_time"] for e in runs["dr4"]["epochs"]]))
    np.testing.assert_allclose(t4, t3, equal_nan=True)


DR4_ALIASES_INV = {"random_index_as": "random_index", "astrometric_params": "astrometric_params_solved"}


def test_without_the_locked_tables(mirror, monkeypatch, tmp_path):
    """The astrophysical parameters and the scan law left out (unreadable on the mirror, 2026-12-02): the same sample
    and epochs, the parameters' columns NaN, no scan-law stage, the check passing on the rest."""
    from gaia_asteroseismology.stars import dust_prior
    from gaia_asteroseismology.tasks import get_task, validate_run

    class NoDust:
        def __init__(self, *a, **k):
            pass

        def reader(self, name):
            return lambda l, b: (np.zeros(np.size(l)), np.zeros(np.size(l)))

    monkeypatch.setattr(dust_prior, "DustMaps", NoDust)
    paths, write = _dr4_layout(mirror["root"], tmp_path / "dr4")
    write("EpochPhotometry", {k: np.asarray(v) for k, v in mirror["epochs"].items()}, "EpochPhotometry")
    paths["astrophysical_parameters"] = ""
    get_task("mirror-check").function(_ctx(tmp_path, "check"), **paths, scan_law="")
    report = json.loads((tmp_path / "run" / "check" / "check.json").read_text())
    assert report["problems"] == [] and report["scan_law"] == {"left_out": True}
    for i in range(2):
        get_task("mirror-extract").function(_ctx(tmp_path, "extract", i, 2), **paths, map_dir="maps", zero_point="0.0",
                                            quiet_share=0.5)
    get_task("mirror-merge").function(_ctx(tmp_path, "merge"), from_stage="extract", from_count=2)
    precut = dict(np.load(tmp_path / "run" / "merge" / "precut.npz"))
    assert precut["source_id"].size == mirror["n_giant_list"] and np.all(np.isnan(precut["lum_flame"]))
    # the late step once the tables are readable: the parameters filled for the same stars, the scan law kept
    ap_paths = {"gaia_source": paths["gaia_source"], "astrophysical_parameters": str(tmp_path / "dr4" / "ApXp")}
    for i in range(2):
        got = get_task("mirror-ap").function(_ctx(tmp_path, "ap", i, 2), **ap_paths, from_stage="run/extract")
        assert got["missing_columns"] == [] and got["with_ap"] == got["stars"]
    get_task("mirror-ap-merge").function(_ctx(tmp_path, "ap-merge"), from_stage="ap", from_count=2,
                                         precut="run/merge/precut.npz")
    full = dict(np.load(tmp_path / "run" / "ap-merge" / "precut.npz"))
    np.testing.assert_array_equal(full["source_id"], precut["source_id"])
    assert np.all(full["lum_flame"] == 500.0) and np.all(full["teff_gspphot"] == 4300.0)
    np.testing.assert_array_equal(full["dr3_source_id"], precut["dr3_source_id"])
    law = get_task("mirror-scan-law").function(_ctx(tmp_path, "scan-law"), scan_law=str(mirror["root"] / "scan_law"))
    assert law["samples"] > 1000
    # the quiet-only rerun: the same quiet stars (a larger share keeps a superset), the list's batches empty
    for i in range(2):
        get_task("mirror-extract").function(_ctx(tmp_path / "q", "extract", i, 2), **paths, map_dir="maps",
                                            zero_point="0.0", quiet_share=1.0, quiet_only=True)
    get_task("mirror-merge").function(_ctx(tmp_path / "q", "merge"), from_stage="extract", from_count=2)
    q_new = dict(np.load(tmp_path / "q" / "run" / "merge" / "quiet_sources.npz"))
    q_old = dict(np.load(tmp_path / "run" / "merge" / "quiet_sources.npz"))
    assert set(q_old["source_id"].tolist()) < set(q_new["source_id"].tolist())
    for i in range(2):
        lst = dict(np.load(tmp_path / "q" / "run" / "extract" / "list" / f"batch_{i:04d}.npz"))
        qb = dict(np.load(tmp_path / "q" / "run" / "extract" / "quiet" / f"batch_{i:04d}.npz"))
        assert lst["asked"].size == 0 and set(np.unique(qb.get("e_source_id", np.zeros(0, int))).tolist()) <= set(q_new["source_id"].tolist())
    s = _study()
    qrun = s.run(env={"GAIA_DR4_MIRROR": "/mnt/gaia/dr4", "GAIA_DR4_MIRROR_STEP": "quiet"})
    assert qrun.name == s.QUIET_NAME and qrun.stages[0].config["quiet_only"] is True
    assert qrun.stages[0].config["quiet_share"] == s.QUIET_SHARE_RERUN
    assert qrun.stages[0].config["astrophysical_parameters"] == ""
    validate_run(qrun)
    late = s.run(env={"GAIA_DR4_MIRROR": "/mnt/gaia/dr4", "GAIA_DR4_MIRROR_STEP": "late"})
    assert late.name == s.LATE_NAME and [st.name for st in late.stages] == ["ap", "ap-merge", "scan-law"]
    assert late.stages[0].count == s.EXTRACT_TASKS and late.stages[0].config["from_stage"] == "dr4-mirror-v0/extract"
    validate_run(late)
    assert [st.name for st in s.run(env={"GAIA_DR4_MIRROR": "/mnt/gaia/dr4", "GAIA_DR4_MIRROR_STEP": "late",
                                         "GAIA_DR4_MIRROR_WITHOUT": "astrophysical_parameters"}).stages] == ["scan-law"]
    r = s.run(env={"GAIA_DR4_MIRROR": "/mnt/gaia/dr4", "GAIA_DR4_MIRROR_WITHOUT": "astrophysical_parameters,scan_law"})
    assert [st.name for st in r.stages] == ["extract", "merge"] and r.stages[0].config["astrophysical_parameters"] == ""
    validate_run(r)
    with pytest.raises(ValueError):
        s.run(env={"GAIA_DR4_MIRROR": "/mnt/gaia/dr4", "GAIA_DR4_MIRROR_WITHOUT": "epochs"})


def test_the_reader_falls_back_when_pyarrow_has_no_zstd(monkeypatch):
    monkeypatch.delenv("GAIA_PARQUET_READER", raising=False)
    monkeypatch.setattr(gm, "_pyarrow_has_zstd", lambda: False)
    assert gm.parquet_reader() in ("polars", "duckdb", "fastparquet")
    monkeypatch.setenv("GAIA_PARQUET_READER", "duckdb")
    assert gm.parquet_reader() == "duckdb"
    monkeypatch.setenv("GAIA_PARQUET_READER", "arrow")
    with pytest.raises(ValueError):
        gm.parquet_reader()


def test_new_sources_get_dr3_system_photometry(mirror, monkeypatch, tmp_path):
    """Study 105 on the DR4-layout mirror: of the pre-cut stars, one new in DR4 (no DR3 neighbour), one split (a DR3
    neighbour ESA did not match), two in study 50's list (A), the rest matched but not listed (B, read from a DR3 mirror
    in ESA's bulk CSV layout). A and B get DR3's magnitudes, the new and the split are bridged by the offset fitted on
    A and B (here 0.01 mag in every band), and the neighbours tell the split from the new."""
    import importlib.util
    from pathlib import Path

    from gaia_asteroseismology.stars import dust_prior
    from gaia_asteroseismology.tasks import get_task, validate_run
    from gaia_asteroseismology.tasks import new_sources as ns

    class NoDust:
        def __init__(self, *a, **k):
            pass

        def reader(self, name):
            return lambda l, b: (np.zeros(np.size(l)), np.zeros(np.size(l)))

    monkeypatch.setattr(dust_prior, "DustMaps", NoDust)
    paths, write = _dr4_layout(mirror["root"], tmp_path / "dr4")
    write("EpochPhotometry", {k: np.asarray(v) for k, v in mirror["epochs"].items()}, "EpochPhotometry")
    giants = np.asarray(mirror["giants"], np.int64)
    n = mirror["n_giant_list"]                                       # the pre-cut giants: the first n
    dr3_ids = np.arange(giants.size) + 7
    nb = {"source_id": np.r_[giants[1], giants[2:]], "dr3_source_id": np.r_[999, dr3_ids[2:]],
          "angular_distance": np.r_[0.8, np.full(giants.size - 2, 0.01)],
          "magnitude_difference": np.r_[1.5, np.zeros(giants.size - 2)],
          "probable_match": np.r_[False, np.ones(giants.size - 2, bool)]}       # giant 0 new, giant 1 split
    import shutil
    shutil.rmtree(tmp_path / "dr4" / "Dr3Neighbourhood")
    write("Dr3Neighbourhood", nb, "Dr3Neighbourhood")
    for i in range(2):
        get_task("mirror-extract").function(_ctx(tmp_path, "extract", i, 2), **paths, map_dir="maps",
                                            zero_point="0.0", quiet_share=0.5)
    get_task("mirror-merge").function(_ctx(tmp_path, "merge"), from_stage="extract", from_count=2)
    pre = dict(np.load(tmp_path / "run" / "merge" / "precut.npz"))
    assert pre["source_id"].size == n
    g4 = {b: pre[b] for b in ns.BANDS}
    by_dr3 = {int(d): j for j, d in enumerate(pre["dr3_source_id"]) if d >= 0}
    listed = sorted(by_dr3)[:2]                                       # A
    unlisted = sorted(by_dr3)[2:]                                     # B
    np.savez(tmp_path / "list.npz", source_id=np.array(listed, np.int64),
             **{b: np.array([g4[b][by_dr3[d]] + 0.01 for d in listed]) for b in ns.BANDS})
    (tmp_path / "dr3" / "gaia_source").mkdir(parents=True)
    pd.DataFrame({"source_id": np.array(unlisted, np.int64), "ra": np.zeros(len(unlisted)),
                  **{b: np.array([g4[b][by_dr3[d]] + 0.01 for d in unlisted]) for b in ns.BANDS}}).to_csv(
        tmp_path / "dr3" / "gaia_source" / "GaiaSource_000000-003111.csv.gz", index=False)
    dr3_source, lst = str(tmp_path / "dr3" / "gaia_source"), str(tmp_path / "list.npz")
    for i in range(2):
        got = get_task("dr3-photometry").function(_ctx(tmp_path, "dr3-photometry", i, 2), sources="run/merge/precut.npz",
                                                  list_file=lst, dr3_source=dr3_source)
        assert got["wanted"] == len(unlisted)
    for i in range(2):
        get_task("dr3-neighbours").function(_ctx(tmp_path, "neighbours", i, 2), gaia_source=paths["gaia_source"],
                                            neighbourhood=paths["neighbourhood"], from_stage="run/extract")
    out = get_task("photometry-bridge").function(_ctx(tmp_path, "bridge"), sources="run/merge/precut.npz", list_file=lst,
                                                 dr3_stage="dr3-photometry", dr3_count=2, neighbours_stage="neighbours",
                                                 neighbours_count=2)
    assert (out["list"], out["dr3"], out["bridged"], out["none"]) == (2, len(unlisted), 2, 0)
    ph = dict(np.load(tmp_path / "run" / "bridge" / "photometry.npz"))
    np.testing.assert_array_equal(ph["source_id"], pre["source_id"])
    for b in ns.BANDS:                                                # every star: DR4's magnitude + 0.01
        np.testing.assert_allclose(ph[b], g4[b] + 0.01, atol=1e-9)
    assert np.all(ph["phot_g_mean_mag_error"][ph["origin"] == 3] >= ns.FLOOR["phot_g_mean_mag"])
    new = dict(np.load(tmp_path / "run" / "bridge" / "new_sources.npz"))
    assert sorted(new["source_id"].tolist()) == sorted([int(giants[0]), int(giants[1])])
    k = {int(s): j for j, s in enumerate(new["source_id"])}
    assert new["neighbours"][k[int(giants[0])]] == 0 and new["neighbours"][k[int(giants[1])]] == 1
    assert new["nearest_dr3_id"][k[int(giants[1])]] == 999
    summary = json.loads((tmp_path / "run" / "bridge" / "summary.json").read_text())
    assert summary["new_sources"] == {"stars": 2, "split": 1, "new": 1}
    # the DR3 identity by position and the change of mean G (the late step's ap-merge)
    ident = ns.identity_columns(pre, ph, ns.read_bridge(tmp_path / "run" / "bridge" / "bridge.npz"), new)
    j = {int(s): i for i, s in enumerate(pre["source_id"])}
    split, fresh = j[int(giants[1])], j[int(giants[0])]
    assert ident["dr3_source_id"][split] == 999 and ident["dr3_match"][split] == ns.DR3_MATCH["position"]
    assert ident["dr3_separation_mas"][split] == pytest.approx(0.8) and ident["g_change_dr3"][split] == pytest.approx(1.5)
    assert ident["dr3_source_id"][fresh] == -1 and ident["dr3_match"][fresh] == 0 and np.isnan(ident["g_change_dr3"][fresh])
    probable = ident["dr3_match"] == ns.DR3_MATCH["probable"]
    assert probable.sum() == n - 2 and np.all(ident["g_change_dr3"][probable] < 1e-6)     # DR3 = DR4 + the offset
    np.testing.assert_array_equal(ident["dr3_source_id"][probable], pre["dr3_source_id"][probable])
    spec = importlib.util.spec_from_file_location("s105", Path(__file__).parents[1] / "studies" / "105_new_sources.py")
    s105 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s105)
    r = s105.run(env={"GAIA_DR4_MIRROR": "/mnt/gaia/dr4"})
    assert [st.name for st in r.stages] == ["dr3-photometry", "neighbours", "bridge"] and len(r.stages) <= 50
    assert r.stages[1].count == 256 and r.stages[0].config["dr3_source"] == s105.DR3_SOURCE
    assert all(st.resources["partition"] == "genx" and st.resources["cpus_per_task"] == 1 for st in r.stages)
    validate_run(r)


def test_the_slim_file_for_the_figures(tmp_path):
    from gaia_asteroseismology.tasks import get_task, validate_run
    from gaia_asteroseismology.tasks.dr4_mirror import SLIM_COLUMNS
    n = 50
    full = {c: np.arange(n, dtype=np.int64) if c in ("source_id", "dr3_source_id", "phot_g_n_obs")
            else np.linspace(0, 1, n) for c in SLIM_COLUMNS}
    (tmp_path / "m").mkdir()
    np.savez(tmp_path / "m" / "precut.npz", **full, extra=np.zeros(n))
    info = get_task("mirror-slim").function(_ctx(tmp_path, "slim"), source="m/precut.npz")
    got = dict(np.load(tmp_path / "run" / "slim" / "precut.npz"))
    assert info["rows"] == n and sorted(got) == sorted(SLIM_COLUMNS) and got["ra"].dtype == np.float32
    assert got["source_id"].dtype == np.int64
    s = _study()
    th = s.run(env={"GAIA_DR4_MIRROR": "/mnt/gaia/dr4", "GAIA_DR4_MIRROR_STEP": "slim-thermo"})
    assert th.name == s.SLIM_THERMO_NAME and th.stages[0].config["source"] == s.THERMOMETER
    assert "cov" not in th.stages[0].config["columns"].split(",")
    validate_run(th)
    ap = s.run(env={"GAIA_DR4_MIRROR": "/mnt/gaia/dr4", "GAIA_DR4_MIRROR_STEP": "slim-ap"})
    assert ap.name == s.SLIM_AP_NAME and ap.stages[0].config["source"] == f"{s.LATE_NAME}/ap-merge/precut.npz"
    validate_run(ap)
    r = s.run(env={"GAIA_DR4_MIRROR": "/mnt/gaia/dr4", "GAIA_DR4_MIRROR_STEP": "slim"})
    assert r.name == s.SLIM_NAME and r.stages[0].resources["partition"] == "genx"
    validate_run(r)


@pytest.mark.parametrize("reader", ["pyarrow", "polars", "duckdb"])
def test_a_flat_zstd_parquet_table_reads_with_each_reader(tmp_path, monkeypatch, reader):
    """The scan law's files (a table not split over the sky) read through ``read_table`` with each Parquet reader
    (2026-12-02: the scan-law task failed on rusty's pyarrow, which has no zstd)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    pytest.importorskip(reader)
    monkeypatch.setenv("GAIA_PARQUET_READER", reader)
    t = np.linspace(1666.0, 1700.0, 50)
    pq.write_table(pa.table({"bjd_fov1": t, "ra_fov1": np.ones(50), "extra": np.zeros(50)}),
                   tmp_path / "CommandedScanLaw_001.parquet", compression="zstd")
    got = gm.read_table(tmp_path / "CommandedScanLaw_001.parquet", ["bjd_fov1", "ra_fov1"])
    assert sorted(got) == ["bjd_fov1", "ra_fov1"]
    np.testing.assert_allclose(got["bjd_fov1"], t)


def test_transits_outside_the_scan_law_are_dropped_and_counted(mirror, tmp_path):
    """A scan law that starts after some transits (the mission's first minutes between the 10-minute samples,
    2026-12-02's clean-file failures): those transits are dropped and counted, the rest get their angles."""
    from gaia_asteroseismology.observations import gaia_epochs as ge
    from gaia_asteroseismology.observations.scan_law import ScanLaw
    from gaia_asteroseismology.simulation.dr4_files import commanded_scan_law_columns
    from gaia_asteroseismology.simulation.nominal_scanning_law import NominalScanningLaw
    ep = {k: np.asarray(v) for k, v in mirror["epochs"].items()}
    t = np.asarray(ep["g_obs_time"], float)
    cut = float(np.nanpercentile(t, 10))                              # the law begins after a tenth of the transits
    nsl = NominalScanningLaw()
    grid = np.arange(np.ceil(cut * 144) / 144, nsl.t[-1], 1 / 144) + 1e-7
    law = ScanLaw.from_table(commanded_scan_law_columns(nsl, grid), every=1, release="test")
    np.testing.assert_array_equal(law.covers(np.array([cut - 1, cut + 1]), np.array([1, 2])), [False, True])
    parts = [gm.read_table(p) for p in gm.files(mirror["root"] / "gaia_source")]
    src = {c: np.concatenate([np.asarray(x[c]) for x in parts]) for c in ("source_id", "ra", "dec", "phot_g_mean_mag",
                                                                           "bp_rp")}
    sid = np.unique(np.asarray(ep["source_id"], np.int64))
    batch = tmp_path / "batch_0000.npz"
    np.savez(batch, asked=sid, no_epochs=np.zeros(0, np.int64), **{f"e_{k}": v for k, v in ep.items()})
    got = ge.clean_file_from_batch(batch, src, law, tmp_path / "clean_0000.h5", "DR4")
    assert got["outside_scan_law"] > 0 and got["stars"] > 0
    from gaia_asteroseismology.observations.hdf5_files import read_lightcurves
    lcf = read_lightcurves(tmp_path / "clean_0000.h5")                    # the AF window class survives the clean-up
    aw = np.asarray(lcf.extra_columns["af_window"])
    assert aw.size == lcf.lightcurves.band.size and set(np.unique(aw)) <= set(range(8))


def test_the_instruments_common_windows_are_dropped_and_counted(mirror, tmp_path, monkeypatch):
    """DR4's common windows (2026-12-03: times when many stars dim, or scatter bright, at once, unmarked by DR4's
    flags; register C7): the clean-up drops the transits inside them and counts them, unless told to keep them; the
    file's header and the counts record the version dropped, ``kept`` otherwise (T1.28 R5)."""
    from gaia_asteroseismology.observations import common_dimming
    from gaia_asteroseismology.observations import gaia_epochs as ge
    from gaia_asteroseismology.observations.hdf5_files import common_windows_of, read_lightcurves
    from gaia_asteroseismology.observations.scan_law import ScanLaw
    from gaia_asteroseismology.simulation.dr4_files import commanded_scan_law_columns
    from gaia_asteroseismology.simulation.nominal_scanning_law import NominalScanningLaw
    ep = {k: np.asarray(v) for k, v in mirror["epochs"].items()}
    nsl = NominalScanningLaw()
    law = ScanLaw.from_table(commanded_scan_law_columns(nsl, np.arange(nsl.t[0], nsl.t[-1], 1 / 144) + 1e-7), every=1,
                             release="test")
    parts = [gm.read_table(p) for p in gm.files(mirror["root"] / "gaia_source")]
    src = {c: np.concatenate([np.asarray(x[c]) for x in parts]) for c in ("source_id", "ra", "dec", "phot_g_mean_mag",
                                                                           "bp_rp")}
    batch = tmp_path / "batch_0000.npz"
    np.savez(batch, asked=np.unique(np.asarray(ep["source_id"], np.int64)), no_epochs=np.zeros(0, np.int64),
             **{f"e_{k}": v for k, v in ep.items()})
    kept = ge.clean_file_from_batch(batch, src, law, tmp_path / "kept.h5", "DR4", drop_common_windows=False)
    t = np.concatenate([np.asarray(lc.t) for lc in read_lightcurves(tmp_path / "kept.h5").lightcurves])
    lo, hi = np.percentile(t, [40, 60]) + common_dimming.TIME_TO_BJD              # a window over the middle fifth
    monkeypatch.setitem(common_dimming.COMMON_WINDOWS, common_dimming.CURRENT_WINDOWS, (((float(lo), float(hi)),), ()))
    got = ge.clean_file_from_batch(batch, src, law, tmp_path / "clean.h5", "DR4")
    assert "in_common_windows" not in kept and got["in_common_windows"] > 0
    assert (kept["common_windows"], got["common_windows"]) == ("kept", "dr4-w1")
    assert [common_windows_of(tmp_path / f) for f in ("kept.h5", "clean.h5")] == ["kept", "dr4-w1"]
    t2 = np.concatenate([np.asarray(lc.t) for lc in read_lightcurves(tmp_path / "clean.h5").lightcurves])
    assert not np.any(common_dimming.in_common_windows(t2)) and np.any(common_dimming.in_common_windows(t))
    assert t2.size < t.size


def test_the_common_windows_cover_their_measured_edges():
    """The dimming windows widened on 2026-12-03 hold the half-days just outside the first ones where the quiet stars still
    dimmed (6880.5, 6897.0, 6911.7), and leave the quiet gap between the second and third (6905)."""
    from gaia_asteroseismology.observations.common_dimming import TIME_TO_BJD, in_common_dimming
    bjd = np.array([6880.5, 6897.0, 6911.7, 6905.0, 6881.0])
    np.testing.assert_array_equal(in_common_dimming(bjd - TIME_TO_BJD), [True, True, True, False, False])


def test_digit_strings_stay_text(tmp_path):
    """A text column of digits (DR4's flags_gspspec) is read as text from Parquet and CSV, nulls as "", never as a
    float that loses its leading zeros (2026-12-03)."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    flags = ["0" * 13 + "1" * 31, None, "2102" + "0" * 40]
    pq.write_table(pa.table({"source_id": pa.array([1, 2, 3]), "flags_gspspec": pa.array(flags)}), tmp_path / "a.parquet")
    got = gm.read_parquet(tmp_path / "a.parquet", reader="pyarrow")["flags_gspspec"]
    assert got.tolist() == [flags[0], "", flags[2]]
    pd.DataFrame({"source_id": [1, 3], "flags_gspspec": [flags[0], flags[2]]}).to_csv(tmp_path / "a.csv", index=False)
    got = gm.read_table(tmp_path / "a.csv")["flags_gspspec"]
    assert got.tolist() == [flags[0], flags[2]]


def _sky_ids(rng, n):
    """n source_ids spread over the sky: random level-8 pixels (DR4's 12 × 4⁸) above random low bits."""
    pix = rng.choice(12 * 4**8, n, replace=False).astype(np.int64)
    return np.sort((pix << 43) + rng.integers(0, 2**30, n))


def _dr4_cells(table, ids, rng, name="t"):
    """A table in DR4's layout for ``ids``: each in its DR4 cell (pyia's), a cell's ids in 1–4 files sorted by
    source_id over two sectors, with a value column and a text one."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from gaia_asteroseismology.observations import gaia_mirror as gm
    for cell, sub in gm.ids_by_region(ids).items():
        for k, chunk in enumerate(np.array_split(sub, min(sub.size, int(rng.integers(1, 5))))):
            d = Path(table) / "data" / f"region={cell}" / f"sector_{k // 2:03d}"
            d.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table({"source_id": pa.array(chunk), "period": pa.array(rng.random(chunk.size)),
                                     "solution_type": pa.array(["EclipsingBinary"] * chunk.size),
                                     "model": pa.array([[0.5, None, 1.5]] * chunk.size)}),   # a list cell a row (DR4's)
                           d / f"{name}_{cell}_{k // 2:03d}_{k:03d}.parquet")


def test_the_files_holding_some_ids_are_found_by_bisection(tmp_path):
    """files_with_ids opens only the files whose footer range holds some of the ids, and reading those (read_ids, or
    read_region with ids) gives exactly the rows a read of every file of the cell, filtered, gives."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from gaia_asteroseismology.observations import gaia_mirror as gm
    rng = np.random.default_rng(3)
    cell = tmp_path / "t" / "data" / "region=000" / "sector_000"
    cell.mkdir(parents=True)
    ids = np.sort(rng.choice(10**6, 4000, replace=False)).astype(np.int64)
    for k, chunk in enumerate(np.array_split(ids, 40)):
        pq.write_table(pa.table({"source_id": pa.array(chunk), "x": pa.array(chunk.astype(float))}),
                       cell / f"t_000_000_{k:03d}.parquet")
    paths = gm.region_files(tmp_path / "t", "000")
    want = np.sort(rng.choice(ids, 7, replace=False))
    opened = []
    real = gm.id_range

    def counted(p, column="source_id"):
        opened.append(p)
        return real(p, column)

    import unittest.mock
    with unittest.mock.patch.object(gm, "id_range", counted):
        hits = gm.files_with_ids(paths, np.append(want, ids.max() + 1))
    assert sorted(np.concatenate(list(hits.values())).tolist()) == want.tolist()
    assert len(hits) <= 7 and len(opened) < 40          # bisection, not a footer per file
    every = gm._concat([gm.read_parquet(p, ["source_id", "x"]) for p in paths], ["source_id", "x"])
    keep = np.isin(every["source_id"], want)
    for got in (gm.read_ids(tmp_path / "t", ["x"], want, region="000"),
                gm.read_region(tmp_path / "t", "000", ["x"], ids=want)):
        o = np.argsort(got["source_id"])
        assert got["source_id"][o].tolist() == every["source_id"][keep].tolist()
        assert got["x"][o].tolist() == every["x"][keep].tolist()


def test_mirror_match_finds_a_catalogues_stars_in_other_tables(tmp_path):
    """mirror-match (study 111): two tables in DR4's layout (cells of Parquet files) and one flat, a catalogue of ids;
    two shards find every listed star's rows and no other, the merge gives one file per table, text kept as text."""
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    from gaia_asteroseismology.observations import gaia_mirror as gm
    from gaia_asteroseismology.tasks.runner import execute
    rng = np.random.default_rng(1)
    sid = _sky_ids(rng, 300)
    tables = {}
    for name in ("vari_eclipsing_binary", "nss_two_body_orbit"):
        keep = sid[rng.random(sid.size) < 0.5]
        _dr4_cells(tmp_path / "mirror" / name, keep, rng, name)
        tables[name] = keep
    assert len(gm.ids_by_region(sid)) > 3                 # the stars span several of DR4's cells
    flat = tmp_path / "mirror" / "alerts" / "data" / "sector_000"      # DR4's flat tables: files under data/
    flat.mkdir(parents=True)
    pq.write_table(pa.table({"source_id": pa.array(sid[:5]), "alert_name": pa.array([f"G{i}" for i in range(5)])}),
                   flat / "alerts.parquet")
    wanted = sid[::3]
    proj = tmp_path / "proj"
    proj.mkdir()
    np.savez(proj / "ids.npz", source_id=wanted)
    opts = {"ids": "ids.npz", "tables": ",".join(str(tmp_path / "mirror" / n) for n in (*tables, "alerts"))}
    for i in range(2):
        execute("mirror-match", run="m", stage="match", index=i, count=2, output_root=proj / "run", options=opts)
    execute("mirror-match-merge", run="m", stage="merge", index=0, count=1, output_root=proj / "run",
            options={"from_stage": "match", "from_count": 2})
    summary = json.loads((proj / "run" / "merge" / "summary.json").read_text())
    for name, keep in tables.items():
        expect = np.intersect1d(keep, wanted)
        with np.load(proj / "run" / "merge" / f"{name}.npz") as f:
            assert sorted(f["source_id"].tolist()) == expect.tolist()
            assert set(f["solution_type"].tolist()) == {"EclipsingBinary"}
            assert set(f["model"].tolist()) == {"[0.5, nan, 1.5]"}   # a missing number reads as nan
        assert summary[name]["stars"] == expect.size
    with np.load(proj / "run" / "merge" / "alerts.npz") as f:
        assert sorted(f["source_id"].tolist()) == np.intersect1d(sid[:5], wanted).tolist()
        assert f["alert_name"].dtype.kind == "U"
    inline = {"source_ids": ",".join(str(x) for x in wanted), "tables": opts["tables"]}    # the ids in the bundle
    execute("mirror-match", run="m", stage="inline", index=0, count=1, output_root=proj / "run", options=inline)
    with np.load(proj / "run" / "inline" / "match_0000.npz") as f:
        name = next(iter(tables))
        assert sorted(f[f"{name}__source_id"].tolist()) == np.intersect1d(tables[name], wanted).tolist()
    few = execute("mirror-match", run="m", stage="few", index=0, count=1, output_root=proj / "run",
                  options={**opts, "max_cells": 1})["result"]                   # the cost check: one cell only
    assert few["cells"] == 1 and few["tables"][next(iter(tables))]["stars"] < summary[next(iter(tables))]["stars"]


def test_t1_ids_keeps_t1_outside_the_held_out_sky(tmp_path):
    """t1-ids (study 129): the thermometer's status-0 stars inside T1's band, less those of the held-out sky."""
    import json

    from gaia_asteroseismology.stars.selection import T1
    from gaia_asteroseismology.tasks.runner import execute
    from gaia_asteroseismology.validation.held_out_sky import held_out_by_sky
    rng = np.random.default_rng(3)
    sid = _sky_ids(rng, 2000)
    ell, tau = rng.uniform(1.5, 4.0, sid.size), np.log10(rng.uniform(3000, 5500, sid.size))
    status = (rng.random(sid.size) < 0.1).astype(int)
    (tmp_path / "proj").mkdir()
    np.savez(tmp_path / "proj" / "thermometer.npz", source_id=sid, status=status, ell=ell, tau=tau)
    execute("t1-ids", run="b", stage="ids", index=0, count=1, output_root=tmp_path / "proj" / "run",
            options={"thermometer": "thermometer.npz", "hold_out_sky": "test"})
    inside = (status == 0) & T1.inside(ell, 10 ** tau)
    expect = np.sort(sid[inside & ~held_out_by_sky(sid, "test")])
    with np.load(tmp_path / "proj" / "run" / "ids" / "ids.npz") as f:
        assert np.array_equal(f["source_id"], expect)
    info = json.loads((tmp_path / "proj" / "run" / "ids" / "summary.json").read_text())
    assert info["held_out"] > 0 and info["kept"] == expect.size


def test_labels_cut_keeps_our_stars_and_the_label_columns(tmp_path):
    """labels-cut on a Parquet file shaped like the RVS/XP labels (2026-12-03): only F's stars, only the numeric
    columns of the prefix, floats as float32, the schema written; a key named for DR3 matched to F's DR3 ids."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from gaia_asteroseismology.tasks.registry import get_task
    n = 50
    sid = np.arange(1000, 1000 + n, dtype=np.int64)
    table = pa.table({"source_id": sid, "rvsxp_teff": np.linspace(3500, 5000, n), "rvsxp_logg": np.full(n, 1.5),
                      "rvsxp_flag_text": [f"f{i}" for i in range(n)], "rvsxp_coeffs": [[1.0, 2.0]] * n,
                      "other": np.zeros(n)})
    pq.write_table(table, tmp_path / "labels.parquet", row_group_size=7)
    (tmp_path / "m").mkdir()
    ours = np.array([1003, 1010, 1049, 5])                       # 5: not in the file
    np.savez(tmp_path / "m" / "precut.npz", source_id=ours, dr3_source_id=ours + 10**6)
    info = get_task("labels-cut").function(_ctx(tmp_path, "cut"), table=str(tmp_path / "labels.parquet"),
                                           ids="m/precut.npz")
    assert info["stars"] == 3 and info["columns"] == ["rvsxp_teff", "rvsxp_logg"]
    with np.load(tmp_path / "run" / "cut" / "labels.npz") as f:
        assert sorted(f["source_id"].tolist()) == [1003, 1010, 1049]
        assert f["rvsxp_teff"].dtype == np.float32 and "other" not in f.files
    schema = json.loads((tmp_path / "run" / "cut" / "schema.json").read_text())
    assert schema["rows"] == n and schema["row_groups"] == 8 and "rvsxp_coeffs" in schema["columns"]
    pq.write_table(table.rename_columns(["dr3_source_id", *table.column_names[1:]]), tmp_path / "dr3.parquet")
    np.savez(tmp_path / "m" / "precut.npz", source_id=ours + 10**6, dr3_source_id=ours)
    info = get_task("labels-cut").function(_ctx(tmp_path, "cut3"), table=str(tmp_path / "dr3.parquet"),
                                           ids="m/precut.npz", columns="rvsxp_teff")
    assert info["key"] == "dr3_source_id" and info["stars"] == 3


def test_the_merge_stores_an_oversize_text_column_ragged(tmp_path, monkeypatch):
    """A text column wider than ``RAGGED_BYTES`` at fixed width is stored as UTF-8 bytes and offsets (DR4's orbit
    ``correlations``: out of memory at 32 GB, 2026-12-06); ``gaia_mirror.text_column`` reads it back, a shard without
    the column gives "nan" cells, short columns stay plain."""
    import json

    from gaia_asteroseismology.observations import gaia_mirror as gm
    from gaia_asteroseismology.tasks import dr4_mirror
    from gaia_asteroseismology.tasks.runner import execute
    monkeypatch.setattr(dr4_mirror, "RAGGED_BYTES", 1000)
    stage = tmp_path / "run" / "orbits"
    stage.mkdir(parents=True)
    cells = [["a", "é" * 300, "b"], ["cc"], ["d", "e"]]
    for i, c in enumerate(cells):
        arrays = {"T__source_id": np.arange(len(c)) + 10 * i, "T__name": np.array([f"s{i}"] * len(c))}
        if i != 1:
            arrays["T__corr"] = np.array(c)
        np.savez(stage / f"match_{i:04d}.npz", **arrays)
        (stage / f"summary_{i:04d}.json").write_text("{}")
    execute("mirror-match-merge", run="r", stage="merge", index=0, count=1, output_root=tmp_path / "run",
            options={"from_stage": "orbits", "from_count": 3})
    with np.load(tmp_path / "run" / "merge" / "T.npz") as f:
        assert "corr" not in f.files and "corr__utf8" in f.files and "name" in f.files
        assert gm.text_column(f, "corr").tolist() == ["a", "é" * 300, "b", "nan", "d", "e"]
        assert gm.text_column(f, "name").tolist() == ["s0"] * 3 + ["s1"] + ["s2"] * 2
        assert f["source_id"].tolist() == [0, 1, 2, 10, 20, 21]
    s = json.loads((tmp_path / "run" / "merge" / "summary.json").read_text())
    assert s["T"] == {"rows": 6, "stars": 6, "ragged": ["corr"]}
