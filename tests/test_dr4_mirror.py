"""DR4's sample from a Gaia mirror (``observations.gaia_mirror``, ``tasks.dr4_mirror``; study 102), on a synthetic
mirror: bulk files over two HEALPix ranges, gaia_source, astrophysical parameters, the DR3 neighbourhood, epoch
photometry per source in one file (DR3's layout, arrays as CSV strings) and per transit in the other (DR4's data model),
and the commanded scan law. The check finds every column; the extract selects the list (query cuts, the pre-cut) and the
thinned quiet stars and takes their epochs; the merge writes the campaign's files; the scan law keeps one sample in ten
minutes; and ``epochs-to-clean`` turns the mirror's batches into clean files holding the pre-cut stars' rows."""
import json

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
    rows = {k: v[np.isin(rows["source_id"], src["source_id"])] for k, v in rows.items()}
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
    assert ex["gaia_source"] == "/mnt/gaia/dr4/gaia_source" and ex["epochs"] == "/mnt/other/epochs"
    assert ex["zero_point"] == s.ZERO_POINT and r.stages[0].resources["partition"] == "genx"
    assert all(st.resources["cpus_per_task"] == 1 for st in r.stages) and len(r.stages) <= 50
    validate_run(r)
    check = s.run(env={**env, "GAIA_DR4_MIRROR_STEP": "check"})
    assert check.name == s.CHECK_NAME and check.stages[0].config["scan_law"] == "/mnt/gaia/dr4/commanded_scan_law"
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
