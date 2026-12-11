"""The guards against DR3-era assumptions on DR4 data (design/dr4_assumptions.md): the DR4 reader refuses a missing,
misshapen or masked flag column (rows A1, A2); a DR4 file records its release and the Gaia DR4 photometric system,
whose unknown zero points make any magnitude or jansky conversion raise while fluxes pass (B1, B2)."""
import numpy as np
import pytest

from gaia_asteroseismology.observations import gaia_epochs as ge
from gaia_asteroseismology.observations.photometric_systems import GAIA_DR3, GAIA_DR4


def dr4_cols(n=4):
    cols = {"source_id": np.arange(n), "transit_id": np.zeros(n, np.int64), "g_n_obs": np.full(n, 9),
            "transit_acq_flags": np.full(n, 1 << 13), "transit_proc_flags": np.zeros(n, int),
            "phot_ccd_proc_flags": np.zeros((n, 12), int), "xp_ccd_info_flags": np.zeros((n, 2), int)}
    for b in ("g", "bp", "rp"):
        cols[f"{b}_obs_time"] = np.arange(n, dtype=float)
        cols[f"{b}_flux"], cols[f"{b}_flux_error"] = np.full(n, 100.0), np.full(n, 1.0)
    return cols


@pytest.mark.parametrize("name", sorted(ge.DR4_FLAG_COLUMNS))
def test_a_missing_flag_column_raises(name):
    cols = dr4_cols()
    del cols[name]
    with pytest.raises(KeyError, match=name):
        ge.epoch_rows(cols, "DR4")


def test_a_misshapen_flag_column_raises():
    cols = dr4_cols()
    cols["phot_ccd_proc_flags"] = np.zeros((4, 10), int)
    with pytest.raises(ValueError, match="phot_ccd_proc_flags"):
        ge.epoch_rows(cols, "DR4")


def test_a_masked_flag_raises_through_the_table_reader():
    from astropy.table import MaskedColumn, Table
    cols = dr4_cols()
    t = Table({k: v for k, v in cols.items()})
    t["transit_proc_flags"] = MaskedColumn(np.zeros(4, np.uint16), mask=[False, True, False, False])
    with pytest.raises(ValueError, match="masked"):
        ge.epoch_rows(ge.as_columns(t), "DR4")


def test_clean_columns_still_read():
    rows = ge.epoch_rows(dr4_cols(), "DR4")
    assert len(rows["time"]) == 12 and not np.any(rows["flag"])


def test_dr4_zero_points_raise_and_dr3_s_do_not():
    assert np.isfinite(GAIA_DR3.zero_point("G"))
    with pytest.raises(ValueError, match="not filled in"):
        GAIA_DR4.zero_point("G")


def test_a_dr4_file_records_its_release_and_reads_in_flux(tmp_path):
    import h5py

    from gaia_asteroseismology.observations.hdf5_files import read_lightcurves
    from gaia_asteroseismology.observations.unit_conversions import Unit
    cols = dr4_cols()
    rows = ge.epoch_rows(cols, "DR4")
    src = {"source_id": np.arange(4), "ra": np.zeros(4), "dec": np.zeros(4)}
    path = ge.write_exchange_file(tmp_path / "x.h5", src, rows, release="DR4", allow_no_scan_angle=True)
    with h5py.File(path) as f:
        assert f.attrs["gaia_release"] == "DR4" and f.attrs["photometric_system"] == "Gaia DR4"
    lcs = read_lightcurves(path)                                           # fluxes need no zero point
    assert len(lcs.lightcurves) == 4 and lcs.lightcurves.system is GAIA_DR4
    with pytest.raises(ValueError, match="not filled in"):
        read_lightcurves(path, unit=Unit.vega_mag)


def test_dr3_rows_behave_as_before_with_a_masked_count():
    from astropy.table import MaskedColumn, Table
    n = 3
    cols = {"source_id": np.arange(n), "transit_id": np.zeros(n, np.int64),
            "g_transit_time": np.arange(n, dtype=float), "g_transit_flux": np.full(n, 100.0),
            "g_transit_flux_error": np.full(n, 1.0)}
    for b in ("bp", "rp"):
        cols[f"{b}_obs_time"], cols[f"{b}_flux"], cols[f"{b}_flux_error"] = (np.arange(n, dtype=float),
                                                                           np.full(n, 100.0), np.full(n, 1.0))
    t = Table(cols)
    t["g_transit_n_obs"] = MaskedColumn(np.array([9, 9, 9], np.uint8), mask=[False, True, False])
    rows = ge.epoch_rows(ge.as_columns(t), "DR3")                          # no DR4 flag columns needed
    g = rows["band"] == 0
    assert (rows["flag"][g] & 1).tolist() == [0, 1, 0]                     # masked count: unusable, as before


def test_the_pipeline_refuses_real_epochs_with_the_neutral_instrument(tmp_path):
    from gaia_asteroseismology.tasks.pipeline import refuse_neutral_on_real_data
    rows = ge.epoch_rows(dr4_cols(), "DR4")
    src = {"source_id": np.arange(4), "ra": np.zeros(4), "dec": np.zeros(4)}
    path = ge.write_exchange_file(tmp_path / "x.h5", src, rows, release="DR3")
    with pytest.raises(ValueError, match="neutral"):
        refuse_neutral_on_real_data(path)
    refuse_neutral_on_real_data(path, allow=True)
    # the stage reads clean files: the release must survive the clean step (audit D1)
    from gaia_asteroseismology.observations.hdf5_files import read_lightcurves, write_clean
    clean = write_clean(tmp_path / "clean.h5", read_lightcurves(path), producer="test")
    with pytest.raises(ValueError, match="neutral"):
        refuse_neutral_on_real_data(clean)


def test_the_crossmatch_uses_a_table_s_reference_epoch():
    from gaia_asteroseismology.observations.infrared import crossmatch
    # a star moving 1″/yr in declination: at its own epoch (2010.5589, the catalogue's) no propagation is needed
    gaia = {"ra": np.array([10.0]), "dec": np.array([0.0]), "pmra": np.array([0.0]), "pmdec": np.array([1000.0]),
            "ref_epoch": np.array([2010.5589])}
    cat = {"ra": np.array([10.0]), "dec": np.array([0.0])}
    assert crossmatch(gaia, cat)["index"][0] == 0
    del gaia["ref_epoch"]                                                   # from 2016.0: 5.4″ away, no match
    assert crossmatch(gaia, cat)["index"][0] == -1


def test_dr3_to_dr4_identity_keeps_only_unambiguous_stars():
    from gaia_asteroseismology.observations.source_identity import map_dr3_to_dr4, rekey
    # DR3 stars: 1 same, 2 changed (→ 20), 3 ambiguous (→ 30, 31), 4 and 5 both claim DR4 40 (conflict), 6 none,
    # 7 only an improbable neighbour
    nb = {"source_id": np.array([1, 20, 30, 31, 40, 40, 70]),
          "dr3_source_id": np.array([1, 2, 3, 3, 4, 5, 7]),
          "probable_match": np.array([True, True, True, True, True, True, False])}
    m = map_dr3_to_dr4([1, 2, 3, 4, 5, 6, 7], nb)
    assert m["status"].tolist() == ["same", "changed", "ambiguous", "conflict", "conflict", "none", "none"]
    assert m["dr4_source_id"].tolist() == [1, 20, -1, -1, -1, -1, -1]
    assert m["counts"] == {"same": 1, "changed": 1, "ambiguous": 1, "conflict": 2, "none": 2}
    table = {"source_id": np.array([1, 2, 3, 6]), "a0": np.array([0.1, 0.2, 0.3, 0.6])}
    out, counts = rekey(table, nb)
    assert out["source_id"].tolist() == [1, 20] and out["dr3_source_id"].tolist() == [1, 2]
    assert out["a0"].tolist() == [0.1, 0.2] and counts["none"] == 1
    with pytest.raises(KeyError, match="probable_match"):
        map_dr3_to_dr4([1], {"source_id": np.array([1]), "dr3_source_id": np.array([1])})


def test_dr4_rows_keep_the_af_window_class_and_dr3_rows_have_none(tmp_path):
    from gaia_asteroseismology.observations.hdf5_files import read_lightcurves
    cols = dr4_cols()
    cols["transit_acq_flags"] = np.array([0, 1 << 4, (1 << 4) | (1 << 13), 0b1110000])   # bits 4–6: the window field
    rows = ge.epoch_rows(cols, "DR4")
    assert rows["af_window"].dtype == np.int8 and len(rows["af_window"]) == len(rows["band"])
    for b in (0, 1, 2):                                                    # the transit's value on G, BP and RP rows
        assert rows["af_window"][rows["band"] == b].tolist() == [0, 1, 1, 7]
    src = {"source_id": np.arange(4), "ra": np.zeros(4), "dec": np.zeros(4)}
    path = ge.write_exchange_file(tmp_path / "x.h5", src, rows, release="DR4", allow_no_scan_angle=True)
    lcf = read_lightcurves(path)
    assert sorted(np.asarray(lcf.extra_columns["af_window"]).tolist()) == sorted(rows["af_window"].tolist())
    lcs = lcf.lightcurves                                                 # each star's epochs carry it, row by row
    for k in range(len(lcs)):
        assert np.array_equal(lcs[k].epochs.window, np.asarray(lcf.extra_columns["af_window"])[lcs.rows(k)])
    assert lcs.take([1, 0]).window is not None and lcs.to("relative_flux")[0].epochs.window is not None
    from gaia_asteroseismology.observations.hdf5_files import gather_stars, write_clean
    picked = gather_stars([(path, [3, 1])])                               # the pilot's copy keeps each row's window
    aw = np.asarray(picked.extra_columns["af_window"])
    for k, j in enumerate((3, 1)):
        assert np.array_equal(aw[picked.lightcurves.rows(k)], lcs[j].epochs.window)
    write_clean(tmp_path / "p.h5", picked, producer="test")
    from gaia_asteroseismology.tasks.pipeline import refuse_no_window
    refuse_no_window(tmp_path / "p.h5")                                   # the stage takes it
    n = 3
    dr3 = {"source_id": np.arange(n), "transit_id": np.zeros(n, np.int64), "g_transit_time": np.arange(n, dtype=float),
           "g_transit_flux": np.full(n, 100.0), "g_transit_flux_error": np.full(n, 1.0)}
    for b in ("bp", "rp"):
        dr3[f"{b}_obs_time"], dr3[f"{b}_flux"], dr3[f"{b}_flux_error"] = (np.arange(n, dtype=float),
                                                                       np.full(n, 100.0), np.full(n, 1.0))
    assert "af_window" not in ge.epoch_rows(dr3, "DR3")


def test_the_stage_refuses_dr4_files_without_the_af_window(tmp_path):
    """``pipeline.refuse_no_window``: DR4 epochs without each row's AF window field (cleaned before 2026-12-10) are
    refused unless allowed; with it, or for DR3 or simulated files, nothing is raised."""
    from gaia_asteroseismology.tasks.pipeline import refuse_no_window
    rows = ge.epoch_rows(dr4_cols(), "DR4")
    src = {"source_id": np.arange(4), "ra": np.zeros(4), "dec": np.zeros(4)}
    good = ge.write_exchange_file(tmp_path / "w.h5", src, rows, release="DR4", allow_no_scan_angle=True)
    old = ge.write_exchange_file(tmp_path / "o.h5", src, {k: v for k, v in rows.items() if k != "af_window"},
                                 release="DR4", allow_no_scan_angle=True)
    refuse_no_window(good)
    with pytest.raises(ValueError, match="AF window"):
        refuse_no_window(old)
    refuse_no_window(old, allow=True)
