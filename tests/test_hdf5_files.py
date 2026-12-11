"""Reading and writing the data-contract files (design M3, D2–D5, D8)."""
import h5py
import numpy as np
import pytest
from astropy.time import Time
from file_helpers import lightcurve_tables, write_exchange

from gaia_asteroseismology.conventions import TIME_REFERENCE_JD, microhertz_to_per_day
from gaia_asteroseismology.observations import hdf5_files as io
from gaia_asteroseismology.observations.file_validation import validate


def messy(tmp_path, name="raw.h5", seed=0, **attrs):
    """An exchange file with rows in random order, a few bad rows, extras and an empty star."""
    sources, rows = lightcurve_tables(n_star=4, n=25, seed=seed)
    rows["value"][[0, 1]] = np.nan
    rows["error"][2] = 0.0
    rows["transit_id"] = np.arange(rows["band"].size) + 100
    rows["psi"] = np.linspace(0, 3, rows["band"].size)
    rows["fov"] = np.where(np.arange(rows["band"].size) % 2, 1, 2).astype(np.int8)
    rows["airmass"] = np.arange(rows["band"].size) * 0.5
    sources["label"] = np.array(["a", "b", "c", "d"], object)
    sources["Teff"] = np.array([4500.0, np.nan, 4600.0, 4700.0])
    sources = {k: np.append(v, {"label": "e", "Teff": np.nan}.get(k, 7 if k == "source_id" else 1.0))
               for k, v in sources.items()}
    return write_exchange(tmp_path / name, sources, rows, **attrs), sources, rows


def same(a, b):
    """Two LightCurveFiles hold the same clean data."""
    la, lb = a.lightcurves, b.lightcurves
    np.testing.assert_array_equal(la.source_id, lb.source_id)
    np.testing.assert_array_equal(la.count, lb.count)
    for c in ("time", "value", "error", "band", "transit_id", "fov", "psi", "flag"):
        np.testing.assert_array_equal(getattr(la, c), getattr(lb, c), err_msg=c)
    np.testing.assert_array_equal(la.f_ref, lb.f_ref)
    assert la.unit is lb.unit
    same_sources(a.sources, b.sources)


def same_sources(a, b):
    """Sources equal field by field, NaN equal to NaN."""
    assert len(a) == len(b)
    for sa, sb in zip(a, b, strict=True):
        ra, rb = sa.to_record(), sb.to_record()
        assert ra.keys() == rb.keys()
        for k in ra:
            assert ra[k] == rb[k] or (ra[k] != ra[k] and rb[k] != rb[k]), k


def test_read_exchange_cleans_and_converts(tmp_path):
    path, sources, rows = messy(tmp_path)
    lcf = io.read_lightcurves(path)
    lcs = lcf.lightcurves
    assert len(lcs) == 4 and lcs.n_rows == rows["band"].size - 3
    assert lcf.cleaning.dropped_row.tolist() == [0, 1, 2]
    np.testing.assert_array_equal(lcf.cleaning.emptied_source_id, [7])
    assert lcf.cleaning.source_sha256 == io.sha256(path)
    np.testing.assert_array_equal(lcs.value, rows["value"][lcf.cleaning.raw_row])
    np.testing.assert_array_equal(lcf.extra_columns["airmass"],
                                  rows["airmass"][lcf.cleaning.raw_row])
    assert lcs.has_scan_angle
    assert [s.extra["label"] for s in lcf.sources] == ["a", "b", "c", "d"]
    assert lcf.sources[1].has("Teff") is False and lcf.sources[0].Teff == 4500.0


def test_interleaved_reads_like_sorted(tmp_path):
    path, sources, rows = messy(tmp_path)
    order = np.lexsort((rows["time"], rows["source_id"]))
    sorted_path = write_exchange(tmp_path / "sorted.h5", sources,
                                 {k: v[order] for k, v in rows.items()})
    a, b = io.read_lightcurves(path), io.read_lightcurves(sorted_path)
    same(a, b)
    np.testing.assert_array_equal(order[b.cleaning.raw_row], a.cleaning.raw_row)


def test_clean_file_round_trip_and_slices(tmp_path):
    path, *_ = messy(tmp_path)
    lcf = io.read_lightcurves(path)
    clean_path = io.write_clean(tmp_path / "clean.h5", lcf, producer="tests")
    assert validate(clean_path).ok
    back = io.read_lightcurves(clean_path)
    same(lcf, back)
    np.testing.assert_array_equal(back.cleaning.raw_row, lcf.cleaning.raw_row)
    np.testing.assert_array_equal(back.cleaning.dropped_reason, lcf.cleaning.dropped_reason)
    np.testing.assert_array_equal(back.extra_columns["airmass"], lcf.extra_columns["airmass"])
    part = io.read_lightcurves(clean_path, stars=slice(1, 3))
    ref = lcf.lightcurves
    np.testing.assert_array_equal(part.lightcurves.source_id, ref.source_id[1:3])
    np.testing.assert_array_equal(part.lightcurves.value,
                                  ref.value[ref.start[1]:ref.start[2] + ref.count[2]])
    same_sources(part.sources, lcf.sources[1:3])
    with pytest.raises(ValueError, match="clean-layout"):
        io.read_lightcurves(path, stars=slice(0, 1))


def test_write_exchange_round_trip(tmp_path):
    path, *_ = messy(tmp_path)
    lcf = io.read_lightcurves(path)
    out = io.write_exchange(tmp_path / "ours.h5", lcf.lightcurves, lcf.sources, producer="tests")
    same(lcf, io.read_lightcurves(out))


def test_measurement_identity_preserved(tmp_path):
    path, _, rows = messy(tmp_path)
    lcf = io.read_lightcurves(path)
    lcs = lcf.lightcurves
    key = set(zip(np.repeat(lcs.source_id, lcs.count).tolist(), lcs.transit_id.tolist(),
                  lcs.band.tolist(), strict=True))
    raw = lcf.cleaning.raw_row
    assert key == set(zip(rows["source_id"][raw].tolist(), rows["transit_id"][raw].tolist(),
                          rows["band"][raw].tolist(), strict=True))


def test_tdb_and_bjd_origin_read_to_the_same_tcb_times(tmp_path):
    path, sources, rows = messy(tmp_path)
    tdb = Time(TIME_REFERENCE_JD + rows["time"], format="jd", scale="tcb").tdb
    bjd = {**rows, "time": tdb.jd1 + tdb.jd2}
    other = write_exchange(tmp_path / "bjd.h5", sources, bjd, time_scale="TDB",
                           time_reference_jd=0.0)
    a, b = io.read_lightcurves(path), io.read_lightcurves(other)
    np.testing.assert_allclose(b.lightcurves.time, a.lightcurves.time, rtol=0, atol=2e-9)
    assert b.attrs["time_scale"] == "TCB" and b.attrs["time_reference_jd"] == TIME_REFERENCE_JD


def test_units_convert_on_read(tmp_path):
    path, *_ = messy(tmp_path)
    lcf = io.read_lightcurves(path)
    for unit in ("vega_mag", "relative_flux"):
        converted = lcf.lightcurves.to(unit)
        p = io.write_exchange(tmp_path / f"{unit}.h5", converted, lcf.sources, producer="tests")
        back = io.read_lightcurves(p)
        assert back.lightcurves.unit.value == unit
        if unit == "relative_flux":
            np.testing.assert_array_equal(back.lightcurves.f_ref, converted.f_ref)
        flux = io.read_lightcurves(p, unit="gaia_flux").lightcurves
        np.testing.assert_allclose(flux.value, lcf.lightcurves.value, rtol=1e-12)
        np.testing.assert_allclose(flux.error, lcf.lightcurves.error, rtol=1e-6)


def test_invalid_file_raises_with_report(tmp_path):
    path = write_exchange(tmp_path / "bad.h5", unit="counts")
    with pytest.raises(io.InvalidFileError, match="attribute unit is 'counts'") as info:
        io.read_lightcurves(path)
    assert not info.value.report.ok


def test_truth_and_estimates_round_trip_in_microhertz(tmp_path):
    numax = microhertz_to_per_day(np.array([30.0, np.nan, 12.5]))
    p = io.write_truth(tmp_path / "truth.h5",
                       dict(source_id=np.arange(3), numax=numax, dnu=numax * 0.1,
                            variability_class=np.array(["solar_like", "constant", "solar_like"]),
                            amplitude=np.ones(3)),
                       lightcurve_sha256="abc", producer="tests",
                       outlier_rows=dict(row=np.array([4, 9]),
                                         outlier_type=np.array(["jump", "spike"])))
    with h5py.File(p) as h5:
        np.testing.assert_allclose(h5["truth/numax"][()], [30.0, np.nan, 12.5])
        assert h5["truth/numax"].attrs["units"] == "uHz"
    t = io.read_truth(p)
    np.testing.assert_allclose(t["truth"]["numax"], numax)
    assert t["truth"]["variability_class"].tolist() == ["solar_like", "constant", "solar_like"]
    assert t["truth_rows"]["outlier_type"].tolist() == ["jump", "spike"]
    assert t.attrs["lightcurve_sha256"] == "abc"

    nan = np.full(2, np.nan)
    est = dict(source_id=np.arange(2), detected=np.array([True, False]),
               log_bayes_factor=np.array([5.0, 0.0]), numax=numax[[0, 1]],
               numax_lo=numax[[0, 1]] * 0.95, numax_hi=numax[[0, 1]] * 1.05,
               dnu=nan, dnu_lo=nan, dnu_hi=nan, n_rows_used=np.array([70, 0]))
    e = io.read_estimates(io.write_estimates(tmp_path / "est.h5", est, lightcurve_sha256="abc",
                                             pipeline_version="deadbeef"))
    np.testing.assert_allclose(e["estimates"]["numax_hi"], est["numax_hi"])
    assert e["estimates"]["detected"].dtype == bool
    with pytest.raises(ValueError, match="expected 'truth'"):
        io.read_truth(tmp_path / "est.h5")


def test_writers_refuse_invalid_output(tmp_path):
    with pytest.raises(io.InvalidFileError, match="variability_class"):
        io.write_truth(tmp_path / "t.h5", dict(source_id=np.arange(2)), lightcurve_sha256="x")


def _twice(rows, i, j, err_i, err_j):
    """Rows i and j made one transit read twice: j takes i's star, band and time, the two errors given."""
    for k in ("source_id", "band", "time"):
        rows[k][j] = rows[k][i]
    rows["error"][i], rows["error"][j] = err_i, err_j


def test_a_transit_read_twice_keeps_its_smaller_error(tmp_path):
    """Rule 6 (``cleaning.same_time``): two rows of one star, band and time (two transit ids), the smaller error kept,
    the other listed as ``same_time`` with its raw row; the rows, counts and extras stay aligned."""
    path, sources, rows = messy(tmp_path)
    base = io.read_lightcurves(path)
    _twice(rows, 10, 11, 0.02, 0.01)                          # the second row the better: it stays
    _twice(rows, 30, 31, 0.01, 0.03)
    lcf = io.read_lightcurves(write_exchange(tmp_path / "twice.h5", sources, rows))
    lcs = lcf.lightcurves
    assert lcs.n_rows == base.lightcurves.n_rows - 2
    code = next(c for c, name in io.REASONS.items() if name == "same_time")
    assert sorted(lcf.cleaning.dropped_row[lcf.cleaning.dropped_reason == code].tolist()) == [10, 31]
    assert 11 in lcf.cleaning.raw_row and 30 in lcf.cleaning.raw_row
    np.testing.assert_array_equal(lcs.value, rows["value"][lcf.cleaning.raw_row])
    np.testing.assert_array_equal(lcf.extra_columns["airmass"], rows["airmass"][lcf.cleaning.raw_row])
    np.testing.assert_array_equal(lcs.start, np.r_[0, np.cumsum(lcs.count)[:-1]])
    key = np.stack([np.repeat(lcs.source_id, lcs.count), lcs.band, lcs.time])
    assert np.unique(key, axis=1).shape[1] == lcs.n_rows


def test_a_clean_file_written_before_the_rule_reads_with_it(tmp_path):
    """A clean file holding a transit twice (cleaned before rule 6) reads with one row, whole or by slice."""
    path, *_ = messy(tmp_path)
    clean_path = io.write_clean(tmp_path / "clean.h5", io.read_lightcurves(path), producer="tests")
    with h5py.File(clean_path, "r+") as f:
        t, e = f["lightcurves/time"], f["lightcurves/error"]
        start = f["sources/start"][:]
        i = int(start[1]) + 2                                  # star 1's third and fourth rows, same band made
        f["lightcurves/band"][i + 1] = f["lightcurves/band"][i]
        t[i + 1] = t[i]
        e[i], e[i + 1] = 0.05, 0.01
        kept_raw = int(f["lightcurves/raw_row"][i + 1])
    whole = io.read_lightcurves(clean_path)
    part = io.read_lightcurves(clean_path, stars=slice(1, 3))
    for lcf in (whole, part):
        assert kept_raw in lcf.cleaning.raw_row
        assert lcf.cleaning.dropped_reason[-1] == next(c for c, n in io.REASONS.items() if n == "same_time")
    assert whole.lightcurves.count[1] == part.lightcurves.count[0]
