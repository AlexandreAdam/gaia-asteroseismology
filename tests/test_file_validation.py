"""Structural checks and the CLI (design M3, D8 step 1)."""
import h5py
import numpy as np
import pytest
from file_helpers import STR, lightcurve_tables, write_exchange, write_tables

from gaia_asteroseismology.observations.file_validation import main, validate


def messages(report):
    return [str(i) for i in report.issues]


def test_valid_exchange_file(tmp_path):
    r = validate(write_exchange(tmp_path / "ok.h5"))
    assert r.ok and not r.issues, r


def edit_rows(fn):
    def make(tmp_path):
        sources, rows = lightcurve_tables()
        fn(sources, rows)
        return write_exchange(tmp_path / "f.h5", sources, rows)
    return make


def edit_attrs(**attrs):
    return lambda tmp_path: write_exchange(tmp_path / "f.h5", **attrs)


def drop_attr(name):
    def make(tmp_path):
        p = write_exchange(tmp_path / "f.h5")
        with h5py.File(p, "a") as h5:
            del h5.attrs[name]
        return p
    return make


def drop_column(group, name):
    def make(tmp_path):
        p = write_exchange(tmp_path / "f.h5")
        with h5py.File(p, "a") as h5:
            del h5[group][name]
        return p
    return make


GALLERY = {
    "no file_kind": (drop_attr("file_kind"), "ERROR   /: no file_kind attribute."),
    "bad file_kind": (edit_attrs(file_kind="spectra"), "ERROR   /: file_kind is 'spectra'."),
    "missing unit": (drop_attr("unit"), "ERROR   /: required attribute unit is missing"),
    "bad unit": (edit_attrs(unit="counts"), "ERROR   /: attribute unit is 'counts'."),
    "bad time scale": (edit_attrs(time_scale="UTC"), "ERROR   /: attribute time_scale is 'UTC'."),
    "new schema": (edit_attrs(schema_version=2), "ERROR   /: schema_version is 2;"),
    "string version": (edit_attrs(schema_version="1"),
                       "ERROR   /: attribute schema_version should be a integer"),
    "nan reference": (edit_attrs(time_reference_jd=np.nan),
                      "ERROR   /: attribute time_reference_jd is not finite."),
    "missing time": (drop_column("lightcurves", "time"),
                     "ERROR   /lightcurves/time: required column is missing."),
    "missing ra": (drop_column("sources", "ra"), "ERROR   /sources/ra: required column is missing."),
    "float32 time": (edit_rows(lambda s, r: r.__setitem__("time", r["time"].astype(np.float32))),
                     "ERROR   /lightcurves/time: has dtype float32, expected kind float64."),
    "float band": (edit_rows(lambda s, r: r.__setitem__("band", r["band"].astype(float))),
                   "ERROR   /lightcurves/band: has dtype float64, expected kind integer."),
    "short column": (edit_rows(lambda s, r: r.__setitem__("error", r["error"][:-1])),
                     "ERROR   /lightcurves: columns have different lengths"),
    "bad band": (edit_rows(lambda s, r: r["band"].__setitem__(0, 7)),
                 "ERROR   /lightcurves/band: 1 rows have codes other than 0, 1, 2"),
    "bad fov": (edit_rows(lambda s, r: r.__setitem__("fov", np.full(r["band"].size, 3, np.int8))),
                "ERROR   /lightcurves/fov: 60 rows have codes other than 1, 2, −1."),
    "unknown star": (edit_rows(lambda s, r: r["source_id"].__setitem__(0, 1)),
                     "ERROR   /lightcurves/source_id: 1 stars have rows but are not in /sources"),
    "duplicate star": (edit_rows(lambda s, r: s["source_id"].__setitem__(1, s["source_id"][0])),
                       "ERROR   /sources: 1 rows repeat the key (source_id)."),
    "bad ra": (edit_rows(lambda s, r: s["ra"].__setitem__(0, 360.0)),
               "ERROR   /sources/ra: 1 values outside [0, 360) deg"),
    "bad dec": (edit_rows(lambda s, r: s["dec"].__setitem__(0, np.nan)),
                "ERROR   /sources/dec: 1 values outside [−90, 90] deg"),
    "wrong units attr": (None, "ERROR   /sources/ra: units attribute is 'rad', expected 'deg'."),
    "relative without f_ref": (edit_attrs(unit="relative_flux"),
                               "ERROR   /sources: f_ref_G, f_ref_BP, f_ref_RP required when unit = relative_flux"),
    "half offsets": (edit_rows(lambda s, r: s.__setitem__("start", np.zeros(3, np.int64))),
                     "ERROR   /sources: start and count must be given together."),
    "wrong offsets": (edit_rows(lambda s, r: (s.__setitem__("start", np.array([0, 20, 40])),
                                              s.__setitem__("count", np.array([20, 20, 20])))),
                      "ERROR   /sources: start/count do not match the source_id of the rows."),
}


def units_attr(tmp_path):
    p = write_exchange(tmp_path / "f.h5")
    with h5py.File(p, "a") as h5:
        h5["sources/ra"].attrs["units"] = "rad"
    return p


GALLERY["wrong units attr"] = (units_attr, GALLERY["wrong units attr"][1])


@pytest.mark.parametrize("case", GALLERY)
def test_each_defect_gives_exactly_its_message(case, tmp_path):
    make, expected = GALLERY[case]
    r = validate(make(tmp_path))
    assert not r.ok
    assert len(r.errors) == 1, messages(r)
    assert str(r.errors[0]).startswith(expected), str(r.errors[0])
    assert "Fix:" in str(r.errors[0]) or case == "no file_kind"


def test_row_problems_are_warnings(tmp_path):
    sources, rows = lightcurve_tables()
    rows["value"][:2] = np.nan
    rows["error"][5] = 0.0
    rows["flag"] = np.zeros(rows["band"].size, np.uint16)
    rows["flag"][7] = 1
    sources["source_id"] = np.append(sources["source_id"], 99)
    sources["ra"] = np.append(sources["ra"], 1.0)
    sources["dec"] = np.append(sources["dec"], 1.0)
    r = validate(write_exchange(tmp_path / "f.h5", sources, rows))
    assert r.ok, r
    text = "\n".join(messages(r))
    assert "2 rows will be dropped by the clean-up (nonfinite)" in text
    assert "1 rows will be dropped by the clean-up (nonpositive_error)" in text
    assert "1 rows will be dropped by the clean-up (flagged_unusable)" in text
    assert "1 stars have no rows" in text


def test_extra_columns_and_attributes_allowed(tmp_path):
    sources, rows = lightcurve_tables()
    sources["my_label"] = np.array(["a", "b", "c"], object)
    rows["airmass"] = np.ones(rows["band"].size)
    r = validate(write_exchange(tmp_path / "f.h5", sources, rows, my_note="hello"))
    assert r.ok and not r.issues, r


def test_narrow_types_and_bjd_origin_allowed(tmp_path):
    sources, rows = lightcurve_tables()
    rows["value"] = rows["value"].astype(np.float32)
    rows["source_id"] = rows["source_id"].astype(np.int32)
    sources["source_id"] = sources["source_id"].astype(np.uint32)
    rows["time"] = rows["time"] + 2455197.5
    r = validate(write_exchange(tmp_path / "f.h5", sources, rows, time_reference_jd=0,
                                time_scale="TDB"))
    assert r.ok and not r.issues, r


def test_not_hdf5(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("source_id,time\n")
    r = validate(p)
    assert not r.ok and "cannot open as HDF5" in str(r.errors[0])


def test_truth_and_estimates(tmp_path):
    truth = write_tables(tmp_path / "t.h5",
                         dict(file_kind="truth", schema_version=1, lightcurve_sha256="ab"),
                         {"truth": dict(source_id=np.arange(3),
                                        variability_class=np.array(["solar_like"] * 3, object),
                                        numax=np.array([30.0, np.nan, -1.0]))})
    r = validate(truth)
    assert [str(i)[:30] for i in r.issues] == ["ERROR   /truth/numax: 1 values"]
    nan = np.full(2, np.nan)
    est = dict(source_id=np.arange(2), detected=np.array([True, False]),
               log_bayes_factor=np.array([5.0, 0.1]), numax=np.array([30.0, np.nan]),
               numax_lo=np.array([29.0, np.nan]), numax_hi=np.array([29.5, np.nan]),
               dnu=nan, dnu_lo=nan, dnu_hi=nan, n_rows_used=np.array([60, 0]))
    r = validate(write_tables(tmp_path / "e.h5",
                              dict(file_kind="estimates", schema_version=1,
                                   lightcurve_sha256="ab", pipeline_version="abc"),
                              {"estimates": est}))
    assert len(r.issues) == 1
    assert str(r.issues[0]).startswith("ERROR   /estimates/numax: 1 rows where numax_lo")


def test_cli(tmp_path, capsys):
    ok = write_exchange(tmp_path / "ok.h5")
    bad = write_exchange(tmp_path / "bad.h5", unit="counts")
    assert main(["validate", str(ok)]) == 0
    assert main(["validate", str(ok), str(bad)]) == 1
    out = capsys.readouterr().out
    assert "ok.h5: valid" in out and "bad.h5: INVALID (1 errors" in out
    assert STR is not None
