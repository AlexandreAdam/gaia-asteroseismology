"""What catalogues already know about a list of sources (``observations.known_variables``; study 113), offline: the
archive and XMatch replaced by fakes."""
import numpy as np
import pytest
from astropy.table import Table

from gaia_asteroseismology.observations import known_variables as kv

IDS = np.array([5, 1, 3, 4, 2], np.int64)


def test_the_dr3_rows_come_chunk_by_chunk_and_keep_the_ids_exact():
    asked = []
    big = 4_000_000_000_000_000_123                                  # 19 digits: a float would lose them

    def run(query):
        ids = [int(s) for s in query.split("IN (")[1].rstrip(")").split(",")]
        asked.append(ids)
        return Table({"source_id": np.array(ids, np.int64), "frequency": np.full(len(ids), 0.5)})

    out = kv.dr3_rows(np.r_[IDS, big], "SELECT source_id, frequency FROM t", chunk=2, run=run, wait=0.0)
    assert [len(a) for a in asked] == [2, 2, 2]
    assert sorted(out["source_id"].tolist()) == sorted(np.r_[IDS, big].tolist()) and big in out["source_id"]


def test_a_chunk_that_keeps_failing_raises():
    def run(query):
        raise OSError("HTTP 500")
    with pytest.raises(RuntimeError, match="kept failing"):
        kv.dr3_rows(IDS, "SELECT source_id FROM t", run=run, tries=2, wait=0.0)


def test_xmatch_keeps_the_nearest_match_per_source():
    def query(cat1, cat2, max_distance, colRA1, colDec1):
        assert cat2 == kv.CATALOGUES["vsx"] and abs(max_distance.value - kv.RADIUS) < 1e-12
        return Table({"angDist": [2.5, 0.4, 1.0], "source_id": np.array([1, 1, 3], np.int64),
                      "Name": ["far", "near", "other"], "Type": ["EA", "EW", "M"], "Period": [1.0, 0.3, 300.0]})
    out = kv.xmatch(IDS, np.zeros(5), np.zeros(5), kv.CATALOGUES["vsx"], query=query)
    assert out["source_id"].tolist() == [1, 3] and out["Name"].tolist() == ["near", "other"]


@pytest.mark.parametrize("vsx_type, binary", [("EA", True), ("EA/DM", True), ("EW:", True), ("ROT|EB", True),
                                              ("ELL", True), ("M", False), ("SR", False), ("", False),
                                              ("DSCT", False), ("ROT", False)])
def test_which_vsx_types_are_binaries(vsx_type, binary):
    assert kv.vsx_is_binary(vsx_type) is binary


def test_the_status_reads_every_catalogue_and_prefers_the_eclipse_model_s_period():
    tables = {
        "dr3_eb": {"source_id": np.array([1], np.int64), "frequency": np.array([0.25])},
        "dr3_class": {"source_id": np.array([1, 2], np.int64), "best_class_name": np.array(["ECL", "SOLAR_LIKE"])},
        "dr3_nss": {"source_id": np.array([1, 4], np.int64), "nss_solution_type": np.array(["EclipsingBinary", "SB1"]),
                    "period": np.array([4.1, 120.0])},
        "vsx": {"source_id": np.array([3, 4], np.int64), "Name": np.array(["V1", "V2"]),
                "Type": np.array(["EA", "M"]), "Period": np.array([2.0, 300.0])},
        "simbad": {"source_id": np.array([2], np.int64), "main_id": np.array(["HD 1"]), "main_type": np.array(["Star"])},
    }
    s = kv.known_status(IDS, tables)
    by = dict(zip(s["source_id"].tolist(), range(5), strict=True))
    assert s["known_binary"][by[1]] and s["period"][by[1]] == 4.0          # 1/f, not the orbit's 4.1
    assert not s["known_binary"][by[2]] and s["dr3_class"][by[2]] == "SOLAR_LIKE" and s["simbad_name"][by[2]] == "HD 1"
    assert s["known_binary"][by[3]] and s["period"][by[3]] == 2.0          # VSX's
    assert s["known_binary"][by[4]] and s["period"][by[4]] == 120.0        # the orbit's, before VSX's
    assert not s["known_binary"][by[5]] and np.isnan(s["period"][by[5]]) and s["vsx_name"][by[5]] == ""


def test_a_catalogue_missing_or_empty_says_nothing():
    empty = {"source_id": np.zeros(0, np.int64), "Name": np.zeros(0, str), "Type": np.zeros(0, str),
             "Period": np.zeros(0)}
    s = kv.known_status(IDS, {"vsx": empty})
    assert not s["known_binary"].any() and np.all(np.isnan(s["period"]))
