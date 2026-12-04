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


def test_xmatch_keeps_the_nearest_match_and_falls_back_to_the_next_server():
    tried = []

    def query(cat1, server, radius):
        tried.append(server)
        if server == "down":
            raise TimeoutError("connect timed out")
        assert radius == kv.RADIUS and cat1["source_id"].tolist() == IDS.tolist()
        return {"source_id": np.array([1, 1, 3], np.int64), "angDist": np.array([2.5, 0.4, 1.0]),
                "Name": np.array(["far", "near", "other"])}
    out = kv.xmatch(IDS, np.zeros(5), np.zeros(5), "vsx", servers=("down", "up"), query=query)
    assert tried == ["down", "up"]
    assert out["source_id"].tolist() == [1, 3] and out["Name"].tolist() == ["near", "other"]


def test_xmatch_raises_when_no_server_answers():
    def query(cat1, server, radius):
        raise TimeoutError("connect timed out")
    with pytest.raises(RuntimeError, match="no server answered for simbad"):
        kv.xmatch(IDS, np.zeros(5), np.zeros(5), "simbad", servers=("a", "b"), query=query)


def test_vsx_rows_point_back_to_their_positions(monkeypatch):
    import astroquery.vizier
    asked = {}

    class FakeVizier:
        def __init__(self, **kw):
            asked.update(kw)

        def query_region(self, centres, radius, catalog):
            asked["catalog"], asked["n"] = catalog, len(centres)
            # VizieR's _q counts the positions from 1: rows for the 2nd and 5th positions, 1″ north of each
            return [Table({"_q": [2, 5], "Name": ["V1", "V2"], "Type": ["EA", "M"], "Period": [1.5, 300.0],
                           "RAJ2000": [10.0, 40.0], "DEJ2000": [-5.0 + 1 / 3600, 20.0 + 1 / 3600]})]
    monkeypatch.setattr(astroquery.vizier, "Vizier", FakeVizier)
    cat1 = Table({"source_id": IDS, "ra": [0.0, 10.0, 20.0, 30.0, 40.0], "dec": [0.0, -5.0, 0.0, 0.0, 20.0]})
    out = kv.vsx_query(cat1, "vizier.cfa.harvard.edu", kv.RADIUS)
    assert asked["vizier_server"] == "vizier.cfa.harvard.edu" and asked["catalog"] == "B/vsx/vsx" and asked["n"] == 5
    assert out["source_id"].tolist() == [IDS[1], IDS[4]] and out["Name"].tolist() == ["V1", "V2"]
    assert np.allclose(out["angDist"], 1.0, atol=1e-6) and "_q" not in out


def test_simbad_uploads_the_positions_and_reads_back_the_distance(monkeypatch):
    import pyvo
    asked = {}

    class FakeService:
        def __init__(self, url):
            asked["url"] = url

        def run_sync(self, adql, uploads):
            asked["adql"], asked["upload"] = adql, uploads["cand"]

            class Result:
                def to_table(self):
                    return Table({"source_id": np.array([3], np.int64), "main_id": ["HD 1"], "main_type": ["EB*"],
                                  "angdist": [0.7]})
            return Result()
    monkeypatch.setattr(pyvo.dal, "TAPService", FakeService)
    cat1 = Table({"source_id": IDS, "ra": np.zeros(5), "dec": np.zeros(5)})
    out = kv.simbad_query(cat1, kv.SERVERS["simbad"][0], kv.RADIUS)
    assert asked["url"].startswith("https://simbad.harvard.edu") and asked["upload"] is cat1
    assert "TAP_UPLOAD.cand" in asked["adql"] and f"{kv.RADIUS / 3600.0}" in asked["adql"]
    assert out["angDist"].tolist() == [0.7] and out["main_type"].tolist() == ["EB*"]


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



def test_a_survey_is_asked_at_vizier_by_its_catalogue_and_rows_point_back(monkeypatch):
    import astroquery.vizier
    asked = {}

    class FakeVizier:
        def __init__(self, **kw):
            asked.update(kw)

        def query_region(self, centres, radius, catalog):
            asked["catalog"] = catalog
            curve = np.empty(1, object)
            curve[0] = np.array([1.0, 2.0])                                 # ATLAS: an array per row, dropped
            return [Table({"_q": [3], "ATOID": ["J069"], "fp-period": [9.2196], "Class": ["DBF"],
                           "RAJ2000": [20.0], "DEJ2000": [1 / 3600], "curve": curve})]
    monkeypatch.setattr(astroquery.vizier, "Vizier", FakeVizier)
    out = kv.xmatch(IDS, [0.0, 10.0, 20.0, 30.0, 40.0], np.zeros(5), "atlas")
    assert asked["catalog"] == kv.SURVEYS["atlas"] and asked["vizier_server"] == kv.SERVERS["vsx"][0]
    assert out["source_id"].tolist() == [IDS[2]] and np.allclose(out["angDist"], 1.0, atol=1e-6)
    assert "curve" not in out
    s = kv.survey_summary(out)
    assert s["class"].tolist() == ["DBF"] and s["period"].tolist() == [9.2196]


def test_a_survey_without_class_or_period_columns_says_so():
    s = kv.survey_summary({"source_id": np.array([1, 2], np.int64), "angDist": np.array([0.1, 0.2]),
                           "Name": np.array(["a", "b"])})
    assert s["class"].tolist() == ["", ""] and np.all(np.isnan(s["period"]))
