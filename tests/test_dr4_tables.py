"""DR4's tables for the list and the quiet stars (study 81; ``source_identity.dr4_table_of``): the joined rows' DR4 ids
kept only where the identity is unambiguous, the losses counted; ``probable_match`` read strictly; the study's queries
fetched in slices from a fake archive into the files the tasks read."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.observations import gaia_archive as archive
from gaia_asteroseismology.observations import source_identity as si

STUDIES = Path(__file__).resolve().parents[1] / "studies"


def joined_rows():
    """Six DR3 stars, one of each status and an unlisted one: (DR3 id, DR4 id, probable) rows with DR4 columns."""
    pairs = [(10, 10, True),                    # same
             (20, 21, True), (20, 29, False),   # changed (a second neighbour, not probable)
             (30, 31, True), (30, 32, True),    # ambiguous
             (40, 41, True), (50, 41, True),    # conflict, both
             (60, 61, False),                   # none
             (70, 70, True)]                    # not on the list
    a, b, p = (np.array(x) for x in zip(*pairs, strict=True))
    return {"dr3_source_id": a.astype(np.int64), "source_id": b.astype(np.int64), "probable_match": p,
            "phot_g_mean_mag": b / 10.0, "angular_distance": np.full(a.size, 5.0)}


def test_dr4_rows_kept_only_for_unambiguous_identities():
    table, identity = si.dr4_table_of([10, 20, 30, 40, 50, 60, 80], joined_rows())
    assert table["source_id"].tolist() == [10, 21] and table["dr3_source_id"].tolist() == [10, 20]
    np.testing.assert_allclose(table["phot_g_mean_mag"], [1.0, 2.1])     # the probable neighbour's own row
    assert "probable_match" not in table
    assert identity["status"].tolist() == ["same", "changed", "ambiguous", "conflict", "conflict", "none", "none"]
    assert identity["dr4_source_id"].tolist() == [10, 21, -1, -1, -1, -1, -1]
    assert identity["counts"] == {"same": 1, "changed": 1, "ambiguous": 1, "conflict": 2, "none": 2}


def test_probable_match_is_read_strictly():
    rows = joined_rows()
    rows["probable_match"] = np.where(rows["probable_match"], "True", "false")
    table, _ = si.dr4_table_of([10, 20], rows)
    assert table["source_id"].tolist() == [10, 21]
    rows["probable_match"] = np.array(["yes"] * rows["source_id"].size)
    with pytest.raises(ValueError, match="probable_match"):
        si.dr4_table_of([10], rows)
    rows["probable_match"] = np.ones(rows["source_id"].size)
    with pytest.raises(TypeError, match="probable_match"):
        si.dr4_table_of([10], rows)


def test_archive_ids_stay_integers():
    from astropy.table import Table
    big = np.array([4295806720, 6917528443525529728], np.int64)
    out = archive.as_arrays(Table({"source_id": big, "dr3_source_id": big - 1, "x": np.array([1, 2])}))
    assert out["dr3_source_id"].dtype == np.int64 and out["dr3_source_id"].tolist() == (big - 1).tolist()
    assert out["x"].dtype == float


@pytest.fixture
def s81(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("s81", STUDIES / "81_dr4_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "OUT", tmp_path / "data" / "dr4_tables")
    return mod


class FakeDR4:
    """Answers study 81's queries: the counts per level-3 pixel of the slicing id, the slices, the quiet stars' count
    and DR4's largest random_index."""

    def __init__(self, rows, key, quiet):
        self.rows, self.key, self.quiet, self.queries = rows, key, quiet, []

    def __call__(self, query):
        from astropy.table import Table
        self.queries.append(query)
        rows, key = (self.rows, self.key) if "dr3_neighbourhood" in query else (self.quiet, "source_id")
        ids = rows[key]
        if "MAX(g.random_index)" in query:
            return Table({"m": [999_999]})
        if "COUNT(*)" in query and "FLOOR" not in query:
            return Table({"n": [ids.size]})
        if "FLOOR" in query:
            ks, ns = np.unique(ids // archive.LEVEL3, return_counts=True)
            return Table({"k": ks, "n": ns})
        lo = int(query.split("g.source_id >= ")[1].split()[0])
        hi = int(query.split("g.source_id < ")[1].split()[0])
        sel = (ids >= lo) & (ids < hi)
        return Table({k: v[sel] for k, v in rows.items()})


def survey(rng):
    """Forty DR3 stars across the sky, each with one probable DR4 neighbour (a quarter renumbered) and some a second,
    improbable one; and 500 quiet DR4 stars."""
    dr3 = np.sort(rng.integers(0, archive.N_LEVEL3 * archive.LEVEL3, 40, dtype=np.int64))
    dr4 = np.where(rng.random(40) < 0.25, dr3 + 7, dr3)
    extra = rng.random(40) < 0.3
    a = np.concatenate([dr3, dr3[extra]])
    b = np.concatenate([dr4, dr4[extra] + 3])
    p = np.concatenate([np.ones(40, bool), np.zeros(extra.sum(), bool)])
    n = a.size
    rows = {"dr3_source_id": a, "source_id": b, "angular_distance": rng.uniform(0, 50, n),
            "magnitude_difference": rng.normal(0, 0.05, n), "probable_match": p,
            "ra": rng.uniform(0, 360, n), "dec": rng.uniform(-90, 90, n), "l": rng.uniform(0, 360, n),
            "b": rng.uniform(-90, 90, n), "parallax": rng.uniform(0.5, 3, n), "parallax_error": np.full(n, 0.02),
            "phot_g_mean_mag": rng.uniform(8, 13, n), "bp_rp": rng.uniform(1, 3, n),
            "flags_gspspec": np.array(["0" * 41] * n)}
    q = np.sort(rng.integers(0, archive.N_LEVEL3 * archive.LEVEL3, 500, dtype=np.int64))
    quiet = {"source_id": q, "ra": rng.uniform(0, 360, 500), "dec": rng.uniform(-90, 90, 500),
             "phot_g_mean_mag": rng.uniform(7.5, 13.5, 500), "bp_rp": rng.uniform(0.5, 3, 500),
             "random_index": rng.integers(0, 1_000_000, 500)}
    return dr3, rows, quiet


def test_study_81_fetches_the_lists_and_quiet_stars_tables(s81, tmp_path):
    from gaia_asteroseismology.observations.gaia_epochs import sources_from_gaia
    from gaia_asteroseismology.stars.star_list import precut_dr4
    from gaia_asteroseismology.tasks import get_task
    from gaia_asteroseismology.tasks.registry import TaskContext
    s50 = s81._study50()
    q = s81.list_query()
    assert s50.CUTS in q and "JOIN gaiadr4.dr3_neighbourhood AS n ON n.dr3_source_id = g.source_id" in q
    body = archive.SlicedQuery(q, ".")._count_body()
    assert "JOIN gaiadr4.gaia_source AS d" in body and "astrophysical_parameters" not in body   # rows, not columns
    assert s81.quiet_subset(100, 999, target=200) == "" and s81.quiet_subset(1000, 999, target=200) == \
        "g.random_index < 200"

    dr3, rows, quiet = survey(np.random.default_rng(0))
    fake = FakeDR4(rows, "dr3_source_id", quiet)
    s81.fetch_list(run=fake, wait=0)
    s81.QUIET_TARGET = 200
    cut = s81.count_quiet(run=fake)
    assert cut["count"] == 500 and cut["subset"] == "g.random_index < 400000"
    s81.fetch_quiet(run=fake, wait=0)
    assert any("g.random_index < 400000" in x for x in fake.queries)
    with np.load(s81.OUT / "quiet_sources.npz") as f:
        assert f["source_id"].size == 500                                     # the fake ignores the cut

    # the list's identities and the pre-cut, the Slurm job after the download (study 82's dr4-list)
    listed = dr3[::2]                                            # the refined list: a subset of the query's stars
    a0 = np.random.default_rng(1).uniform(0, 1, listed.size)
    np.savez(tmp_path / "list.npz", source_id=listed, a0_sfd=a0)
    out = get_task("dr4-list").function(TaskContext("r", "list", 0, 1, tmp_path / "run"), list_file=str(tmp_path / "list.npz"),
                                        rows=str(s81.OUT / "list_rows.npz"), zero_point="0.0")
    d = tmp_path / "run" / "list"
    summary = json.loads((d / "summary.json").read_text())
    with np.load(d / "sources.npz") as f:
        src = {k: f[k] for k in f.files}
    assert summary["listed"] == listed.size and summary["identity"]["same"] + summary["identity"]["changed"] == listed.size
    assert src["dr3_source_id"].tolist() == listed.tolist()
    first = {int(x): int(y) for x, y, p in zip(rows["dr3_source_id"], rows["source_id"], rows["probable_match"],
                                                strict=True) if p}
    assert src["source_id"].tolist() == [first[int(x)] for x in listed]
    assert src["source_id"].dtype == np.int64 and src["dr3_source_id"].dtype == np.int64
    np.testing.assert_array_equal(src["a0_sfd"], a0)                          # carried by the DR3 id
    keep, reasons, _ = precut_dr4(src, a0, 0.0)
    assert 0 < keep.sum() < keep.size and out["kept"] == reasons["kept"] == summary["precut"]["kept"]
    with np.load(d / "precut.npz") as f:
        assert f["source_id"].tolist() == src["source_id"][keep].tolist() and "m_g_bright" in f.files
        assert sources_from_gaia({k: f[k] for k in f.files})["G"].size == keep.sum()   # epochs-to-clean reads it
    with np.load(d / "identity.npz") as f:
        assert f["status"].tolist().count("none") == 0 and f["dr3_source_id"].tolist() == listed.tolist()
    with pytest.raises(ValueError, match="zero-point"):
        get_task("dr4-list").function(TaskContext("r", "list", 0, 1, tmp_path / "run"), list_file="a", rows="b")


def test_study_81_fetches_the_commanded_scan_law_in_slices(s81):
    """A fake commanded_scan_law from the simulator's scanning law, one row in 10 minutes as the query asks."""
    from astropy.table import Table

    from gaia_asteroseismology.observations.scan_law import ScanLaw
    from gaia_asteroseismology.simulation.dr4_files import commanded_scan_law_columns
    from gaia_asteroseismology.simulation.nominal_scanning_law import NominalScanningLaw
    nsl = NominalScanningLaw()
    t = np.arange(nsl.t[0], nsl.t[-1], 1 / 144)                 # one sample in 10 min, as the query keeps
    cols = commanded_scan_law_columns(nsl, t)
    asked = []

    def fake(query):
        lo = float(query.split("s.bjd_fov1 >= ")[1].split()[0])
        hi = float(query.split("s.bjd_fov1 < ")[1].split()[0])
        asked.append((lo, hi))
        sel = (cols["bjd_fov1"] >= lo) & (cols["bjd_fov1"] < hi)
        return Table({k: np.asarray(v)[sel] for k, v in cols.items()})

    law = s81.fetch_scan_law(run=fake, wait=0)
    assert len(asked) > 5 and all(b - a == s81.SCAN_SLICE_DAYS for a, b in asked)
    back = ScanLaw.read(s81.OUT / "scan_law.npz")
    full = ScanLaw.from_table(cols, every=1)
    inside = (t > asked[0][0]) & (t < min(asked[-1][1], t[-1]))
    np.testing.assert_allclose(back.axis_at(t[inside][::500], np.ones(inside[::500].sum(), int)),
                               full.axis_at(t[inside][::500], np.ones(inside[::500].sum(), int)), atol=1e-9)
    assert law.meta["release"] == "Gaia DR4" and "FLOOR(s.bjd_fov1 * 144)" in s81.scan_query(0, 1)
