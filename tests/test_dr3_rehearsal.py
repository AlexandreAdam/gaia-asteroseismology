"""Study 41 and the studies' archive helpers (``studies/gaia_archive.py``), offline: the sliced query against a fake
archive, DR3's per-source epoch photometry flattened to one row per transit (checked against the archive's own
per-transit serialisation of the same stars), the batched fetch, and the queries' text."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

STUDIES = Path(__file__).resolve().parents[1] / "studies"
DATA = Path(__file__).parent / "data"
sys.path.insert(0, str(STUDIES))
import gaia_archive as archive  # noqa: E402

sys.path.remove(str(STUDIES))
GAIA, STANDARD = DATA / "dr3_epoch_photometry_gaia.ecsv", DATA / "dr3_epoch_photometry_sample.ecsv"


class FakeArchive:
    """Answers the count query and slice queries from a fixed set of source_ids; fails the first call of each slice."""

    def __init__(self, ids):
        self.ids, self.seen = np.asarray(ids, np.int64), set()

    def __call__(self, query):
        from astropy.table import Table
        if "COUNT(*)" in query:
            k = self.ids // archive.LEVEL3
            ks, ns = np.unique(k, return_counts=True)
            return Table({"k": ks, "n": ns})
        lo = int(query.split("g.source_id >= ")[1].split()[0])
        hi = int(query.split("g.source_id < ")[1].split()[0])
        if (lo, hi) not in self.seen:
            self.seen.add((lo, hi))
            raise RuntimeError("HTTP 500")
        sel = self.ids[(self.ids >= lo) & (self.ids < hi)]
        return Table({"source_id": sel, "x": sel.astype(float) * 0 + 1.0})


def test_sliced_query_counts_retries_and_resumes(tmp_path):
    rng = np.random.default_rng(0)
    ids = np.sort(rng.integers(0, archive.N_LEVEL3 * archive.LEVEL3, 300, dtype=np.int64))
    template = "SELECT g.source_id, 1 AS x FROM t AS g WHERE g.source_id >= {lo} AND g.source_id < {hi}"
    fake = FakeArchive(ids)
    out = archive.SlicedQuery(template, tmp_path, run=fake, wait=0).fetch()
    assert np.array_equal(np.sort(out["source_id"]), ids)
    again = archive.SlicedQuery(template, tmp_path, run=lambda q: pytest.fail("refetched"), wait=0).fetch()
    assert np.array_equal(np.sort(again["source_id"]), ids)                       # from the slice cache


@pytest.mark.skipif(not GAIA.exists(), reason="fixture missing: run tests/data/fetch_dr3_epoch_sample.py")
def test_flattened_gaia_model_equals_the_archive_per_transit_rows():
    from astropy.table import Table
    flat = archive.flatten_per_source(Table.read(GAIA, format="ascii.ecsv"))
    std = Table.read(STANDARD, format="ascii.ecsv")
    assert len(flat["source_id"]) == len(std) == int(Table.read(GAIA, format="ascii.ecsv")["n_transits"].sum())
    order, ref = np.argsort(flat["transit_id"]), np.argsort(np.asarray(std["transit_id"]))
    assert np.array_equal(flat["transit_id"][order], np.asarray(std["transit_id"])[ref])
    for col in ("g_transit_time", "g_transit_flux", "bp_flux", "rp_flux_error"):
        np.testing.assert_array_equal(flat[col][order], np.asarray(std[col], float)[ref])


@pytest.mark.skipif(not GAIA.exists(), reason="fixture missing: run tests/data/fetch_dr3_epoch_sample.py")
def test_fetch_epochs_batches_and_resumes(tmp_path):
    from astropy.table import Table
    table = Table.read(GAIA, format="ascii.ecsv")
    calls = []

    def load(ids):
        calls.append(len(ids))
        return [table[np.isin(table["source_id"], ids)]]

    files = archive.fetch_epochs(table["source_id"], tmp_path, per_call=1, per_file=2, load=load, wait=0)
    assert calls == [1, 1, 1] and len(files) == 2
    n = sum(len(np.load(f)["source_id"]) for f in files)
    assert n == int(table["n_transits"].sum())
    archive.fetch_epochs(table["source_id"], tmp_path, per_call=1, per_file=2, load=lambda ids: pytest.fail("x"))


def test_study_queries_are_sliceable_and_well_formed():
    spec = importlib.util.spec_from_file_location("s41", STUDIES / "41_dr3_rehearsal.py")
    s41 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s41)
    q = s41.query(s41.SAMPLE_CUTS, s41.subset(400_000)).format(lo=0, hi=archive.LEVEL3)
    assert "g.source_id >= 0 AND g.source_id < 9007199254740992" in q and "random_index < 679391164" in q
    assert s41.subset(50_000) == "" and "CONTAINS" in s41.query(s41.KEPLER_CUTS)
    assert q.count("LEFT OUTER JOIN") == 3 and q.index("FROM") > q.index("is_cstar")


def test_a_cone_is_fetched_from_its_own_pixels_only(tmp_path):
    pixels = archive.cone_pixels(290.6667, 44.5, 9.0)
    assert 1 <= len(pixels) <= 12
    rng = np.random.default_rng(1)
    inside = np.concatenate([k * archive.LEVEL3 + rng.integers(0, archive.LEVEL3, 20, dtype=np.int64) for k in pixels])
    asked = []

    class Fake(FakeArchive):
        def __call__(self, query):
            asked.append(query)
            if "COUNT(*)" in query:
                from astropy.table import Table
                lo = int(query.split("g.source_id >= ")[1].split()[0])
                return Table({"n": [int(np.sum((self.ids >= lo) & (self.ids < lo + archive.LEVEL3)))]})
            return super().__call__(query)

    template = "SELECT g.source_id FROM t AS g WHERE g.source_id >= {lo} AND g.source_id < {hi}"
    out = archive.SlicedQuery(template, tmp_path, run=Fake(np.sort(inside)), wait=0, pixels=pixels).fetch()
    assert np.array_equal(np.sort(out["source_id"]), np.sort(inside))
    assert not any("GROUP BY" in q for q in asked)                  # no sky-wide aggregate


def test_counts_leave_the_joins_out():
    template = ("SELECT g.source_id, ap.x FROM t AS g\nLEFT OUTER JOIN u AS ap ON ap.source_id = g.source_id\n"
                "WHERE g.source_id >= {lo} AND g.source_id < {hi}")
    body = archive.SlicedQuery(template, ".")._count_body()
    assert "JOIN" not in body and body.startswith("FROM t AS g") and "{lo}" in body



def test_a_pixel_over_the_row_cap_is_split_below_level_three(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "ROW_CAP", 30)
    rng = np.random.default_rng(2)
    ids = np.sort(230 * archive.LEVEL3 + rng.integers(0, archive.LEVEL3, 100, dtype=np.int64))   # 100 rows, one pixel

    class Capped(FakeArchive):
        def __call__(self, query):
            from astropy.table import Table
            lo = int(query.split("g.source_id >= ")[1].split()[0])
            hi = int(query.split("g.source_id < ")[1].split()[0])
            sel = self.ids[(self.ids >= lo) & (self.ids < hi)]
            if "COUNT(*)" in query:
                return Table({"n": [len(sel)]})
            return Table({"source_id": sel[:30]})                   # the archive truncates at its cap

    template = "SELECT g.source_id FROM t AS g WHERE g.source_id >= {lo} AND g.source_id < {hi}"
    out = archive.SlicedQuery(template, tmp_path, run=Capped(ids), wait=0, pixels=[230]).fetch()
    assert np.array_equal(np.sort(out["source_id"]), ids)


def test_no_slice_over_the_row_cap_is_queried(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "ROW_CAP", 40)
    rng = np.random.default_rng(3)
    ids = np.sort(rng.integers(0, archive.N_LEVEL3 * archive.LEVEL3, 400, dtype=np.int64))   # 400 rows, cap 40

    class Strict(FakeArchive):
        asked = []

        def __call__(self, query):
            from astropy.table import Table
            if "COUNT(*)" in query and "GROUP BY" in query.upper():
                k = self.ids // archive.LEVEL3
                ks, ns = np.unique(k, return_counts=True)
                return Table({"k": ks, "n": ns})
            lo = int(query.split("g.source_id >= ")[1].split()[0])
            hi = int(query.split("g.source_id < ")[1].split()[0])
            sel = self.ids[(self.ids >= lo) & (self.ids < hi)]
            if "COUNT(*)" in query:
                return Table({"n": [len(sel)]})
            self.asked.append(len(sel))
            return Table({"source_id": sel})

    template = "SELECT g.source_id FROM t AS g WHERE g.source_id >= {lo} AND g.source_id < {hi}"
    fake = Strict(ids)
    out = archive.SlicedQuery(template, tmp_path, run=fake, wait=0).fetch()
    assert np.array_equal(np.sort(out["source_id"]), ids)
    assert max(fake.asked) <= 40                                  # every query fits under the cap


def test_a_range_that_always_fails_is_fetched_in_quarters(tmp_path):
    """Study 60, 2026-11-24: pixel 465's whole range fit under the row cap but its join failed every time; the fetch
    stopped. A range that keeps failing is now split, its quarters fetched."""
    rng = np.random.default_rng(4)
    ids = np.sort(465 * archive.LEVEL3 + rng.integers(0, archive.LEVEL3, 80, dtype=np.int64))

    class Slow(FakeArchive):
        def __call__(self, query):
            from astropy.table import Table
            lo = int(query.split("g.source_id >= ")[1].split()[0])
            hi = int(query.split("g.source_id < ")[1].split()[0])
            sel = self.ids[(self.ids >= lo) & (self.ids < hi)]
            if "COUNT(*)" in query:
                return Table({"n": [len(sel)]})
            if hi - lo > archive.LEVEL3 // 8:                     # too large a range: always times out
                raise RuntimeError("HTTP 500")
            return Table({"source_id": sel})

    template = "SELECT g.source_id FROM t AS g WHERE g.source_id >= {lo} AND g.source_id < {hi}"
    out = archive.SlicedQuery(template, tmp_path, run=Slow(ids), wait=0, pixels=[465]).fetch()
    assert np.array_equal(np.sort(out["source_id"]), ids)


def test_a_row_the_archive_never_returns_is_skipped_and_recorded(tmp_path):
    """Study 60, 2026-11-24: a range in pixel 472 failed down to the smallest quarters while its count answered. The
    fetch narrows to the source and skips it, recorded, rather than stopping."""
    rng = np.random.default_rng(5)
    ids = np.sort(472 * archive.LEVEL3 + rng.integers(0, archive.LEVEL3, 60, dtype=np.int64))
    poison = int(ids[17])

    class Poisoned(FakeArchive):
        def __call__(self, query):
            from astropy.table import Table
            lo = int(query.split("g.source_id >= ")[1].split()[0])
            hi = int(query.split("g.source_id < ")[1].split()[0])
            sel = self.ids[(self.ids >= lo) & (self.ids < hi)]
            if "COUNT(*)" in query:
                return Table({"n": [len(sel)]})
            if lo <= poison < hi:
                raise RuntimeError("HTTP 500")
            return Table({"source_id": sel})

    template = "SELECT g.source_id FROM t AS g WHERE g.source_id >= {lo} AND g.source_id < {hi}"
    out = archive.SlicedQuery(template, tmp_path, run=Poisoned(ids), wait=0, pixels=[472]).fetch()
    assert np.array_equal(np.sort(out["source_id"]), np.delete(ids, 17))
    assert archive.skipped_rows(tmp_path) == 1
