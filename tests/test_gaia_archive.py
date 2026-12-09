"""The archive client's DR4 path (``observations.gaia_archive.fetch_raw_epochs``), offline: a fake DataLink serving
simulated stars in DR4's layout (``simulation.dr4_files``) as zips of VOTables. Batches keep every column and all three
bands, record the stars with no epochs, resume, survive an interrupted batch and a failing call, and refuse DR3's
layout or sources that were not asked for; a batch read back is the reader's input."""
import io
import zipfile

import numpy as np
import pytest

from gaia_asteroseismology.observations import gaia_archive as archive
from gaia_asteroseismology.observations import gaia_epochs as ge


@pytest.fixture(scope="module")
def dr4_table():
    """Eight simulated stars' epoch photometry in DR4's columns (one row per transit, G, BP and RP side by side)."""
    from astropy.table import Table

    from gaia_asteroseismology.amortized.stream import challenge_config, stream_rng
    from gaia_asteroseismology.simulation.dr4_files import dr4_epoch_columns
    from gaia_asteroseismology.simulation.epoch_library import build_epoch_library
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    from gaia_asteroseismology.validation.self_challenge import draw_challenge
    lib = build_epoch_library(200, np.random.default_rng(0), split_seed=2026)
    ch = draw_challenge(challenge_config(8, library=lib, split="validation", prior=TemplatePrior(shape_range=(0.0, 0.0))),
                        stream_rng(1, "validation", 0))
    sim = {k: np.asarray(v) for k, v in ch.rows.items()}
    return Table({k: np.asarray(v) for k, v in dr4_epoch_columns(sim, np.random.default_rng(1)).items()})


def zipped(table, name="EPOCH_PHOTOMETRY-Gaia DR4.xml") -> bytes:
    """One DataLink product: a zip holding one VOTable, as the archive serves it."""
    vot = io.BytesIO()
    table.write(vot, format="votable")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr(name, vot.getvalue())
    return out.getvalue()


class FakeDataLink:
    def __init__(self, table, fail_first=0):
        self.table, self.calls, self.fail_first = table, [], fail_first

    def __call__(self, ids):
        self.calls.append(len(ids))
        if self.fail_first > 0:
            self.fail_first -= 1
            raise ConnectionError("503")
        return zipped(self.table[np.isin(self.table["source_id"], ids)])


def keyed(cols):
    order = np.lexsort((cols["transit_id"], cols["source_id"]))
    return {k: np.asarray(v)[order] for k, v in cols.items()}


def test_raw_batches_keep_every_column_and_band_and_resume(dr4_table, tmp_path):
    stars = np.unique(np.asarray(dr4_table["source_id"], np.int64))
    silent = int(stars.max()) + 12345                           # asked for, no epochs
    ids = np.append(stars, silent)
    fake = FakeDataLink(dr4_table)
    files = archive.fetch_raw_epochs(ids, tmp_path, per_call=2, per_file=4, load=fake, wait=0)
    assert [f.name for f in files] == ["batch_0000.zip", "batch_0001.zip", "batch_0002.zip"]
    assert fake.calls == [2, 2, 2, 2, 1]
    back = keyed({k: np.concatenate([archive.read_epoch_batch(f).get(k, []) for f in files[:2]])
                  for k in dr4_table.colnames})
    want = keyed(ge.as_columns(dr4_table))
    assert set(back) == set(dr4_table.colnames)                # every column, BP and RP included
    for name in dr4_table.colnames:
        np.testing.assert_array_equal(back[name], want[name], err_msg=name)
    assert any(c.startswith("bp_") for c in back) and any(c.startswith("rp_") for c in back)
    assert archive.batch_manifest(files[2])["no_epochs"] == [silent]
    assert archive.read_epoch_batch(files[2]) == {}
    m = archive.batch_manifest(files[0])
    assert m["calls"] == [[int(i) for i in ids[:2]], [int(i) for i in ids[2:4]]] and m["valid_data"] is False
    archive.fetch_raw_epochs(ids, tmp_path, per_call=2, per_file=4, load=lambda i: pytest.fail("refetched"))


def test_a_batch_read_back_is_the_readers_input(dr4_table, tmp_path):
    (path,) = archive.fetch_raw_epochs(dr4_table["source_id"], tmp_path, per_call=50, per_file=50,
                                       load=FakeDataLink(dr4_table), wait=0)
    rows = ge.epoch_rows(archive.read_epoch_batch(path), "DR4")
    direct = ge.epoch_rows(ge.as_columns(dr4_table), "DR4")
    assert set(np.unique(rows["band"])) == set(np.unique(direct["band"])) and len(np.unique(rows["band"])) == 3
    a, b = (keyed({**r, "transit_id": r["transit_id"] * 4 + r["band"]}) for r in (rows, direct))
    for name in ("source_id", "time", "value", "error", "band", "flag"):
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)


def test_an_interrupted_batch_and_a_failing_call_are_fetched_again(dr4_table, tmp_path):
    ids = np.unique(np.asarray(dr4_table["source_id"], np.int64))[:2]
    (tmp_path / "batch_0000.zip.part").write_bytes(b"half")    # a batch cut off while being written
    fake = FakeDataLink(dr4_table, fail_first=2)
    (path,) = archive.fetch_raw_epochs(ids, tmp_path, per_call=2, per_file=2, load=fake, wait=0)
    assert fake.calls == [2, 2, 2] and path.exists() and not (tmp_path / "batch_0000.zip.part").exists()
    assert set(np.unique(archive.read_epoch_batch(path)["source_id"])) == set(ids)


def test_dr3_layout_and_unasked_sources_are_refused(dr4_table, tmp_path):
    from astropy.table import Table
    ids = np.unique(np.asarray(dr4_table["source_id"], np.int64))
    one_row_per_source = Table({"source_id": ids[:2], "g_transit_flux": np.array([np.ones(3), np.ones(5)], object)})
    with pytest.raises(ValueError, match="one row per source"):
        archive.fetch_raw_epochs(ids[:2], tmp_path / "a", per_call=2, per_file=2,
                                 load=lambda i: zipped(one_row_per_source), tries=1, wait=0)
    with pytest.raises(ValueError, match="not asked for"):
        archive.fetch_raw_epochs(ids[:1], tmp_path / "b", per_call=1, per_file=1,
                                 load=lambda i: zipped(dr4_table[np.isin(dr4_table["source_id"], ids[:2])]),
                                 tries=1, wait=0)
    assert not list((tmp_path / "a").glob("batch_*")) and not list((tmp_path / "b").glob("batch_*"))


def test_per_transit_array_cells_are_accepted_and_the_product_recorded(dr4_table, tmp_path):
    """DR4 serves per-CCD cells as variable-length arrays (phot_ccd_proc_flags; EPOCH_PHOTOMETRY_CCD's nine AF fluxes),
    one row per transit: accepted (a transit_id column tells the layout), and the batch records the retrieval type."""
    from astropy.table import Table
    ids = np.unique(np.asarray(dr4_table["source_id"], np.int64))[:2]
    rows = dr4_table[np.isin(dr4_table["source_id"], ids)]
    ccd = Table({"source_id": rows["source_id"], "transit_id": rows["transit_id"],
                 "af_flux": np.array([np.ones(9 - (i % 2)) for i in range(len(rows))], object)})
    (path,) = archive.fetch_raw_epochs(ids, tmp_path, per_call=2, per_file=2, load=lambda i: zipped(ccd), wait=0,
                                       retrieval_type="EPOCH_PHOTOMETRY_CCD")
    assert archive.batch_manifest(path)["retrieval_type"] == "EPOCH_PHOTOMETRY_CCD"


def test_one_call_returns_the_datalink_zip_astroquery_keeps(monkeypatch, tmp_path):
    """``load_raw_epochs`` against a stand-in for astroquery (importing the real one contacts the archive): the call
    asks for every row (valid_data=False) and the zip it leaves in the working directory comes back byte for byte,
    from a temporary directory, the caller's directory untouched."""
    import os
    import sys
    import types
    asked = {}
    served = b"PK\x05\x06" + b"\0" * 18                        # an empty zip

    class Gaia:
        @staticmethod
        def load_data(**kw):
            asked.update(kw)
            with open("datalink_output_20261202T000000.000000.zip", "wb") as f:   # where astroquery writes it
                f.write(served)

    monkeypatch.setitem(sys.modules, "astroquery.gaia", types.SimpleNamespace(Gaia=Gaia))
    monkeypatch.chdir(tmp_path)
    assert archive.load_raw_epochs([3, 1, 2], retrieval_type="EPOCH_PHOTOMETRY_CCD") == served
    assert asked["retrieval_type"] == "EPOCH_PHOTOMETRY_CCD"
    assert archive.load_raw_epochs([3, 1, 2]) == served
    assert asked["valid_data"] is False and asked["dump_to_file"] is True and asked["ids"] == [3, 1, 2]
    assert asked["data_release"] == archive.DR4_RELEASE and asked["retrieval_type"] == "EPOCH_PHOTOMETRY"
    assert os.getcwd() == str(tmp_path) and not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="at most"):
        archive.load_raw_epochs(np.arange(archive.DATALINK_MAX + 1))
