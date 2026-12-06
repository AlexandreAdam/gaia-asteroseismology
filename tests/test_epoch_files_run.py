"""``epochs-to-clean`` end to end on simulated DR4 stars: written as DR4's epoch photometry, served by a fake DataLink,
fetched into raw batches (``gaia_archive.fetch_raw_epochs``), then each batch into a clean file. The clean files hold
the listed stars only, all three bands and ψ, the same rows as the reader's direct path, the batch's provenance, and
give the stage its input; a batch without listed epochs gives a summary and no file; a rerun redoes nothing."""
import io
import json
import zipfile

import numpy as np
import pytest

from gaia_asteroseismology.observations import gaia_archive as archive
from gaia_asteroseismology.observations import gaia_epochs as ge
from gaia_asteroseismology.observations.file_schema import BAND_CODES


@pytest.fixture(scope="module")
def survey(tmp_path_factory):
    """Eight simulated stars: their DR4 epoch table, gaia_source columns and the commanded scan law."""
    from astropy.table import Table

    from gaia_asteroseismology.amortized.stream import challenge_config, stream_rng
    from gaia_asteroseismology.observations.scan_law import ScanLaw
    from gaia_asteroseismology.simulation.dr4_files import (
        commanded_scan_law_columns,
        dr4_epoch_columns,
        gaia_source_columns,
    )
    from gaia_asteroseismology.simulation.epoch_library import build_epoch_library
    from gaia_asteroseismology.simulation.nominal_scanning_law import NominalScanningLaw
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    from gaia_asteroseismology.validation.self_challenge import draw_challenge
    lib = build_epoch_library(200, np.random.default_rng(0), split_seed=2026)
    ch = draw_challenge(challenge_config(8, library=lib, split="validation", prior=TemplatePrior(shape_range=(0.0, 0.0))),
                        stream_rng(1, "validation", 0))
    sim = {k: np.asarray(v) for k, v in ch.rows.items()}
    table = Table({k: np.asarray(v) for k, v in dr4_epoch_columns(sim, np.random.default_rng(1)).items()})
    nsl = NominalScanningLaw()
    scan = ScanLaw.from_table(commanded_scan_law_columns(nsl, nsl.t), every=1, release="simulated")
    return {"table": table, "gaia": {k: np.asarray(v) for k, v in gaia_source_columns(ch.sources).items()},
            "scan": scan, "dir": tmp_path_factory.mktemp("survey")}


def zipped(table) -> bytes:
    vot, out = io.BytesIO(), io.BytesIO()
    table.write(vot, format="votable")
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("EPOCH_PHOTOMETRY.xml", vot.getvalue())
    return out.getvalue()


def test_raw_batches_become_the_stages_clean_files(survey):
    from gaia_asteroseismology.observations.hdf5_files import read_lightcurves
    from gaia_asteroseismology.star_inference.evidence_pipeline import star_data
    from gaia_asteroseismology.tasks import get_task
    from gaia_asteroseismology.tasks.registry import TaskContext
    root, table, gaia = survey["dir"], survey["table"], survey["gaia"]
    stars = np.unique(np.asarray(table["source_id"], np.int64))
    silent = int(stars.max()) + 1000                           # listed, asked for, no epochs: alone in the last batch
    unlisted = int(stars[1])                                   # fetched, then dropped from the list
    ids = np.append(stars, silent)
    archive.fetch_raw_epochs(ids, root / "raw", per_call=2, per_file=4,
                             load=lambda q: zipped(table[np.isin(table["source_id"], q)]), wait=0)
    listed = {k: np.append(v, v[:1]) for k, v in gaia.items()}  # the silent star's row: a copy, its own id
    listed["source_id"][-1] = silent
    keep = listed["source_id"] != unlisted
    np.savez(root / "list.npz", **{k: v[keep] for k, v in listed.items()})
    survey["scan"].write(root / "scan_law.npz")

    run = get_task("epochs-to-clean").function
    out = root / "run"
    summaries = [run(TaskContext("r", "clean", i, 3, out), batches=str(root / "raw"), sources=str(root / "list.npz"),
                     scan_law=str(root / "scan_law.npz")) for i in range(3)]
    assert [s["clean_file"] for s in summaries] == ["clean_0000.h5", "clean_0001.h5", None]
    assert summaries[2]["stars"] == 0 and summaries[2]["no_epochs"] == 1
    assert json.loads((out / "clean" / "summary_0002.json").read_text()) == summaries[2]

    files = [read_lightcurves(out / "clean" / f"clean_{i:04d}.h5") for i in range(2)]
    got = np.concatenate([f.lightcurves.source_id for f in files])
    assert set(got) == set(stars) - {unlisted}                 # the listed stars only
    for f in files:
        assert f.lightcurves.has_scan_angle and set(np.unique(f.lightcurves.band)) == set(BAND_CODES.values())
        assert f.attrs["gaia_release"] == "DR4" and f.attrs["raw_batch"].startswith("batch_")
        assert len(f.attrs["raw_batch_sha256"]) == 64

    # the same rows as the reader's direct path on the whole table (exchange file → read)
    src = ge.sources_from_gaia({k: v[keep] for k, v in listed.items()})
    rows = ge.epoch_rows(ge.as_columns(table), "DR4")
    from gaia_asteroseismology.observations.common_dimming import in_common_windows
    keep_rows = np.isin(rows["source_id"], src["source_id"]) & ~in_common_windows(rows["time"])   # the clean-up drops
    rows = {k: v[keep_rows] for k, v in rows.items()}                                            # DR4's common windows
    direct = read_lightcurves(ge.write_exchange_file(root / "direct.h5", src, ge.attach_scan_angles(rows, src, survey["scan"])))
    for f in files:
        for lc in f.lightcurves:
            ref = direct.lightcurves.by_id(lc.source_id)
            np.testing.assert_array_equal(lc.t, ref.t)
            np.testing.assert_array_equal(lc.value, ref.value)
            np.testing.assert_array_equal(lc.band, ref.band)
            np.testing.assert_array_equal(lc.epochs.psi, ref.epochs.psi)

    star = star_data(files[0].lightcurves[0], files[0].sources[0], bands=("G",))   # the stage's input, G only
    assert star.X.shape[1] == 2 + 2 * 3 * 2

    before = (out / "clean" / "clean_0000.h5").stat().st_mtime_ns
    again = run(TaskContext("r", "clean", 0, 3, out), batches=str(root / "missing"), sources="x", scan_law="y")
    assert again == summaries[0] and (out / "clean" / "clean_0000.h5").stat().st_mtime_ns == before


def test_several_batches_a_task_give_the_same_files(survey, tmp_path):
    from gaia_asteroseismology.observations.hdf5_files import read_lightcurves
    from gaia_asteroseismology.tasks import get_task
    from gaia_asteroseismology.tasks.registry import TaskContext
    table, gaia = survey["table"], survey["gaia"]
    stars = np.unique(np.asarray(table["source_id"], np.int64))
    archive.fetch_raw_epochs(stars, tmp_path / "raw", per_call=2, per_file=3,
                             load=lambda q: zipped(table[np.isin(table["source_id"], q)]), wait=0)
    np.savez(tmp_path / "list.npz", **gaia)
    survey["scan"].write(tmp_path / "scan_law.npz")
    paths = {"batches": str(tmp_path / "raw"), "sources": str(tmp_path / "list.npz"),
             "scan_law": str(tmp_path / "scan_law.npz")}
    run = get_task("epochs-to-clean").function
    n = 3                                                       # 8 stars, 3 a batch
    for i in range(n):
        run(TaskContext("r", "clean", i, n, tmp_path / "one"), **paths)
    done = [run(TaskContext("r", "clean", i, 2, tmp_path / "two"), per_task=2, n_batches=n, **paths) for i in range(2)]
    assert [d["batches"] for d in done] == [["batch_0000.zip", "batch_0001.zip"], ["batch_0002.zip"]]
    assert sum(d["stars"] for d in done) == stars.size
    for k in range(n):
        a, b = (tmp_path / d / "clean" for d in ("one", "two"))
        assert json.loads((a / f"summary_{k:04d}.json").read_text()) == json.loads((b / f"summary_{k:04d}.json").read_text())
        la, lb = (read_lightcurves(d / f"clean_{k:04d}.h5").lightcurves for d in (a, b))
        np.testing.assert_array_equal(la.source_id, lb.source_id)
        np.testing.assert_array_equal(la.band, lb.band)
        np.testing.assert_array_equal(np.concatenate([lc.value for lc in la]), np.concatenate([lc.value for lc in lb]))
    with pytest.raises(ValueError, match="takes no batch"):
        run(TaskContext("r", "clean", 2, 3, tmp_path / "two"), per_task=2, n_batches=n, **paths)
    with pytest.raises(ValueError, match="--n-batches"):
        run(TaskContext("r", "clean", 0, 1, tmp_path / "two"), per_task=2, **paths)
