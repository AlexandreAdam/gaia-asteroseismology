"""The transit-flags task (``tasks.transit_flags``) on a fake raw batch in the mirror's format: large-error transits
are counted apart, a flag set only on them shows in their share alone, their flux deviation is summed, runs are
counted, masked flags count as off, and the merge sums the tasks."""
import json

import numpy as np
import pytest

from gaia_asteroseismology.tasks import TaskContext
from gaia_asteroseismology.tasks import transit_flags as tf


def fake_batch(path, n_stars=3, n=60, seed=0):
    """Stars at G ≈ 11.2 whose every fifth transit is large-error, 2 % faint, with phot_ccd_proc_flags bit 0 on AF3."""
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("source_id", "g_obs_time", "g_flux", "g_flux_error", "g_n_obs", "g_mag",
                            "phot_ccd_proc_flags", "transit_acq_flags", "transit_proc_flags")}
    for s in range(n_stars):
        t = np.sort(rng.uniform(1700, 3000, n))
        big = np.arange(n) % 5 == 0
        f = np.where(big, 0.98, 1.0) * 6e5
        pp = np.zeros((n, 12), np.int64)
        pp[big, 3] = 1
        pp[0, 5] = -1                                            # a masked cell
        for k, v in (("source_id", np.full(n, 100 + s)), ("g_obs_time", t), ("g_flux", f),
                     ("g_flux_error", np.where(big, 5e-3, 5e-4) * f), ("g_n_obs", np.full(n, 9)),
                     ("g_mag", np.full(n, 11.23)), ("phot_ccd_proc_flags", pp),
                     ("transit_acq_flags", np.full(n, 8192 + 64)), ("transit_proc_flags", np.zeros(n, int))):
            cols[k].append(v)
    np.savez(path, asked=np.arange(100, 100 + n_stars), no_epochs=np.zeros(0, np.int64),
             **{f"e_{k}": np.concatenate(v) for k, v in cols.items()})


def test_large_error_transits_and_their_flags(tmp_path):
    batches = tmp_path / "quiet"
    batches.mkdir()
    for k in range(2):
        fake_batch(batches / f"batch_{k:04d}.npz", seed=k)
    out = tmp_path / "run"
    for i in range(2):
        tf.transit_flags(TaskContext("r", "flags", i, 2, out), batches=str(batches), n_batches=2, per_task=1,
                         windows="kept")
    s = tf.transit_flags_merge(TaskContext("r", "merge", 0, 1, out), from_stage="flags", from_count=2)
    assert s["stars"] == 6 and s["transits"] == [6 * 48, 6 * 12]
    with np.load(out / "merge" / "flags.npz") as f:
        b = int(np.floor((11.23 - 9.0) / 0.1))
        j = list(tf.FEATURES).index("pproc_af_b0")
        assert f["share"][b, j, 1] == pytest.approx(1.0) and f["share"][b, j, 0] == 0.0
        assert f["mean_delta_on"][b, j, 1] == pytest.approx(-0.02)
        assert f["share"][b, list(tf.FEATURES).index("acq_b6"), 0] == 1.0
        assert f["n_obs"][b, 9].tolist() == [6 * 48, 6 * 12]
        assert f["after"][b, 1, 1] == 0                           # never two large in a row here
    assert json.loads((out / "flags" / "summary_0001.json").read_text())["stars"] == 3
    with pytest.raises(ValueError, match="takes no batch"):
        tf.transit_flags(TaskContext("r", "flags", 5, 6, out), batches=str(batches), n_batches=2, per_task=1)


def _study124(monkeypatch, run=None):
    import importlib.util
    from pathlib import Path
    if run:
        monkeypatch.setenv("STUDY124_RUN", run)
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    return s124


def test_study_124_transit_flags_run_is_wired_as_planned(monkeypatch):
    from gaia_asteroseismology.tasks import validate_run
    s124 = _study124(monkeypatch, "transit-flags")
    run = s124.run()
    st = {s.name: s for s in run.stages}
    assert run.name == "dr4-transit-flags-v0" and len(run.stages) == 4
    assert st["quiet"].count == st["giants"].count == 16
    assert st["quiet"].count * st["quiet"].config["per_task"] == st["quiet"].config["n_batches"] == 256
    assert st["quiet"].config["batches"] == "dr4-mirror-quiet-v0/extract/quiet" and "ids" not in st["quiet"].config
    assert st["giants"].config["ids"] == "dr4-mirror-late-v0/ap-merge/precut.npz"
    assert st["giants-merge"].config == {"from_stage": "giants", "from_count": 16}
    for s in run.stages:
        assert s.resources["partition"] == "genx" and s.resources["cpus_per_task"] == 1
    validate_run(run)


def test_the_ccd_sample_is_drawn_once_and_fetched_in_both_products(monkeypatch, tmp_path):
    s124 = _study124(monkeypatch)
    rng = np.random.default_rng(0)
    for path, n in ((s124.QUIET_SOURCES, 9000), (s124.PRECUT_IDS, 3000)):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(tmp_path / path, source_id=np.arange(n) + (0 if n == 9000 else 10**6),
                 phot_g_mean_mag=rng.uniform(8, 14, n))
    ids = s124.ccd_sample_ids(tmp_path)
    assert ids.size == np.unique(ids).size and 3000 < ids.size <= 4000
    assert np.array_equal(s124.ccd_sample_ids(tmp_path), ids)        # read back, not drawn again
    import io
    import zipfile

    from astropy.table import Table

    from gaia_asteroseismology.observations import gaia_archive as archive

    def product(chunk):                                      # one transit a star, in DR4's layout
        vot, out = io.BytesIO(), io.BytesIO()
        Table({"source_id": np.asarray(chunk, np.int64), "transit_id": np.arange(len(chunk))}).write(vot,
                                                                                                    format="votable")
        with zipfile.ZipFile(out, "w") as z:
            z.writestr("p.xml", vot.getvalue())
        return out.getvalue()
    s124.ccd_sample_fetch(root=tmp_path, wait=0, load=product)
    n = -(-ids.size // 500)
    for sub, kind in (("ccd", "EPOCH_PHOTOMETRY_CCD"), ("fov", "EPOCH_PHOTOMETRY")):
        files = sorted((tmp_path / s124.CCD_SAMPLE / sub).glob("batch_*.zip"))
        assert len(files) == n and archive.batch_manifest(files[0])["retrieval_type"] == kind
