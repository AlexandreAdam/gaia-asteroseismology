"""DR4's quiet stars to the instrument's fit, end to end on simulated stars (T1.16 (h), T1.18 item 5): quiet stars drawn
with a planted instrument (``simulation.quiet_stars``), written as DR4's epoch photometry, served by a fake DataLink,
fetched into raw batches, each batch into a clean file (``epochs-to-clean``), the clean files into ``instrument-fit``'s
input (``quiet-epochs``), and fitted. The input holds each star's G epochs as simulated, up to its own scale, with the
same times; a batch without a clean file is skipped by its summary; the fit runs on it."""
import io
import json
import zipfile

import numpy as np

from gaia_asteroseismology.observations import gaia_archive as archive


def zipped(table) -> bytes:
    vot, out = io.BytesIO(), io.BytesIO()
    table.write(vot, format="votable")
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("EPOCH_PHOTOMETRY.xml", vot.getvalue())
    return out.getvalue()


def simulated_quiet_survey(n, rng):
    """n quiet stars' arrays (``draw_quiet_stars``), their DR4 epoch table (G only: BP and RP absent) and gaia_source
    columns."""
    from astropy.table import Table

    from gaia_asteroseismology.observations.photometric_systems import GAIA_DR3, Band
    from gaia_asteroseismology.simulation.dr4_files import dr4_epoch_columns, encode_transit_id
    from gaia_asteroseismology.simulation.epoch_library import build_epoch_library
    from gaia_asteroseismology.simulation.quiet_stars import SCENARIOS, draw_quiet_stars
    lib = build_epoch_library(200, np.random.default_rng(0), split_seed=2026)
    arrays, truth = draw_quiet_stars(n, lib, SCENARIOS["nominal"], rng)
    flux = 10 ** (-0.4 * (arrays["G"] - GAIA_DR3.zero_point(Band.G)))         # the star's flux at its G [e⁻ s⁻¹]
    k, i = np.nonzero(arrays["mask"])
    t = arrays["t"][k, i]
    fov = rng.integers(1, 3, t.size)
    rows = {"source_id": arrays["source_id"][k], "band": np.zeros(t.size, int), "time": t, "fov": fov,
            "transit_id": encode_transit_id(t, fov, rng), "flag": np.zeros(t.size, int),
            "value": arrays["y"][k, i] * flux[k], "error": arrays["sigma"][k, i] * flux[k]}
    order = np.lexsort((rows["time"], rows["source_id"]))
    rows = {name: v[order] for name, v in rows.items()}
    u = truth["u"]
    gaia = {"source_id": arrays["source_id"], "ra": np.rad2deg(np.arctan2(u[:, 1], u[:, 0])) % 360,
            "dec": np.rad2deg(np.arcsin(u[:, 2])), "phot_g_mean_mag": arrays["G"], "bp_rp": arrays["bp_rp"]}
    table = Table({name: np.asarray(v) for name, v in dr4_epoch_columns(rows, rng).items()})
    return arrays, table, gaia


def test_quiet_stars_reach_the_instrument_fit_through_the_dr4_path(tmp_path):
    from gaia_asteroseismology.observations.scan_law import ScanLaw
    from gaia_asteroseismology.simulation.dr4_files import commanded_scan_law_columns
    from gaia_asteroseismology.simulation.nominal_scanning_law import NominalScanningLaw
    from gaia_asteroseismology.tasks import get_task
    from gaia_asteroseismology.tasks.registry import TaskContext
    arrays, table, gaia = simulated_quiet_survey(120, np.random.default_rng(3))
    ids = np.append(arrays["source_id"], int(arrays["source_id"].max()) + 1)    # the last: asked, no epochs, alone
    archive.fetch_raw_epochs(ids, tmp_path / "raw", per_call=50, per_file=60,
                             load=lambda q: zipped(table[np.isin(table["source_id"], q)]), wait=0)
    np.savez(tmp_path / "quiet.npz", **gaia)
    nsl = NominalScanningLaw()
    ScanLaw.from_table(commanded_scan_law_columns(nsl, nsl.t), every=1, release="simulated").write(tmp_path / "scan.npz")
    out = tmp_path / "run"
    clean = get_task("epochs-to-clean").function
    summaries = [clean(TaskContext("r", "clean", i, 3, out), batches=str(tmp_path / "raw"),
                       sources=str(tmp_path / "quiet.npz"), scan_law=str(tmp_path / "scan.npz")) for i in range(3)]
    assert summaries[2]["clean_file"] is None                     # the star without epochs: a summary, no file

    counts = get_task("quiet-epochs").function(TaskContext("r", "quiet", 0, 1, out), clean=str(out / "clean"),
                                               batches=3)
    assert counts["batches_without_file"] == 1 and counts["files"] == 2
    from gaia_asteroseismology.observations.common_dimming import in_common_windows
    usable = arrays["mask"] & (arrays["y"] > 0) & ~in_common_windows(arrays["t"])   # the clean-up drops DR4's windows
    assert counts["stars"] == int(np.sum(usable.sum(1) >= 30))
    with np.load(out / "quiet" / "epochs.npz") as f:
        got = {name: f[name] for name in f.files}
    assert json.loads((out / "quiet" / "summary.json").read_text())["stars"] == counts["stars"]
    assert str(got.pop("common_windows")) == counts["common_windows_version"] == "dr4-w1"   # the version, carried (R5)
    where = {int(s): k for k, s in enumerate(arrays["source_id"])}
    for j, sid in enumerate(got["source_id"]):
        k = where[int(sid)]
        m, keep = got["mask"][j], usable[k]
        assert m.sum() == keep.sum()
        np.testing.assert_allclose(got["t"][j][m], arrays["t"][k][keep], atol=1e-9)
        scale = arrays["y"][k][keep] / (1 + got["y"][j][m])         # F/F_ref − 1: one F_ref per star
        np.testing.assert_allclose(scale, scale[0], rtol=1e-5)
        np.testing.assert_allclose(arrays["sigma"][k][keep] / got["sigma"][j][m], scale[0], rtol=1e-5)
        assert got["G"][j] == arrays["G"][k] and got["bp_rp"][j] == arrays["bp_rp"][k]

    fit = get_task("instrument-fit").function(TaskContext("r", "fit", 0, 1, out), epochs=str(out / "quiet" / "epochs.npz"),
                                              iterations=2, no_scale_check=True, drift_bin=0.0, min_stars=5)
    assert fit["stars"] == counts["stars"] and (out / "fit" / "instrument.npz").exists()
    j0 = np.array(json.loads((out / "fit" / "summary.json").read_text())["j0"], dtype=float)
    assert np.isfinite(j0).sum() >= 3
    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    assert InstrumentFit.from_npz(out / "fit" / "instrument.npz").windows() == "dr4-w1"
    assert json.loads((out / "fit" / "summary.json").read_text())["common_windows"] == "dr4-w1"
