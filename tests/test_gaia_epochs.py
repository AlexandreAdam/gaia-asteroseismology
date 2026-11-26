"""The DR4 reader (``observations.gaia_epochs``) and the fake DR4 files (``simulation.dr4_files``): real DR3 epoch
photometry through the reader, DR4's flags onto ours, and simulated stars written as DR4 and read back unchanged."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.observations import gaia_epochs as ge
from gaia_asteroseismology.observations.file_schema import FLAG_UNUSABLE

DATA = Path(__file__).parent / "data"
GAIA = DATA / "dr3_epoch_photometry_gaia.ecsv"


def flatten(table):
    spec = importlib.util.spec_from_file_location("ga", Path(__file__).parents[1] / "studies" / "gaia_archive.py")
    ga = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ga)
    return ga.flatten_per_source(table)


@pytest.mark.skipif(not GAIA.exists(), reason="fixture missing: run tests/data/fetch_dr3_epoch_sample.py")
def test_real_dr3_epochs_become_a_valid_exchange_file(tmp_path):
    from astropy.table import Table

    from gaia_asteroseismology.observations.hdf5_files import read_lightcurves
    flat = flatten(Table.read(GAIA, format="ascii.ecsv"))
    rows = ge.epoch_rows(flat, "DR3")
    n = len(flat["transit_id"])
    assert np.bincount(rows["band"]).tolist() == [n, n, n]                 # three bands per transit
    assert set(np.unique(rows["fov"])) <= {1, 2}
    np.testing.assert_array_equal(rows["time"][rows["band"] == 0], flat["g_transit_time"])
    bad = (rows["flag"] & FLAG_UNUSABLE).astype(bool)
    assert np.all(~np.isfinite(np.concatenate([flat["g_transit_flux"], flat["bp_flux"], flat["rp_flux"]])) <= bad)
    sources = {"source_id": np.unique(flat["source_id"]), "ra": np.zeros(3), "dec": np.zeros(3)}
    lcf = read_lightcurves(ge.write_exchange_file(tmp_path / "dr3.h5", sources, rows, "DR3"))
    assert sum(len(lc) for lc in lcf.lightcurves) == int((~bad).sum())


def test_dr4_flags_map_onto_our_bits():
    n = 6
    cols = {"source_id": np.arange(n), "transit_id": np.zeros(n, np.int64), "g_n_obs": np.array([9, 0, 9, 9, 9, 9]),
            "transit_acq_flags": np.array([1 << 13, 1 << 13, (1 << 13) | (1 << 3), (1 << 13) | 2, 1 << 13, 1 << 13]),
            "transit_proc_flags": np.array([0, 0, 0, 0, 2, 1 << 10]),
            "phot_ccd_proc_flags": np.zeros((n, 12), int), "xp_ccd_info_flags": np.zeros((n, 2), int)}
    cols["phot_ccd_proc_flags"][5, 3] = 1 << 8                                 # AF3: a satellite event
    for b in ("g", "bp", "rp"):
        cols[f"{b}_obs_time" if b != "g" else "g_obs_time"] = np.arange(n, dtype=float)
        cols[f"{b}_flux"], cols[f"{b}_flux_error"] = np.full(n, 100.0), np.full(n, 1.0)
    rows = ge.epoch_rows(cols, "DR4")
    flag = {(int(s), int(b)): int(f) for s, b, f in zip(rows["source_id"], rows["band"], rows["flag"], strict=True)}
    assert flag[(0, 0)] == 0 and flag[(1, 0)] & FLAG_UNUSABLE                     # g_n_obs = 0: G unusable
    assert flag[(2, 1)] & FLAG_UNUSABLE and not flag[(2, 2)] & FLAG_UNUSABLE      # no BP window: BP only
    assert flag[(3, 1)] >> ge.FLAG_MAP["truncated"] & 1                           # BP window truncated
    assert flag[(4, 0)] >> ge.FLAG_MAP["multiple_source"] & 1                     # IPD found two sources
    assert flag[(5, 0)] >> ge.FLAG_MAP["colour"] & 1 and flag[(5, 0)] >> ge.FLAG_MAP["satellite_or_noisy"] & 1
    assert not flag[(5, 1)] >> ge.FLAG_MAP["satellite_or_noisy"] & 1              # AF3's event is not BP's


def test_transit_id_encodes_the_field_of_view_as_gaia_does():
    from gaia_asteroseismology.simulation.dr4_files import encode_transit_id
    rng = np.random.default_rng(0)
    fov = np.array([1, 2, 2, 1])
    tid = encode_transit_id(np.array([10.0, 500.0, 2000.0, 3900.0]), fov, rng)
    np.testing.assert_array_equal(ge.fov_of(tid), fov)
    assert np.all(np.diff(tid >> 17) > 0)                                          # OBMT follows the time


def test_simulated_stars_written_as_dr4_read_back_unchanged(tmp_path):
    from gaia_asteroseismology.amortized.stream import challenge_config, stream_rng
    from gaia_asteroseismology.observations.hdf5_files import read_lightcurves
    from gaia_asteroseismology.simulation.dr4_files import (
        dr4_epoch_columns,
        gaia_source_columns,
        write_votable,
    )
    from gaia_asteroseismology.simulation.epoch_library import build_epoch_library
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    from gaia_asteroseismology.validation.self_challenge import draw_challenge
    lib = build_epoch_library(200, np.random.default_rng(0), split_seed=2026)
    ch = draw_challenge(challenge_config(8, library=lib, split="validation", prior=TemplatePrior(shape_range=(0.0, 0.0))),
                        stream_rng(1, "validation", 0))
    sim = {k: np.asarray(v) for k, v in ch.rows.items()}
    vot = write_votable(tmp_path / "epoch_photometry.xml", dr4_epoch_columns(sim, np.random.default_rng(1)))
    back = ge.read_epoch_file(vot, "DR4")

    def keyed(r):
        key = np.lexsort((r["time"], r["band"], r["source_id"]))
        return {k: np.asarray(v)[key] for k, v in r.items()}

    a, b = keyed(sim), keyed(back)
    assert len(a["time"]) == len(b["time"])
    for name in ("source_id", "band", "fov"):
        np.testing.assert_array_equal(a[name], b[name])
    np.testing.assert_array_equal(a["time"], b["time"])
    usable = ~(a["flag"] & FLAG_UNUSABLE).astype(bool) & (a["value"] > 0) & (a["error"] > 0)   # Gaia rejects ≤ 0
    np.testing.assert_array_equal(usable, ~(b["flag"] & FLAG_UNUSABLE).astype(bool))
    np.testing.assert_allclose(b["value"][usable], a["value"][usable], rtol=1e-6)        # float32 in DR4
    np.testing.assert_allclose(b["error"][usable], a["error"][usable], rtol=1e-6)
    src = ge.sources_from_gaia(gaia_source_columns(ch.sources))
    with pytest.raises(ValueError, match="commanded_scan_law"):                     # DR4 rows need ψ
        ge.write_exchange_file(tmp_path / "dr4.h5", src, back)
    # ψ joined from DR4's commanded_scan_law, written from the simulator's own law: the simulator's ψ comes back
    from gaia_asteroseismology.observations.scan_law import ScanLaw
    from gaia_asteroseismology.simulation.dr4_files import commanded_scan_law_columns
    from gaia_asteroseismology.simulation.nominal_scanning_law import NominalScanningLaw
    nsl = NominalScanningLaw()
    back = ge.attach_scan_angles(back, src, ScanLaw.from_table(commanded_scan_law_columns(nsl, nsl.t), every=1))
    np.testing.assert_allclose(np.angle(np.exp(1j * (keyed(back)["psi"] - a["psi"]))), 0.0, atol=1e-6)
    lcf = read_lightcurves(ge.write_exchange_file(tmp_path / "dr4.h5", src, back))
    assert sum(len(lc) for lc in lcf.lightcurves) == int(usable.sum())
    assert lcf.lightcurves.has_scan_angle                                           # so the blend columns are built:
    from gaia_asteroseismology.star_inference.evidence_pipeline import star_data
    assert star_data(lcf.lightcurves[0], bands=("G",)).X.shape[1] == 2 + 2 * 3 * 2  # offsets + cos, sin 2kψ per FoV
