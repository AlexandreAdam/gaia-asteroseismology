"""The per-CCD photometry: the transit from its CCDs, the gate read off them, the flags, and reading DataLink zips."""
import io
import zipfile

import numpy as np
import pytest

from gaia_asteroseismology.observations import ccd_photometry as cp


def _gated_sample(rng, n=40_000, step=11.1, ratio=1.37):
    """Transits with an SM magnitude, AF fluxes in e⁻/s and photon errors; brighter than ``step`` the integration is
    shorter, so the relative error is ``ratio`` times larger at a given flux."""
    sm = rng.uniform(10.5, 11.7, n)
    flux = 1e6 * 10 ** (-0.4 * (sm - 11.0))
    q = np.where(sm < step, 1.0 * ratio, 1.0)
    afe = q[:, None] * np.sqrt(flux)[:, None] * np.ones((1, 9))
    af = flux[:, None] + afe * rng.normal(size=(n, 9))
    return sm, af, afe


def test_transit_flux_is_the_weighted_mean_and_its_error_the_scatter():
    af = np.array([[100.0, 102, 98, 101, np.nan, 99, 100, 103, 97]])
    afe = np.array([[1.0, 2, 1, 1, 1, 1, 2, 1, 1]])
    f, e, n = cp.transit_flux(af, afe)
    w = 1 / afe[0, np.isfinite(af[0])] ** 2
    assert f[0] == pytest.approx(np.sum(w * af[0, np.isfinite(af[0])]) / w.sum())
    assert e[0] == pytest.approx(np.nanstd(af[0], ddof=1) / np.sqrt(8)) and n[0] == 8
    keep = np.isfinite(af) & (np.arange(9) < 3)
    f3, e3, n3 = cp.transit_flux(af, afe, keep)
    assert n3[0] == 3 and np.isfinite(e3[0])
    assert np.isnan(cp.transit_flux(af, afe, np.arange(9)[None, :] < 2)[1][0])     # fewer than 3 CCDs: no error


def test_gate_steps_and_state_find_a_planted_gate():
    rng = np.random.default_rng(1)
    sm, af, afe = _gated_sample(rng)
    q = cp.transit_index(af, afe)
    steps = cp.gate_steps(sm, q, lo=10.5, hi=11.7)
    assert len(steps) == 1 and steps[0] == pytest.approx(11.1, abs=0.06)
    which, gated = cp.gate_state(sm, q, steps)
    near = which == 0
    assert np.mean(gated[near] == (sm[near] < 11.1)) > 0.99


def test_flags_by_the_data_model():
    proc = np.zeros((2, 20), int)
    proc[0, 2] = 1 << 8                          # AF2 saturation removed (set 1)
    proc[0, 12] = 5 << 3                         # AF2: 5 saturated samples discarded, coded (set 2)
    sat = cp.saturated(proc)
    assert sat.shape == (2, 9) and sat[0, 1] and sat.sum() == 1
    assert cp.saturated_samples(proc)[0, 1] == 5
    assert cp.bit(np.array([4, 3]), cp.MULTI_GATE).tolist() == [True, False]


def test_read_zip_reads_nested_datalink_zips():
    from astropy.io.votable import from_table, writeto
    from astropy.table import Table
    n = 3
    t = Table({"source_id": np.arange(n, dtype=np.int64), "transit_id": np.arange(n, dtype=np.int64) * 10,
               "af_obs_time": np.full((n, 9), 2000.0), "af_flux": np.full((n, 9), 1e5),
               "af_flux_error": np.full((n, 9), 300.0), "sm_mag": np.full(n, 11.2),
               "transit_acq_flags": np.full(n, 8192, np.int16), "ccd_acq_flags": np.full((n, 10), 4, np.int16),
               "ccd_proc_flags": np.zeros((n, 20), np.int16), "phot_ccd_proc_flags": np.zeros((n, 12), np.int16)})
    vot = io.BytesIO()
    writeto(from_table(t), vot)
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("EPOCH_PHOTOMETRY_CCD_DATAMODEL_GAIA.xml", vot.getvalue())
    outer = io.BytesIO()
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr("call_0000.zip", inner.getvalue())
        z.writestr("call_0001.zip", inner.getvalue())
        z.writestr("manifest.json", "{}")
    outer.seek(0)
    path = __import__("pathlib").Path(__import__("tempfile").mkdtemp()) / "batch.zip"
    path.write_bytes(outer.getvalue())
    C = cp.read_zip(path)
    assert C["af"].shape == (2 * n, 9) and C["ccd_proc"].shape == (2 * n, 20) and C["phot_proc"].shape == (2 * n, 12)
    assert cp.bit(C["ccd_acq"][:, 2:10], cp.MULTI_GATE).all() and np.all(C["sm_mag"] == 11.2)
