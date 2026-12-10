"""DR4's commanded_scan_law into each transit's scan angle (``observations.scan_law``): the simulator's ψ recovered from
a table written as DR4 serves it, and the guards on the table's convention, the times and the stars."""
import numpy as np
import pytest

from gaia_asteroseismology.coordinates import ecliptic_to_unit_vector
from gaia_asteroseismology.observations.scan_law import COLUMNS, ScanLaw
from gaia_asteroseismology.simulation.dr4_files import commanded_scan_law_columns
from gaia_asteroseismology.simulation.nominal_scanning_law import NominalScanningLaw, scan_angle


@pytest.fixture(scope="module")
def law():
    return NominalScanningLaw()


@pytest.fixture(scope="module")
def table(law):
    return commanded_scan_law_columns(law, law.t)          # the law's own 10-minute grid


def _wrap(x):
    return np.angle(np.exp(1j * x))


def test_the_simulators_scan_angle_is_recovered_from_the_table(law, table):
    sl = ScanLaw.from_table(table, every=1)
    rng = np.random.default_rng(3)
    for lon, lat in zip(rng.uniform(0, 360, 6), np.degrees(np.arcsin(rng.uniform(-1, 1, 6))), strict=True):
        u = ecliptic_to_unit_vector(lon, lat)
        t, fov = law.transits(u)
        psi = sl.scan_angles(t, fov, np.broadcast_to(u, (t.size, 3)))
        np.testing.assert_allclose(_wrap(psi - scan_angle(law, u, t)), 0.0, atol=1e-6)   # the sign too, not mod π


def test_a_decimated_table_keeps_the_angle(law, table):
    sl = ScanLaw.from_table(table, every=6)                 # one sample an hour: the axis moves ~0.2 deg
    u = ecliptic_to_unit_vector(40.0, -20.0)
    t, fov = law.transits(u)
    psi = sl.scan_angles(t, fov, np.broadcast_to(u, (t.size, 3)))
    assert np.max(np.abs(_wrap(psi - scan_angle(law, u, t)))) < 1e-3


def test_a_scan_angle_read_with_the_opposite_sense_is_refused(table):
    flipped = {**table, **{f"scan_angle_fov{f}": (table[f"scan_angle_fov{f}"] + 180.0) % 360 for f in (1, 2)}}
    with pytest.raises(ValueError, match="from the Sun"):
        ScanLaw.from_table(flipped, every=60)


def test_a_scan_angle_measured_west_of_north_is_refused(table):
    mirrored = {**table, **{f"scan_angle_fov{f}": (-table[f"scan_angle_fov{f}"]) % 360 for f in (1, 2)}}
    with pytest.raises(ValueError, match="two fields"):
        ScanLaw.from_table(mirrored, every=60)


def test_a_star_off_the_scan_circle_is_refused(law, table):
    sl = ScanLaw.from_table(table, every=60)
    u = ecliptic_to_unit_vector(10.0, 30.0)
    t, fov = law.transits(u)
    other = ecliptic_to_unit_vector(100.0, -50.0)
    with pytest.raises(ValueError, match="off the scan circle"):
        sl.scan_angles(t, fov, np.broadcast_to(other, (t.size, 3)))
    with pytest.raises(ValueError, match="outside"):
        sl.scan_angles(np.array([law.t[-1] + 10.0]), np.array([1]), u[None])
    with pytest.raises(ValueError, match="fov"):
        sl.scan_angles(t[:1], np.array([3]), u[None])


def test_the_tables_columns_are_required(table):
    with pytest.raises(KeyError, match="scan_angle_fov2"):
        ScanLaw.from_table({k: v for k, v in table.items() if k != "scan_angle_fov2"})
    assert set(COLUMNS) <= set(table)


def test_the_compact_form_round_trips(tmp_path, table):
    sl = ScanLaw.from_table(table, every=60, release="simulated")
    back = ScanLaw.read(sl.write(tmp_path / "scan_law.npz"))
    np.testing.assert_array_equal(back.time, sl.time)
    np.testing.assert_array_equal(back.axis, sl.axis)
    assert back.meta == sl.meta and back.meta["every"] == 60 and back.meta["release"] == "simulated"


def test_each_star_s_visits_are_its_transits_directions(law, table):
    """``visit_angles`` from the law alone: one visit per group of the simulator's transits (runs of 6-hour turns),
    each transit's ψ near its visit's (within 1° typically; ψ turns faster during a visit near the ecliptic pole)."""
    sl = ScanLaw.from_table(table, every=1)
    for lon, lat in ((40.0, -20.0), (200.0, 5.0), (120.0, 70.0)):
        u = ecliptic_to_unit_vector(lon, lat)
        t, _ = law.transits(u)
        psi = scan_angle(law, u, t)
        visits = sl.visit_angles(u[None])[0]
        groups = 1 + int(np.sum(np.diff(np.sort(t)) > 2.0))
        assert abs(visits.size - groups) <= 0.1 * groups + 2, (visits.size, groups)
        near = np.min(np.abs(_wrap(psi[:, None] - visits[None, :])), axis=1)
        assert np.median(near) < np.deg2rad(1.0) and np.quantile(near, 0.95) < np.deg2rad(10.0)
