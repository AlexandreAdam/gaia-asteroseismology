"""Tests for lightcurve_set.py: ragged storage, identity, reordering, padded batches."""
import numpy as np
import pytest

from gaia_asteroseismology.observations import Unit
from gaia_asteroseismology.observations.lightcurve import LightCurve
from gaia_asteroseismology.observations.lightcurve_set import COLUMNS, PAD_MULTIPLE, LightCurveSet

RNG = np.random.default_rng(11)


def random_lc(source_id, n_transit, scan_angle=False, rng=RNG):
    """One star, n_transit transits; each transit observed in a random subset of bands."""
    t0 = np.sort(rng.uniform(1700, 2700, n_transit))
    rows = [(t + 1e-5 * b, b, 1000 * k + 7) for k, t in enumerate(t0) for b in range(3)
            if rng.random() < (0.95 if b == 0 else 0.8)]
    t = np.array([r[0] for r in rows])
    band = np.array([r[1] for r in rows], int)
    tid = np.array([r[2] for r in rows], int)
    flux = 1e4 * (1 + band) * (1 + 0.1 * rng.standard_normal(t.size))
    psi = rng.uniform(-np.pi, np.pi, t.size) if scan_angle else None
    return LightCurve.from_arrays(source_id, t, flux, 0.01 * flux, band, Unit.gaia_flux,
                                  fov=rng.integers(1, 3, t.size), psi=psi, transit_id=tid,
                                  flag=(rng.random(t.size) < 0.05).astype(np.uint16))


@pytest.fixture(scope="module")
def lcs():
    lengths = np.concatenate([[0, 1], RNG.integers(5, 150, 120)])
    return [random_lc(10_000 + 3 * i, int(n)) for i, n in enumerate(lengths)]


@pytest.fixture(scope="module")
def lcset(lcs):
    return LightCurveSet.from_lightcurves(lcs)


def same_lc(a, b):
    return (a.source_id == b.source_id and a.unit is b.unit
            and all(np.array_equal(getattr(a, c), getattr(b, c))
                    for c in ("value", "error", "band", "transit_id", "flag"))
            and np.array_equal(a.t, b.t) and np.array_equal(a.epochs.fov, b.epochs.fov))


def identity_and_values(lc_iter):
    """{(source_id, transit_id, band): (time, value, error)} over all measurements."""
    return {(lc.source_id, int(k), int(b)): (t, v, e)
            for lc in lc_iter for k, b, t, v, e in zip(lc.transit_id, lc.band, lc.t, lc.value,
                                                        lc.error, strict=True)}


# ---------------------------------------------------------------- storage
def test_ragged_layout(lcs, lcset):
    assert len(lcset) == len(lcs) and lcset.n_rows == sum(lc.n for lc in lcs)
    assert lcset.start[0] == 0 and np.array_equal(lcset.start[1:], np.cumsum(lcset.count)[:-1])
    for c in COLUMNS:
        assert getattr(lcset, c).shape == (lcset.n_rows,)


def test_get_returns_the_original_light_curves(lcs, lcset):
    assert all(same_lc(lcset[j], lc) for j, lc in enumerate(lcs))
    assert same_lc(lcset[-1], lcs[-1])
    assert same_lc(lcset.by_id(lcs[7].source_id), lcs[7])


def test_columns_are_read_only(lcset):
    with pytest.raises(ValueError):
        lcset.value[0] = 0.0


def test_scan_angle_kept_when_every_star_has_it():
    s = LightCurveSet.from_lightcurves([random_lc(i, 20, scan_angle=True) for i in range(3)])
    assert s.has_scan_angle and s[1].epochs.has_scan_angle


def _cols(n):
    return {c: np.zeros(n) for c in COLUMNS}


@pytest.mark.parametrize("args, msg", [
    (([1, 2], [0, 5], [3, 2], _cols(5)), "contiguous"),
    (([1, 1], [0, 3], [3, 2], _cols(5)), "unique"),
    (([1, 2], [0, 3], [3, 2], _cols(4)), "shape"),
    (([1], [0], [2], {**_cols(2), "time": np.array([2.0, 1.0])}), "sorted within"),
])
def test_validation(args, msg):
    with pytest.raises(ValueError, match=msg):
        LightCurveSet(*args, unit=Unit.gaia_flux)


def test_unsorted_times_across_stars_are_fine():
    cols = {**_cols(4), "time": np.array([5.0, 6.0, 1.0, 2.0])}
    assert len(LightCurveSet([1, 2], [0, 2], [2, 2], cols, Unit.gaia_flux)) == 2


# ---------------------------------------------------------------- reordering keeps identity
def test_sorted_by_length(lcs, lcset):
    s = lcset.sorted_by_length()
    assert np.all(np.diff(s.count) >= 0)
    assert all(same_lc(s[k], lcs[s.original_index[k]]) for k in range(len(s)))
    assert identity_and_values(s) == identity_and_values(lcs)


def test_take_composes_original_index(lcset):
    a = lcset.take([5, 2, 9]).take([2, 0])
    assert a.original_index.tolist() == [9, 5]


# ---------------------------------------------------------------- units
@pytest.mark.parametrize("unit", list(Unit))
def test_set_conversion_matches_per_star(lcs, lcset, unit):
    conv = lcset.to(unit)
    for j in (2, 30, 99):
        ref = lcs[j].to(unit)
        assert np.allclose(conv[j].value, ref.value, rtol=1e-12, equal_nan=True)
        assert dict(conv[j].f_ref) == pytest.approx(dict(ref.f_ref))
    back = conv.to(Unit.gaia_flux)
    assert np.allclose(back.value, lcset.value, rtol=1e-12)


# ---------------------------------------------------------------- batches
@pytest.mark.parametrize("sort", [False, True])
def test_batches_round_trip_identity_and_values(lcset, sort):
    s = lcset.sorted_by_length() if sort else lcset
    seen = {}
    for b in s.batches(16):
        assert b.shape[1] % PAD_MULTIPLE == 0 and b.shape[1] >= b.n_valid.max()
        assert np.array_equal(b.mask.sum(1), b.n_valid)
        for j in range(b.shape[0]):
            m = b.mask[j]
            for k, band, t, v, e in zip(b.transit_id[j][m], b.band[j][m], b.time[j][m],
                                        b.value[j][m], b.error[j][m], strict=True):
                seen[(int(b.source_id[j]), int(k), int(band))] = (t, v, e)
    assert seen == identity_and_values(lcset)


def test_mask_is_a_prefix_and_padding_is_finite(lcset):
    for b in lcset.batches(32):
        k = np.arange(b.shape[1])
        assert np.array_equal(b.mask, k[None, :] < b.n_valid[:, None])
        for c in ("time", "value", "error"):
            assert np.all(np.isfinite(getattr(b, c)))
        assert np.all(b.error[~b.mask] == 1.0) and np.all(b.transit_id[~b.mask] == -1)


def masked_gaussian_loglike(value, error, mask, mean):
    """Σ over real cells of log N(value | mean, error²): a likelihood that honours the mask."""
    r = (value - mean[:, None]) / error
    return np.where(mask, -0.5 * r**2 - np.log(error) - 0.5 * np.log(2 * np.pi), 0.0).sum(1)


def test_padding_is_invisible_to_masked_computation(lcset):
    b = lcset.batch(0, len(lcset))
    mean = np.array([v.mean() if v.size else 0.0 for v in b.unpad("value")])
    batched = masked_gaussian_loglike(b.value, b.error, b.mask, mean)
    per_star = [masked_gaussian_loglike(lc.value[None], lc.error[None], np.ones((1, lc.n), bool),
                                        mean[j:j + 1])[0] for j, lc in enumerate(lcset)]
    assert np.allclose(batched, per_star, rtol=1e-12)
    # Overwrite every padded cell with garbage: the result must not move.
    junk_v = np.where(b.mask, b.value, RNG.normal(0, 1e6, b.shape))
    junk_e = np.where(b.mask, b.error, RNG.uniform(1e-3, 1e3, b.shape))
    assert np.array_equal(masked_gaussian_loglike(junk_v, junk_e, b.mask, mean), batched)


def test_sorting_reduces_padding(lcset):
    def waste(s):
        cells = sum(b.mask.size for b in s.batches(16))
        return cells / s.n_rows - 1
    assert waste(lcset.sorted_by_length()) < waste(lcset)
    assert waste(lcset.sorted_by_length()) < 0.35


def test_unpad(lcset):
    b = lcset.batch(3, 8)
    assert all(np.array_equal(v, lcset[j].value) for v, j in zip(b.unpad("value"), range(3, 8),
                                                                  strict=True))


def test_empty_star_in_batch(lcs, lcset):
    b = lcset.batch(0, 2)          # stars with 0 transits and 1 transit (1-3 band rows)
    assert b.n_valid.tolist() == [0, lcs[1].n] and lcs[1].n >= 1 and b.shape == (2, PAD_MULTIPLE)
    assert not b.mask[0].any()


def test_sorted_batches_split_where_width_changes(lcset):
    s = lcset.sorted_by_length()
    batches = list(s.batches(1000))
    assert sum(b.shape[0] for b in batches) == len(s)
    for b in batches:          # each batch only pads up to the next multiple of 32
        assert b.shape[1] == PAD_MULTIPLE * max(1, -(-int(b.n_valid.max()) // PAD_MULTIPLE))
        assert b.shape[1] - b.n_valid.min() < PAD_MULTIPLE or b.n_valid.min() == 0


def test_unsorted_set_does_not_split(lcset):
    assert [b.shape[0] for b in lcset.batches(50)] == [50, 50, 22]
