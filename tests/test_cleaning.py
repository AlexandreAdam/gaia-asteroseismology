"""Clean-up of raw rows (design M3, D8)."""
import numpy as np
import pytest

from gaia_asteroseismology.observations import cleaning
from gaia_asteroseismology.observations.cleaning import REASONS, clean, row_reasons


def raw(n_star=4, n=30, seed=0):
    """Clean rows of ``n_star`` stars in the given order, already grouped and sorted."""
    rng = np.random.default_rng(seed)
    ids = np.array([900 + 7 * j for j in range(n_star)], np.int64)
    sid = np.repeat(ids, n)
    t = np.concatenate([np.sort(rng.uniform(0, 1000, n)) for _ in ids])
    return ids, dict(source_id=sid, time=t, value=rng.uniform(1e4, 2e4, sid.size),
                     error=rng.uniform(10, 20, sid.size), band=rng.integers(0, 3, sid.size),
                     transit_id=np.tile(np.arange(n), n_star),
                     flag=np.zeros(sid.size, np.uint16))


def test_clean_data_pass_through():
    ids, rows = raw()
    out = clean(ids, rows, "gaia_flux")
    assert out.dropped_row.size == 0
    np.testing.assert_array_equal(out.raw_row, np.arange(rows["time"].size))
    np.testing.assert_array_equal(out.source_id, ids)
    np.testing.assert_array_equal(out.count, 30)
    assert not out.transit_id_assigned


@pytest.mark.parametrize("unit, code, edit", [
    ("gaia_flux", 1, lambda r: r["value"].__setitem__(5, np.nan)),
    ("gaia_flux", 1, lambda r: r["time"].__setitem__(5, np.inf)),
    ("gaia_flux", 1, lambda r: r["error"].__setitem__(5, np.nan)),
    ("gaia_flux", 2, lambda r: r["error"].__setitem__(5, 0.0)),
    ("gaia_flux", 3, lambda r: r["value"].__setitem__(5, -3.0)),
    ("flux_density_jy", 3, lambda r: r["value"].__setitem__(5, 0.0)),
    ("relative_flux", 3, lambda r: r["value"].__setitem__(5, -1.0)),
    ("gaia_flux", 4, lambda r: r["flag"].__setitem__(5, 1 | 4)),
    ("gaia_flux", 5, lambda r: [r[k].__setitem__(5, r[k][3]) for k in ("transit_id", "band")]),
])
def test_each_rule_drops_exactly_its_row(unit, code, edit):
    ids, rows = raw()
    if unit == "relative_flux":
        rows["value"] = rows["value"] * 0 + 0.01
    edit(rows)
    out = clean(ids, rows, unit)
    np.testing.assert_array_equal(out.dropped_row, [5])
    np.testing.assert_array_equal(out.dropped_reason, [code])
    assert out.summary()[REASONS[code]] == 1
    assert out.dropped_per_star()[0, code - 1] == 1 and out.dropped_per_star().sum() == 1


def test_magnitudes_never_dropped_for_sign():
    ids, rows = raw()
    rows["value"][:] = -0.5        # a very bright star in mag: fine
    assert clean(ids, rows, "vega_mag").dropped_row.size == 0


def test_first_rule_wins_and_other_flag_bits_are_kept():
    ids, rows = raw()
    rows["value"][2] = np.nan
    rows["error"][2] = -1.0          # also bad, but nonfinite comes first
    rows["flag"][7] = 2              # producer bit 1: kept
    out = clean(ids, rows, "gaia_flux")
    np.testing.assert_array_equal(out.dropped_reason, [1])
    assert 7 in out.raw_row


def test_duplicate_keeps_the_first_surviving_row():
    ids, rows = raw()
    for k in ("transit_id", "band"):
        rows[k][6] = rows[k][4]
    rows["value"][4] = np.nan       # the earlier copy is bad, so the later one survives
    out = clean(ids, rows, "gaia_flux")
    np.testing.assert_array_equal(out.dropped_row, [4])
    assert 6 in out.raw_row


def test_duplicates_by_time_without_transit_id():
    ids, rows = raw()
    del rows["transit_id"]
    rows["time"][9], rows["band"][9] = rows["time"][8], rows["band"][8]
    out = clean(ids, rows, "gaia_flux")
    np.testing.assert_array_equal(out.dropped_row, [9])
    np.testing.assert_array_equal(out.dropped_reason, [5])


def test_shuffled_input_cleans_like_sorted():
    ids, rows = raw()
    rows["value"][[3, 50, 100]] = np.nan
    ref = clean(ids, rows, "gaia_flux")
    perm = np.random.default_rng(1).permutation(rows["time"].size)
    out = clean(ids, {k: v[perm] for k, v in rows.items()}, "gaia_flux")
    np.testing.assert_array_equal(out.start, ref.start)
    np.testing.assert_array_equal(out.count, ref.count)
    for k in rows:
        np.testing.assert_array_equal(out.columns[k], ref.columns[k])
    np.testing.assert_array_equal(perm[out.raw_row], ref.raw_row)
    np.testing.assert_array_equal(np.sort(perm[out.dropped_row]), [3, 50, 100])


def test_every_clean_row_maps_back_to_its_raw_row():
    ids, rows = raw()
    perm = np.random.default_rng(2).permutation(rows["time"].size)
    shuffled = {k: v[perm] for k, v in rows.items()}
    out = clean(ids, shuffled, "gaia_flux")
    for k in shuffled:
        np.testing.assert_array_equal(out.columns[k], shuffled[k][out.raw_row])


def test_grouped_in_given_star_order_and_sorted_by_time():
    ids, rows = raw()
    order = ids[::-1]
    out = clean(order, rows, "gaia_flux")
    np.testing.assert_array_equal(out.source_id, order)
    for j in range(len(order)):
        r = slice(out.start[j], out.start[j] + out.count[j])
        assert np.all(out.columns["source_id"][r] == order[j])
        assert np.all(np.diff(out.columns["time"][r]) >= 0)


def test_emptied_and_rowless_stars_are_listed():
    ids, rows = raw(n_star=3)
    ids = np.append(ids, 5)          # a star with no rows at all
    rows["value"][rows["source_id"] == ids[1]] = np.nan
    out = clean(ids, rows, "gaia_flux")
    np.testing.assert_array_equal(out.source_id, ids[[0, 2]])
    np.testing.assert_array_equal(out.emptied_source_id, ids[[1, 3]])
    np.testing.assert_array_equal(out.start, [0, 30])


def test_transit_ids_assigned_over_all_raw_rows_in_time_order():
    ids, rows = raw(n_star=2)
    del rows["transit_id"]
    rows["value"][0] = np.nan        # dropped, but still numbered
    perm = np.random.default_rng(3).permutation(rows["time"].size)
    out = clean(ids, {k: v[perm] for k, v in rows.items()}, "gaia_flux")
    assert out.transit_id_assigned
    np.testing.assert_array_equal(out.columns["transit_id"][:29], np.arange(1, 30))
    np.testing.assert_array_equal(out.columns["transit_id"][29:], np.arange(30))


def test_missing_optional_columns_are_filled():
    ids, rows = raw()
    for k in ("flag", "transit_id"):
        del rows[k]
    out = clean(ids, rows, "gaia_flux")
    assert np.all(out.columns["fov"] == -1) and np.all(np.isnan(out.columns["psi"]))
    assert np.all(out.columns["flag"] == 0)


def test_extra_columns_follow_their_rows():
    ids, rows = raw()
    rows["my_note"] = np.arange(rows["time"].size) * 10
    perm = np.random.default_rng(4).permutation(rows["time"].size)
    out = clean(ids, {k: v[perm] for k, v in rows.items()}, "gaia_flux")
    np.testing.assert_array_equal(out.columns["my_note"], perm[out.raw_row] * 10)


@pytest.mark.parametrize("edit, message", [
    (lambda ids, r: r.pop("error"), "missing required"),
    (lambda ids, r: r["band"].__setitem__(0, 3), "band code"),
    (lambda ids, r: r["source_id"].__setitem__(0, 1), "not among the stars"),
    (lambda ids, r: r.__setitem__("psi", np.zeros(3)), "shape"),
])
def test_structural_problems_raise(edit, message):
    ids, rows = raw()
    edit(ids, rows)
    with pytest.raises(ValueError, match=message):
        clean(ids, rows, "gaia_flux")


def test_duplicate_star_ids_raise():
    with pytest.raises(ValueError, match="unique"):
        cleaning.star_index([1, 1], [1])


def test_row_reasons_alone():
    ids, rows = raw()
    rows["error"][0] = 0
    r = row_reasons(rows, "gaia_flux")
    assert r[0] == 2 and np.all(r[1:] == 0)


def test_same_time_drops_all_but_the_smallest_error():
    star = np.array([0, 0, 0, 0, 1, 1])
    band = np.array([0, 0, 0, 1, 0, 0])
    t = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 2.0])
    err = np.array([0.3, 0.1, 0.2, 0.5, 0.4, 0.4])
    assert cleaning.same_time(star, band, t, err).tolist() == [True, False, True, False, False, False]
    assert cleaning.same_time(star, band, t, np.ones(6)).tolist() == [False, True, True, False, False, False]
