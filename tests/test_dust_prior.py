"""``stars.dust_prior``: the regions, the distance quantiles, the mixture's moments and the fallbacks (beyond Bayestar's
reach to Marshall, a map without a value to region 5), with fake maps; and, where the maps are staged locally, real
values of the right size; the task's shards merged by source_id."""
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.stars import dust_prior as dp

MAPS = Path(__file__).resolve().parents[1] / "data" / "dust_maps"


def test_regions():
    l = np.array([0.0, 0.0, 250.0, 10.0, 200.0])
    b = np.array([5.0, 5.0, -40.0, 2.0, -3.0])
    dec = np.array([10.0, 10.0, -60.0, -45.0, -50.0])
    d = np.array([0.5, 3.0, 3.0, 3.0, 3.0])
    assert dp.regions(l, b, dec, d).tolist() == [1, 2, 3, 4, 5]


def test_distance_quantiles_are_centred_on_the_parallax():
    d = dp.distance_samples([1.0, 0.2], [0.05, 0.1], n=7)
    assert d.shape == (2, 7) and abs(np.median(d[0]) - 1.0) < 1e-12
    assert d[1].max() <= 1 / dp.PARALLAX_FLOOR + 1e-9                      # a parallax near zero is floored


def fake_maps(reliable=True, marshall_nan=False):
    calls = {}

    def bayestar(l, b, d):
        calls["bayestar"] = calls.get("bayestar", 0) + 1
        return 0.2 * d, np.full(d.shape, 0.02), np.full(d.shape, reliable)

    def marshall(l, b, d):
        calls["marshall"] = calls.get("marshall", 0) + 1
        a = np.full(d.shape, np.nan) if marshall_nan else 0.5 * d
        return a, np.full(d.shape, 0.05)

    def edenhofer(l, b, d):
        d = np.minimum(d, dp.EDENHOFER_REACH)
        return 0.1 * d, np.full(d.shape, 0.01)

    def sfd(l, b, d=None):
        return np.full(np.shape(l), 1.0), np.zeros(np.shape(l))
    return dp.DustMaps(MAPS, readers={"bayestar": bayestar, "marshall": marshall, "edenhofer": edenhofer,
                                      "sfd": sfd}), calls


def test_the_mixture_s_moments():
    maps, _ = fake_maps()
    out = maps.prior([0.0], [30.0], [20.0], [0.5], [0.05], n_dist=5)          # north, 2 kpc, Bayestar 0.2 d
    d = dp.distance_samples([0.5], [0.05], 5)[0]
    mu = 0.2 * d
    var = 0.02 ** 2 + mu.var() + (dp.FRACTION * mu.mean()) ** 2 + dp.FLOOR ** 2
    assert out["region"].tolist() == [2]
    assert np.isclose(out["mean"][0], mu.mean()) and np.isclose(out["sd"][0], np.sqrt(var))


def test_beyond_bayestar_s_reach_marshall_takes_over_in_the_plane():
    maps, calls = fake_maps(reliable=False)
    out = maps.prior([10.0, 120.0], [2.0, 2.0], [-20.0, 60.0], [0.25, 0.25], [0.01, 0.01])
    assert out["region"].tolist() == [4, 2]                                    # l = 120° is outside Marshall
    assert np.isclose(out["mean"][0], 0.5 * np.mean(dp.distance_samples([0.25], [0.01])[0]))
    assert out["sd"][1] > dp.FALLBACK_FRACTION * out["mean"][1]                # the wider floor
    assert calls["marshall"] == 1


def test_a_map_without_a_value_falls_back_between_its_bounds():
    maps, _ = fake_maps(marshall_nan=True)
    out = maps.prior([10.0], [2.0], [-45.0], [0.25], [0.01])
    low, high = 0.1 * dp.EDENHOFER_REACH, 1.0
    assert out["region"].tolist() == [5]
    assert np.isclose(out["mean"][0], (low + high) / 2)
    assert out["sd"][0] > (high - low) / np.sqrt(12)


@pytest.mark.skipif(not (MAPS / "bayestar" / "bayestar2019.h5").exists()
                    or not (MAPS / "marshall" / "marshall.h5").exists()
                    or not (MAPS / "sfd" / "SFD_dust_4096_ngp.fits").exists(), reason="dust maps not staged")
@pytest.mark.slow
def test_real_maps_give_values_of_the_right_size():
    maps = dp.DustMaps(MAPS)
    # north, out of the plane, 3 kpc; and the inner plane in the south at 4 kpc (Marshall)
    out = maps.prior([60.0, 340.0], [40.0, 1.0], [35.0, -45.0], [0.333, 0.25], [0.02, 0.02])
    assert out["region"].tolist() == [2, 4]
    # at low dust Bayestar19 sits ~0.04 in E above SFD (0.06 against 0.023 here, 0.09 mag in A₀, about 2.5 σ of the
    # prior): a known disagreement for the DR3 checks to settle (A34), not a fault of the conversion
    assert 0.0 < out["mean"][0] < 0.3 and abs(out["mean"][0] - out["a0_sfd"][0]) < 0.15
    assert 1.0 < out["mean"][1] < 30.0


def test_the_task_shards_and_the_summary_merges(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from gaia_asteroseismology.tasks import dust_prior as task
    maps, _ = fake_maps()
    monkeypatch.setattr(dp, "DustMaps", lambda map_dir: maps)
    n = 11
    rng = np.random.default_rng(1)
    star_file = tmp_path / "stars.npz"
    np.savez(star_file, source_id=np.arange(n)[::-1], l=rng.uniform(0, 360, n), b=rng.uniform(-60, 60, n),
             dec=rng.uniform(-80, 80, n), parallax=rng.uniform(0.1, 2, n), parallax_error=np.full(n, 0.02))
    out = tmp_path / "run"
    for i in range(3):
        ctx = SimpleNamespace(index=i, count=3, output_dir=out / "prior")
        task.dust_prior(ctx, star_file=str(star_file), map_dir="x", zero_point="corrected")
    ctx = SimpleNamespace(output_dir=out / "summary", stage_dir=lambda s: out / s)
    task.dust_prior_summary(ctx, from_stage="prior", from_count=3)
    z = np.load(out / "summary" / "dust_prior.npz")
    assert z["source_id"].tolist() == list(range(n)) and np.all(z["sd"] > 0)


def test_study_49_validates():
    import importlib.util

    from gaia_asteroseismology.tasks import validate_run
    spec = importlib.util.spec_from_file_location(
        "study49", Path(__file__).resolve().parents[1] / "studies" / "49_dust_prior_dr3.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for local in (False, True):
        validate_run(module.run(local=local))
    stage = module.run().stages[0]
    assert stage.count == 4 and float(stage.config["zero_point"]) < 0 and "gres" not in stage.resources



def test_the_task_refuses_an_unstated_zero_point(tmp_path):
    from types import SimpleNamespace

    from gaia_asteroseismology.tasks import dust_prior as task
    with pytest.raises(ValueError, match="zero-point"):
        task.dust_prior(SimpleNamespace(index=0, count=1, output_dir=tmp_path), star_file="s.npz", map_dir="m")


def test_distances_are_kept_within_a_map_s_radial_range():
    assert dp.clamp_distance([0.01, 0.5, 1.25, 3.0], 0.07, 1.24).tolist() == [0.07, 0.5, 1.24, 1.24]


def test_a_nan_from_a_map_never_leaves_the_prior():
    maps, _ = fake_maps()
    maps.readers["bayestar"] = lambda l, b, d: (np.full(d.shape, np.nan), np.zeros(d.shape), np.ones(d.shape, bool))
    maps.readers["marshall"] = lambda l, b, d: (np.full(d.shape, np.nan), np.zeros(d.shape))
    out = maps.prior([120.0], [30.0], [40.0], [0.3], [0.01])       # north, Bayestar NaN: falls to region 5
    assert out["region"].tolist() == [5] and np.isfinite(out["mean"]).all()
