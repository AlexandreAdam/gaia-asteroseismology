"""Study 127's calibration set, offline: catalogue ids read as integers, the positional match, the choice per ν_max bin
(Yu 2020 first, TESS after, the held-out sky never), the run's stages and limits, and the comparison's δ and coverage."""
import math

import numpy as np
import pytest
from test_dr4_campaign import study


@pytest.fixture(scope="module")
def kc():
    return study("127_kepler_tess_calibration")


def test_ids_are_read_as_integers_never_through_floats(kc):
    assert kc._int("4000000000000000123") == 4000000000000000123
    assert kc._int("757076.0") == 757076 and kc._int("") == 0 and kc._int("--") == 0


def _rows(cat, ra, numax, dr2=0):
    n = len(ra)
    return {"catalogue": np.array([cat] * n), "kic": np.zeros(n, np.int64), "tic": np.zeros(n, np.int64),
            "dr2": np.full(n, dr2, np.int64), "ra": np.asarray(ra, float), "dec": np.zeros(n),
            "numax": np.asarray(numax, float), "e_numax": np.full(n, 0.1), "dnu": np.full(n, np.nan),
            "e_dnu": np.full(n, np.nan)}


def _precut(n=6):
    return {"source_id": np.arange(1, n + 1, dtype=np.int64) * 10, "ra": np.arange(n, dtype=float),
            "dec": np.zeros(n), "dr3_source_id": np.arange(1, n + 1, dtype=np.int64) * 10,
            "phot_g_mean_mag": np.full(n, 10.0), "phot_g_n_obs": np.full(n, 600)}


def test_the_match_takes_the_nearest_within_the_radius(kc, monkeypatch):
    from gaia_asteroseismology.validation import held_out_sky
    monkeypatch.setattr(held_out_sky, "held_out_by_sky", lambda sid, region: np.asarray(sid) == 30)
    off = 1.0 / 3600                                               # 1″ and 5″ away
    rows = _rows("yu18", [0 + off, 1 + 5 * off, 2, np.nan], [4.0, 4.0, 4.0, 4.0], dr2=10)
    m = kc.match(rows, _precut())
    assert m["source_id"].tolist() == [10, 0, 30, 0]
    assert abs(m["sep"][0] - 1.0) < 1e-3 and m["held_out"].tolist() == [False, False, True, False]
    assert m["dr2_agrees"][0] == 1 and m["dr2_agrees"][2] == 0


def test_the_choice_caps_each_bin_puts_yu20_first_and_skips_the_held_out(kc):
    m = {"source_id": np.array([1, 1, 2, 3, 4, 5, 6, 7], np.int64),
         "catalogue": np.array(["yu18", "yu20", "yu18", "yu18", "hon21", "hon21", "hon21", "yu18"]),
         "numax": np.array([7.0, 2.0, 7.0, 7.0, 7.0, 7.0, 0.05, 15.0]),
         "held_out": np.array([False, False, False, False, False, False, False, True])}
    ids = kc.choose(m, per_bin=1, seed=1)
    assert 1 in ids                                    # in Yu 2020's 1–3 µHz bin, so it leaves 5–10 µHz to 2 or 3
    assert len(set(ids) & {2, 3}) == 1 and len(set(ids) & {4, 5}) == 1
    assert 6 not in ids and 7 not in ids               # below the bins; held out
    again = kc.choose({**m, "source_id": np.array([1, 1, 2, 3, 2, 5, 6, 7], np.int64)}, per_bin=1, seed=1)
    assert len(again) == len(set(again))               # a star chosen for Kepler is not chosen again for TESS


def test_the_run_names_the_stars_and_stays_within_the_limits(kc):
    ids = np.arange(1, 298, dtype=np.int64)
    r = kc.run(ids=ids)
    assert [s.name for s in r.stages] == ["pilot", "stars", "merge"]
    pilot, stars, merge = r.stages
    assert pilot.config["source_ids"].split(",") == [str(i) for i in ids] and pilot.config["hold_out_sky"] == "test"
    assert stars.count == math.ceil(ids.size / kc.STARS_PER_TASK) and merge.config["from_count"] == stars.count
    assert stars.config["method"] == "grid" and stars.config["prior"] == "t1-dr4"
    assert pilot.config["instrument"] == stars.config["instrument"] == kc.INSTRUMENT    # the giants' floor
    assert kc.INSTRUMENT.startswith("dr4-instrument-giants-v1/")  # the floor without the held-out sky
    assert pilot.resources["partition"] == merge.resources["partition"] == "genx"
    assert pilot.resources["cpus_per_task"] == 1 and stars.resources["cpus_per_task"] == 1
    assert stars.resources["gres"] == "gpu:1" and len(r.stages) <= 50 and sum(s.count for s in r.stages) <= 500


def test_the_comparison_reads_bias_and_coverage(kc):
    m = {"source_id": np.array([10, 20, 30], np.int64), "catalogue": np.array(["yu20", "yu18", "hon21"]),
         "numax": np.array([2.0, 8.0, 8.0]), "e_numax": np.array([0.0, 0.0, 0.0])}
    o = {"source_id": np.array([10, 20], np.int64), "status": np.array(["time", "ok"]),
         "q": np.array([[1.8, 2.0, 2.2], [9.0, 10.0, 11.0]])}
    c = kc.compare(o, m)
    assert c["source_id"].tolist() == [10, 20]                     # the TESS star was not run
    assert np.allclose(c["delta"], [0.0, np.log10(10 / 8)])
    assert c["covered"].tolist() == [True, False]                  # 10 against 8: outside ±0.04 dex
    assert c["table"]["kepler_1_3"]["n"] == 1 and c["table"]["kepler_5_10"]["bias"] == pytest.approx(np.log10(1.25))
    both = {k: np.concatenate([v, v[:1]]) for k, v in m.items()}                # star 10 in Yu 2018 as well
    both["catalogue"][-1], both["numax"][-1] = "yu18", 7.0                        # in another bin there
    c2 = kc.compare(o, both)
    assert c2["source_id"].tolist().count(10) == 1 and c2["numax"][c2["source_id"] == 10][0] == 2.0   # Yu 2020's
    assert c2["table"]["kepler_5_10"]["n"] == 1                                   # once per star, not per row
