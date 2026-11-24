"""Study 51's query covers the sky in 48 slices of source_id and its aggregation recovers the sky spread and the change
with G of a synthetic table."""
import importlib.util
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[1] / "studies" / "51_dr3_excess_scatter.py"


def load():
    spec = importlib.util.spec_from_file_location("study51", STUDY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_slices_tile_source_id():
    s = load()
    assert s.LEVEL1 * 48 == 2**35 * 12 * 4**12                 # 48 level-1 pixels span every source_id
    assert s.LEVEL4_DIV * 3072 == 2**35 * 12 * 4**12
    q0, q47 = s.slice_query(0), s.slice_query(47, 0)
    assert "g.source_id >= 0 AND" in q0 and f"g.source_id < {48 * s.LEVEL1}" in q47
    assert "GROUP BY hpx4, gbin" in q0 and "CASE" not in q0 and "{" not in q0
    assert "g.bp_rp > 0.85" in q0 and "g.bp_rp <= 0.85" in q47 and "0 AS red" in q47


def test_the_sky_spread_and_the_g_trend_are_recovered():
    s = load()
    rng = np.random.default_rng(0)
    rows = []
    for g in (8, 9, 10):
        for pix in range(200):
            m = -3 + 0.1 * (g - 8) + rng.normal(0, 0.02)          # 0.02 dex across the sky, 0.1 dex per mag
            n = 100
            x = m + rng.normal(0, 0.1, n)
            rows.append((pix, g, 1, n, x.sum(), (x**2).sum()))
    z = {k: np.array(v) for k, v in zip(("hpx4", "gbin", "red", "n", "s1", "s2"), zip(*rows, strict=True), strict=True)}
    out = s.sky_versus_g(z)
    assert abs(out[(9, 1)]["mean"] - out[(8, 1)]["mean"] - 0.1) < 0.01
    assert 0.015 < out[(8, 1)]["sky_sd"] < 0.03 and abs(out[(8, 1)]["star_sd"] - 0.1) < 0.01
