"""The grid's per-star budget (``star_stage.analyse(star_seconds=)``): the LSP references' grids share what the star has
left, each at least ``MIN_REFERENCE_SECONDS``, never more than the per-grid ``max_seconds``. Whether the star itself
ends "ok" or at its budget ("time") depends on the machine's load; the shares are what is tested."""
import time

import numpy as np
import pytest

from gaia_asteroseismology.star_inference import adaptive_grid as ag
from gaia_asteroseismology.star_inference import star_stage as ss
from gaia_asteroseismology.star_inference.grid_evaluator import GridPriors
from gaia_asteroseismology.star_inference.star_likelihood import StarData


@pytest.mark.slow
def test_the_references_share_the_star_s_budget(monkeypatch):
    rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(0, 2000, 90))
    y = 0.002 * np.sin(2 * np.pi * 0.05 * t) + 0.003 * np.sin(2 * np.pi * t / 800) + 0.002 * rng.normal(size=90)
    star = StarData(t=t, band=np.zeros(90, int), y=y, sigma=np.full(90, 0.002))
    real, seen = ag.refine, []

    def recording(evaluator, x_range, u_range, **kw):
        seen.append((time.time(), kw.get("max_seconds"), kw.get("max_cells")))
        return real(evaluator, x_range, u_range, **{**kw, "max_cells": min(kw.get("max_cells") or 300, 300)})
    monkeypatch.setattr(ag, "refine", recording)
    t0 = time.time()
    r = ss.analyse(star, 1, priors=GridPriors(n_q=3, n_s=3), lsp_points=32, lsp_bands=4, lsp_merge=0.0,
                   max_seconds=900.0, star_seconds=400.0)
    assert r.status in ("ok", "time")                 # a star at its budget ends "time" (a loaded machine reaches it)
    grids = seen[1:]                                  # the coarse pass first, then one grid a reference
    assert grids and all(ss.MIN_REFERENCE_SECONDS <= s <= 900.0 for _, s, _ in grids)
    for k, (when, s, _) in enumerate(grids):          # each its share of what is left
        left = t0 + 400.0 - when
        assert s <= max(left / (len(grids) - k), ss.MIN_REFERENCE_SECONDS) + 1.0
