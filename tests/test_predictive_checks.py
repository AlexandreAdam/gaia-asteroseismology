"""The per-star posterior predictive checks of the light curves (``star_inference.predictive_checks``, tasks
``star-checks`` and ``star-checks-merge``; PLAN T1.15 (f), built 2026-12-02)."""
import json

import numpy as np
import pytest
from test_star_stage import TINY, files, run_stage  # noqa: F401  (the stage's fixture, shared)

from gaia_asteroseismology.star_inference import predictive_checks as pc


def test_the_whitened_residuals_ignore_the_columns_and_have_n_minus_p_degrees_of_freedom():
    rng = np.random.default_rng(0)
    n, p = 120, 5
    t = np.sort(rng.uniform(0, 1000, n))
    S0 = 0.5 * np.exp(-np.abs(t[:, None] - t[None]) / 30.0) + np.eye(n)
    X = np.stack([np.ones(n)] + [np.cos(2 * np.pi * k * t / 1000) for k in range(1, p)], -1)
    L = np.linalg.cholesky(S0)
    chi2 = []
    for _ in range(400):
        y = L @ rng.standard_normal(n)
        e, Q = pc.whitened_residuals(S0, y, X)
        e2, _ = pc.whitened_residuals(S0, y + X @ rng.normal(0, 10, p), X)     # any column values: the same e
        np.testing.assert_allclose(e2, e, atol=1e-8)
        chi2.append(np.sum(e**2))
    assert Q.shape == (n, p)
    assert abs(np.mean(chi2) - (n - p)) < 3 * np.sqrt(2 * (n - p) / 400)


def test_the_periodogram_finds_a_periodicity_white_noise_does_not_have():
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0, 2000, 150))
    low, high = pc.bands(t)
    assert low.max() <= 1 / pc.LOW_PERIOD < high.min() and high.max() <= pc.F_MAX + 1e-9
    reps = rng.standard_normal((300, t.size))
    rep_low, rep_high = pc.schuster_max(reps, t, low, high)
    e = rng.standard_normal(t.size)
    lsp = e + 0.5 * np.sin(2 * np.pi * t / 400.0)
    p_white = np.mean(pc.schuster_max(e, t, low, high)[0][0] <= rep_low)
    p_lsp = np.mean(pc.schuster_max(lsp, t, low, high)[0][0] <= rep_low)
    assert p_white > 0.01 and p_lsp < 0.01


def test_the_summary_reads_only_the_stars_outside_the_held_out_sky():
    from gaia_asteroseismology.tasks.star_checks import summarize
    n = 40
    held = np.zeros(n, bool)
    held[:10] = True
    p = np.full(n, 0.5)
    p[:10] = 1e-4                                     # the held-out stars all fail: the summary must not see it
    checks = {"source_id": np.arange(n), "held_out": held, "error": np.array([""] * n), "ppc_p": p,
              "ppc_chi2": np.ones(n), "p_chi2": p, "p_ls_low": p, "p_ls_high": p, "p_outliers": p,
              "G": np.linspace(10, 14, n)}
    s = summarize(checks)
    assert s["all"]["n"] == 30 and s["held_out_unread"] == 10
    assert s["all"]["ppc_p"]["below_0.01"] == 0.0 and {"g1", "g2", "g3"} <= set(s)


@pytest.mark.slow
def test_the_checks_run_on_the_stage_s_merged_file(files, tmp_path):  # noqa: F811
    from gaia_asteroseismology.tasks import Run, Stage, run_index
    run, _ = run_stage(tmp_path, files)
    run_index(run, "merge", 0, tmp_path, force=True)
    checks = Run("t", (Stage("checks", "star-checks", {"stars": str(tmp_path / "merge" / "stars.h5"), "n_q": 2,
                                                       "n_s": 2, "n_draws": 2, "n_rep": 50}, count=2),
                       Stage("checks-merge", "star-checks-merge", {"from_stage": "checks", "from_count": 2},
                             depends_on=("checks",))))
    for i in range(2):
        run_index(checks, "checks", i, tmp_path, force=True)
    run_index(checks, "checks-merge", 0, tmp_path, force=True)
    with np.load(tmp_path / "checks-merge" / "checks.npz") as z:
        assert z["source_id"].size == 3 and np.all(z["error"] == "")
        assert np.all((z["ppc_p"] > 0) & (z["ppc_p"] <= 1)) and np.all(z["ppc_chi2"] > 0)
        assert np.all(z["rows_in"] > 10)
    summary = json.loads((tmp_path / "checks-merge" / "summary.json").read_text())
    assert summary["stars"] == 3 and summary["failed"] == 0


def test_the_common_dimming_windows_in_the_package_s_time():
    from gaia_asteroseismology.observations.common_dimming import (
        DR4_COMMON_DIMMING_WINDOWS,
        TIME_TO_BJD,
        in_common_dimming,
    )
    assert TIME_TO_BJD == 5197.5 and len(DR4_COMMON_DIMMING_WINDOWS) == 5
    t = np.array([7150.0, 7155.99, 7156.0, 6900.0, 7000.0]) - TIME_TO_BJD
    np.testing.assert_array_equal(in_common_dimming(t), [True, True, False, True, False])


def test_the_summary_reads_both_readings():
    from gaia_asteroseismology.tasks.star_checks import summarize
    n = 30
    p, clean = np.full(n, 0.5), np.full(n, 0.5)
    p[:9] = 1e-4                                      # failures from the dimmings, gone once they are left out
    checks = {"source_id": np.arange(n), "held_out": np.zeros(n, bool), "error": np.array([""] * n), "ppc_p": p,
              "ppc_chi2": np.ones(n), "ppc_p_clean": clean, "rows_in_dips": np.full(n, 6.0), "G": np.linspace(10, 14, n)}
    for k in ("chi2", "ls_low", "ls_high", "outliers"):
        checks[f"p_{k}"], checks[f"p_{k}_clean"] = p, clean
    s = summarize(checks)["all"]
    assert s["ppc_p"]["below_0.01"] == 0.3 and s["ppc_p_clean"]["below_0.01"] == 0.0
    assert s["p_outliers_clean"]["below_0.05"] == 0.0 and s["rows_in_dips_median"] == 6.0
