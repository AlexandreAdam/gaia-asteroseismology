"""Study 50's December 2 list: the query's cuts as written, and the refinement keeps a star exactly when, at the bright end
of its parallax and with SFD's most extinction, it could be as luminous as T1's faintest."""
import importlib.util
from pathlib import Path

import numpy as np

from gaia_asteroseismology.stars import star_list
from gaia_asteroseismology.tasks import validate_run

STUDY = Path(__file__).resolve().parents[1] / "studies" / "50_december_list.py"


def load():
    spec = importlib.util.spec_from_file_location("study50", STUDY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_query_s_cuts():
    s = load()
    q = s.query()
    assert "BETWEEN 7.5 AND 13.5" in q and "g.bp_rp > 0.85" in q and "parallax_over_error > 2.0" in q
    assert "POWER(10, (12.70 - g.phot_g_mean_mag) / 5)" in q and "{lo}" in q


def test_the_refinement():
    # M_G at the bright end: G + 5 log10(plx_c − 2σ) − 10; with G = 10, plx_c − 2σ = 1 mas → M = 0
    z = {"phot_g_mean_mag": np.array([10.0, 10.0, 12.0, 10.0]), "parallax": np.array([1.2, 1.2, 1.2, 0.1]),
         "parallax_error": np.array([0.1, 0.1, 0.1, 0.1])}
    zp = np.zeros(4)
    a0 = np.array([0.0, 0.0, 0.0, 0.0])
    keep, m, _ = star_list.refine_mask(z, a0, zp)
    assert np.allclose(m[:3], [0.0, 0.0, 2.0]) and keep.tolist() == [True, True, False, True]   # last: bright end < 0
    a0 = np.array([0.0, 0.0, 2.0, 0.0])                       # SFD allows A_G = 1.6: 2.0 − 1.6 = 0.4 < 0.7, kept
    keep, m, _ = star_list.refine_mask(z, a0, zp)
    assert keep[2] and np.isclose(m[2], 0.4)
    keep, _, plx_c = star_list.refine_mask(z, np.zeros(4), np.full(4, -0.017))
    assert np.allclose(plx_c, z["parallax"] + 0.017)


def test_the_cluster_refinement_validates_and_runs(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from gaia_asteroseismology.tasks import star_list as task
    s = load()
    validate_run(s.run())
    n = 6
    q = {"source_id": np.arange(n), "l": np.zeros(n), "b": np.full(n, 40.0), "parallax": np.full(n, 0.5),
         "parallax_error": np.full(n, 0.05), "phot_g_mean_mag": np.array([9, 10, 11, 12, 13, 14.0]),
         "has_epoch_photometry": np.array(["True", "False"] * 3), "astrometric_params_solved": np.full(n, 31),
         "nu_eff_used_in_astrometry": np.full(n, 1.45), "pseudocolour": np.full(n, np.nan), "ecl_lat": np.full(n, 30.0)}
    (tmp_path / "data").mkdir()
    np.savez(tmp_path / "data" / "query.npz", **q)
    monkeypatch.setattr("gaia_asteroseismology.stars.dust_prior.DustMaps",
                        lambda d: SimpleNamespace(reader=lambda name: lambda l, b: (np.zeros(len(l)), np.zeros(len(l)))))
    ctx = SimpleNamespace(output_root=tmp_path / "run", output_dir=tmp_path / "run" / "summary")
    out = task.star_list_refine(ctx, query_file="data/query.npz", map_dir="maps")
    z = np.load(ctx.output_dir / "list.npz")
    assert out["query"] == n and out["kept"] == z["source_id"].size and "zero_point" in z.files
