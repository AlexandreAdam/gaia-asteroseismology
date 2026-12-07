"""The per-star quality flags (``stars.quality_flags``, task ``quality-flags``; study 129): each condition sets its bit,
the catalogue and the law exclude what they should, stars without a row get no bit, and the law's and the dimming
summary's ``--quality`` read the file."""
import json

import numpy as np

from gaia_asteroseismology.stars import quality_flags as qf


def _tables():
    sid = np.array([10, 20, 30, 40, 50, 60], np.int64)
    therm = {"source_id": sid, "a0_sd": np.array([0.1, 31.0, 0.1, 0.1, 0.1, 0.1])}
    labels = {"source_id": sid[::-1], "rvsxp_has_xp": np.array([True, True, True, True, True, False])[::-1],
              "rvsxp_gaia_colours_used": np.array([True, True, True, True, True, False])[::-1]}
    gaia = {"source_id": sid[:5], "ruwe": np.array([1.0, 1.0, 3.9, 1.1, 1.0]),
            "ipd_frac_multi_peak": np.array([0, 0, 0, 76, 0])}
    multi = {"source_id": np.array([50], np.int64)}
    return sid, therm, labels, gaia, multi


def test_each_condition_sets_its_bit_and_the_exclusions_follow():
    sid, therm, labels, gaia, multi = _tables()
    out = qf.quality_flags(sid, therm, labels, gaia, multi)
    b = {name: 1 << bit for name, bit in qf.BITS.items()}
    assert out["flags"].tolist() == [0, b["extinction_unconstrained"], b["ruwe"], b["multi_peak"], b["resolved_pair"],
                                     b["no_colour"]]          # star 60: no astrometry row, so no gaia bit
    assert out["evaluated"] == ["thermometer", "labels", "gaia", "multiplicity"]
    c = qf.counts(out["flags"])
    assert c["catalogue_excluded"] == 2 and c["law_excluded"] == 4 and c["resolved_pair"] == 1
    q = {"source_id": out["source_id"], "flags": out["flags"]}
    assert qf.excluded([10, 20, 30, 99], q).tolist() == [False, True, True, False]       # 99: no row, kept
    assert qf.excluded([20, 30], q, qf.CATALOGUE_EXCLUDE).tolist() == [True, False]


def test_rvs_from_the_combined_spectrum_are_flagged_for_rv_labels_only():
    """DR4's rv_single_method_used = 2 (Alexandre, 2026-12-06): the RV-method bit, in RV_EXCLUDE, not in the catalogue's
    or the law's exclusions."""
    sid, therm, _, _, _ = _tables()
    rvs = {"source_id": sid[:4], "rv_single_method_used": np.array([1, 2, 2, 1])}
    out = qf.quality_flags(sid, therm, rvs=rvs)
    b = 1 << qf.BITS["rv_method_2"]
    assert out["evaluated"] == ["thermometer", "rvs"] and ((out["flags"] & b) > 0).tolist() == [0, 1, 1, 0, 0, 0]
    q = {"source_id": out["source_id"], "flags": out["flags"]}
    assert qf.excluded([20, 30], q, qf.RV_EXCLUDE).tolist() == [True, True]
    assert qf.excluded([30], q).tolist() == [False] and qf.counts(out["flags"])["rv_excluded"] == 2


def test_without_optional_tables_their_bits_are_not_set():
    sid, therm, _, _, _ = _tables()
    out = qf.quality_flags(sid, therm)
    assert out["evaluated"] == ["thermometer"] and out["flags"].tolist() == [0, 2, 0, 0, 0, 0]


def test_the_task_writes_the_flags_and_a_summary(tmp_path):
    from gaia_asteroseismology.tasks.runner import execute
    sid, therm, labels, gaia, multi = _tables()
    proj = tmp_path / "proj"
    (proj / "rv").mkdir(parents=True)
    (proj / "orbits").mkdir()
    np.savez(proj / "ids.npz", source_id=sid)
    np.savez(proj / "thermometer.npz", **therm)
    np.savez(proj / "labels.npz", **labels)
    np.savez(proj / "rv" / "GaiaSourceWithRv.npz", **gaia)
    np.savez(proj / "orbits" / "NssMultiplicity.npz", **multi)
    np.savez(proj / "method.npz", source_id=sid, rv_single_method_used=np.array([1, 1, 1, 1, 2, 1]))
    execute("quality-flags", run="q", stage="flags", index=0, count=1, output_root=proj / "run",
            options={"ids": "ids.npz", "thermometer": "thermometer.npz", "labels": "labels.npz", "rv": "rv",
                     "orbits": "orbits", "rv_method": "method.npz"})
    with np.load(proj / "run" / "flags" / "quality.npz") as f:
        assert f["source_id"].tolist() == sid.tolist()
        assert int(f["flags"][4]) == (1 << qf.BITS["resolved_pair"]) | (1 << qf.BITS["rv_method_2"])
    s = json.loads((proj / "run" / "flags" / "summary.json").read_text())
    assert s["law_excluded"] == 4 and s["rv_excluded"] == 1 and s["evaluated"][-1] == "rvs"



def test_the_task_refuses_a_missing_orbit_merge(tmp_path):
    """v0 ran before the orbit merge and silently left out the resolved pairs (2026-12-06): now it refuses."""
    import pytest

    from gaia_asteroseismology.tasks.runner import execute
    sid, therm, _, _, _ = _tables()
    proj = tmp_path / "proj"
    (proj / "orbits").mkdir(parents=True)
    np.savez(proj / "ids.npz", source_id=sid)
    np.savez(proj / "thermometer.npz", **therm)
    with pytest.raises(FileNotFoundError, match="orbit merge"):
        execute("quality-flags", run="q", stage="flags", index=0, count=1, output_root=proj / "run",
                options={"ids": "ids.npz", "thermometer": "thermometer.npz", "orbits": "orbits"})

def test_the_law_leaves_out_the_flagged_stars(tmp_path):
    """``population-fit --quality``'s helper: the stars the file flags for the law."""
    from types import SimpleNamespace

    from gaia_asteroseismology.tasks.rehearsal import _quality_excluded
    sid, therm, labels, gaia, multi = _tables()
    out = qf.quality_flags(sid, therm, labels, gaia, multi)
    (tmp_path / "run").mkdir()
    np.savez(tmp_path / "quality.npz", source_id=out["source_id"], flags=out["flags"])
    ctx = SimpleNamespace(output_root=tmp_path / "run")
    assert _quality_excluded(ctx, "quality.npz", np.array([10, 30, 60, 70])).tolist() == [False, True, True, False]


def test_the_dimming_summary_keeps_the_flags_and_counts_the_unflagged(tmp_path):
    from gaia_asteroseismology.observations.dimming import FLAGS
    from gaia_asteroseismology.tasks import provenance
    from gaia_asteroseismology.tasks.runner import execute
    rng = np.random.default_rng(2)
    sid = rng.integers(1, 2**59, 400, dtype=np.int64) * 8
    flag = np.where(np.arange(sid.size) % 4 == 0, FLAGS["clear"], 0)
    stage = tmp_path / "other" / "dip-flags"
    stage.mkdir(parents=True)
    np.savez(stage / "dips_0000.npz", source_id=sid, flag=flag, mirror=np.zeros(sid.size, int))
    provenance.write_marker(stage, 0, run="other", stage="dip-flags", stage_hash="h", code="c", seconds=0.0,
                            result={})
    blended = sid[::8]                                     # half the clear stars
    np.savez(tmp_path / "quality.npz", source_id=blended, flags=np.full(blended.size, 1 << qf.BITS["ruwe"]))
    execute("dip-flags-summary", run="d", stage="summary", index=0, count=1, output_root=tmp_path / "run",
            options={"from_dir": "other/dip-flags", "from_count": 1, "hold_out_sky": "none", "quality": "quality.npz"})
    s = json.loads((tmp_path / "run" / "summary" / "summary.json").read_text())
    assert s["clear"] == 100 and s["clear_unflagged"] == 50
    with np.load(tmp_path / "run" / "summary" / "dips.npz") as f:
        assert "quality" in f.files


def _flag_files(d, sid):
    """``mirror-match-merge``'s three files for stars ``sid``: star 1 two-peaked, star 2 a non-single star, star 3 a
    resolved pair, star 4 with RUWE 2, star 0 clean; star 5 in no file; text cells as the merge writes them."""
    d.mkdir()
    np.savez(d / "AllSourceAstrometry.npz", source_id=sid[:5], ruwe=np.array(["1.0", "1.1", "1.0", "1.2", "2.0"]))
    np.savez(d / "AllSourceFlags.npz", source_id=sid[:5], ipd_frac_multi_peak=np.array([0, 30, 0, 0, 0]),
             non_single_star=np.array(["0", "0", "3", "0", ""]))
    np.savez(d / "NssMultiplicity.npz", source_id=sid[3:4])


def test_the_instruments_quiet_star_rule_counts_pairs_and_non_single_stars(tmp_path):
    sid = np.array([11, 22, 33, 44, 55, 66], np.int64)
    _flag_files(tmp_path / "merge", sid)
    f = qf.binary_or_blend(sid[::-1], tmp_path / "merge")
    assert f["flagged"][::-1].tolist() == [False, True, True, True, True, False]
    assert f["matched"][::-1].tolist() == [True] * 5 + [False]
    assert f["resolved_pair"][::-1].tolist() == [False, False, False, True, False, False]


def test_instrument_fit_leaves_out_the_flagged_quiet_stars(tmp_path):
    import json

    from gaia_asteroseismology.tasks.registry import TaskContext, get_task
    rng = np.random.default_rng(3)
    n, k = 240, 40
    sid = (rng.integers(0, 12 * 4**12, n).astype(np.int64) << 35) + np.arange(n)
    sigma = np.full((n, k), 1e-3)
    np.savez(tmp_path / "epochs.npz", source_id=sid, G=rng.uniform(9, 12, n), bp_rp=rng.uniform(1.0, 1.4, n),
             y=rng.normal(0, 1.2e-3, (n, k)), sigma=sigma, mask=np.ones((n, k), bool),
             t=np.sort(rng.uniform(0, 1000, (n, k)), axis=1))
    _flag_files(tmp_path / "merge", sid[:6])
    task = get_task("instrument-fit").function
    kw = dict(epochs=str(tmp_path / "epochs.npz"), iterations=2, no_scale_check=True, drift_bin=0.0, min_stars=5,
              no_sky=True)
    task(TaskContext("r", "all", 0, 1, tmp_path), **kw)
    task(TaskContext("r", "cut", 0, 1, tmp_path), leave_out_flagged=str(tmp_path / "merge"), **kw)
    a = json.loads((tmp_path / "all" / "summary.json").read_text())
    c = json.loads((tmp_path / "cut" / "summary.json").read_text())
    assert a["stars"] == n and a["flagged_left_out"] == 0
    assert c["stars"] == n - 4 and c["flagged_left_out"] == 4
