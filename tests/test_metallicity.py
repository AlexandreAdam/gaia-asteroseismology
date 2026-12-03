"""The metallicity validation (``stars.metallicity``): known offsets, scatters and error inflations recovered per T_eff bin;
the survey readers' quality cuts on small files with the surveys' columns."""
import numpy as np
from astropy.io import fits

from gaia_asteroseismology.stars import metallicity as mt


def synthetic(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    sid = rng.permutation(10**6)[:n].astype(np.int64) + 1
    truth = rng.normal(-0.2, 0.3, n)
    teff = rng.uniform(3300, 5200, n)
    sr = np.full(n, 0.03)
    ref = mt.Catalogue(sid, truth + rng.normal(0, 1, n) * sr, sr, teff, "ref")
    # the candidate: 0.1 dex high below 4000 K, its stated errors half its real ones there, 2 % outliers
    sc = np.full(n, 0.08)
    cool = teff < 4000
    real = np.where(cool, 2 * sc, sc)
    m = truth + np.where(cool, 0.1, 0.0) + rng.normal(0, 1, n) * real
    bad = rng.random(n) < 0.02
    m[bad] += rng.choice([-1.5, 1.5], bad.sum())
    return mt.candidate(sid, m, sigma=sc, name="cand"), ref, cool


def test_compare_recovers_offset_scatter_pull_and_outliers():
    cand, ref, _ = synthetic()
    out = mt.compare(cand, ref)
    cool, warm = out["3300-4000"], out["4500-5200"]
    assert abs(cool["offset"] - 0.1) < 0.02 and abs(warm["offset"]) < 0.01
    assert abs(cool["scatter"] - np.hypot(0.16, 0.03)) < 0.02 and abs(warm["scatter"] - np.hypot(0.08, 0.03)) < 0.01
    assert abs(cool["pull"] - np.hypot(0.16, 0.03) / np.hypot(0.08, 0.03)) < 0.2 and abs(warm["pull"] - 1) < 0.1
    assert 0.01 < out["all"]["outliers"] < 0.03


def test_keep_restricts_to_the_list_and_percentiles_give_sigma():
    cand, ref, _ = synthetic(1000)
    keep = cand.source_id[:300]
    assert mt.compare(cand, ref, keep=keep)["all"]["n"] == 300
    c = mt.candidate([1, 2], [0.0, 0.1], lower=[-0.1, 0.0], upper=[0.1, 0.4])
    assert np.allclose(c.sigma, [0.1, 0.2])


def test_readers_apply_the_surveys_cuts(tmp_path):
    apogee = fits.BinTableHDU.from_columns([
        fits.Column("GAIAEDR3_SOURCE_ID", "K", array=np.array([11, 12, 13, 14, 0])),
        fits.Column("EXTRATARG", "J", array=np.array([0, 16, 0, 0, 0])),                # 12: a duplicate
        fits.Column("ASPCAPFLAG", "K", array=np.array([0, 0, 1 << 23, 0, 0])),          # 13: STAR_BAD
        fits.Column("SNR", "E", array=np.array([100, 100, 100, 50, 100])),              # 14: low S/N
        fits.Column("M_H", "E", array=np.array([-0.1, 0.0, 0.0, 0.0, 0.0])),
        fits.Column("M_H_ERR", "E", array=np.full(5, 0.02)),
        fits.Column("TEFF", "E", array=np.full(5, 4200.0))])
    apogee.writeto(tmp_path / "apogee.fits")
    a = mt.read_apogee(tmp_path / "apogee.fits")
    assert list(a.source_id) == [11] and np.isclose(a.m[0], -0.1)
    galah = fits.BinTableHDU.from_columns([
        fits.Column("gaiadr3_source_id", "K", array=np.array([21, 22, 23, 24])),
        fits.Column("flag_sp", "J", array=np.array([0, 1, 0, 0])),
        fits.Column("flag_fe_h", "J", array=np.array([0, 0, 4, 0])),
        fits.Column("snr_px_ccd3", "E", array=np.array([60, 60, 60, 10])),
        fits.Column("fe_h", "E", array=np.array([0.2, 0.0, 0.0, 0.0])),
        fits.Column("e_fe_h", "E", array=np.full(4, 0.05)),
        fits.Column("teff", "E", array=np.full(4, 4800.0))])
    galah.writeto(tmp_path / "galah.fits")
    g = mt.read_galah(tmp_path / "galah.fits")
    assert list(g.source_id) == [21] and np.isclose(g.m[0], 0.2)


def test_the_validation_task_end_to_end(tmp_path):
    """Study 61's run on small files: a candidate .npz as study 60 writes it, a list, both surveys."""
    import importlib.util
    import json
    from pathlib import Path

    from gaia_asteroseismology.tasks import run_index, validate_run
    cand, ref, _ = synthetic(3000)
    n = cand.source_id.size
    flags = np.array(["0" * 41] * n)
    flags[: n // 2] = "1" + "0" * 40
    np.savez(tmp_path / "query.npz", source_id=cand.source_id, mh_gspspec=cand.m, mh_gspspec_lower=cand.m - 0.08,
             mh_gspspec_upper=cand.m + 0.08, flags_gspspec=flags, mh_gspphot=cand.m + 0.3,
             mh_gspphot_lower=cand.m + 0.2, mh_gspphot_upper=cand.m + 0.4)
    np.savez(tmp_path / "list.npz", source_id=cand.source_id[: 2000])
    fits.BinTableHDU.from_columns([
        fits.Column("gaiadr3_source_id", "K", array=ref.source_id), fits.Column("flag_sp", "J", array=np.zeros(n)),
        fits.Column("flag_fe_h", "J", array=np.zeros(n)), fits.Column("snr_px_ccd3", "E", array=np.full(n, 60.0)),
        fits.Column("fe_h", "E", array=ref.m), fits.Column("e_fe_h", "E", array=ref.sigma),
        fits.Column("teff", "E", array=ref.teff)]).writeto(tmp_path / "galah.fits")
    spec = importlib.util.spec_from_file_location("s61", Path(__file__).resolve().parents[1] / "studies" /
                                                  "61_metallicity_validation.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    validate_run(study.run())
    run = study.run(local=True, candidates=str(tmp_path / "query.npz"), list_file=str(tmp_path / "list.npz"),
                    apogee="", galah=str(tmp_path / "galah.fits"))
    run_index(run, "summary", 0, tmp_path / "run", force=True)
    s = json.loads((tmp_path / "run" / "summary" / "summary.json").read_text())
    assert s["list"] == 2000 and abs(s["sources"]["mh_gspspec_clean"]["coverage"] - 0.25) < 0.01   # 1500 of the listed 2000 flagged
    phot = s["sources"]["mh_gspphot"]["against"]["galah"]["4500-5200"]
    assert abs(phot["offset"] - 0.3) < 0.02


def test_gspspec_flags_read_as_numbers_are_judged_by_value():
    """DR4's pre-cut held flags_gspspec as float64 (2026-12-03: a digit string read as a number, leading zeros lost): a
    string of L digits starts with 13 zeros exactly when its value is below 10^(L − 13); a longer value raises."""
    import pytest

    from gaia_asteroseismology.tasks.metallicity import clean_gspspec
    L = 44
    text = np.array(["0" * 13 + "2" * 31, "0" * 12 + "1" + "0" * 31, "2102000990" + "0" * 34, "0" * L])
    numbers = np.array([float(t) for t in text] + [np.nan])
    assert clean_gspspec(text, L).tolist() == [True, False, False, True]
    assert clean_gspspec(numbers, L).tolist() == [True, False, False, True, False]
    with pytest.raises(ValueError, match="digits"):
        clean_gspspec(numbers, 41)
    assert clean_gspspec(np.array([float("9" * 59), 2.1e43, 3.0e52])).tolist() == [False, True, False]   # DR4: L = 59
