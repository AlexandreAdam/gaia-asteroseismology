"""Study 42 and ``observations.infrared``: the blocks, the brightness cut, the proper-motion propagation, the
cross-match, and the download and match tasks end to end against a fake catalogue (no network, no pyarrow)."""
from pathlib import Path

import numpy as np

from gaia_asteroseismology.jobs.bundles import bundle
from gaia_asteroseismology.jobs.commands import load_study
from gaia_asteroseismology.observations import infrared as ir
from gaia_asteroseismology.tasks import run_index

STUDY = Path(__file__).resolve().parents[1] / "studies" / "42_infrared_catalogue.py"


def test_blocks_tile_the_sphere_without_gaps():
    edges = [ir.block_pixels(i, 96) for i in range(96)]
    assert edges[0][0] == 0 and edges[-1][1] == ir.N_PIXELS_K5
    assert all(a[1] == b[0] for a, b in zip(edges, edges[1:], strict=False))


def test_bright_keeps_either_band_and_drops_missing():
    cols = {"w1mpro": np.array([11.0, 13.0, np.nan, 13.0]), "k_m_2mass": np.array([13.0, 11.5, 10.0, np.nan])}
    assert ir.bright(cols).tolist() == [True, True, True, False]


def test_propagate_moves_by_the_proper_motion_and_back():
    ra, dec = np.array([10.0, 200.0]), np.array([60.0, -30.0])
    pmra, pmdec = np.array([100.0, -50.0]), np.array([-20.0, 30.0])
    r, d = ir.propagate(ra, dec, pmra, pmdec, -5.44)
    back = ir.propagate(r, d, pmra, pmdec, 5.44)
    np.testing.assert_allclose(back, (ra, dec), atol=1e-9)
    np.testing.assert_allclose(d - dec, pmdec * -5.44 / 3.6e6)


def test_crossmatch_finds_the_moved_star_not_its_neighbour():
    rng = np.random.default_rng(0)
    n = 500
    ra, dec = rng.uniform(0, 360, n), np.degrees(np.arcsin(rng.uniform(-1, 1, n)))
    pmra, pmdec = rng.normal(0, 200, n), rng.normal(0, 200, n)        # mas/yr: up to ~1″ over 5.4 yr
    ra_w, dec_w = ir.propagate(ra, dec, pmra, pmdec, ir.EPOCH_ALLWISE - ir.EPOCH_GAIA)
    decoy_ra, decoy_dec = ra_w + 2.5 / 3600 / np.cos(np.radians(dec_w)), dec_w   # 2.5″ from the star then
    cat = {"ra": np.concatenate([ra_w, decoy_ra]), "dec": np.concatenate([dec_w, decoy_dec])}
    m = ir.crossmatch({"ra": ra, "dec": dec, "pmra": pmra, "pmdec": pmdec}, cat)
    assert np.array_equal(m["index"], np.arange(n)) and np.all(m["separation"] < 1e-3)
    assert np.all(m["n_within"] == 1)
    lost = ir.crossmatch({"ra": ra, "dec": dec - 0.01 * np.sign(dec)}, cat)        # 36″ off: nothing within 1.5″
    assert np.all(lost["index"] == -1) and np.all(np.isnan(lost["separation"]))


def test_bundle():
    b = bundle(load_study(STUDY).run(), "abc")
    assert set(b) == {"allwise"} and b["allwise"]["slurm"]["array"] == "0-95"
    assert "gres" not in b["allwise"]["slurm"] and b["allwise"]["slurm"]["cpus_per_task"] == 1


def test_download_and_match_end_to_end_with_a_fake_catalogue(tmp_path, monkeypatch):
    import gaia_asteroseismology.tasks.infrared as task

    rng = np.random.default_rng(1)
    n = 3000
    ra, dec = rng.uniform(0, 360, n), np.degrees(np.arcsin(rng.uniform(-1, 1, n)))
    import astropy.units as u
    from astropy.coordinates import ICRS
    from astropy_healpix import HEALPix

    from gaia_asteroseismology.tasks.infrared import blocks_needed  # noqa: F401  (the module's helpers load)
    pix = np.asarray(HEALPix(nside=32, order="nested", frame=ICRS()).lonlat_to_healpix(ra * u.deg, dec * u.deg))
    fake = {"ra": ra, "dec": dec, "w1mpro": rng.uniform(6, 15, n), "k_m_2mass": rng.uniform(5, 14, n),
            "designation": np.array([f"J{i:06d}" for i in range(n)]), "healpix_k5": pix}
    calls = []

    def reader(lo, hi, columns, mag_max):
        calls.append((lo, hi))
        sel = (pix >= lo) & (pix < hi)
        return {k: v[sel] for k, v in fake.items()}

    monkeypatch.setattr(task, "READER", reader)
    gaia = tmp_path / "gaia.npz"
    keep = ir.bright(fake)
    np.savez(gaia, source_id=np.arange(n)[keep][:200], ra=ra[keep][:200], dec=dec[keep][:200])
    study = load_study(STUDY)
    monkeypatch.setattr(study, "GAIA_FILE", str(gaia))
    run = study.run(local=True)
    out = tmp_path / "runs" / "infrared-catalogue-v0"
    for stage in run.stages:
        for i in range(stage.count):
            run_index(run, stage.name, i, out)
    assert len(calls) == 3
    rows = sum(len(np.load(f)["ra"]) for f in sorted((out / "allwise").glob("block_*.npz")))
    assert rows == int(keep.sum())                                                 # the cut, every block
    m = np.load(out / "match-dr3" / "match.npz")
    assert np.all(m["index"] >= 0) and np.all(m["separation"] < 1e-3)
    np.testing.assert_array_equal(m["wise_designation"], fake["designation"][keep][:200])
    run_index(run, "allwise", 0, out)                                              # resumes: skipped, not refetched
    assert len(calls) == 3
    monkeypatch.setattr(study, "N_BLOCKS", 3)
    study.match(str(out), str(gaia))                                               # by hand: reads allwise/'s blocks
    np.testing.assert_array_equal(np.load(out / "match.npz")["wise_designation"], m["wise_designation"])


def test_slices_are_equal_area_and_cover_the_sky():
    from gaia_asteroseismology.tasks.infrared import slice_bounds
    bounds = [slice_bounds(i, 180) for i in range(180)]
    assert bounds[0][0] == -90.0 and bounds[-1][1] == 90.0
    area = [np.sin(np.radians(hi)) - np.sin(np.radians(lo)) for lo, hi in bounds]
    np.testing.assert_allclose(area, 2 / 180, rtol=1e-9)


def test_the_tap_route_fetches_bands_resumes_and_matches(tmp_path, monkeypatch):
    import importlib.util

    import gaia_asteroseismology.tasks.infrared as task
    rng = np.random.default_rng(2)
    n = 4000
    ra, dec = rng.uniform(0, 360, n), np.degrees(np.arcsin(rng.uniform(-1, 1, n)))
    w1 = rng.uniform(6, 15, n)
    queries = []

    def run(q):
        from astropy.table import Table
        queries.append(q)
        lo = float(q.split("dec >= ")[1].split()[0])
        closed = "dec <= " in q
        hi = float(q.split("dec <= " if closed else "dec < ")[1].split()[0])
        sel = (dec >= lo) & ((dec <= hi) if closed else (dec < hi)) & (w1 < 12)
        return Table({"designation": np.array([f"J{i:05d}" for i in np.flatnonzero(sel)]), "ra": ra[sel],
                      "dec": dec[sel], "w1mpro": w1[sel], "k_m_2mass": np.full(sel.sum(), np.nan)})

    monkeypatch.setattr(task, "QUERY", lambda lo, hi, cols, mag: task.query_slice(lo, hi, cols, mag, run=run))
    spec = importlib.util.spec_from_file_location("s42", STUDY)
    s42 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s42)
    monkeypatch.setattr(s42, "N_SLICES", 6)
    monkeypatch.setattr("time.sleep", lambda s: None)                              # no waiting on a retry
    s42.irsa(str(tmp_path), workers=3)
    assert len(queries) == 6 and all("w1mpro < 12.0" in q and "healpix" not in q for q in queries)
    files = sorted((tmp_path / "allwise_tap").glob("slice_*.npz"))
    assert len(files) == 6 and sum(len(np.load(f)["ra"]) for f in files) == int((w1 < 12).sum())   # no star twice
    s42.irsa(str(tmp_path), workers=3)                                              # resumes: nothing fetched again
    assert len(queries) == 6
    bright_ = np.flatnonzero(w1 < 12)[:100]
    np.savez(tmp_path / "gaia.npz", source_id=bright_, ra=ra[bright_], dec=dec[bright_])
    s42.match(str(tmp_path), str(tmp_path / "gaia.npz"))
    m = np.load(tmp_path / "match.npz")
    np.testing.assert_array_equal(m["wise_designation"], [f"J{i:05d}" for i in bright_])


def test_transfer_estimate_reads_the_footers_of_a_local_dataset(tmp_path, monkeypatch):
    import pytest
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    import gaia_asteroseismology.tasks.infrared as task
    rng = np.random.default_rng(3)
    for k in range(4):
        d = tmp_path / f"healpix_k5={k}"
        d.mkdir()
        t = pa.table({"ra": rng.uniform(0, 1, 1000), "dec": rng.uniform(0, 1, 1000), "w1mpro": rng.uniform(5, 15, 1000),
                      "junk": rng.uniform(0, 1, 1000)})
        pq.write_table(t, d / "part.parquet")
    e = task.transfer_estimate(("ra", "dec", "w1mpro"), n_sample=4, source=str(tmp_path))
    assert e["files"] == 4 and e["rows"] == 4000 and 0 < e["our_columns_gb"] < e["all_columns_gb"]


def test_http_range_file_reads_like_a_file_with_few_small_requests():
    import gaia_asteroseismology.tasks.infrared as task
    data = bytes(np.random.default_rng(4).integers(0, 256, 10_000_000, dtype=np.uint8))
    calls = []

    def fetch(url, start, end):
        calls.append((start, end))
        return data[start:end + 1]

    f = task.HttpRangeFile("https://x/y.parquet", len(data), fetch=fetch)
    f.seek(-8, 2)
    assert f.read(8) == data[-8:]                                    # a Parquet reader's first move
    f.seek(-60_000, 2)
    assert f.read(59_992) == data[-60_000:-8]                        # then the footer: inside the same read-ahead
    assert len(calls) == 1 and calls[0][1] - calls[0][0] + 1 == task.READAHEAD
    f.seek(5_000_000)
    assert f.read(6_000_000) == data[5_000_000:10_000_000]          # past the end: truncated, as a file
    assert f.read(10) == b"" and f.tell() == len(data)
    f.seek(100)
    assert f.read(50) == data[100:150] and f.read(1000) == data[150:1150]   # served from the read-ahead
    assert len(calls) == 3


def test_listing_pages_and_partitions():
    import gaia_asteroseismology.tasks.infrared as task

    def page(keys, token):
        body = "".join(f"<Contents><Key>{k}</Key><Size>{n}</Size></Contents>" for k, n in keys)
        tail = f"<IsTruncated>true</IsTruncated><NextContinuationToken>{token}</NextContinuationToken>" if token \
            else "<IsTruncated>false</IsTruncated>"
        return f"<ListBucketResult>{body}{tail}</ListBucketResult>"

    pre = task.PREFIX
    pages = [page([(pre + "_metadata", 9), (pre + "healpix_k0=0/healpix_k5=0/part0.snappy.parquet", 100)], "abc"),
             page([(pre + "healpix_k0=0/healpix_k5=17/part0.snappy.parquet", 200)], "")]
    asked = []

    def get(url):
        asked.append(url)
        return pages[len(asked) - 1]

    files = task.list_files(get=get)
    assert [(s, k) for _, s, k in files] == [(100, 0), (200, 17)]           # _metadata left out
    assert "continuation-token=abc" in asked[1] and files[0][0].startswith(task.BUCKET_URL)


def test_the_match_study_reads_the_catalogue_run_and_a_sample_beside_the_runs(tmp_path, monkeypatch):
    from gaia_asteroseismology.tasks.infrared import infrared_match  # noqa: F401  (the task is registered)
    study = load_study(STUDY.with_name("42_infrared_match_dr3.py"))
    b = bundle(study.run(), "abc")
    assert set(b) == {"summary"} and "array" not in b["summary"]["slurm"] and "gres" not in b["summary"]["slurm"]
    assert b["summary"]["slurm"]["cpus_per_task"] == 1
    rng = np.random.default_rng(5)
    n = 2000
    ra, dec = rng.uniform(0, 360, n), np.degrees(np.arcsin(rng.uniform(-1, 1, n)))
    root = tmp_path / "gaia-seismo"
    blocks = root / "infrared-catalogue-v0" / "allwise"
    blocks.mkdir(parents=True)
    import astropy.units as u
    from astropy.coordinates import ICRS
    from astropy_healpix import HEALPix
    pix = np.asarray(HEALPix(nside=32, order="nested", frame=ICRS()).lonlat_to_healpix(ra * u.deg, dec * u.deg))
    for i in range(3):
        lo, hi = ir.block_pixels(i, 3)
        sel = (pix >= lo) & (pix < hi)
        np.savez(blocks / f"block_{i:03d}.npz", ra=ra[sel], dec=dec[sel], healpix_k5=pix[sel])
    (root / "dr3-rehearsal").mkdir()
    np.savez(root / "dr3-rehearsal" / "sample.npz", source_id=np.arange(300), ra=ra[:300], dec=dec[:300])
    run = study.run(local=True)
    run_index(run, "summary", 0, root / "infrared-match-dr3-v0")
    m = np.load(root / "infrared-match-dr3-v0" / "summary" / "match.npz")
    np.testing.assert_allclose(m["wise_ra"], ra[:300])
    assert np.all(m["separation"] < 1e-3)
