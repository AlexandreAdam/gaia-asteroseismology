"""The infrared catalogue as tasks: AllWISE (with 2MASS) cut to bright stars, block by block, and the cross-match with
Gaia stars (study 42; lab notebook A34).

* ``allwise-block``: index i reads block i of ``n_blocks`` (contiguous order-5 HEALPix pixels,
  ``observations.infrared.block_pixels``) of the AllWISE Parquet catalogue, only ``COLUMNS`` and only rows brighter than
  ``mag_max`` in W1 or K_s, and writes ``block_<i>.npz``; a block already written is skipped (the download resumes).
  The reader fetches the remote Parquet files over plain HTTPS (``read_block_https``: S3's public listing for the file
  list, then range requests through a seekable ``HttpRangeFile``, so that only each file's footer and our columns'
  chunks travel; rusty's pyarrow has no S3 module, 2026-11-20), or reads a local copy (``source``); ``READER`` can be
  replaced (tests). It needs network and pyarrow only: it
  runs as a Slurm task or, the same code through ``tasks.run_index``, by hand on a login or transfer node.
* ``allwise-slice``: the same catalogue by IRSA's query service (TAP, table ``allwise_p3as_psd``), the cut and the
  columns applied on IRSA's server so that only the bright rows travel (a few GB in all, against tens of GB of columns
  for the Parquet route): index i fetches declination band i of ``n_slices`` equal-area bands (``slice_bounds``) into
  ``slice_<i>.npz``, skipped if already there. Needs network and astroquery only: the route for a laptop.
* ``infrared-match``: the stars of a Gaia table (``gaia_file``: an .npz with ``source_id``, ``ra``, ``dec`` and, if
  present, ``pmra``, ``pmdec`` and ``ref_epoch``, DR4's own: design/dr4_assumptions.md C4) matched to the catalogue's parts (the blocks their order-5 pixels and neighbours fall
  in, or the declination bands their declinations fall in) (``observations.infrared.crossmatch``),
  writes ``match.npz``: per star the match's index, separation and neighbour count, and its catalogue columns (NaN
  or empty where none).

``schema()`` returns the catalogue's schema (the column names to check before the first download).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``n_blocks``        —           blocks of order-5 pixels (one task each)
``mag_max``         —           the faintest W1 or K_s kept [mag]
``ALLWISE``         —           the bucket path of the Parquet catalogue
``n_slices``        —           equal-area declination bands (the TAP route's parts)
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A34, "Luminosities and temperatures: the design".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .registry import task

ALLWISE = "nasa-irsa-wise/wise/allwise/catalogs/p3as_psd/healpix_k5/wise-allwise.parquet"
REGION = "us-west-2"


BUCKET_URL = "https://nasa-irsa-wise.s3.us-west-2.amazonaws.com"
PREFIX = "wise/allwise/catalogs/p3as_psd/healpix_k5/wise-allwise.parquet/"
READAHEAD = 256 << 10                 # bytes a range request fetches at least (a footer: two small requests)
WORKERS = 8                           # files read at once (latency-bound; well under scicomp's 1–2 Gbit/s)


def _fetch(url: str, start: int, end: int) -> bytes:
    """Bytes [start, end] of ``url`` by an HTTP range request (retried: a dropped connection)."""
    import time
    import urllib.request
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except OSError as error:
            if attempt == 5:
                raise
            print(f"  range {start}-{end}, attempt {attempt + 1}: {error!r:.80}", flush=True)
            time.sleep(min(10 * 2**attempt, 300))
    raise RuntimeError("unreachable")


FETCH = _fetch


class HttpRangeFile:
    """A read-only, seekable file over HTTPS by range requests: each read fetches what is asked, at least
    ``READAHEAD`` bytes, and keeps the last range fetched (a Parquet reader asks for the file's last bytes, then the
    footer, then the column chunks it needs)."""

    def __init__(self, url: str, size: int, fetch=None):
        self.url, self.size, self.pos = url, int(size), 0
        self.fetch = fetch or FETCH
        self.buf_start, self.buf = 0, b""
        self.closed = False
        self.requests = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def writable(self):
        return False

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.pos + n, self.size)
        if end <= self.pos:
            return b""
        if not (self.buf_start <= self.pos and end <= self.buf_start + len(self.buf)):
            start = self.pos
            stop = min(max(end, start + READAHEAD), self.size)
            if stop - start < READAHEAD:                   # near the end (a footer): reach back for a full read-ahead
                start = max(0, stop - READAHEAD)
            self.buf_start, self.buf = start, self.fetch(self.url, start, stop - 1)
            self.requests += 1
        out = self.buf[self.pos - self.buf_start:end - self.buf_start]
        self.pos = end
        return out

    def close(self):
        self.closed = True


def parse_listing(xml: str) -> tuple[list[tuple[str, int]], str]:
    """(key, size) pairs of one S3 ListObjectsV2 page, and its continuation token ("" if the last)."""
    import re
    keys = re.findall(r"<Contents>.*?<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>.*?</Contents>", xml, re.S)
    token = re.findall(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
    return [(k, int(n)) for k, n in keys], (token[0] if "<IsTruncated>true" in xml and token else "")


def list_files(get=None) -> list[tuple[str, int, int]]:
    """The catalogue's Parquet files as (url, size, healpix_k5), by S3's public listing over HTTPS (13 pages)."""
    import re
    import urllib.parse
    import urllib.request
    get = get or (lambda url: urllib.request.urlopen(url, timeout=60).read().decode())
    out, token = [], ""
    while True:
        query = {"list-type": "2", "prefix": PREFIX, **({"continuation-token": token} if token else {})}
        page, token = parse_listing(get(f"{BUCKET_URL}/?{urllib.parse.urlencode(query)}"))
        for key, size in page:
            m = re.search(r"healpix_k5=(\d+)/", key)
            if m and key.endswith(".parquet"):
                out.append((f"{BUCKET_URL}/{key}", size, int(m.group(1))))
        if not token:
            return out


def _parquet(url: str, size: int):
    """A remote Parquet file, its reads of nearby column chunks merged into fewer requests (``pre_buffer``)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    handle = pa.PythonFile(HttpRangeFile(url, size), mode="r")
    try:
        return pq.ParquetFile(handle, pre_buffer=True)
    except TypeError:                                      # an older pyarrow without the option
        return pq.ParquetFile(handle)


def _dataset(source: str = ""):
    """The AllWISE Parquet dataset: a local copy (``source``, e.g. the rclone mirror on ceph) or IRSA's S3 bucket."""
    import pyarrow.dataset as ds
    if source:
        return ds.dataset(source, partitioning="hive")
    import pyarrow.fs as pafs
    return ds.dataset(ALLWISE, filesystem=pafs.S3FileSystem(anonymous=True, region=REGION), partitioning="hive")


def schema(source: str = ""):
    """The AllWISE dataset's schema (no data read): a local copy's, or the remote ``_common_metadata``'s over HTTPS."""
    if source:
        return _dataset(source).schema
    import pyarrow as pa
    import pyarrow.parquet as pq
    url = f"{BUCKET_URL}/{PREFIX}_common_metadata"
    size = int(_head_size(url))
    return pq.read_schema(pa.PythonFile(HttpRangeFile(url, size), mode="r"))


def _head_size(url: str) -> int:
    import urllib.request
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
        return int(r.headers["Content-Length"])


def transfer_estimate(columns, n_sample: int = 200, seed: int = 0, source: str = "") -> dict:
    """What streaming ``columns`` would transfer, from the Parquet footers of ``n_sample`` random files (a few MB
    read): those columns' compressed size and all columns', scaled to every file. Remote over HTTPS, or a local copy."""
    import pyarrow.parquet as pq
    if source:
        dataset = _dataset(source)
        files = [(f, None, None) for f in dataset.files]

        def meta_of(f):
            with dataset.filesystem.open_input_file(f[0]) as h:
                return pq.ParquetFile(h).metadata
    else:
        files = list_files()

        def meta_of(f):
            return _parquet(f[0], f[1]).metadata
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(files), min(n_sample, len(files)), replace=False)
    want = set(columns)
    ours = total = rows = 0
    for i in pick:
        meta = meta_of(files[i])
        rows += meta.num_rows
        for g in range(meta.num_row_groups):
            rg = meta.row_group(g)
            for c in range(rg.num_columns):
                col = rg.column(c)
                total += col.total_compressed_size
                if col.path_in_schema in want:
                    ours += col.total_compressed_size
    scale = len(files) / len(pick)
    out = {"files": len(files), "sampled": len(pick), "rows": int(rows * scale),
           "all_columns_gb": total * scale / 1e9, "our_columns_gb": ours * scale / 1e9}
    if files[0][1] is not None:
        out["file_bytes_gb"] = sum(f[1] for f in files) / 1e9
    return out


def read_block_https(lo: int, hi: int, columns, mag_max: float, workers: int = WORKERS) -> dict:
    """Rows of order-5 pixels [lo, hi) brighter than ``mag_max`` in W1 or K_s, ``columns`` only, from the remote files
    over HTTPS, ``workers`` files at a time (only the footers and those columns' chunks are fetched; no S3 support
    needed in pyarrow)."""
    from concurrent.futures import ThreadPoolExecutor

    from ..observations.infrared import bright

    def one(f):
        url, size, k5 = f
        pf = _parquet(url, size)
        names = [c for c in columns if c != "healpix_k5" and c in pf.schema_arrow.names]
        table = pf.read(columns=names)
        cols = {}
        for name in table.column_names:
            arr = table[name].to_numpy(zero_copy_only=False)
            cols[name] = arr.astype(str) if arr.dtype == object else arr
        keep = bright(cols, mag_max)
        part = {k: v[keep] for k, v in cols.items()}
        part["healpix_k5"] = np.full(int(keep.sum()), k5, np.int64)
        return part

    files = [f for f in list_files() if lo <= f[2] < hi]
    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(one, files))
    if not parts:
        return {c: np.zeros(0) for c in columns}
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def read_block(lo: int, hi: int, columns, mag_max: float, source: str = "") -> dict:
    """Rows of order-5 pixels [lo, hi) brighter than ``mag_max`` in W1 or K_s, ``columns`` only, as plain arrays."""
    import pyarrow.compute as pc
    f = pc.field
    cut = (f("healpix_k5") >= lo) & (f("healpix_k5") < hi) & ((f("w1mpro") < mag_max) | (f("k_m_2mass") < mag_max))
    table = _dataset(source).to_table(columns=list(columns), filter=cut)
    out = {}
    for name in table.column_names:
        col = table[name]
        arr = col.to_numpy(zero_copy_only=False)
        out[name] = arr.astype(str) if arr.dtype == object else arr
    return out


def read_any(lo: int, hi: int, columns, mag_max: float, source: str = "") -> dict:
    """A local copy through pyarrow's dataset (``source``), else the remote files over HTTPS."""
    return read_block(lo, hi, columns, mag_max, source) if source else read_block_https(lo, hi, columns, mag_max)


READER = read_any
IRSA_TABLE = "allwise_p3as_psd"


def slice_bounds(index: int, n_slices: int) -> tuple[float, float]:
    """Declination band ``index`` of ``n_slices`` equal-area bands [deg] (equal steps in sin δ)."""
    edges = np.degrees(np.arcsin(np.linspace(-1.0, 1.0, n_slices + 1)))
    return float(edges[index]), float(edges[index + 1])


def query_slice(lo: float, hi: float, columns, mag_max: float, run=None) -> dict:
    """One declination band's bright sources by IRSA's TAP service, the cut and the columns server-side."""
    if run is None:
        from astroquery.ipac.irsa import Irsa

        def run(q):
            return Irsa.query_tap(q, async_job=True).to_table()
    cols = ", ".join(c for c in columns if c != "healpix_k5")
    upper = "<=" if hi >= 90.0 else "<"
    q = (f"SELECT {cols} FROM {IRSA_TABLE} WHERE dec >= {lo:.10f} AND dec {upper} {hi:.10f} "
         f"AND (w1mpro < {mag_max} OR k_m_2mass < {mag_max})")
    table = run(q)
    out = {}
    for name in table.colnames:
        col = np.ma.asarray(table[name])
        if col.dtype.kind in "USO":
            out[name] = np.asarray(np.ma.filled(col, ""), str)
        elif col.dtype.kind == "f":
            out[name] = np.asarray(np.ma.filled(col, np.nan), float)
        else:
            out[name] = np.asarray(np.ma.filled(col.astype(float), np.nan), float) if np.ma.is_masked(col) else \
                np.asarray(col)
    return out


QUERY = query_slice


def fetch_slice(index: int, n_slices: int, out_dir, mag_max: float) -> dict:
    """Band ``index`` into ``out_dir/slice_<index>.npz`` (skipped if there; written atomically)."""
    from ..observations.infrared import COLUMNS
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"slice_{index:03d}.npz"
    lo, hi = slice_bounds(index, n_slices)
    if path.exists():
        return {"slice": index, "dec": [lo, hi], "skipped": True}
    rows = QUERY(lo, hi, COLUMNS, mag_max)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **rows)
    tmp.replace(path)
    return {"slice": index, "dec": [lo, hi], "rows": int(len(rows["ra"]))}


@task("allwise-slice")
def allwise_slice(ctx, n_slices: int = 180, mag_max: float = 12.0):
    """Declination band ``index`` of the bright AllWISE catalogue, by IRSA's TAP service (module docstring)."""
    return fetch_slice(ctx.index, n_slices, ctx.output_dir, mag_max)


@task("allwise-block")
def allwise_block(ctx, n_blocks: int = 96, mag_max: float = 12.0, source: str = ""):
    """Block ``index`` of the bright AllWISE catalogue (module docstring)."""
    from ..observations.infrared import COLUMNS, block_pixels, bright
    out = ctx.output_dir
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"block_{ctx.index:03d}.npz"
    lo, hi = block_pixels(ctx.index, n_blocks)
    if path.exists():
        return {"block": ctx.index, "pixels": [lo, hi], "skipped": True}
    rows = READER(lo, hi, COLUMNS, mag_max, source) if source else READER(lo, hi, COLUMNS, mag_max)
    keep = bright(rows, mag_max)                   # again, in case a reader did not push the cut down
    rows = {k: np.asarray(v)[keep] for k, v in rows.items()}
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **rows)
    tmp.replace(path)
    return {"block": ctx.index, "pixels": [lo, hi], "rows": int(keep.sum())}


def blocks_needed(ra, dec, n_blocks: int) -> list[int]:
    """The blocks holding the order-5 pixels of these positions and the eight neighbours of each (a star near a pixel's
    edge may match a source across it; in nested order a neighbour can lie in a distant block)."""
    import astropy.units as u
    from astropy.coordinates import ICRS
    from astropy_healpix import HEALPix

    from ..observations.infrared import N_PIXELS_K5
    hp = HEALPix(nside=32, order="nested", frame=ICRS())
    pix = np.unique(np.asarray(hp.lonlat_to_healpix(np.asarray(ra) * u.deg, np.asarray(dec) * u.deg)))
    near = np.asarray(hp.neighbours(pix)).ravel()
    pix = np.unique(np.concatenate([pix, near[near >= 0]]))
    edges = np.linspace(0, N_PIXELS_K5, n_blocks + 1).astype(int)
    return sorted(set((np.searchsorted(edges, pix, side="right") - 1).tolist()))


@task("infrared-match")
def infrared_match(ctx, gaia_file: str = "", catalogue_run: str = "", catalogue_stage: str = "allwise",
                   n_blocks: int = 96, radius: float = 1.5):
    """The stars of ``gaia_file`` matched to the bright AllWISE catalogue (module docstring). A relative ``gaia_file``
    is under the project's folder of the results root, beside the runs (``dr3-rehearsal/sample.npz``)."""
    from ..observations.infrared import crossmatch
    gaia_path = Path(gaia_file)
    if not gaia_path.is_absolute():
        gaia_path = ctx.output_root.parent / gaia_path
    with np.load(gaia_path) as f:
        gaia = {k: f[k] for k in f.files if k in ("source_id", "ra", "dec", "pmra", "pmdec", "ref_epoch")}
    cat_dir = Path(ctx.output_root.parent / (catalogue_run or ctx.output_root.name) / catalogue_stage)
    if any(cat_dir.glob("slice_*.npz")):                       # the TAP route: every band (they hold only bright rows)
        parts = [dict(np.load(f)) for f in sorted(cat_dir.glob("slice_*.npz"))]
    else:
        needed = blocks_needed(gaia["ra"], gaia["dec"], n_blocks)
        parts = [dict(np.load(cat_dir / f"block_{b:03d}.npz")) for b in needed]
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    m = crossmatch(gaia, cat, radius)
    hit = m["index"] >= 0
    out = {"source_id": gaia["source_id"], **m}
    for k, v in cat.items():
        col = np.full(len(hit), "" if v.dtype.kind in "US" else np.nan, dtype=v.dtype if v.dtype.kind in "US" else float)
        col[hit] = v[m["index"][hit]]
        out[f"wise_{k}"] = col
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ctx.output_dir / "match.npz", **out)
    return {"stars": int(len(hit)), "matched": int(hit.sum()), "crowded": int((m["n_within"] > 1).sum())}
