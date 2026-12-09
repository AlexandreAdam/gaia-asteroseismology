"""Fetching from the Gaia archive: sliced, counted, resumable queries and batched DataLink products.

The archive (anonymous use) returns at most 3 × 10⁶ rows a job and cuts long scans (a short table or an HTTP 500), so a
large selection is fetched in slices of source_id, which is indexed and orders the sky by HEALPix (2^35 · 4^(12−k)
per level-k pixel; level 3: 768 pixels, ``LEVEL3``). One aggregate query first counts the selection per level-3
pixel; a slice is then fetched as one job, kept only if its rows match the count, and split in four (down to one
level-3 pixel) if it keeps failing; a slice whose count exceeds the row cap is split without being queried. Each slice is saved as it arrives, so a rerun resumes. Study 38 (which has its own
copy of this logic, written first) and study 41 use it.

DataLink products (epoch photometry) are not in TAP: ``Gaia.load_data`` serves them for at most 5000 sources a call
(``DATALINK_MAX``: 50 anonymous, November 2026), in the serialisation ``DATAMODEL_GAIA`` (DPAC's own model: in DR3 one row per source with an array
per transit; in DR4 one row per transit) or ``DATAMODEL_STANDARD``. ``flatten_per_source`` turns DR3's one row per
source into one row per transit, the layout of DR4 and of the reader; every column is kept under its archive name.
``fetch_epochs`` (DR3, the studies) saves the flattened rows.

**DR4: fetched once, kept raw** (decided 2026-11-27). ``fetch_raw_epochs`` saves what the archive serves, untouched:
every column, the three bands (G, BP, RP), their flags, the rows the photometry rejected (``valid_data=False``), units
and metadata. Each DataLink call's product is the zip astroquery keeps with ``dump_to_file=True`` (``load_raw_epochs``);
a batch of ``per_file`` sources is one file, ``batch_<k>.zip`` (members stored, not recompressed):

    call_<j>.zip      the j-th call's DataLink zip, as served
    manifest.json     release, structure, format, retrieval type (EPOCH_PHOTOMETRY, or EPOCH_PHOTOMETRY_CCD: G per
                      CCD, the Sky Mapper, each CCD's flags; DR4 data model §11.2); per call the sources asked for; the
                      sources with no rows

Each call's zip is opened and checked before the batch is written (every member a table, one row per transit: a
``transit_id`` column, which DR3's one row per source lacks, array cells allowed, as DR4 serves its per-CCD columns; no
source that was not asked for), and the batch is written to
a temporary name and renamed, so an interrupted batch is fetched again, never read half-written. ``read_epoch_batch``
gives a batch's columns (``gaia_epochs.as_columns``, concatenated), the reader's input (``gaia_epochs.epoch_rows``).

The archive is closed from 2026-11-25 12:00 CET until DR4 (2026-12-02).

Symbols
-------
k                   HEALPix level; a level-k pixel spans 2^35 · 4^(12−k) values of source_id
LEVEL3              2^53, the source_id span of one level-3 pixel (N_LEVEL3 = 768 of them)
ROW_CAP             rows one archive job returns to an anonymous user
DATALINK_MAX        sources one DataLink call serves (50 anonymous, 5000 logged in)
n_transits          DR3: the length of a source's per-transit arrays (flattened into rows)
j, k                a DataLink call within a batch, a batch (``per_file`` sources) within a fetch

Reference: the model and the code (notes/model), Chapter B1, "Light curves, sources and files" (Gaia's epoch
photometry); the lab notebook (notes/lab_notebook), Chapter A33, "Reading DR4".
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

LEVEL3 = 2**53                    # source_id span of one level-3 HEALPix pixel
N_LEVEL3 = 768
DATALINK_MAX = 50                 # sources a DataLink call, anonymous (the archive's limit, November 2026)
MAX_DEPTH = 18                     # quarters below a level-3 pixel: 4¹⁸ of them reach single sources
ROW_CAP = 50_000                   # rows a job returns to an anonymous user (the archive's limit, November 2026)
CALL_TIMEOUT = 300.0               # seconds a DataLink call may take before it is abandoned and retried
DR4_RELEASE = "Gaia DR4"           # astroquery's data_release for DR4 (confirm on release: register A6)
DR4_STRUCTURE = "DATAMODEL_GAIA"   # DPAC's model, one row per transit in DR4 (confirm on release: register A6)
MAX_WAIT = 600.0                  # s: a retry waits at most this (a network drop pauses a long fetch, not ends it)
DR3_RANDOM_INDEX_MAX = 1_811_709_771   # gaia_source rows in DR3: random_index runs over 0 … N − 1


def launch(query: str):
    """One asynchronous archive job's results (an astropy table)."""
    from astroquery.gaia import Gaia
    Gaia.ROW_LIMIT = -1
    return Gaia.launch_job_async(query).get_results()


def fetch_table(query: str, tries: int, run=launch, wait: float = 10.0):
    """One archive job, retried; None if it keeps failing (HTTP 500s, dropped connections)."""
    for attempt in range(tries):
        try:
            return run(query)
        except Exception as error:                     # noqa: BLE001 (the archive's errors are bare HTTP 500s)
            print(f"  attempt {attempt + 1}: {error!r:.80}", flush=True)
            time.sleep(wait)
    return None


def as_arrays(table) -> dict:
    """A table's columns as plain arrays: strings as str, numbers as float with NaN for masked (ints become float,
    but identifiers, ``source_id`` and any ``*_source_id`` such as DR4's ``dr3_source_id``, are kept as int64: a float
    holds only 15–16 of their 19 digits)."""
    out = {}
    for col in table.colnames:
        if col == "source_id" or col.endswith("_source_id"):
            out[col] = np.asarray(table[col], np.int64)
        elif table[col].dtype.kind in "SUO":
            out[col] = np.asarray(np.ma.filled(table[col], ""), str)
        elif table[col].dtype.kind == "b":
            out[col] = np.asarray(np.ma.filled(table[col], False), bool)
        else:
            out[col] = np.ma.filled(np.ma.asarray(table[col]).astype(float), np.nan)
    return out


class SlicedQuery:
    """A selection fetched slice by slice (module docstring). ``template`` is a full ADQL query whose WHERE clause
    holds ``g.source_id >= {lo} AND g.source_id < {hi}`` (the table aliased ``g``); slices go to ``cache``."""

    def __init__(self, template: str, cache, run=launch, wait: float = 10.0, pixels=None):
        self.template, self.cache, self.run, self.wait = template.strip(), Path(cache), run, wait
        self.pixels = None if pixels is None else sorted(int(k) for k in pixels)

    def _count_body(self) -> str:
        """The template from FROM on, without its LEFT OUTER JOINs: they add columns, not rows (each joined table has
        at most one row per source), and a sky-wide aggregate over them times out where one over the main table
        does not."""
        body = self.template[self.template.index("FROM"):]
        return "\n".join(line for line in body.splitlines() if not line.lstrip().startswith("LEFT OUTER JOIN"))

    def counts(self) -> dict[int, int]:
        """Rows per level-3 pixel, from the cache or one aggregate query (with ``pixels``, a small region such as a
        cone: one count per pixel, each over its own source_id range, cheap where a sky-wide scan is not)."""
        path = self.cache / "counts.npz"
        if not path.exists() and self.pixels is not None:
            body = self._count_body()
            ns = []
            for k in self.pixels:
                table = fetch_table(f"SELECT COUNT(*) AS n {body.format(lo=k * LEVEL3, hi=(k + 1) * LEVEL3)}", 4,
                                    self.run, self.wait)
                if table is None:
                    raise RuntimeError(f"the count of pixel {k} keeps failing")
                ns.append(int(table["n"][0]))
            self.cache.mkdir(parents=True, exist_ok=True)
            np.savez(path, k=np.asarray(self.pixels, int), n=np.asarray(ns, int))
        if not path.exists():
            body = self._count_body().format(lo=0, hi=N_LEVEL3 * LEVEL3)
            table = fetch_table(f"SELECT FLOOR(g.source_id / {LEVEL3}) AS k, COUNT(*) AS n {body} GROUP BY k", 4,
                                self.run, self.wait)
            if table is None:
                raise RuntimeError("the count query keeps failing")
            self.cache.mkdir(parents=True, exist_ok=True)
            np.savez(path, k=np.asarray(table["k"], int), n=np.asarray(table["n"], int))
        with np.load(path) as f:
            return {int(k): int(n) for k, n in zip(f["k"], f["n"], strict=True)}

    def _range(self, lo: int, hi: int, expected: dict) -> list[dict]:
        path = self.cache / f"{lo:03d}_{hi:03d}.npz"
        want = sum(expected.get(k, 0) for k in range(lo, hi))
        if path.exists():
            return [dict(np.load(path))]
        if want == 0:
            return []
        quarter = (hi - lo) // 4
        children = [(lo + i * quarter, lo + (i + 1) * quarter) for i in range(4)] if quarter else []
        if want > ROW_CAP:                         # over the archive's cap: split without a doomed query
            if not children:
                return self._ids(lo * LEVEL3, hi * LEVEL3, want)
            return [part for a, b in children for part in self._range(a, b, expected)]
        if not any((self.cache / f"{a:03d}_{b:03d}.npz").exists() for a, b in children):
            query = self.template.format(lo=lo * LEVEL3, hi=hi * LEVEL3)
            for _ in range(2):
                table = fetch_table(query, 2, self.run, self.wait)
                if table is not None and len(table) == want:
                    arrays = as_arrays(table)
                    np.savez(path, **arrays)
                    print(f"pixels {lo}–{hi - 1}: {want} rows", flush=True)
                    return [arrays]
                print(f"  pixels {lo}–{hi - 1}: {'failed' if table is None else f'{len(table)} of {want}'}",
                      flush=True)
            if not children:                       # one level-3 pixel: split its source_id range further
                print(f"  splitting pixel {lo} below level 3", flush=True)
                return self._ids(lo * LEVEL3, hi * LEVEL3, want)
            print(f"  splitting pixels {lo}–{hi - 1}", flush=True)
        return [part for a, b in children for part in self._range(a, b, expected)]

    def _ids(self, lo: int, hi: int, want: int, depth: int = 0) -> list[dict]:
        """The rows with lo ≤ source_id < hi (finer than a level-3 pixel: a quarter of the range is a pixel one level
        down), from the cache or one job if they fit under the archive's row cap and come back complete, else in
        four quarters, each counted first."""
        path = self.cache / f"id_{lo}_{hi}.npz"
        if path.exists():
            return [dict(np.load(path))]
        if want == 0:
            return []
        if want <= ROW_CAP:                       # fits: retry a failure (a busy archive), then split
            query = self.template.format(lo=lo, hi=hi)
            table = fetch_table(query, 3, self.run, self.wait)
            if table is not None and len(table) == want:
                arrays = as_arrays(table)
                np.savez(path, **arrays)
                print(f"  source_id range at depth {depth}: {want} rows", flush=True)
                return [arrays]
            # a range that fits can still fail every time: a dense pixel's join runs past the archive's time limit
            # (pixel 465 for study 60, 2026-11-24); quarters are smaller and faster, so split it as a short answer is
            print(f"  source_id range at depth {depth}: {'failed' if table is None else f'{len(table)} of {want}'}"
                  ", splitting", flush=True)
        if want <= 1 or depth >= MAX_DEPTH or hi - lo < 4:
            # a range down to one source that still fails is not the size: a row the archive cannot return (pixel 472
            # for study 60, 2026-11-24: its count answered, its rows never). Skipped and recorded, not fatal.
            import json
            (self.cache / f"failed_{lo}_{hi}.json").write_text(json.dumps({"lo": lo, "hi": hi, "rows": want}))
            print(f"  source_id range {lo}–{hi} ({want} rows) keeps failing: skipped, recorded", flush=True)
            return []
        step = (hi - lo) // 4
        out = []
        for a in range(4):
            a_lo, a_hi = lo + a * step, (hi if a == 3 else lo + (a + 1) * step)
            body = self._count_body().format(lo=a_lo, hi=a_hi)
            table = fetch_table(f"SELECT COUNT(*) AS n {body}", 4, self.run, self.wait)
            if table is None:
                raise RuntimeError(f"the count of source_id range {a_lo}–{a_hi} keeps failing")
            out += self._ids(a_lo, a_hi, int(table["n"][0]), depth + 1)
        return out

    def fetch(self) -> dict:
        """Every slice (from the cache or the archive), concatenated; checked against the counts."""
        self.cache.mkdir(parents=True, exist_ok=True)
        expected = self.counts()
        print(f"expected: {sum(expected.values())} rows", flush=True)
        if self.pixels is None:
            parts = [p for pixel in range(48) for p in self._range(16 * pixel, 16 * (pixel + 1), expected)]
        else:
            parts = [p for k in self.pixels for p in self._range(k, k + 1, expected)]
        if not parts:
            return {}
        out = {col: np.concatenate([p[col] for p in parts]) for col in parts[0]}
        n = len(next(iter(out.values())))
        skipped = skipped_rows(self.cache)
        if n + skipped != sum(expected.values()):
            raise RuntimeError(f"{n} rows fetched and {skipped} skipped, {sum(expected.values())} counted")
        if skipped:
            print(f"{skipped} rows skipped (the archive would not return them; failed_*.json in the cache)", flush=True)
        return out


def skipped_rows(cache) -> int:
    """The rows of the ranges a fetch skipped (``failed_*.json``)."""
    import json
    return sum(json.loads(f.read_text())["rows"] for f in Path(cache).glob("failed_*.json"))


def cone_pixels(ra: float, dec: float, radius: float) -> list[int]:
    """The level-3 HEALPix pixels (nested, ICRS: Gaia's source_id order) that a cone [degrees] touches."""
    import astropy.units as u
    from astropy.coordinates import ICRS
    from astropy_healpix import HEALPix
    hp = HEALPix(nside=8, order="nested", frame=ICRS())
    return sorted(int(k) for k in hp.cone_search_lonlat(ra * u.deg, dec * u.deg, radius * u.deg))


def flatten_per_source(table) -> dict:
    """DR3's DATAMODEL_GAIA (one row per source, an array per transit) to one row per transit: array columns
    concatenated, scalar columns (source_id, solution_id, n_transits) repeated per transit."""
    names = table.colnames
    cols = {name: [] for name in names}
    for row in table:
        n = int(row["n_transits"])
        for name in names:
            value = np.ma.asarray(row[name])
            arr = np.asarray(np.ma.filled(value, np.nan) if value.dtype.kind == "f" else np.ma.filled(value))
            per_transit = arr.ndim == 1 and arr.size == n
            cols[name].append(arr if per_transit else np.repeat(arr.reshape(-1)[:1], n))
    return {name: np.concatenate(parts) for name, parts in cols.items()}


def load_epochs(ids, structure: str = "DATAMODEL_GAIA", release: str = "Gaia DR3"):
    """EPOCH_PHOTOMETRY for at most ``DATALINK_MAX`` sources, as a list of astropy tables."""
    from astroquery.gaia import Gaia
    if len(ids) > DATALINK_MAX:
        raise ValueError(f"at most {DATALINK_MAX} sources a DataLink call")
    data = Gaia.load_data(ids=[int(i) for i in ids], retrieval_type="EPOCH_PHOTOMETRY", data_release=release,
                          data_structure=structure, format="votable")
    return [t.to_table() if hasattr(t, "to_table") else t
            for chunk in data.values() for t in (chunk if isinstance(chunk, list) else [chunk])]


class CallTimeout(RuntimeError):
    """A DataLink call that did not answer within ``CALL_TIMEOUT``."""


def _with_timeout(fn, seconds: float):
    """fn() abandoned after ``seconds`` (a hung connection: 2026-11-24, a call that never returned for 30 minutes),
    by SIGALRM; only from the main thread, as the studies call it."""
    import signal

    def raise_timeout(signum, frame):
        raise CallTimeout(f"no answer in {seconds:.0f} s")

    old = signal.signal(signal.SIGALRM, raise_timeout)
    signal.alarm(int(seconds))
    try:
        return fn()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _call(load, ids, tries: int, wait: float, timeout: float = 0.0):
    """One DataLink call, retried with a growing wait, at most ``MAX_WAIT`` (the data server answers 503 when busy;
    the laptop's network may drop), each attempt abandoned after ``timeout`` seconds (0: ``CALL_TIMEOUT``)."""
    timeout = timeout or CALL_TIMEOUT
    for attempt in range(tries):
        try:
            return _with_timeout(lambda: load(ids), timeout)
        except Exception as error:                     # noqa: BLE001
            pause = min(wait * 2**attempt, MAX_WAIT)
            print(f"  attempt {attempt + 1}: {error!r:.80}; waiting {pause:.0f} s", flush=True)
            time.sleep(pause)
    raise RuntimeError(f"a DataLink call of {len(ids)} sources keeps failing")


def fetch_epochs(ids, cache, per_call: int = DATALINK_MAX, per_file: int = 1000, load=load_epochs, tries: int = 20,
                 wait: float = 30.0) -> list[Path]:
    """Every source's epoch photometry, ``per_call`` sources a DataLink call, ``per_file`` sources a file in ``cache``
    (a file already there is skipped; an interrupted one is fetched again), one row per transit
    (``flatten_per_source``): DR3, the studies. DR4 goes through ``fetch_raw_epochs``. Returns the files."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    ids = np.sort(np.asarray(ids, np.int64))
    files = []
    t0 = time.time()
    for k, start in enumerate(range(0, len(ids), per_file)):
        path = cache / f"batch_{k:04d}.npz"
        files.append(path)
        if path.exists():
            continue
        part = ids[start:start + per_file]
        flat = []
        for j in range(0, len(part), per_call):
            flat += [flatten_per_source(t) for t in _call(load, part[j:j + per_call], tries, wait)]
        out = {name: np.concatenate([f[name] for f in flat]) for name in flat[0]}
        part_path = path.with_name(path.stem + ".part.npz")
        np.savez_compressed(part_path, **out)
        part_path.replace(path)                        # never a half-written batch under the final name
        done = min(start + per_file, len(ids))
        print(f"file {k}: {len(np.unique(out['source_id']))} of {len(part)} sources, {len(out['source_id'])} "
              f"transits; {done} of {len(ids)} in {(time.time() - t0) / 60:.0f} min", flush=True)
    return files


# ---------------------------------------------------------------- DR4: the archive's products kept raw
def load_raw_epochs(ids, release: str = DR4_RELEASE, structure: str = DR4_STRUCTURE, fmt: str = "votable",
                    retrieval_type: str = "EPOCH_PHOTOMETRY") -> bytes:
    """One DataLink product (``retrieval_type``: EPOCH_PHOTOMETRY, or EPOCH_PHOTOMETRY_CCD for G per CCD, DR4 data model
    §11.2) for at most ``DATALINK_MAX`` sources, as served: the bytes of the call's DataLink zip (astroquery writes it
    to the working directory with ``dump_to_file=True``, so the call runs in a temporary one)."""
    import os
    import tempfile

    from astroquery.gaia import Gaia
    if len(ids) > DATALINK_MAX:
        raise ValueError(f"at most {DATALINK_MAX} sources a DataLink call")
    here = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            Gaia.load_data(ids=[int(i) for i in ids], retrieval_type=retrieval_type, data_release=release,
                           data_structure=structure, format=fmt, valid_data=False, dump_to_file=True)
            zips = sorted(Path(tmp).glob("datalink_output_*.zip"))
            if len(zips) != 1:
                raise RuntimeError(f"expected one DataLink zip, found {len(zips)}")
            return zips[0].read_bytes()
        finally:
            os.chdir(here)


def _tables_in(product: bytes) -> list:
    """The tables of one DataLink zip (members by suffix: VOTable, FITS, ECSV, CSV)."""
    import io
    import zipfile

    from astropy.table import Table
    formats = {".xml": "votable", ".vot": "votable", ".fits": "fits", ".ecsv": "ascii.ecsv", ".csv": "ascii.csv"}
    tables = []
    with zipfile.ZipFile(io.BytesIO(product)) as z:
        for name in sorted(z.namelist()):
            if name.endswith("/"):
                continue
            fmt = formats.get(Path(name).suffix.lower())
            if fmt is None:
                raise ValueError(f"DataLink member {name!r}: unknown format")
            tables.append(Table.read(io.BytesIO(z.read(name)), format=fmt))
    return tables


def _checked_sources(product: bytes, asked) -> np.ndarray:
    """The sources with rows in one call's product, after the checks of the module docstring (raises). One row per
    transit is told by a ``transit_id`` column, not by the absence of array cells: DR4 serves its per-CCD columns
    (``phot_ccd_proc_flags``; the AF fluxes of EPOCH_PHOTOMETRY_CCD) as variable-length arrays, one per transit."""
    tables = _tables_in(product)
    found = []
    for t in tables:
        if "transit_id" not in t.colnames:
            raise ValueError("a table without transit_id: one row per source (DR3's layout), not one row per transit "
                             "(check DR4_STRUCTURE)")
        if "source_id" not in t.colnames:
            raise ValueError("a DataLink table without source_id")
        found.append(np.asarray(t["source_id"], np.int64))
    sid = np.unique(np.concatenate(found)) if found else np.zeros(0, np.int64)
    extra = np.setdiff1d(sid, np.asarray(asked, np.int64))
    if extra.size:
        raise ValueError(f"{extra.size} sources returned that were not asked for (e.g. {int(extra[0])})")
    return sid


def fetch_raw_epochs(ids, cache, per_call: int = DATALINK_MAX, per_file: int = 1000, load=None,
                     tries: int = 20, wait: float = 30.0, release: str = DR4_RELEASE,
                     structure: str = DR4_STRUCTURE, fmt: str = "votable", part: int = 0,
                     parts: int = 1, retrieval_type: str = "EPOCH_PHOTOMETRY") -> list[Path]:
    """Every source's epoch photometry kept as served (module docstring): ``per_call`` sources a DataLink call
    (``load(ids)`` → the call's zip bytes), ``per_file`` sources a batch ``cache/batch_<k>.zip``; a batch already there
    is skipped, an interrupted one fetched again. With ``parts`` > 1, only the batches k ≡ ``part`` (mod ``parts``):
    several processes share one fetch, each batch numbered as in a single one (the ids are sorted first). Returns
    every batch's path, fetched by this process or not. ``retrieval_type`` names the product (``load_raw_epochs``),
    recorded in each batch's manifest; ``load`` defaults to ``load_raw_epochs`` for it."""
    import functools
    import json
    import zipfile
    from datetime import datetime, timezone
    if load is None:
        load = functools.partial(load_raw_epochs, release=release, structure=structure, fmt=fmt,
                                 retrieval_type=retrieval_type)
    if per_call > per_file:
        raise ValueError("per_call must not exceed per_file")
    if not 0 <= part < parts:
        raise ValueError(f"part {part} of {parts}: needs 0 ≤ part < parts")
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    ids = np.unique(np.asarray(ids, np.int64))
    files = []
    t0 = time.time()
    for k, start in enumerate(range(0, len(ids), per_file)):
        path = cache / f"batch_{k:04d}.zip"
        files.append(path)
        if path.exists() or k % parts != part:
            continue
        batch = ids[start:start + per_file]
        products, asked, found = [], [], []
        for j in range(0, len(batch), per_call):
            chunk = batch[j:j + per_call]
            product = _call(load, chunk, tries, wait)
            found.append(_checked_sources(product, chunk))
            products.append(product)
            asked.append(chunk)
        with_rows = np.concatenate(found)
        manifest = dict(release=release, structure=structure, format=fmt, retrieval_type=retrieval_type,
                        valid_data=False, batch=k, fetched_utc=datetime.now(timezone.utc).isoformat(),
                        calls=[[int(i) for i in a] for a in asked],
                        no_epochs=[int(i) for i in np.setdiff1d(batch, with_rows)])
        tmp = path.with_name(path.name + ".part")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
            for j, product in enumerate(products):
                z.writestr(f"call_{j:04d}.zip", product)
            z.writestr("manifest.json", json.dumps(manifest, indent=1))
        tmp.replace(path)
        done = min(start + per_file, len(ids))
        print(f"batch {k}: {with_rows.size} of {len(batch)} sources with epochs; {done} of {len(ids)} in "
              f"{(time.time() - t0) / 60:.0f} min", flush=True)
    return files


def batch_manifest(path) -> dict:
    """A raw batch's manifest (``fetch_raw_epochs``)."""
    import json
    import zipfile
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read("manifest.json"))


def read_epoch_batch(path) -> dict:
    """A raw batch's epoch photometry as columns (``gaia_epochs.as_columns`` of every table, concatenated): one row per
    transit, every column the archive served, the reader's input (``gaia_epochs.epoch_rows``)."""
    import zipfile

    from .gaia_epochs import as_columns
    parts = []
    with zipfile.ZipFile(path) as z:
        for name in sorted(n for n in z.namelist() if n.startswith("call_")):
            parts += [as_columns(t) for t in _tables_in(z.read(name))]
    parts = [p for p in parts if len(p.get("source_id", ())) > 0]
    if not parts:
        return {}
    names = list(parts[0])
    if any(list(p) != names for p in parts):
        raise ValueError("the batch's tables have different columns")
    return {name: np.concatenate([p[name] for p in parts]) for name in names}

