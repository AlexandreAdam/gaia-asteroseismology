"""Small HDF5 files written with plain h5py, as an outside producer would (tests only)."""
import h5py
import numpy as np

STR = h5py.string_dtype()


def lightcurve_tables(n_star=3, n=20, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.array([4000 + j for j in range(n_star)], np.int64)
    sources = dict(source_id=ids, ra=rng.uniform(0, 360, n_star), dec=rng.uniform(-80, 80, n_star))
    sid = np.repeat(ids, n)
    rows = dict(source_id=sid, time=rng.uniform(1700, 3700, sid.size),
                value=rng.uniform(1e4, 2e4, sid.size), error=rng.uniform(10, 20, sid.size),
                band=rng.integers(0, 3, sid.size).astype(np.int8))
    perm = rng.permutation(sid.size)          # rows in any order
    return sources, {k: v[perm] for k, v in rows.items()}


def write_tables(path, attrs, tables):
    with h5py.File(path, "w") as h5:
        for k, v in attrs.items():
            h5.attrs[k] = v
        for group, cols in tables.items():
            g = h5.create_group(group)
            for name, values in cols.items():
                values = np.asarray(values)
                g.create_dataset(name, data=values,
                                 dtype=STR if values.dtype.kind in "OU" else values.dtype)
    return path


LIGHTCURVE_ATTRS = dict(file_kind="lightcurves", schema_version=1, unit="gaia_flux",
                        photometric_system="Gaia DR3", time_scale="TCB",
                        time_reference_jd=2455197.5, producer="tests")


def write_exchange(path, sources=None, rows=None, **attrs):
    if sources is None:
        sources, rows = lightcurve_tables()
    return write_tables(path, {**LIGHTCURVE_ATTRS, **attrs},
                        {"sources": sources, "lightcurves": rows})
