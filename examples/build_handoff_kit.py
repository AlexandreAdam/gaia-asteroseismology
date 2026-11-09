"""Build the hand-off kit for an outside producer of light-curve files (design M3, D7).

    python examples/build_handoff_kit.py OUTPUT_DIR [--n-stars 20] [--seed 0]

The kit needs only numpy and h5py, never this (private) package:

    data_format.md              the specification (prose + tables generated from the schema)
    write_lightcurve_file.py    a standalone writer to copy from
    gaia_seismo_files/          standalone copies of file_schema, cleaning, file_validation;
                                run  python -m gaia_seismo_files validate FILE ...
    example/lightcurves.h5      an exchange file from our simulator: G/BP/RP, rows shuffled,
    example/truth.h5            a few injected outliers (listed in /truth_rows) and a few bad
                                rows (NaN, zero error, flagged, duplicated) for the clean-up

The copies are verbatim: inside the observations subpackage the three modules import only each
other (relative imports) and the standard library, numpy and h5py.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from gaia_asteroseismology.observations import cleaning, file_schema, file_validation
from gaia_asteroseismology.observations.hdf5_files import sha256, write_tables, write_truth
from gaia_asteroseismology.observations.source import Source
from gaia_asteroseismology.observations.unit_conversions import Unit, convert
from gaia_asteroseismology.simulation.gaia_dr4 import GaiaDR4Sampler
from gaia_asteroseismology.simulation.light_curves import draw_light_curve
from gaia_asteroseismology.simulation.photometric_noise import per_transit_error
from gaia_asteroseismology.simulation.star_populations import draw_solar_like_star

ROOT = Path(__file__).resolve().parents[1]
KIT_MODULES = (file_schema, cleaning, file_validation)
BAND_OFFSET = {0: 0.0, 1: 0.6, 2: -0.7}          # mean BP, RP relative to G [mag], a red giant
BAND_AMPLITUDE = {0: 1.0, 1: 1.3, 2: 0.8}        # oscillation amplitude relative to G
BAND_ERROR = {0: 1.0, 1: 2.0, 2: 2.0}            # BP/RP per-transit errors relative to G

_INIT = '''"""Standalone checks for Gaia asteroseismology data files (schema v{v}).

Copied verbatim from the gaia_asteroseismology package; needs numpy and h5py.
Run:  python -m gaia_seismo_files validate FILE [FILE ...]
"""
'''
_MAIN = '''import sys

from .file_validation import main

sys.exit(main())
'''


def write_package(out: Path) -> Path:
    pkg = out / "gaia_seismo_files"
    pkg.mkdir(parents=True, exist_ok=True)
    for module in KIT_MODULES:
        shutil.copy(module.__file__, pkg / Path(module.__file__).name)
    (pkg / "__init__.py").write_text(_INIT.format(v=file_schema.SCHEMA_VERSION))
    (pkg / "__main__.py").write_text(_MAIN)
    return pkg


def simulate(n_stars: int, rng: np.random.Generator):
    """Exchange-layout tables and truth from our simulator, with outliers and bad rows."""
    sampler = GaiaDR4Sampler()
    stars, rows, truth = [], [], []
    for j in range(n_stars):
        source = Source.from_ecliptic(2_000_000 + j, rng.uniform(0, 360), rng.uniform(-80, 80),
                                      G=rng.uniform(9.0, 12.0))
        ep = sampler.epochs(source, rng, scan_angle=True)
        solar_like = j % 5 != 4                   # every fifth star is constant
        star = draw_solar_like_star(rng, amp=0.01) if solar_like else None
        y = draw_light_curve(star, ep.t, rng=rng) if solar_like else np.zeros(ep.n)
        sig_g = per_transit_error(source.G)
        for band in (0, 1, 2):
            err = np.full(ep.n, sig_g * BAND_ERROR[band])
            mag = source.G + BAND_OFFSET[band] + BAND_AMPLITUDE[band] * y + \
                err * rng.standard_normal(ep.n)
            flux, flux_err = convert(mag, err, Unit.vega_mag, Unit.gaia_flux, band=band)
            rows.append(dict(source_id=np.full(ep.n, source.source_id), time=ep.t, value=flux,
                             error=flux_err, band=np.full(ep.n, band, np.int8),
                             transit_id=np.arange(ep.n), fov=ep.fov, psi=ep.psi,
                             flag=np.zeros(ep.n, np.uint16)))
        stars.append(source)
        truth.append((source.source_id, "solar_like" if solar_like else "constant",
                      star.numax if solar_like else np.nan, star.dnu if solar_like else np.nan))
    cols = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    n = cols["time"].size

    # injected outliers (part of the test: not flagged, listed in the truth file)
    outlier = rng.choice(n, size=max(3, n // 500), replace=False)
    cols["value"][outlier] *= rng.choice([0.7, 1.3], size=outlier.size)
    # bad rows the clean-up must drop
    bad = rng.choice(np.setdiff1d(np.arange(n), outlier), size=4, replace=False)
    cols["value"][bad[0]] = np.nan
    cols["error"][bad[1]] = 0.0
    cols["flag"][bad[2]] |= file_schema.FLAG_UNUSABLE
    dup = {k: v[bad[3]:bad[3] + 1] for k, v in cols.items()}
    cols = {k: np.concatenate([v, dup[k]]) for k, v in cols.items()}

    perm = rng.permutation(cols["time"].size)     # any row order is allowed
    cols = {k: v[perm] for k, v in cols.items()}
    new_row = np.empty_like(perm)
    new_row[perm] = np.arange(perm.size)

    sources = {"source_id": np.array([s.source_id for s in stars], np.int64),
               "ra": np.array([s.ra for s in stars]), "dec": np.array([s.dec for s in stars]),
               "G": np.array([s.G for s in stars])}
    sid, cls, numax, dnu = (np.array(c) for c in zip(*truth, strict=True))
    truth_table = dict(source_id=sid, variability_class=cls, numax=numax, dnu=dnu)
    outliers = dict(row=np.sort(new_row[outlier]),
                    outlier_type=np.array(["scaled_flux"] * outlier.size))
    return sources, cols, truth_table, outliers


def write_examples(out: Path, n_stars: int, seed: int) -> tuple[Path, Path]:
    out.mkdir(parents=True, exist_ok=True)
    sources, rows, truth, outliers = simulate(n_stars, np.random.default_rng(seed))
    attrs = dict(file_kind="lightcurves", schema_version=file_schema.SCHEMA_VERSION,
                 unit="gaia_flux", photometric_system="Gaia DR3", time_scale="TCB",
                 time_reference_jd=file_schema.TIME_REFERENCE_JD,
                 producer="gaia_asteroseismology example kit")
    lc = write_tables(out / "lightcurves.h5", attrs, {"sources": sources, "lightcurves": rows})
    tr = write_truth(out / "truth.h5", truth, lightcurve_sha256=sha256(lc),
                     lightcurve_file=lc.name, producer="gaia_asteroseismology example kit",
                     outlier_rows=outliers)
    return lc, tr


def build(out, n_stars: int = 20, seed: int = 0) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "docs" / "data_format.md", out / "data_format.md")
    shutil.copy(ROOT / "examples" / "write_lightcurve_file.py", out / "write_lightcurve_file.py")
    write_package(out)
    write_examples(out / "example", n_stars, seed)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--n-stars", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print("kit written to", build(args.out, args.n_stars, args.seed))
