"""Write a light-curve file and its truth file in the exchange format (schema v1).

Standalone: needs only numpy and h5py. Copy it and replace ``simulate`` with your own code; the
rest shows everything the format needs. See data_format.md for the full specification, and check
the result with ``python -m gaia_seismo_files validate lightcurves.h5``.

    python write_lightcurve_file.py OUTPUT_DIR
"""
import hashlib
import sys
from pathlib import Path

import h5py
import numpy as np

STRING = h5py.string_dtype()          # variable-length UTF-8 strings


def simulate(rng, n_stars=5):
    """Toy light curves: a sinusoid in magnitudes, at random times, in G, BP and RP."""
    stars, rows, truth = [], [], []
    for j in range(n_stars):
        source_id = 1_000_000 + j
        stars.append((source_id, rng.uniform(0, 360), rng.uniform(-60, 60)))
        n_transits = rng.integers(40, 80)
        t = np.sort(rng.uniform(1700.0, 3700.0, n_transits))  # TCB days since 2010.0
        numax_uhz = rng.uniform(1.0, 20.0)
        signal = 0.01 * np.sin(2 * np.pi * numax_uhz * 0.0864 * t)
        for band, mean_mag in ((0, 11.0), (1, 11.6), (2, 10.3)):           # G, BP, RP
            err = np.full(n_transits, 0.003)
            mag = mean_mag + signal + err * rng.standard_normal(n_transits)
            for k in range(n_transits):
                rows.append((source_id, t[k], mag[k], err[k], band, k))
        truth.append((source_id, "solar_like", numax_uhz, np.nan))
    return stars, rows, truth


def write(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    stars, rows, truth = simulate(rng)
    source_id, ra, dec = (np.array(c) for c in zip(*stars, strict=True))
    r_sid, r_time, r_value, r_error, r_band, r_transit = (np.array(c) for c in zip(*rows, strict=True))

    lc_path = out_dir / "lightcurves.h5"
    with h5py.File(lc_path, "w") as h5:
        # header: what the numbers mean
        h5.attrs["file_kind"] = "lightcurves"
        h5.attrs["schema_version"] = 1
        h5.attrs["unit"] = "vega_mag"             # or gaia_flux, ab_mag, flux_density_jy, relative_flux
        h5.attrs["photometric_system"] = "Gaia DR3"
        h5.attrs["time_scale"] = "TCB"            # or "TDB"
        h5.attrs["time_reference_jd"] = 2455197.5  # t = 0 at 2010.0; use 0.0 for plain (B)JD
        h5.attrs["producer"] = "write_lightcurve_file.py example"
        # one row per star
        s = h5.create_group("sources")
        s["source_id"] = source_id.astype(np.int64)
        s["ra"] = ra.astype(np.float64)
        s["dec"] = dec.astype(np.float64)
        # one row per measurement, in any order
        lc = h5.create_group("lightcurves")
        lc["source_id"] = r_sid.astype(np.int64)
        lc["time"] = r_time.astype(np.float64)     # must be float64
        lc["value"] = r_value
        lc["error"] = r_error
        lc["band"] = r_band.astype(np.int8)        # 0 = G, 1 = BP, 2 = RP
        lc["transit_id"] = r_transit.astype(np.int64)

    sha = hashlib.sha256(lc_path.read_bytes()).hexdigest()
    t_sid, t_class, t_numax, t_dnu = (np.array(c) for c in zip(*truth, strict=True))
    with h5py.File(out_dir / "truth.h5", "w") as h5:
        h5.attrs["file_kind"] = "truth"
        h5.attrs["schema_version"] = 1
        h5.attrs["lightcurve_sha256"] = sha
        h5.attrs["lightcurve_file"] = lc_path.name
        g = h5.create_group("truth")
        g["source_id"] = t_sid.astype(np.int64)
        g.create_dataset("variability_class", data=t_class.astype(object), dtype=STRING)
        g["numax"] = t_numax.astype(np.float64)    # µHz
        g["dnu"] = t_dnu.astype(np.float64)        # µHz; NaN where it does not apply
        g["numax"].attrs["units"] = "uHz"
    return lc_path, out_dir / "truth.h5"


if __name__ == "__main__":
    for p in write(sys.argv[1] if len(sys.argv) > 1 else "."):
        print("wrote", p)
