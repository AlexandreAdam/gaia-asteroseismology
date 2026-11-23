"""Synthetic photometry of giants from MARCS: colours, bolometric corrections and each band's extinction (T1.7; lab
notebook A34).

Casagrande & VandenBerg (2014, MNRAS 444, 392; 2018, MNRAS 479, L102) tabulate MARCS synthetic magnitudes in Gaia DR3's
G, BP, RP and 2MASS's J, H, K_s over T_eff (2500–8000 K), log g (−0.5 to 5.5), [Fe/H] (−5 to +1, α-enhanced below solar
as tabulated) and reddening E(B − V) (0 to 0.72 by 0.02; Cardelli/O'Donnell, R_V = 3.1), each magnitude reddened through
the star's own spectrum (``grid.tar.gz`` of github.com/casaluca/bolometric-corrections, staged in ``data/bc_marcs``).
From them, for a band x,

    BC_x(T, g, Z, E) = m_bol − m_x,
    (x − y)₀ = BC_y − BC_x                                                 (at E = 0),
    A_x(T, g, Z, E) = BC_x(T, g, Z, 0) − BC_x(T, g, Z, E),                 A₀ ≈ 3.1 E(B − V),

so that one grid gives the thermometer's colours below the empirical relations' range, BC_K for the luminosity, and the
extinction in each band for the star's spectrum (the broad Gaia bands' coefficients change with colour, A38). The
tables are read into a cube over (T_eff, log g, [Fe/H], E(B − V)) and interpolated linearly; missing grid points (a few
at the coolest T_eff and the highest log g) give NaN, and so does anything outside the cube. Beyond E(B − V) = 0.72
(A₀ ≈ 2.2) ``extinction`` extrapolates linearly in E from the last two tabulated values when ``extrapolate`` is set.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``teff``            T_eff       effective temperature [K]
``logg``            log g       surface gravity [cgs]
``feh``             [Fe/H]      metallicity [dex]
``ebv``             E(B − V)    reddening [mag]
``bc``              BC_x        bolometric correction in band x [mag]
``BANDS``           —           G, BP, RP (Gaia DR3), J, H, Ks (2MASS)
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A34, "The fit: temperature and extinction together".
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np

BANDS = ("G", "BP", "RP", "J", "H", "Ks")
COLUMNS = {"G": "G3", "BP": "BP3", "RP": "RP3", "J": "J", "H": "H", "Ks": "Ks"}
HEADER = ("Teff", "feh", "alpha", "logg", "EBV", "mbol", "G2", "BP2", "RP2", "G3", "BP3", "RP3", "J", "H", "Ks")
RV = 3.1


def default_grid_dir() -> Path:
    """``$GAIA_SEISMO_BC_GRID``, else ``data/bc_marcs`` under the repository."""
    env = os.environ.get("GAIA_SEISMO_BC_GRID")
    return Path(env) if env else Path(__file__).resolve().parents[3] / "data" / "bc_marcs"


class SyntheticPhotometry:
    """The MARCS grid as a cube; ``bc``, ``colour``, ``extinction`` (module docstring)."""

    def __init__(self, grid_dir=None):
        from scipy.interpolate import RegularGridInterpolator
        grid_dir = Path(grid_dir) if grid_dir is not None else default_grid_dir()
        files = sorted(glob.glob(str(grid_dir / f"STcolors_2MASS_GaiaDR2_EDR3_Rv{RV}_EBV_*.dat")))
        if not files:
            raise FileNotFoundError(f"no MARCS tables in {grid_dir} (stage grid.tar.gz there; module docstring)")
        tables = [np.loadtxt(f, comments="#") for f in files]
        ebv = np.array([float(Path(f).stem.rsplit("_", 1)[1]) for f in files])
        col = {name: i for i, name in enumerate(HEADER)}
        t0 = tables[0]
        self.teff_axis = np.unique(t0[:, col["Teff"]])
        self.logg_axis = np.unique(t0[:, col["logg"]])
        self.feh_axis = np.unique(t0[:, col["feh"]])
        self.ebv_axis = ebv
        shape = (self.teff_axis.size, self.logg_axis.size, self.feh_axis.size, ebv.size)
        cube = {b: np.full(shape, np.nan) for b in BANDS}
        for k, tab in enumerate(tables):
            it = np.searchsorted(self.teff_axis, tab[:, col["Teff"]])
            ig = np.searchsorted(self.logg_axis, tab[:, col["logg"]])
            iz = np.searchsorted(self.feh_axis, tab[:, col["feh"]])
            for b in BANDS:
                cube[b][it, ig, iz, k] = tab[:, col["mbol"]] - tab[:, col[COLUMNS[b]]]
        axes = (self.teff_axis, self.logg_axis, self.feh_axis, self.ebv_axis)
        self._interp = {b: RegularGridInterpolator(axes, cube[b], bounds_error=False, fill_value=np.nan)
                        for b in BANDS}

    def bc(self, band: str, teff, logg, feh=0.0, ebv=0.0):
        """BC in ``band`` [mag]; NaN outside the grid or at a missing point."""
        pts = np.broadcast_arrays(*(np.asarray(v, float) for v in (teff, logg, feh, ebv)))
        shape = pts[0].shape
        return self._interp[band](np.stack([p.ravel() for p in pts], axis=-1)).reshape(shape)

    def colour(self, a: str, b: str, teff, logg, feh=0.0, ebv=0.0):
        """(a − b) [mag]: intrinsic at ``ebv`` = 0, reddened otherwise."""
        return self.bc(b, teff, logg, feh, ebv) - self.bc(a, teff, logg, feh, ebv)

    def extinction(self, band: str, teff, logg, feh=0.0, ebv=0.0, extrapolate: bool = False):
        """A_band for this star's spectrum [mag]; beyond the grid's E(B − V), linear in E from its last two values if
        ``extrapolate``."""
        ebv = np.asarray(ebv, float)
        top = self.ebv_axis[-1]
        inside = np.minimum(ebv, top) if extrapolate else ebv
        a = self.bc(band, teff, logg, feh, 0.0) - self.bc(band, teff, logg, feh, inside)
        if extrapolate:
            prev = self.ebv_axis[-2]
            slope = ((self.bc(band, teff, logg, feh, prev) - self.bc(band, teff, logg, feh, top)) / (top - prev))
            a = a + np.where(ebv > top, slope * (ebv - top), 0.0)
        return a
