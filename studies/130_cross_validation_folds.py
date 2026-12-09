"""
Study 130: the cross-validation folds as balanced patches of the sky (Alexandre, 2026-12-06: "the sectors should be
somewhat homogeneous so that cross validation ... only probe how effective the statistical model [is], and not
physical effects"; "let's keep the held out set ... just redraw the cross validation sectors as best we can").

The eight sectors of 36° in ecliptic longitude held 3.7 % to 23.4 % of the giants, and six of them none of the inner
Galaxy: a fold's score mixed the model's skill with the physics its sky holds (crowding, the bulge's population, the
scanning law's depth). Here the sky outside DR4's held-out sky (kept as it is, blind) is cut into level-3 HEALPix
patches (54 deg²), each given an environment stratum (``held_out_sky.fold_strata``: the inner Galaxy or a band of
Galactic latitude, a tercile of ecliptic latitude, dense or not), and the patches are dealt to the folds stratum by
stratum (``held_out_sky.deal_folds``). The table of patches (pixel, stars, stratum) is frozen into the package
(``held_out_sky.FOLD_TABLE``), so every task and study gets the same folds whatever stars it reads.

The stars: T1's band giants (thermometer v5, status 0, inside the band, G 8–13), the sample of study 124's noise fit.
Run on the laptop (``python studies/130_cross_validation_folds.py``): writes the table and prints each fold's share of
the stars, of the plane, the inner Galaxy and the dense sky, against the old sectors'. Nothing is read but positions,
so the held-out sky stays unread.
"""
import sys

import numpy as np
import plot_style as ps
import study_support as support

from gaia_asteroseismology.stars.selection import T1
from gaia_asteroseismology.validation import held_out_sky as hs

FOLDS = 8


def band_giants() -> np.ndarray:
    with np.load(support.DATA / "runs" / "dr4-thermometer-v5" / "slim" / "thermometer.npz") as z:
        sid, ell, teff, st = z["source_id"].astype(np.int64), z["ell"].astype(float), z["teff"], z["status"]
    with np.load(support.DATA / "runs" / "dr4-mirror-slim-v0" / "slim" / "precut.npz") as z:
        G = z["phot_g_mean_mag"]
    return sid[(st == 0) & ps.t1_inside(teff, ell) & T1.in_g(G)]


def describe(sid, fold, title):
    """Each fold's share of the stars and of the environments that set the noise and the modes."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    ra, dec = hs.healpix_nested_radec(sid // 2**35)
    g = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).galactic
    l, b = (g.l.deg + 180) % 360 - 180, g.b.deg
    beta = np.abs(hs.ecliptic_latitude_of(sid))
    p6 = sid // 2**35 >> 12
    dense = np.bincount(p6)[p6] / 0.839 > hs.DENSE_SKY
    inner, plane = (np.abs(l) < 30) & (np.abs(b) < 10), np.abs(b) < 10
    print(f"\n{title}\nfold  stars %  plane %  inner %  dense %  |beta| med")
    for k in range(FOLDS):
        m = fold == k
        print(f"{k + 1:4d}  {100 * m.sum() / (fold >= 0).sum():7.1f}  {100 * plane[m].mean():7.1f}  "
              f"{100 * inner[m].mean():7.1f}  {100 * dense[m].mean():7.1f}  {np.median(beta[m]):9.1f}")
    m = fold >= 0
    print(f" all  {100.0:7.1f}  {100 * plane[m].mean():7.1f}  {100 * inner[m].mean():7.1f}  "
          f"{100 * dense[m].mean():7.1f}  {np.median(beta[m]):9.1f}")


def main(write: bool = True):
    sid = band_giants()
    table = hs.fold_strata(sid)
    if write:
        np.savez(hs.FOLD_TABLE, **table)
        hs._fold_table.cache_clear()
        print(f"wrote {hs.FOLD_TABLE}: {table['stars'].size} patches ({int((~table['whole']).sum())} of them quarters), "
              f"{np.unique(table['stratum']).size} strata")
    fold = hs.fold_by_sky(sid, FOLDS)
    describe(sid, fold, "the folds: patches dealt within strata")
    by_patch = hs.deal_folds(table["stars"], table["stratum"], FOLDS)
    print("patches per fold:", np.bincount(by_patch, minlength=FOLDS))
    return table


if __name__ == "__main__":
    main(write="--dry" not in sys.argv)
