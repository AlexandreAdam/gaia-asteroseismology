"""
Step 5a: 2D likelihood grids (nu_max x Delta nu factor) of the seismic template GP for the
cached toy luminous giants of 04_single_star_recovery.py (S/N = 2, 4, 8
all five latitudes).
Output: data/hier_grids.pkl  (~10 min on 16 cores)
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import pickle
import time
from multiprocessing import Pool

import numpy as np

from gaia_asteroseismology.paths import DATA
from gaia_asteroseismology.star_inference.frequency_grid import frequency_grid
from gaia_asteroseismology.star_inference.gaussian_process_likelihood import gp_loglike_grid_2d
from gaia_asteroseismology.validation.monte_carlo import worker_count

FACTORS = np.geomspace(0.9, 1.1, 9)
SNRS = (2.0, 4.0, 8.0)


def one(r):
    fr = frequency_grid(r["T"])
    L, iq = gp_loglike_grid_2d(r["t"], r["y"], r["sig"], fr, FACTORS)
    keep = {k: r[k] for k in ("numax", "Q", "dnu", "beta", "snr", "n", "T", "t", "y", "sig")}
    keep.update(L2=L.astype(np.float32), iq=iq)
    return keep


def main():
    res = pickle.loads((DATA / "seismo_mc.pkl").read_bytes())
    stars = [r for (mac, snr), v in res.items() if snr in SNRS for r in v]
    print(f"{len(stars)} stars", flush=True)
    t0 = time.time()
    with Pool(worker_count()) as pool:
        out = []
        for i, o in enumerate(pool.imap(one, stars, chunksize=4)):
            out.append(o)
            if (i + 1) % 400 == 0:
                print(f"  {i + 1} done ({time.time() - t0:.0f}s)", flush=True)
    (DATA / "hier_grids.pkl").write_bytes(pickle.dumps(dict(factors=FACTORS, stars=out)))
    print("saved", flush=True)


if __name__ == "__main__":
    main()
