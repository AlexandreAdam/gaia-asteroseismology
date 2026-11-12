"""
Step 8: what does the M5 likelihood cost per star? (M5.1, design M5 D4)

History: the numbers in the lab notebook, Chapter A7 were measured in M5.1 with celerite2
on one CPU core, to size the screen-and-refine of D4. M5.4d moved the likelihood to JAX (tinygp) for
full grids on GPU and retired D4; this script now times the JAX functions (compiled, one evaluation
at a time, on whatever device JAX has) and is kept runnable, not rerun.

Times one likelihood evaluation on realistic Gaia DR4 stars (G, BP, RP rows at ~70 transits) for:
  single   one band, the solar-like template kernel (tinygp)
  multi    three bands through the exact rank-1 reduction (star_inference/multiband.py)
  multi+X  the same with p nuisance columns marginalised by Woodbury (marginal_likelihood.py)
and turns them into the cost of the two-stage evaluation of design M5 D4:
  screen   every trial frequency, three GP classes, no nuisance columns
  refine   candidates per class x frequencies around each x Q values x Delta-nu values
           (solar-like) x amplitude evaluations (Laplace), with the nuisance columns; two sizes:
           "full" (5 x 21 x 6 x 9 x 5, the first guess) and "lean" (3 x 11 x 6 x 5 x 3)
Budget (M5 Q2): <= 2 s per star on one core.

Figure l01; numbers \\lik... in notes/numbers.tex; write-up in the lab notebook (notes/lab_notebook), Chapter A7.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import time

import jax
import matplotlib.pyplot as plt
import numpy as np
from study_support import COLORS, FIGURES, apply_style, save_numbers

from gaia_asteroseismology.observations.source import Source
from gaia_asteroseismology.simulation.gaia_dr4 import GaiaDR4Sampler
from gaia_asteroseismology.star_inference.frequency_grid import frequency_grid
from gaia_asteroseismology.star_inference.marginal_likelihood import (
    GPSolver,
    gaussian_loglike,
    marginal_loglike,
)
from gaia_asteroseismology.star_inference.multiband import MultibandSolver
from gaia_asteroseismology.star_inference.signal_models import SolarLike

N_STARS = 12
P_VALUES = [0, 6, 12, 24, 42]
REFINES = {"full": dict(candidates=5, freqs=21, Qs=6, dnus=9, amplitude_evals=5),
           "lean": dict(candidates=3, freqs=11, Qs=6, dnus=5, amplitude_evals=3)}
GP_CLASSES = 3                                     # solar-like, one SHO, red noise
BUDGET = 2.0


def best_time(fn, *args, repeat=30):
    """Median wall time of fn(*args) over repeats, after one warm-up (compilation) [s]."""
    jax.block_until_ready(fn(*args))
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def star_rows(rng, sampler, lat):
    ep = sampler.epochs(Source.from_ecliptic(1, rng.uniform(0, 360), lat), rng, scan_angle=True)
    t = np.repeat(ep.t, 3)
    band = np.tile([0, 1, 2], ep.n)
    sigma = np.array([0.002, 0.004, 0.004])[band]
    fov = np.repeat(ep.fov, 3)
    psi = np.repeat(ep.psi, 3)
    y = rng.standard_normal(t.size) * sigma
    return t, band, sigma, fov, psi, y, ep


def nuisance_columns(band, fov, psi, p):
    """p columns: band offsets, FoV offsets per band, then scan-angle harmonics per FoV and band."""
    cols = [(band == b) * 1.0 for b in (1, 2)]
    cols += [((fov == 2) & (band == b)) * 1.0 for b in (0, 1, 2)]
    for k in (1, 2, 3):
        for f in (1, 2):
            for b in (0, 1, 2):
                sel = ((fov == f) & (band == b)) * 1.0
                cols += [sel * np.cos(2 * k * psi), sel * np.sin(2 * k * psi)]
    return np.column_stack(cols[:p]) if p else None


def refine_evaluations(r):
    """Likelihood evaluations of one refine: every GP class, plus the Delta-nu axis of the template."""
    per_class = r["candidates"] * r["freqs"] * r["Qs"] * r["amplitude_evals"]
    return GP_CLASSES * per_class + per_class * (r["dnus"] - 1)


def kernel():
    return SolarLike().kernel((0.02, 1.0, 0.02 / 20.0), 0.003)


def single_band(t, sigma, y):
    return jax.jit(lambda s, yy: gaussian_loglike(GPSolver(kernel(), t, s**2), yy)), (sigma, y)


def three_bands(t, band, sigma, y):
    return jax.jit(lambda s, yy: MultibandSolver(kernel(), t, band, s, (1, 1.4, 0.8)).loglike(yy)), \
        (sigma, y)


def three_bands_columns(t, band, sigma, y, X):
    lam = None if X is None else np.full(X.shape[1], 1e-5)
    fn = jax.jit(lambda s, yy: marginal_loglike(MultibandSolver(kernel(), t, band, s, (1, 1.4, 0.8)),
                                                yy, X, lam).log_likelihood)
    return fn, (sigma, y)


def main():
    rng = np.random.default_rng(0)
    sampler = GaiaDR4Sampler()
    rows = {"single": [], "multi": [], **{f"p{p}": [] for p in P_VALUES}}
    n_freq, n_transit = [], []
    for i in range(N_STARS):
        t, band, sigma, fov, psi, y, ep = star_rows(rng, sampler, lat=rng.uniform(-80, 80))
        g = band == 0
        n_freq.append(frequency_grid(ep.T).size)
        n_transit.append(ep.n)
        o = np.argsort(t[g])                       # tinygp: times in order
        fn, args = single_band(t[g][o], sigma[g][o], y[g][o])
        rows["single"].append(best_time(fn, *args))
        fn, args = three_bands(t, band, sigma, y)
        rows["multi"].append(best_time(fn, *args))
        for p in P_VALUES:
            X = nuisance_columns(band, fov, psi, p)
            fn, args = three_bands_columns(t, band, sigma, y, X)
            rows[f"p{p}"].append(best_time(fn, *args))
        print(f"star {i}: {ep.n} transits, {n_freq[-1]} trial frequencies", flush=True)

    med = {k: float(np.median(v)) for k, v in rows.items()}
    nf = int(np.median(n_freq))
    screen = GP_CLASSES * nf * med["multi"]
    evals = {name: refine_evaluations(r) for name, r in REFINES.items()}
    refine = {(name, p): evals[name] * med[f"p{p}"] for name in REFINES for p in P_VALUES}
    for k, v in med.items():
        print(f"{k:8s} {1e6 * v:8.0f} us per evaluation")
    print(f"screen: {nf} frequencies x {GP_CLASSES} classes = {screen:.2f} s")
    for name in REFINES:
        for p in P_VALUES:
            print(f"{name} refine, p={p:2d}: {evals[name]} evaluations = {refine[name, p]:.2f} s,"
                  f" total {screen + refine[name, p]:.2f} s")

    num = {"likNTransit": int(np.median(n_transit)), "likNFreq": nf,
           "likUsSingle": round(1e6 * med["single"]), "likUsMulti": round(1e6 * med["multi"]),
           "likScreenS": round(screen, 2), "likRefineEvalsFull": evals["full"],
           "likRefineEvalsLean": evals["lean"]}
    for p in P_VALUES:
        key = {0: "Zero", 6: "Six", 12: "Twelve", 24: "TwentyFour", 42: "FortyTwo"}[p]
        num[f"likUs{key}"] = round(1e6 * med[f"p{p}"])
        for name in REFINES:
            num[f"likTotalS{name.capitalize()}{key}"] = round(screen + refine[name, p], 2)
    save_numbers(num)

    apply_style()
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(P_VALUES, [1e6 * med[f"p{p}"] for p in P_VALUES], "o-", color=COLORS[0],
               label="three bands + $p$ columns")
    ax[0].axhline(1e6 * med["multi"], color=COLORS[2], ls="--", label="three bands, no columns")
    ax[0].axhline(1e6 * med["single"], color=COLORS[1], ls=":", label="G only")
    ax[0].set_xlabel("nuisance columns $p$")
    ax[0].set_ylabel(r"one evaluation [$\mu$s]")
    ax[0].legend(fontsize=9)
    x = np.arange(len(P_VALUES))
    for k, name in enumerate(REFINES):
        xs = x + (k - 0.5) * 0.38
        ax[1].bar(xs, [screen] * len(P_VALUES), 0.36, color=COLORS[2],
                  label="screen" if k == 0 else None)
        ax[1].bar(xs, [refine[name, p] for p in P_VALUES], 0.36, bottom=[screen] * len(P_VALUES),
                  color=COLORS[[0, 1][k]], label=f"{name} refine")
    ax[1].axhline(BUDGET, color="k", ls=":", label="budget")
    ax[1].set_xticks(x, [str(p) for p in P_VALUES])
    ax[1].set_xlabel("nuisance columns $p$ in the refine")
    ax[1].set_ylabel("seconds per star, one core")
    ax[1].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "l01_likelihood_cost.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
