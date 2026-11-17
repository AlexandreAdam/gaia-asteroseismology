"""
Step 12: the Jeffreys prior of the one-mode class on the (frequency, linewidth) plane (M5.4a).

For one typical star, the median-baseline star of study 07's baseline set (three bands, its own errors,
its 42 object-level nuisance columns), the Fisher information of the Gaussian likelihood

    y ~ N(0, C),   C(nu, Gamma) = R K R^T + D + X Lambda X^T,
    F_ij = 1/2 tr(C^-1 dC/dtheta_i C^-1 dC/dtheta_j),   theta = (nu, Gamma),

with the mode kernel k(tau) = sigma^2 exp(-pi Gamma tau) [cos 2 pi nu tau + Gamma/(2 nu) sin 2 pi nu tau]
at a reference amplitude sigma_ref (the population's median), and the Jeffreys density sqrt(det F),
normalised on 0 <= nu, Gamma <= 0.2 d^-1 (the model and the code (notes/model), Appendix BB, "The alternative: Jeffreys' prior"; the one-mode
class"). Shown per unit (ln nu, ln Gamma), with its marginals against log-uniform ones.

Writes figures/j01_jeffreys_prior.pdf and the \\jeff... numbers. No cache: about a minute.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import time
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import cho_factor, solve_triangular
from study_support import COLORS, DATA, FIGURES, apply_style, replace_numbers

from gaia_asteroseismology.observations.hdf5_files import read_lightcurves
from gaia_asteroseismology.observations.unit_conversions import reference_flux
from gaia_asteroseismology.star_inference.object_nuisance import standard_nuisance

SET = DATA / "misspecification" / "baseline" / "lightcurves.h5"
RATIO = np.array([1.0, 1.4, 0.8])
SIGMA_REF = 2.4e-3            # median amplitude of the default population [relative flux]
SIGMA_LOW = 0.6e-3            # a weak mode, a quarter of it
F_MAX = 0.2                   # domain: periods >= 5 d, lifetimes >= 1.6 d
LOG_NU = np.linspace(-4.5, np.log10(F_MAX), 72)
LOG_GAMMA = np.linspace(-5.5, np.log10(F_MAX), 72)

STAR = {}


def typical_star():
    """Rows of the median-baseline star: t, band, error, FoV, scan angle."""
    lcf = read_lightcurves(SET, unit="relative_flux")
    T = np.array([lc.t.max() - lc.t.min() for lc in lcf.lightcurves])
    j = int(np.argsort(T)[len(T) // 2])
    lc = lcf.lightcurves[j]
    y = lc.value.copy()
    for b in (0, 1, 2):
        sel = lc.band == b
        y[sel] -= reference_flux(y[sel], lc.error[sel])
    return dict(t=lc.t, band=lc.band.astype(int), sigma=lc.error, fov=lc.epochs.fov.astype(int),
                psi=lc.epochs.psi, T=float(T[j]), n_transit=int(np.unique(lc.t).size))


def setup(star):
    """Fixed parts: the lag matrix, the band-ratio products, and N = D + X Lambda X^T."""
    cols = standard_nuisance(star["t"], star["band"], star["fov"], star["psi"])
    r = RATIO[star["band"]]
    STAR.update(tau=np.abs(star["t"][:, None] - star["t"][None, :]), rr=np.outer(r, r),
                N=np.diag(star["sigma"] ** 2) + (cols.X * cols.prior_var) @ cols.X.T)


def kernel_and_derivatives(tau, nu, gamma, s2):
    """k, dk/dnu, dk/dGamma of the mode kernel (the model and the code, Appendix BB, Jeffreys' prior)."""
    a, b = np.pi * gamma, 2 * np.pi * nu
    e = np.exp(-a * tau)
    cos = np.cos(b * tau)
    sinc = tau * np.sinc(b * tau / np.pi)            # sin(b tau) / b, -> tau as nu -> 0
    k = s2 * e * (cos + a * sinc)
    dk_dg = np.pi * s2 * e * (-tau * cos + (1 - a * tau) * sinc)
    if b > 0:
        dk_dn = 2 * np.pi * s2 * e * (-tau * np.sin(b * tau) + (a / b) * (tau * cos - sinc))
    else:
        dk_dn = np.zeros_like(tau)
    return k, dk_dn, dk_dg


def log_sqrt_det_fisher(args):
    """log sqrt(det F) at one (nu, Gamma, sigma)."""
    nu, gamma, sigma = args
    k, dn, dg = kernel_and_derivatives(STAR["tau"], nu, gamma, sigma**2)
    rr = STAR["rr"]
    L, _ = cho_factor(STAR["N"] + rr * k, lower=True)
    A = []
    for d in (rr * dn, rr * dg):
        w = solve_triangular(L, d, lower=True)
        A.append(solve_triangular(L, w.T, lower=True))
    F = 0.5 * np.array([[np.sum(A[i] * A[j]) for j in range(2)] for i in range(2)])
    det = np.linalg.det(F)
    return 0.5 * np.log(det) if det > 0 else -np.inf


def jeffreys(pool, sigma):
    """log sqrt(det F) on the grid, at amplitude sigma."""
    cells = [(n, g, sigma) for n in 10 ** LOG_NU for g in 10 ** LOG_GAMMA]
    return np.array(pool.map(log_sqrt_det_fisher, cells, chunksize=16)).reshape(LOG_NU.size,
                                                                               LOG_GAMMA.size)


def summarise(lsd, T):
    """Mass per cell (normalised), mass of each region, and N = integral of sqrt(det F)."""
    nu, gamma = 10 ** LOG_NU, 10 ** LOG_GAMMA
    log_j = lsd + np.log(nu)[:, None] + np.log(gamma)[None, :]      # per unit (ln nu, ln Gamma)
    dl = np.log(10) ** 2 * np.diff(LOG_NU)[0] * np.diff(LOG_GAMMA)[0]
    w = np.exp(log_j - log_j.max())
    n_models = float(w.sum() * np.exp(log_j.max()) * dl)
    w /= w.sum()
    G, NU = np.meshgrid(gamma, nu)
    regions = {"Coherent": G < 1 / (np.pi * T), "RedNoise": NU < G / 2, "Trend": NU < 1 / T}
    mass = {k: float(w[m].sum()) for k, m in regions.items()}
    mass["Mode"] = float(w[~(regions["Coherent"] | regions["RedNoise"])].sum())
    return w, mass, n_models, {k: float(m.mean()) for k, m in regions.items()}


def main():
    t0 = time.time()
    star = typical_star()
    T = star["T"]
    with Pool(initializer=setup, initargs=(star,)) as pool:
        lsd = {s: jeffreys(pool, s) for s in (SIGMA_REF, SIGMA_LOW)}
    print(f"star: T = {T:.0f} d, {star['n_transit']} transits, {star['t'].size} rows; "
          f"median error {np.median(star['sigma']):.2g}")
    num = {"jeffT": round(T), "jeffNTransit": star["n_transit"],
           "jeffSigmaRef": f"{SIGMA_REF:g}", "jeffSigmaLow": f"{SIGMA_LOW:g}"}
    for s, key in ((SIGMA_REF, "Ref"), (SIGMA_LOW, "Low")):
        w, mass, n_models, loguni = summarise(lsd[s], T)
        print(f"sigma = {s:g}: integral of sqrt(det F) = {n_models:.3g} "
              f"(ln = {np.log(n_models):.1f})")
        for k in mass:
            print(f"  mass {k:9s} {100 * mass[k]:5.1f} %"
                  + (f"   (log-uniform on the same box: {100 * loguni[k]:5.1f} %)"
                     if k in loguni else ""))
        num.update({f"jeffMass{k}{key}": round(100 * v) for k, v in mass.items()})
        num[f"jeffLogN{key}"] = round(float(np.log(n_models)), 1)
        w_all = locals().get("w_all", {})
        w_all[key] = w
        if key == "Ref":
            num.update({f"jeffLogUniMass{k}": round(100 * v) for k, v in loguni.items()})
    figure(10 ** LOG_NU, 10 ** LOG_GAMMA, w_all["Ref"], w_all["Low"], T)
    replace_numbers("jeff", num)
    print(f"done in {time.time() - t0:.0f} s")


def figure(nu, gamma, w, w_low, T):
    """Left: the density on (Gamma, nu); right: the marginals, at two amplitudes, against log-uniform."""
    density = w / (np.log(10) ** 2 * np.diff(LOG_NU)[0] * np.diff(LOG_GAMMA)[0])
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axes[0]
    with np.errstate(divide="ignore"):
        im = ax.pcolormesh(gamma, nu, np.log10(density), cmap="viridis", shading="nearest",
                           vmin=np.log10(density.max()) - 4, edgecolors="none", rasterized=True)
    fig.colorbar(im, ax=ax, label=r"$\log_{10}$ prior density per unit $\ln\nu\,\ln\Gamma$")
    order = np.sort(w.ravel())[::-1]
    levels = [order[np.searchsorted(np.cumsum(order), q)] for q in (0.9, 0.5)]
    ax.contour(gamma, nu, w, levels=levels, colors="w", linewidths=[0.8, 1.6])
    g = np.array([gamma[0], gamma[-1]])
    ax.axvline(1 / (np.pi * T), color="w", ls="--", lw=1)
    ax.plot(g, g / 2, color="orange", ls="--", lw=1.4)
    ax.axhline(1 / T, color="w", ls=":", lw=1)
    for q in (5, 100):
        ax.plot(g, q * g, color="w", ls="-.", lw=0.7)
    ax.text(1.12 / (np.pi * T), 4e-5, r"$\Gamma=1/\pi T$", color="w", rotation=90, va="bottom")
    ax.text(3e-3, 4e-4, "red noise\n($\\nu<\\Gamma/2$)", color="orange")
    ax.text(5e-6, 1.12 / T, r"$\nu=1/T$", color="w", va="bottom")
    ax.text(3e-5, 4.5e-3, "$Q=100$", color="w", rotation=36)
    ax.text(6e-4, 4.5e-3, "$Q=5$", color="w", rotation=36)
    ax.text(5e-6, 6e-2, "coherent, high frequency:\nmost distinguishable models", color="k",
            fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(gamma[0], gamma[-1])
    ax.set_ylim(nu[0], nu[-1])
    ax.set_xlabel(r"linewidth $\Gamma$ [d$^{-1}$]")
    ax.set_ylabel(r"frequency $\nu$ [d$^{-1}$]")
    ax.set_title(rf"Jeffreys prior, typical star ($T={T:.0f}$ d, $\sigma={SIGMA_REF:g}$); 50, 90\% of mass")
    ax.minorticks_off()

    ax = axes[1]
    dln = np.log(10)
    for ww, lw, lab in ((w, 1.6, rf"$\sigma={SIGMA_REF:g}$"), (w_low, 0.9, rf"$\sigma={SIGMA_LOW:g}$")):
        ax.plot(nu, ww.sum(1) / (dln * np.diff(LOG_NU)[0]), color=COLORS[0], lw=lw,
                label=rf"$\nu$, {lab}")
        ax.plot(gamma, ww.sum(0) / (dln * np.diff(LOG_GAMMA)[0]), color=COLORS[2], lw=lw,
                label=rf"$\Gamma$, {lab}")
    ax.axhline(1 / (dln * (LOG_NU[-1] - LOG_NU[0])), color=COLORS[0], ls="--", lw=0.9,
               label=r"log-uniform $\nu$, same range")
    ax.axhline(1 / (dln * (LOG_GAMMA[-1] - LOG_GAMMA[0])), color=COLORS[2], ls="--", lw=0.9,
               label=r"log-uniform $\Gamma$, same range")
    ax.axvline(1 / T, color="k", ls=":", lw=0.8)
    ax.axvline(1 / (np.pi * T), color="k", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 3)
    ax.set_xlabel(r"$\nu$ or $\Gamma$ [d$^{-1}$]")
    ax.set_ylabel(r"marginal density per unit $\ln$")
    ax.set_title(r"marginals (dotted: $1/T$; dashed: $1/\pi T$)")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURES / "j01_jeffreys_prior.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
