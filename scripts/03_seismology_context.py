"""
Step 3: single-star asteroseismology with Gaia DR4 sampling -- context figures.

  s01_kepler_spectra     synthetic Kepler-like spectra: a red giant and a luminous giant
  s02_landscape          pulsator classes vs Gaia DR4 detection thresholds
  s03_alias_vs_dnu       Gaia window alias spacings vs the large separation
  s04_kepler_vs_gaia     one luminous giant: true spectrum vs what Gaia's sampling shows
  s05_single_star        likelihood vs frequency for three methods, with and without prior
  s06_systematics        scan-angle / FoV systematics and their marginalisation
  cost benchmarks        -> numbers.tex
"""
import time

import numpy as np
import matplotlib.pyplot as plt

from gaia_asteroseismology.sampling import GaiaDR4Sampler
from gaia_asteroseismology.paths import FIGURES, DATA, save_numbers
from gaia_asteroseismology.plotting import COLORS, apply_style
from gaia_asteroseismology.conventions import DAYS_PER_JULIAN_YEAR
from reference_positions import POSITIONS
from gaia_asteroseismology.conventions import microhertz_to_per_day, per_day_to_microhertz
from gaia_asteroseismology.physics.scaling_relations import granulation_frequency, large_separation
from gaia_asteroseismology.photometry.noise_model import per_transit_error
from gaia_asteroseismology.stars.populations import draw_light_curve
from gaia_asteroseismology.stars.solar_like import SolarLikeStar
from gaia_asteroseismology.spectral.frequency_grid import frequency_grid
from gaia_asteroseismology.inference.priors import lognormal_prior
from gaia_asteroseismology.likelihoods.gaussian_process import gp_loglike_grid, large_separation_loglike_scan
from gaia_asteroseismology.likelihoods.nuisance_regressors import nuisance_matrix
from gaia_asteroseismology.likelihoods.sinusoid import sinusoid_loglike_grid
from gaia_asteroseismology.spectral import expected_periodogram

apply_style()
num = {}
d = np.load(DATA / "dr4_sampling.npz")
TIMES = {p["key"]: d[f"t_{p['key']}"] for p in POSITIONS}
POS = {p["key"]: p for p in POSITIONS}
rng = np.random.default_rng(12)
F_PREC = 1 / 62.9


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def inv(x):
    with np.errstate(divide="ignore"):
        return 1.0 / microhertz_to_per_day(np.asarray(x, float))


# ===================================================================== s01 Kepler-like spectra
def solar_like_psd(nu, numax, A_max, gamma, white, eps=1.2, n_orders=None):
    """Illustrative solar-like spectrum [ppm^2/uHz]: Harvey background + p modes (l=0,1,2)."""
    dnu = 0.263 * numax**0.772
    fwhm = 0.66 * numax**0.88
    sig_env = fwhm / 2.355
    a = 3382 * numax**-0.609
    b1, b2 = 0.317 * numax**0.97, 0.948 * numax**0.992
    zeta = 2 * np.sqrt(2) / np.pi
    bg = sum(zeta * a**2 / b / (1 + (nu / b) ** 4) for b in (b1, b2)) + white
    modes = np.zeros_like(nu)
    nmax = numax / dnu - eps
    for n in range(int(nmax) - 6, int(nmax) + 7):
        for l, V, shift in ((0, 1.0, 0.0), (1, 1.5, 0.5 - 0.025), (2, 0.6, -0.12)):
            nu0 = dnu * (n + eps + shift)
            if nu0 <= 0:
                continue
            env = np.exp(-0.5 * ((nu0 - numax) / sig_env) ** 2)
            H = 2 * (A_max**2 * V * env) / (np.pi * gamma)
            modes += H / (1 + 4 * ((nu - nu0) / gamma) ** 2)
    return bg, bg + modes, dnu


fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
nu = np.arange(1.0, 283.0, 0.008)
bg, P, dnu100 = solar_like_psd(nu, 100.0, 30.0, 0.12, 36.0)
real = P * rng.exponential(1.0, nu.size)
k = 400
sm = np.convolve(real, np.ones(k) / k, mode="same")
sm[: k // 2] = sm[-k // 2:] = np.nan
ax[0].loglog(nu, real, color="0.8", lw=0.3, rasterized=True)
ax[0].loglog(nu, sm, color=COLORS[0], lw=1.2, label="smoothed")
ax[0].loglog(nu, bg, color=COLORS[3], ls="--", lw=1.2, label="granulation + noise")
ax[0].annotate(r"$\nu_{\max}$", (100, 4e3), (100, 4e4), ha="center", fontsize=12,
               arrowprops=dict(arrowstyle="->"))
ax[0].set_xlabel(r"frequency [$\mu$Hz]")
ax[0].set_ylabel(r"PSD [ppm$^2\,\mu$Hz$^{-1}$]")
ax[0].set_title(r"(a) Kepler-like red giant, $\nu_{\max}=100\,\mu$Hz")
ax[0].set_ylim(5, 1e6)
ax[0].legend(loc="lower left")

z = (nu > 75) & (nu < 125)
ax[1].plot(nu[z], P[z], color=COLORS[0], lw=0.7)
eps = 1.2
pk = lambda f: P[np.argmin(np.abs(nu - f))]
for n in (9, 10):
    for lab, f0 in ((r"$\ell=0$", dnu100 * (n + eps)), (r"$\ell=2$", dnu100 * (n + eps - 0.12)),
                    (r"$\ell=1$", dnu100 * (n + eps + 0.475))):
        ax[1].text(f0, pk(f0) + 0.03 * P[z].max(), lab, ha="center", fontsize=9)
f9, f10 = dnu100 * (9 + eps), dnu100 * (10 + eps)
ax[1].annotate("", (f9, P[z].max() * 1.25), (f10, P[z].max() * 1.25),
               arrowprops=dict(arrowstyle="<->"))
ax[1].text(0.5 * (f9 + f10), P[z].max() * 1.3, rf"$\Delta\nu={dnu100:.1f}\,\mu$Hz", ha="center")
ax[1].set_ylim(0, P[z].max() * 1.5)
ax[1].set_xlabel(r"frequency [$\mu$Hz]")
ax[1].set_title("(b) zoom: the mode pattern")

nu2 = np.arange(0.02, 10, 0.008)
bg2, P2, dnu1 = solar_like_psd(nu2, 1.0, 2000.0, 0.03, 36.0)
real2 = P2 * rng.exponential(1.0, nu2.size)
sm2 = np.convolve(real2, np.ones(9) / 9, mode="same")
sm2[:5] = sm2[-5:] = np.nan
ax[2].loglog(nu2, real2, color="0.8", lw=0.3, rasterized=True)
ax[2].loglog(nu2, sm2, color=COLORS[0], lw=1.0)
ax[2].loglog(nu2, bg2, color=COLORS[3], ls="--", lw=1.2)
ax[2].annotate(r"$\nu_{\max}$", (1.0, 1.5e8), (1.0, 2e9), ha="center", fontsize=12,
               arrowprops=dict(arrowstyle="->"))
ax[2].set_ylim(1, 1e10)
ax[2].set_xlabel(r"frequency [$\mu$Hz]")
ax[2].set_title(rf"(c) luminous giant, $\nu_{{\max}}=1\,\mu$Hz, $\Delta\nu={dnu1:.2f}\,\mu$Hz")
top = ax[2].secondary_xaxis("top", functions=(inv, inv))
top.set_xlabel("period [d]", fontsize=11)
fig.tight_layout()
save(fig, "s01_kepler_spectra")
num.update(dnuHundred=f"{dnu100:.1f}", dnuOne=f"{dnu1:.2f}")

# ===================================================================== s02 landscape
classes = [  # name, P range [d], semi-amplitude range [mag] -- approximate, for orientation
    ("solar-like\nMS / subgiants", (0.002, 0.04), (2e-6, 5e-5)),
    ("red giants\n(Kepler)", (0.04, 2.5), (2e-5, 2e-3)),
    ("luminous giants,\nOSARGs, SRs", (2.5, 300), (1e-3, 0.2)),
    ("Miras", (100, 1000), (0.4, 4)),
    ("Cepheids", (1, 100), (0.05, 0.6)),
    ("RR Lyrae", (0.2, 1.0), (0.1, 0.6)),
    (r"$\delta$ Sct", (0.02, 0.3), (1e-3, 0.3)),
    (r"$\gamma$ Dor / SPB", (0.3, 5), (1e-3, 0.04)),
]
fig, ax = plt.subplots(figsize=(10, 6))
for i, (name, (p0, p1), (a0, a1)) in enumerate(classes):
    c = COLORS[i % len(COLORS)]
    ax.add_patch(plt.Rectangle((p0, a0), p1 - p0, a1 - a0, fc=c, ec=c, alpha=0.18, lw=1.2))
    ax.text(np.sqrt(p0 * p1), np.sqrt(a0 * a1), name, ha="center", va="center", fontsize=9)
P = np.geomspace(0.05, 1500, 100)
dchi2 = 40.0   # ~ false-alarm 1e-3 over ~1e5 independent frequencies
for G, ls in ((13, "-"), (16, "--"), (19, ":")):
    for nn, c in ((POS["ecl0"], COLORS[0]), (POS["b45"], COLORS[2])):
        n = TIMES[nn["key"]].size
        A = per_transit_error(G) * np.sqrt(2 * dchi2 / n)
        ax.plot([0.05, 1000], [A, A], ls=ls, color=c, lw=1.5)
    ax.text(1100, per_transit_error(G) * np.sqrt(2 * dchi2 / TIMES["ecl0"].size), f"$G={G}$", va="center", fontsize=10)
ax.plot([], [], color=COLORS[0], label=f"ecliptic ($n={TIMES['ecl0'].size}$)")
ax.plot([], [], color=COLORS[2], label=f"coverage ridge ($n={TIMES['b45'].size}$)")
ax.axvspan(1e-3, 0.25 / 2, color="0.9", zorder=-5)
ax.text(0.0013, 2, "periods $<3$\\,h:\naliased by the 6\\,h spin", fontsize=9, color="0.3")
ax.axvline(2005 / 2, color="0.4", ls="-.", lw=1)
ax.text(830, 2e-6, "half the\nDR4 baseline", fontsize=9, ha="right", color="0.3")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(1e-3, 3000); ax.set_ylim(1e-6, 10)
ax.set_xlabel("period [d]")
ax.set_ylabel("semi-amplitude [mag]")
ax.set_title("pulsators vs Gaia DR4 detection limits for a coherent sinusoid")
ax.legend(loc="upper center")
top = ax.secondary_xaxis("top", functions=(inv, inv))
top.set_xlabel(r"frequency [$\mu$Hz]")
save(fig, "s02_landscape")
for G, w in ((13, "Thirteen"), (16, "Sixteen"), (19, "Nineteen")):
    num[f"sigG{w}"] = f"{1e3 * per_transit_error(G):.0f}"
    num[f"AminEcl{w}"] = f"{1e3 * per_transit_error(G) * np.sqrt(2 * dchi2 / TIMES['ecl0'].size):.1f}"
    num[f"AminRidge{w}"] = f"{1e3 * per_transit_error(G) * np.sqrt(2 * dchi2 / TIMES['b45'].size):.1f}"

# ===================================================================== s03 alias spacing vs Dnu
numax_u = np.geomspace(0.05, 50, 400)
dnu_u = 0.263 * numax_u**0.772
fig, ax = plt.subplots(figsize=(8.5, 5))
ax.fill_between(numax_u, dnu_u * 0.9, dnu_u * 1.1, color=COLORS[0], alpha=0.2, lw=0)
ax.loglog(numax_u, dnu_u, color=COLORS[0], lw=2, label=r"large separation $\Delta\nu(\nu_{\max})$")
lines = [(1 / DAYS_PER_JULIAN_YEAR, r"1/yr", COLORS[5]), (F_PREC, r"1/63\,d (precession)", COLORS[3]),
         (2 * F_PREC, r"2/63\,d (high-latitude alias)", COLORS[2]),
         (1 / 2005, r"$1/T$ (DR4 resolution)", COLORS[4])]
cross = {}
for f, lab, c in lines:
    fu = per_day_to_microhertz(f)
    ax.axhline(fu, color=c, ls="--", lw=1.3)
    ax.text(0.055, fu * 1.12, lab, color=c, fontsize=10)
    nx = (fu / 0.263) ** (1 / 0.772)
    cross[lab] = nx
    if 0.05 < nx < 50:
        ax.plot(nx, fu, "o", color=c, ms=7)
ax.set_xlabel(r"$\nu_{\max}$ [$\mu$Hz]")
ax.set_ylabel(r"frequency spacing [$\mu$Hz]")
ax.set_title(r"when the window's alias spacings mimic $\Delta\nu$")
ax.legend(loc="upper left")
top = ax.secondary_xaxis("top", functions=(inv, inv))
top.set_xlabel(r"period $1/\nu_{\max}$ [d]")
save(fig, "s03_alias_vs_dnu")
num.update(numaxCrossPrec=f"{cross[lines[1][1]]:.2f}", numaxCrossTwoPrec=f"{cross[lines[2][1]]:.2f}",
           PCrossPrec=f"{1 / microhertz_to_per_day(cross[lines[1][1]]):.0f}", PCrossTwoPrec=f"{1 / microhertz_to_per_day(cross[lines[2][1]]):.1f}",
           resUHz=f"{per_day_to_microhertz(1 / 2005) * 1e3:.1f}")

# ===================================================================== s04 Kepler vs Gaia view
SNR = 4.0
sig = 1 / SNR
star = SolarLikeStar(numax=microhertz_to_per_day(1.0), amp=1.0, Q=30.0)
fu = np.linspace(0.02, 3.0, 3000)            # uHz
fd = microhertz_to_per_day(fu)
fig, ax = plt.subplots(4, 1, figsize=(9, 9.5), sharex=True)
ax[0].plot(fu, star.psd(fd), color=COLORS[0])
ax[0].set_ylabel(r"$P(f)$")
ax[0].set_title(r"(a) true spectrum: modes at $\nu_{\max}$, $\nu_{\max}\pm\Delta\nu$, granulation"
                r" ($\approx$ what a 4-yr continuous light curve gives)", loc="left", fontsize=11)
for a in ax:
    for fm in per_day_to_microhertz(star.mode_freqs):
        a.axvline(fm, color="0.6", lw=0.8, ls=":")
for a, key, lab in zip(ax[1:], ["ecl0", "b45", "b70"], ["(b)", "(c)", "(d)"]):
    t = TIMES[key]
    K = star.kernel().get_value(np.abs(t[:, None] - t[None, :]).ravel()).reshape(t.size, t.size)
    E = expected_periodogram(t, K + sig**2 * np.eye(t.size), fd)
    y = draw_light_curve(star, t, sig, rng, jitter=1e-12)
    _, pd_ = None, None
    from gaia_asteroseismology.spectral import dirty_periodogram
    fp, per = dirty_periodogram(t, y, microhertz_to_per_day(3.0), oversample=10)
    a.plot(per_day_to_microhertz(fp), per, color=COLORS[3], lw=0.6, alpha=0.8, label="one realisation")
    a.plot(fu, E, color="k", lw=1.2, label="expected periodogram")
    a.set_ylabel("power")
    a.set_title(f"{lab} Gaia DR4, {POS[key]['name']} {POS[key]['coord']}, $n={t.size}$", loc="left", fontsize=11)
ax[1].legend(loc="upper right", fontsize=9)
ax[-1].set_xlabel(r"frequency [$\mu$Hz]")
fig.tight_layout()
save(fig, "s04_kepler_vs_gaia")

# ===================================================================== s05 single-star likelihoods
star = SolarLikeStar(numax=microhertz_to_per_day(1.0), amp=1.0, Q=30.0, dnu_factor=1.03)
prior_c = star.numax * 10 ** 0.08
fig, ax = plt.subplots(3, 2, figsize=(12, 8.5), sharex=True)
t_ls = {}
for j, key in enumerate(["ecl0", "b70"]):
    t = TIMES[key]
    y = draw_light_curve(star, t, sig, np.random.default_rng(3 + j), jitter=1e-12)
    fr = frequency_grid(t.max() - t.min())
    lp = lognormal_prior(fr, prior_c, 0.2)
    grids = {"least squares (sinusoid)": sinusoid_loglike_grid(t, y, sig, fr),
             "GP, one SHO mode": gp_loglike_grid(t, y, sig, fr),
             "GP, seismic template": gp_loglike_grid(t, y, sig, fr, model="seismic")}
    for i, (name, L) in enumerate(grids.items()):
        a = ax[i, j]
        a.plot(per_day_to_microhertz(fr), L - L.max(), color=COLORS[0], lw=0.9, label=r"$\log L$")
        lpost = L + lp
        a.plot(per_day_to_microhertz(fr), lpost - lpost.max(), color=COLORS[3], lw=1.1, ls="--",
               label=r"$\log L$ + log prior (0.2 dex)")
        a.plot(per_day_to_microhertz(fr[np.argmax(lpost)]), 0, "v", color=COLORS[3], ms=9)
        for fm in per_day_to_microhertz(star.mode_freqs):
            a.axvline(fm, color="k", lw=0.8, ls=":")
        a.set_ylim(-30, 3)
        if j == 0:
            a.set_ylabel(r"$\log L - \max$")
        a.set_title(f"{name}: {POS[key]['name']}", fontsize=11, loc="left")
ax[0, 0].legend(loc="upper right", fontsize=9)
for a in ax[-1]:
    a.set_xlabel(r"trial $\nu_{\max}$ [$\mu$Hz]")
    a.set_xlim(0, 4.6)
fig.tight_layout()
save(fig, "s05_single_star")

# ===================================================================== s06 systematics
S = GaiaDR4Sampler()
ep = S.epochs(POS["b20"]["u"], np.random.default_rng(5), scan_angle=True)
t, fov, psi = ep.t, ep.fov, ep.psi
star = SolarLikeStar(numax=1 / 15.0, amp=0.35, Q=2000.0, side_amp=0.0, gran_amp=0.0)
y_star = draw_light_curve(star, t, sig, np.random.default_rng(8), jitter=1e-12)
sys = 0.5 * np.cos(2 * (psi - 0.6)) + 0.25 * np.where(fov == 1, 1, -1)
fr = frequency_grid(t.max() - t.min())
X = nuisance_matrix(fov, psi)
noise_only = sig * np.random.default_rng(9).standard_normal(t.size)
panels = [("(a) systematics + noise only, plain fit", noise_only + sys, None),
          ("(b) star + systematics, plain fit", y_star + sys, None),
          ("(c) star + systematics, systematics marginalised", y_star + sys, X),
          ("(d) reference: star without systematics", y_star, None)]
fig, ax = plt.subplots(4, 1, figsize=(9, 9), sharex=True)
for a, (title, yy, XX) in zip(ax, panels):
    L = sinusoid_loglike_grid(t, yy, sig, fr, X=XX)
    a.plot(per_day_to_microhertz(fr), L, color=COLORS[0], lw=0.8)
    a.axvline(per_day_to_microhertz(star.numax), color=COLORS[3], lw=1, ls=":")
    a.plot(per_day_to_microhertz(fr[np.argmax(L)]), L.max(), "v", color=COLORS[3], ms=8)
    a.set_ylabel(r"$\Delta\log L$")
    a.set_title(title, loc="left", fontsize=11)
ax[-1].set_xlabel(r"frequency [$\mu$Hz]")
ax[-1].set_xlim(0, 4.6)
fig.tight_layout()
save(fig, "s06_systematics")
num.update(sysN=f"{t.size}", sysStarP="15", sysStarAmp="0.35", sysScan="0.5", sysFov="0.25")

# ===================================================================== cost benchmarks
t = TIMES["b20"]
T = t.max() - t.min()
fr = frequency_grid(T)
y = draw_light_curve(SolarLikeStar(numax=1 / 40.0, amp=1.0, Q=30.0), t, sig, rng, jitter=1e-12)


def bench(fn, reps):
    fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps


c_ls = bench(lambda: sinusoid_loglike_grid(t, y, sig, fr), 20)
c_gp = bench(lambda: gp_loglike_grid(t, y, sig, fr), 2)
c_gps = bench(lambda: gp_loglike_grid(t, y, sig, fr, model="seismic"), 2)
c_dnu = bench(lambda: large_separation_loglike_scan(t, y, sig, 1 / 40.0, np.linspace(0.7, 1.4, 36)), 3)
n_eval = 3 * fr.size
num.update(nFreq=f"{fr.size}", costLSms=f"{1e3 * c_ls:.1f}", costGPs=f"{c_gp:.2f}",
           costGPSs=f"{c_gps:.2f}", costDnums=f"{1e3 * c_dnu:.0f}",
           costEvalGPus=f"{1e6 * c_gp / n_eval:.0f}", costEvalGPSus=f"{1e6 * c_gps / n_eval:.0f}",
           cpuhLSeEight=f"{c_ls * 1e8 / 3600:.0f}", cpuhGPSeEight=f"{c_gps * 1e8 / 3600:,.0f}".replace(",", "{,}"),
           cpuhLSbillion=f"{c_ls * 2e9 / 3600:,.0f}".replace(",", "{,}"),
           cpuhGPSbillion=f"{c_gps * 2e9 / 3600:,.0f}".replace(",", "{,}"))
print(f"costs per star: LS {1e3*c_ls:.1f} ms, GP {c_gp:.2f} s, GP-seismic {c_gps:.2f} s, dnu scan {1e3*c_dnu:.0f} ms")
save_numbers(num)
print("done")
