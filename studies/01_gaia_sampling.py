"""
Step 1: Gaia DR4 sampling and spectral window functions.

Figures (figures/):
  f01_sky_counts          transits over the sky, reference positions marked
  f02_counts_vs_latitude  why coverage peaks at |beta| = 45 deg
  f03_scan_geometry       angle star--spin axis vs time for three latitudes
  f04_epochs              DR4 epoch timelines at the reference positions
  f05_dt_hist             time between consecutive transits
  f06_window_low          |W(f)|^2 in the long-period-variable band
  f07_window_high         |W(f)|^2 up to 30 c/d (spin / FoV comb)
  f08_toy_star            one toy star: light curve, PSD, periodograms
"""
import matplotlib.pyplot as plt
import numpy as np
from reference_positions import POSITIONS

from gaia_asteroseismology.conventions import DAYS_PER_JULIAN_YEAR
from gaia_asteroseismology.coordinates import ecliptic_to_unit_vector
from gaia_asteroseismology.paths import DATA, FIGURES, save_numbers
from gaia_asteroseismology.plotting import COLORS, apply_style
from gaia_asteroseismology.sampling import GaiaDR4Sampler
from gaia_asteroseismology.sampling.data_gaps import T_DR4_END, T_EPSL_START, T_NSL_START
from gaia_asteroseismology.star_inference import (
    dirty_periodogram,
    expected_periodogram,
    window_function,
)
from gaia_asteroseismology.stars.populations import OscillatorPopulation, draw_light_curve

apply_style()
S = GaiaDR4Sampler()
epoch_rng = np.random.default_rng(42)   # epochs, then the toy star's noise (same stream as before)
sl = S.scanning_law
F_PREC, F_SPIN = S.precession_frequency, 24.0 / sl.spin_period_h
P_PREC = 1 / F_PREC
times = {p["key"]: S.epochs(p["u"], epoch_rng).t for p in POSITIONS}
num = {}

print(f"DR4 span {T_DR4_END - T_EPSL_START:.0f} d, precession period {P_PREC:.2f} d")
for p in POSITIONS:
    print(f"  {p['name']:16s} n = {times[p['key']].size}")
    num[f"n{p['mac']}"] = times[p["key"]].size

# ---------------------------------------------------------------- f01 sky map
dlon, dlat = 3.0, 2.0
lon_e = np.arange(0, 360 + dlon, dlon)
lat_e = np.arange(-90, 90 + dlat, dlat)
lon_c, lat_c = 0.5 * (lon_e[1:] + lon_e[:-1]), 0.5 * (lat_e[1:] + lat_e[:-1])
counts = np.array([[S.epochs(ecliptic_to_unit_vector(a, b), epoch_rng).n for a in lon_c] for b in lat_c])

fig = plt.figure(figsize=(8, 4.6))
ax = fig.add_subplot(projection="mollweide")
L, B = np.meshgrid(np.deg2rad(lon_e - 180), np.deg2rad(lat_e))
im = ax.pcolormesh(L, B, counts, cmap="Blues", vmin=0, vmax=np.percentile(counts, 99.5),
                   shading="flat", rasterized=True)
for i, p in enumerate(POSITIONS):
    x, y = np.deg2rad(p["lam"] - 180), np.deg2rad(p["beta"])
    ax.plot(x, y, "o", ms=8, mfc=COLORS[i], mec="white", mew=1.2)
    off = {"ecl0": (-10, -18), "lmc": (8, 4)}.get(p["key"], (6, 6))
    ax.annotate(p["name"], (x, y), xytext=off, textcoords="offset points", fontsize=10,
                color="k", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
ax.set_xticks(np.deg2rad(np.arange(-150, 181, 60)))
ax.set_xticklabels([rf"${v}^\circ$" for v in np.arange(30, 361, 60)], fontsize=9)
ax.set_yticks(np.deg2rad([-60, -45, -30, 0, 30, 45, 60]))
ax.set_yticklabels([rf"${v}^\circ$" for v in [-60, -45, -30, 0, 30, 45, 60]], fontsize=10)
ax.grid(True, color="0.5", lw=0.4, alpha=0.6)
ax.set_xlabel(r"ecliptic longitude $\lambda$")
ax.set_ylabel(r"ecliptic latitude $\beta$")
cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.6, pad=0.1)
cb.set_label("number of DR4 transits")
fig.savefig(FIGURES / "f01_sky_counts.pdf", bbox_inches="tight")
fig.savefig(FIGURES / "f01_sky_counts.png", bbox_inches="tight")
plt.close(fig)
area = np.broadcast_to(np.cos(np.deg2rad(lat_c))[:, None], counts.shape).ravel()
o = np.argsort(counts.ravel())
cdf = np.cumsum(area[o]) / area.sum()
wq = lambda q: counts.ravel()[o][np.searchsorted(cdf, q)]
sky_mean = np.average(counts.ravel(), weights=area)
num.update(nSkyMean=f"{sky_mean:.0f}",
           nSkyPerYear=f"{sky_mean / ((T_DR4_END - T_EPSL_START) / DAYS_PER_JULIAN_YEAR):.1f}",
           nSkyLow=f"{wq(0.05):.0f}", nSkyHigh=f"{wq(0.95):.0f}",
           PprecDays=f"{P_PREC:.1f}", DRspanDays=f"{T_DR4_END - T_EPSL_START:.0f}")

# ---------------------------------------------------------------- f02 counts vs |beta|
absb = np.abs(lat_c)
ub = np.unique(absb)
cnt_b = np.array([counts[absb == b].ravel() for b in ub])
# scan passages: groups of transits separated by > 1 d; and fraction of year observable
s_hat = np.stack([np.cos(sl.lam), np.sin(sl.lam), np.zeros_like(sl.lam)], -1)
rng = np.random.default_rng(1)
pas, per_pas, f_obs = [], [], []
for b in ub:
    n_p, n_t, fo = [], [], []
    for a in rng.uniform(0, 360, 12):
        u = ecliptic_to_unit_vector(a, b)
        t, _ = sl.transits(u)
        n_p.append(1 + np.sum(np.diff(t) > 1.0) if t.size else 0)
        n_t.append(t.size)
        ang = np.degrees(np.arccos(s_hat @ u))
        fo.append(np.mean((ang > 45) & (ang < 135)))
    pas.append(np.mean(n_p))
    per_pas.append(np.sum(n_t) / max(np.sum(n_p), 1))
    f_obs.append(np.mean(fo))
pas, per_pas, f_obs = map(np.array, (pas, per_pas, f_obs))
span_yr = (T_DR4_END - T_EPSL_START) / DAYS_PER_JULIAN_YEAR

fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
ax[0].fill_between(ub, np.percentile(cnt_b, 16, axis=1), np.percentile(cnt_b, 84, axis=1),
                   color=COLORS[0], alpha=0.25, lw=0, label="16--84\\% over $\\lambda$")
ax[0].plot(ub, np.median(cnt_b, axis=1), color=COLORS[0], label="median")
ax[0].set_ylabel("DR4 transits per star")
ax[0].set_title("(a) coverage")
ax[0].legend(loc="upper right")
ax[1].plot(ub, f_obs, color=COLORS[2])
ax[1].set_ylabel("fraction of the year")
ax[1].set_title(r"(b) Sun--star angle in $[45^\circ,135^\circ]$")
ax[1].set_ylim(0, 1.05)
ax[2].plot(ub, pas / span_yr, color=COLORS[1], label="scan passages per year")
ax[2].plot(ub, per_pas, color=COLORS[3], label="transits per passage")
ax[2].set_title("(c) how the transits come")
ax[2].legend(loc="center right")
for a in ax:
    a.set_xlabel(r"$|\beta|$ [deg]")
    a.axvline(45, color="0.5", ls=":", lw=1)
    a.set_xticks([0, 15, 30, 45, 60, 75, 90])
fig.tight_layout()
fig.savefig(FIGURES / "f02_counts_vs_latitude.pdf")
fig.savefig(FIGURES / "f02_counts_vs_latitude.png")
plt.close(fig)
i45 = np.argmin(np.abs(ub - 45))
i0 = 0
i70 = np.argmin(np.abs(ub - 69))
num.update(nBetaZero=f"{np.median(cnt_b[i0]):.0f}", nBetaFortyFive=f"{np.median(cnt_b[i45]):.0f}",
           nBetaSeventy=f"{np.median(cnt_b[i70]):.0f}",
           fobsEcl=f"{f_obs[i0]:.2f}", passEcl=f"{pas[i0] / span_yr:.1f}", passHigh=f"{pas[i70] / span_yr:.1f}",
           perPassEcl=f"{per_pas[i0]:.1f}", perPassFortyFive=f"{per_pas[i45]:.1f}",
           perPassHigh=f"{per_pas[i70]:.1f}")

# ---------------------------------------------------------------- f03 scan geometry
m = (sl.t > T_NSL_START) & (sl.t < T_NSL_START + DAYS_PER_JULIAN_YEAR)
td = sl.t[m] - T_NSL_START
fig, ax = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
for a, p, c in zip(ax, [POSITIONS[0], POSITIONS[2], POSITIONS[3]], [COLORS[0], COLORS[2], COLORS[3]]):
    u = p["u"]
    theta = np.degrees(np.arccos(sl.z[m] @ u))
    sun = np.degrees(np.arccos(s_hat[m] @ u))
    a.fill_between(td, np.clip(sun - 45, 0, 180), np.clip(sun + 45, 0, 180), color="0.85", lw=0,
                   label=r"allowed range: Sun--star angle $\pm 45^\circ$")
    a.plot(td, theta, color=c, lw=0.9, label=r"angle star--spin axis $\theta(t)$")
    a.axhline(90, color="k", lw=1, ls="--")
    tt, _ = sl.transits(u)
    tt = tt[(tt > T_NSL_START) & (tt < T_NSL_START + DAYS_PER_JULIAN_YEAR)] - T_NSL_START
    a.plot(tt, np.full(tt.size, 90), "|", color="k", ms=14, mew=1.2, label="transit ($\\theta=90^\\circ$)")
    a.set_ylim(0, 180)
    a.set_yticks([0, 45, 90, 135, 180])
    a.set_ylabel(r"$\theta$ [deg]")
    a.set_title(f"{p['label']}: {tt.size} transits in the first year", loc="left")
ax[-1].set_xlabel("days since start of the nominal scanning law (2014-08-22)")
fig.tight_layout(rect=(0, 0, 1, 0.95))
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, fontsize=10, bbox_to_anchor=(0.5, 1.0))
fig.savefig(FIGURES / "f03_scan_geometry.pdf")
fig.savefig(FIGURES / "f03_scan_geometry.png")
plt.close(fig)

# ---------------------------------------------------------------- f04 epoch timelines
fig, ax = plt.subplots(figsize=(9, 4))
for i, p in enumerate(POSITIONS):
    t = times[p["key"]]
    yr = 2014.56 + (t - T_EPSL_START) / DAYS_PER_JULIAN_YEAR
    ax.vlines(yr, i - 0.35, i + 0.35, color=COLORS[i], lw=0.8)
ax.set_yticks(range(len(POSITIONS)))
ax.set_yticklabels([f"{p['name']}\n{p['coord']}, $n={times[p['key']].size}$" for p in POSITIONS], fontsize=10)
ax.invert_yaxis()
ax.set_xlabel("year")
ax.set_xlim(2014.5, 2020.1)
ax.set_title("Gaia DR4 epochs (one tick = one field-of-view transit)")
ax.minorticks_off()
fig.tight_layout()
fig.savefig(FIGURES / "f04_epochs.pdf")
fig.savefig(FIGURES / "f04_epochs.png")
plt.close(fig)

# ---------------------------------------------------------------- f05 Delta t histogram
sel = [POSITIONS[0], POSITIONS[2], POSITIONS[5]]
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
bins = np.logspace(-2, 3, 90)
marks = [(1.775 / 24, r"1.8\,h"), (4.225 / 24, r"4.2\,h"), (0.5 / F_PREC, r"31\,d"), (1 / F_PREC, r"63\,d")]
for a, p in zip(ax, sel):
    i = POSITIONS.index(p)
    a.hist(np.diff(times[p["key"]]), bins=bins, color=COLORS[i], alpha=0.8)
    a.set_xscale("log")
    for j, (x, lab) in enumerate(marks):
        a.axvline(x, color="0.4", ls=":", lw=1)
        a.text(x * 1.1, 0.97 - 0.09 * (j % 2), lab, transform=a.get_xaxis_transform(),
               fontsize=9, va="top", color="0.3")
    a.set_title(f"{p['name']} {p['coord']}", fontsize=11)
    a.set_xlabel(r"$\Delta t$ between consecutive transits [d]")
ax[0].set_ylabel("number of pairs")
fig.tight_layout()
fig.savefig(FIGURES / "f05_dt_hist.pdf")
fig.savefig(FIGURES / "f05_dt_hist.png")
plt.close(fig)

# ---------------------------------------------------------------- f06 / f07 windows
FMAX = 30.0
win = {p["key"]: window_function(times[p["key"]], FMAX, oversample=10) for p in POSITIONS}

fig, ax = plt.subplots(3, 2, figsize=(11, 8), sharex=True, sharey=True)
side = {}
for i, (a, p) in enumerate(zip(ax.ravel(), POSITIONS)):
    f, W = win[p["key"]]
    lo = (f > 0) & (f <= 0.08)
    a.semilogy(f[lo], W[lo], color=COLORS[i], lw=0.8)
    a.axvline(1 / DAYS_PER_JULIAN_YEAR, color="0.3", ls="--", lw=0.8)
    for k in range(1, 6):
        a.axvline(k * F_PREC, color="0.3", ls=":", lw=0.8)
    a.set_ylim(1e-4, 1.5)
    a.set_title(f"{p['name']} {p['coord']}, $n={times[p['key']].size}$", fontsize=11)
    pk = (f > 0.003) & (f <= 0.08)
    side[p["key"]] = (W[pk].max(), f[pk][np.argmax(W[pk])], np.median(W[pk]))
for a in ax[-1]:
    a.set_xlabel(r"frequency $f$ [d$^{-1}$]")
for a in ax[:, 0]:
    a.set_ylabel(r"$|W(f)|^2/|W(0)|^2$")
for a in ax[0]:
    top = a.secondary_xaxis("top")
    top.set_xticks([1 / DAYS_PER_JULIAN_YEAR] + [k * F_PREC for k in range(1, 6)],
                   ["1/yr", "1/63d", "2/63d", "3/63d", "4/63d", "5/63d"], fontsize=8, rotation=45)
    top.minorticks_off()
fig.tight_layout()
fig.savefig(FIGURES / "f06_window_low.pdf")
fig.savefig(FIGURES / "f06_window_low.png")
plt.close(fig)
num.update(sideLMC=f"{side['lmc'][0]:.2f}", sideLMCfreqP=f"{1 / side['lmc'][1]:.1f}",
           sideHigh=f"{side['b70'][0]:.2f}", sideEcl=f"{side['ecl0'][0]:.2f}",
           floorEcl=f"{side['ecl0'][2]:.3f}", floorRidge=f"{side['b45'][2]:.3f}",
           floorLMC=f"{side['lmc'][2]:.3f}")

fig, ax = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
for a, p in zip(ax, [POSITIONS[1], POSITIONS[2]]):
    i = POSITIONS.index(p)
    f, W = win[p["key"]]
    nb = 4000
    fb = f[: (f.size // nb) * nb].reshape(nb, -1)
    Wb = W[: fb.size].reshape(nb, -1).max(1)
    a.semilogy(fb[:, 0], Wb, color=COLORS[i], lw=0.7)
    for k in range(1, int(FMAX / F_SPIN) + 1):
        a.axvline(k * F_SPIN, color="0.3", ls=":", lw=0.8)
    a.set_ylim(1e-3, 1.5)
    a.set_ylabel(r"$|W(f)|^2/|W(0)|^2$")
    a.set_title(f"{p['name']} {p['coord']}, $n={times[p['key']].size}$ (dotted: multiples of 4\\,d$^{{-1}}$)",
                fontsize=11)
ax[-1].set_xlabel(r"frequency $f$ [d$^{-1}$]")
fig.tight_layout()
fig.savefig(FIGURES / "f07_window_high.pdf")
fig.savefig(FIGURES / "f07_window_high.png")
plt.close(fig)

# ---------------------------------------------------------------- f08 toy star
pop = OscillatorPopulation()
star = pop.draw(1, rng=7)[0]
t = times["b20"]
t_dense = np.linspace(t.min(), t.max(), 4000)
y_all = draw_light_curve(star, np.concatenate([t_dense, t]), 0.0, rng=11)
y_dense = y_all[: t_dense.size]
y = y_all[t_dense.size:] + pop.sigma_obs * epoch_rng.standard_normal(t.size)

fg = np.linspace(1e-4, 0.08, 4000)
K = star.acf(np.abs(t[:, None] - t[None, :]).ravel()).reshape(t.size, t.size)
C = K + pop.sigma_obs**2 * np.eye(t.size)
Eper = expected_periodogram(t, C, fg)
f, per = dirty_periodogram(t, y, 0.08, oversample=10)

fig, ax = plt.subplots(3, 1, figsize=(9, 8.5))
yr = lambda tt: 2014.56 + (tt - T_EPSL_START) / DAYS_PER_JULIAN_YEAR
ax[0].plot(yr(t_dense), y_dense, color="0.45", lw=0.8, label="true light curve")
ax[0].plot(yr(t), y, "o", ms=5, color=COLORS[3], mec="white", mew=0.6, label=f"Gaia DR4 epochs ($n={t.size}$)")
ax[0].invert_yaxis()
ax[0].set_xlabel("year")
ax[0].set_ylabel(r"$\Delta m$ [mag]")
ax[0].legend(loc="lower left", ncol=2)
ax[0].set_title(r"(a) toy star at " + POSITIONS[1]["coord"] + r": periods "
                + ", ".join(f"{p:.0f}" for p in star.periods) + r"\,d, $Q$ = "
                + ", ".join(f"{q:.0f}" for q in star.Qs), loc="left")
ax[1].semilogy(fg, star.psd(fg), color=COLORS[0])
ax[1].set_ylabel(r"$P(f)$ [mag$^2$\,d]")
ax[1].set_ylim(star.psd(fg).max() * 1e-4, star.psd(fg).max() * 3)
ax[1].set_title("(b) true power spectrum of this star", loc="left")
ax[2].semilogy(f, per, color=COLORS[3], lw=0.9, label="periodogram of the 56 epochs")
ax[2].semilogy(fg, Eper, color="k", lw=1.2, label="its expectation: window $\\ast$ spectrum + noise")
ax[2].set_ylim(Eper.max() * 1e-3, Eper.max() * 5)
ax[2].set_ylabel(r"power [mag$^2$]")
ax[2].set_title("(c) what the Gaia sampling lets us see directly", loc="left")
ax[2].legend(loc="upper right")
for a in ax[1:]:
    a.set_xlabel(r"frequency $f$ [d$^{-1}$]")
    for k in range(1, 6):
        a.axvline(k * F_PREC, color="0.5", ls=":", lw=0.8)
fig.tight_layout()
fig.savefig(FIGURES / "f08_toy_star.pdf")
fig.savefig(FIGURES / "f08_toy_star.png")
plt.close(fig)
num.update(toyPone=f"{star.periods[0]:.0f}", toyPtwo=f"{star.periods[1]:.0f}",
           toyPthree=f"{star.periods[2]:.0f}", toyN=f"{t.size}")

np.savez(DATA / "dr4_sampling.npz", keys=[p["key"] for p in POSITIONS],
         **{f"t_{p['key']}": times[p["key"]] for p in POSITIONS})
save_numbers(num)
print("written", sorted(x.name for x in FIGURES.glob("f0*.png")))
