"""
Step 2: what can Gaia DR4 sampling tell us about the power spectrum?

Model: y_n ~ N(0, C_n), C_n = sum_b p_b Q_b(t_n) + sigma^2 I, with Q_b the
population-mean PSD restricted to band b (fiducial p_b = 1). The mixture over
the population has exactly this covariance, so the quadratic (QML) estimator
is unbiased for the population-mean spectrum
only its variance depends on the
star-to-star scatter.

Figures (figures/):
  f09_population_psd     individual-star spectra, population mean, bands
  f10_fisher_single      one star: bandpower errors at the reference positions
  f11_fisher_pooled      1000 stars: same window vs spread over the sky
  f12_correlations       bandpower correlation matrices
  f13_qml_montecarlo     QML scatter: Gaussian vs population draws
"""
import matplotlib.pyplot as plt
import numpy as np
from reference_positions import POSITIONS

from gaia_asteroseismology.paths import DATA, FIGURES, save_numbers
from gaia_asteroseismology.plotting import COLORS, apply_style
from gaia_asteroseismology.sampling import GaiaDR4Sampler
from gaia_asteroseismology.star_inference import band_templates, bandpower_fisher
from gaia_asteroseismology.stars.populations import OscillatorPopulation, draw_light_curve

apply_style()
rng = np.random.default_rng(3)
num = {}

# ---------------------------------------------------------------- spectrum & bands
pop = OscillatorPopulation()
fgrid = np.geomspace(1e-6, 5.0, 3000)
S_pop = pop.mean_psd(fgrid, n_mc=40000)
shape = lambda f: np.exp(np.interp(np.log(f), np.log(fgrid), np.log(S_pop)))

edges = np.concatenate([[1e-5], np.geomspace(1 / 2000, 0.1, 13)])
fc = np.sqrt(edges[:-1] * edges[1:])
Pc = 1 / fc
NB = fc.size
band_var = np.array([np.trapezoid(shape(f), f) for f in
                     (np.geomspace(lo, hi, 400) for lo, hi in zip(edges[:-1], edges[1:]))])
frac = band_var / band_var.sum()
labels = ["trend"] + [f"{p:.0f}" for p in Pc[1:]]
print("band centre periods [d]:", labels)
print("variance fraction per band:", np.round(frac, 3))
sig2 = pop.sigma_obs**2

fig, ax = plt.subplots(figsize=(8, 4.2))
for s in pop.draw(25, rng=5):
    ax.loglog(1 / fgrid, s.psd(fgrid), color="0.75", lw=0.6)
ax.loglog(1 / fgrid, S_pop, color=COLORS[0], lw=2, label="population mean $\\bar P(f)$")
ax.plot([], [], color="0.75", lw=0.6, label="25 individual stars")
for e in edges[1:-1]:
    ax.axvline(1 / e, color=COLORS[3], lw=0.7, ls="--")
ax.set_xlim(5e3, 5)
ax.set_ylim(S_pop.max() * 1e-5, S_pop.max() * 300)
ax.set_xlabel("period $1/f$ [d]")
ax.set_ylabel(r"$P(f)$ [mag$^2$\,d]")
ax.set_title("toy population spectrum; dashed lines = bandpower edges")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(FIGURES / "f09_population_psd.pdf")
fig.savefig(FIGURES / "f09_population_psd.png")
plt.close(fig)

# ---------------------------------------------------------------- 1. single stars
d = np.load(DATA / "dr4_sampling.npz")
times = {p["key"]: d[f"t_{p['key']}"] for p in POSITIONS}


def fisher_for(t):
    return bandpower_fisher(band_templates(t, edges, shape), sig2)


def marg(F):
    return np.sqrt(np.diag(np.linalg.inv(F)))


F1 = {p["key"]: fisher_for(times[p["key"]]) for p in POSITIONS}
core = (Pc > 50) & (Pc < 500)       # bands holding most of the variance
print(f"core bands hold {frac[core].sum():.0%} of the variance")
num["coreVarFrac"] = f"{100 * frac[core].sum():.0f}"

fig, ax = plt.subplots(figsize=(8, 4.8))
for i, p in enumerate(POSITIONS):
    e = marg(F1[p["key"]])
    ax.loglog(Pc[1:], e[1:], "o-", color=COLORS[i], ms=5,
              label=f"{p['name']} {p['coord']}, $n={times[p['key']].size}$")
    num[f"bestErr{p['mac']}"] = f"{e[core].min():.2f}"
    print(f"  {p['name']:16s} best core-band error {e[core].min():.2f}")
ax.axhline(1, color="k", ls="--", lw=1)
ax.text(1500, 0.72, r"100\% error", fontsize=10)
ax.invert_xaxis()
ax.set_xlabel("band centre period [d]")
ax.set_ylabel(r"$\sigma(p_b)/p_b$")
ax.set_title("one star: fractional error on each bandpower")
ax.legend(fontsize=9, loc="upper center")
ax.set_ylim(0.2, 3e3)
fig.tight_layout()
fig.savefig(FIGURES / "f10_fisher_single.pdf")
fig.savefig(FIGURES / "f10_fisher_single.png")
plt.close(fig)

# ---------------------------------------------------------------- 2. pooling
N_POOL = 1000
S = GaiaDR4Sampler()
epoch_rng = np.random.default_rng(7)
v = rng.normal(size=(N_POOL, 3))
v /= np.linalg.norm(v, axis=1)[:, None]
F_sky = np.zeros((NB, NB))
n_sky = []
for u in v:
    t = S.epochs(u, epoch_rng).t
    if t.size < 5:
        continue
    n_sky.append(t.size)
    F_sky += fisher_for(t)
n_sky = np.array(n_sky)
N_EP = n_sky.sum()
print(f"sky pool: {n_sky.size} stars, {N_EP} epochs")
same = {k: F1[k] * N_EP / times[k].size for k in ("b20", "lmc")}
e_sky, e_mid, e_lmc = marg(F_sky), marg(same["b20"]), marg(same["lmc"])
i30 = np.argmin(np.abs(Pc - 30))
num.update(nPool=f"{n_sky.size}", nPoolEpochs=f"{N_EP}",
           poolBest=f"{100 * e_sky[core].min():.0f}", poolCoreMax=f"{100 * e_sky[core].max():.0f}",
           poolThirtySky=f"{e_sky[i30]:.2f}", poolThirtyLMC=f"{e_lmc[i30]:.1f}",
           poolThirtyMid=f"{e_mid[i30]:.2f}",
           poolLongSky=f"{e_sky[1]:.2f}", poolLongMid=f"{e_mid[1]:.2f}", poolLongLMC=f"{e_lmc[1]:.2f}")

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.loglog(Pc[1:], e_mid[1:], "o-", color=COLORS[1], ms=5,
          label=f"all {N_EP} epochs at {POSITIONS[1]['coord']}")
ax.loglog(Pc[1:], e_lmc[1:], "s-", color=COLORS[5], ms=5,
          label=f"all {N_EP} epochs at the LMC")
ax.loglog(Pc[1:], e_sky[1:], "D-", color=COLORS[4], ms=5, lw=2,
          label=f"{n_sky.size} stars spread over the sky")
ax.invert_xaxis()
ax.set_xlabel("band centre period [d]")
ax.set_ylabel(r"$\sigma(p_b)/p_b$")
ax.set_title(f"pooling {n_sky.size} stars (same total number of epochs)")
ax.legend(fontsize=10, loc="upper center")
fig.tight_layout()
fig.savefig(FIGURES / "f11_fisher_pooled.pdf")
fig.savefig(FIGURES / "f11_fisher_pooled.png")
plt.close(fig)


def corr(F):
    Ci = np.linalg.inv(F)
    dd = np.sqrt(np.diag(Ci))
    return Ci / np.outer(dd, dd)


R = {"Mid latitude, one star": corr(F1["b20"]), "LMC, one star": corr(F1["lmc"]),
     "spread over the sky": corr(F_sky)}
off = lambda M: np.abs(M[~np.eye(NB, dtype=bool)]).max()
num.update(corrMaxMid=f"{off(R['Mid latitude, one star']):.2f}",
           corrMaxLMC=f"{off(R['LMC, one star']):.2f}",
           corrMaxSky=f"{off(R['spread over the sky']):.2f}",
           corrLMCtrendThirty=f"{R['LMC, one star'][0, i30]:.2f}")
fig, ax = plt.subplots(1, 3, figsize=(13, 4.6))
for a, (title, M) in zip(ax, R.items()):
    im = a.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
    a.set_title(title)
    a.set_xticks(range(NB), labels, rotation=90, fontsize=9)
    a.set_yticks(range(NB), labels, fontsize=9)
    a.minorticks_off()
    a.tick_params(length=0)
    a.set_xlabel("band centre period [d]")
fig.colorbar(im, ax=ax, shrink=0.8, label="correlation of bandpower errors")
fig.savefig(FIGURES / "f12_correlations.pdf", bbox_inches="tight")
fig.savefig(FIGURES / "f12_correlations.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 3. QML Monte Carlo
t = times["b20"]
Qs = band_templates(t, edges, shape)
C = Qs.sum(0) + sig2 * np.eye(t.size)
Ci = np.linalg.inv(C)
F = 0.5 * np.einsum("ij,ajk,kl,bli->ab", Ci, Qs, Ci, Qs)
Finv = np.linalg.inv(F)
CQC = np.einsum("ij,ajk,kl->ail", Ci, Qs, Ci)
bias = 0.5 * np.einsum("aij,ji->a", Qs, Ci)


def qml(Y):
    q = 0.5 * np.einsum("si,aij,sj->sa", Y, CQC, Y) - bias
    return 1.0 + q @ Finv.T     # one Newton step from p = 1


N_MC = 3000
Yg = rng.standard_normal((N_MC, t.size)) @ np.linalg.cholesky(C).T
Yp = np.array([draw_light_curve(s, t, pop.sigma_obs, rng=rng) for s in pop.draw(N_MC, rng=rng)])
pg, pp = qml(Yg), qml(Yp)
sig_F = np.sqrt(np.diag(Finv))
rg, rp = pg.std(0) / sig_F, pp.std(0) / sig_F
print("std/sigma_F Gaussian  :", np.round(rg, 2))
print("std/sigma_F population:", np.round(rp, 2))
num.update(nMC=f"{N_MC}", qmlGaussLo=f"{rg.min():.2f}", qmlGaussHi=f"{rg.max():.2f}",
           qmlPopCoreLo=f"{rp[core].min():.1f}", qmlPopCoreHi=f"{rp[core].max():.1f}",
           qmlPopLo=f"{rp.min():.1f}", qmlPopHi=f"{rp.max():.1f}",
           neffLo=f"{rp[core].min() ** 2:.0f}", neffHi=f"{rp[core].max() ** 2:.0f}")

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.loglog(Pc[1:], sig_F[1:], "-", color="k", lw=1.5, label="Fisher prediction")
ax.loglog(Pc[1:], pg.std(0)[1:], "o", color=COLORS[0], ms=7,
          label="simulated: Gaussian process with the mean spectrum")
ax.loglog(Pc[1:], pp.std(0)[1:], "s", color=COLORS[3], ms=7,
          label="simulated: stars drawn from the population")
ax.invert_xaxis()
ax.set_xlabel("band centre period [d]")
ax.set_ylabel(r"scatter of $\hat p_b$ (one star)")
ax.set_title(f"{N_MC} simulated stars at {POSITIONS[1]['coord']}: quadratic estimator")
ax.legend(fontsize=10, loc="upper center")
ax.set_ylim(0.3, 3e3)
fig.tight_layout()
fig.savefig(FIGURES / "f13_qml_montecarlo.pdf")
fig.savefig(FIGURES / "f13_qml_montecarlo.png")
plt.close(fig)

num.update(nBands=f"{NB}")
save_numbers(num)
np.savez(DATA / "fisher.npz", edges=edges, F_sky=F_sky, n_sky=n_sky,
         **{f"F_{k}": v for k, v in F1.items()}, qml_gauss=pg, qml_pop=pp)
print("done")
